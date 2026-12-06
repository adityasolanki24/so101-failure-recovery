"""Refine a contextual GR00T target estimate with learned moments from its early visual patch embeddings."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F


def patch_projection(cp):
    prefix = "_groot_model.backbone.model.model.visual.patch_embed.proj."
    with safe_open(cp / "model.safetensors", framework="pt", device="cpu") as f:
        # Repeating a still RGB image over the temporal kernel makes the native
        # 3-D patch projection exactly a 2-D convolution with these summed weights.
        return f.get_tensor(prefix + "weight").float().sum(2), f.get_tensor(prefix + "bias").float()


def patch_samples(paths, projection):
    rng = np.random.default_rng(4100)
    xx, yy = [], []
    for path in paths:
        with np.load(path) as d:
            images = d["front"]
        for image in images:
            r, g, b = image.astype(np.int16).transpose(2, 0, 1)
            mask = ((r > 75) & (r > 1.8 * g) & (r > 1.8 * b)).astype("uint8")
            n, components, stats, _ = cv2.connectedComponentsWithStats(mask)
            if n > 1:
                mask = (components == (1 + np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype("uint8")
            regions = mask.reshape(30, 16, 40, 16).transpose(0, 2, 1, 3).reshape(1200, 16, 16)
            counts = regions.sum((1, 2))
            pos = np.flatnonzero(counts > 0)
            neg = rng.choice(np.flatnonzero(counts == 0), size=32, replace=False)
            ids = np.r_[pos, neg]
            target = regions[ids].astype("float32")
            area = target.mean((1, 2))
            coords = (np.arange(16) + 0.5) / 16
            px = (target * coords[None, None, :]).sum((1, 2)) / np.maximum(1, counts[ids])
            py = (target * coords[None, :, None]).sum((1, 2)) / np.maximum(1, counts[ids])
            labels = np.stack([counts[ids] >= 3, area, px, py], axis=-1)
            rgb = image.reshape(30, 16, 40, 16, 3).transpose(0, 2, 4, 1, 3).reshape(1200, -1)[ids]
            w, bias = projection
            xx.append(F.linear(torch.from_numpy(rgb).float() / 127.5 - 1, w.flatten(1), bias))
            yy.append(torch.from_numpy(labels).float())
    return torch.cat(xx), torch.cat(yy)


def network(width):
    return nn.Sequential(nn.Linear(width, 96), nn.GELU(), nn.Linear(96, 64), nn.GELU(), nn.Linear(64, 4))


def error(raw, target):
    presence = F.binary_cross_entropy_with_logits(raw[:, 0], target[:, 0])
    estimate = raw[:, 1:].sigmoid()
    coverage = (estimate[:, 0] - target[:, 1]).square().mean()
    location = ((estimate[:, 1:] - target[:, 2:]).square().mean(1) * target[:, 1]).mean()
    return presence + 10 * coverage + 5 * location


def fit(source, cp, acquisition, out):
    torch.set_num_threads(3)
    projection = patch_projection(cp)
    acquired = json.loads(acquisition.read_text())["trials"]
    if len(acquired) != 160:
        raise ValueError("Incomplete separate acquisition cohort")
    initial = sorted(source.glob("train-*.npz"))[:32]
    later = [source / f"train-{r['layout'] - 65000:03d}.npz" for r in acquired if r.get("lesson_verified")]
    if not later or any(r["success"] for r in acquired if r.get("lesson_verified")):
        raise ValueError("Expected physically verified lessons on learner failures")
    train, ty = patch_samples(initial, projection)
    extra, ey = patch_samples(later, projection)
    val, vy = patch_samples(sorted(source.glob("validation-*.npz")), projection)
    torch.manual_seed(4100)
    center = train.mean(0)
    _, s, axes = torch.pca_lowrank(train - center, q=96, center=False, niter=3)
    axes = axes / (s / (len(train) - 1) ** 0.5).clamp_min(0.01)
    x = (train - center) @ axes
    v = (val - center) @ axes
    head = network(96)
    for stage in ("initial", "updated"):
        if stage == "updated":
            x = torch.cat([x, (extra - center) @ axes])
            ty = torch.cat([ty, ey])
            head.load_state_dict(torch.load(out / "initial.pt", weights_only=True)["state"])
        opt = torch.optim.AdamW(head.parameters(), lr=0.001)
        best = float("inf")
        for epoch in range(80):
            for idx in torch.randperm(len(x)).split(256):
                loss = error(head(x[idx]), ty[idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            if epoch % 5 == 4:
                with torch.no_grad():
                    score = error(head(v), vy).item()
                if score < best:
                    best = score
                    torch.save(
                        {
                            "center": center,
                            "axes": axes,
                            "state": head.state_dict(),
                            "validation_loss": score,
                            "epoch": epoch + 1,
                            "layouts": len(initial) + (len(later) if stage == "updated" else 0),
                        },
                        out / f"{stage}.pt",
                    )
        print(stage, "patch validation loss", best, flush=True)


def restore_coarse(path):
    from vlm_spatial_readout import TargetReadout

    saved = torch.load(path, weights_only=True)
    net = TargetReadout(saved["axes"].shape[1]).cuda().eval()
    net.load_state_dict(saved["state"])
    return net, saved["mean"].cuda(), saved["axes"].cuda()


def restore_refiner(path):
    saved = torch.load(path, weights_only=True)
    net = network(saved["axes"].shape[1]).cuda().eval()
    net.load_state_dict(saved["state"])
    return net, saved["center"].cuda(), saved["axes"].cuda()


def refine(raw, coarse):
    # Predict visible area and first moments per 16x16 patch. A broad prior
    # from the contextual action head downweights remote distractors.
    p = raw.sigmoid()
    area = p[..., 1] * p[..., 0] * (p[..., 0] > 0.5)
    y, x = torch.meshgrid(torch.arange(30, device=p.device), torch.arange(40, device=p.device), indexing="ij")
    origin = torch.stack((x, y), dim=-1).reshape(1, 1200, 2)
    xy = 16 * (origin + p[..., 2:])
    prior = torch.exp(-((xy - coarse) ** 2).sum(-1) / (2 * 72**2))
    weight = area * prior
    chosen = weight.sum(1).argmax()
    total = weight[chosen].sum()
    if float(total) < 0.01:
        return coarse
    return (xy[chosen] * weight[chosen, :, None]).sum(0) / total


@torch.no_grad()
def evaluate(cp, motor_file, coarse_dir, out):
    from matched_frames import MatchedRenderer
    from native_pair_model import load_parent
    from prepare_vlm_readout import observations, scene_spec
    from vlm_spatial_readout import execute_motor, image_tokens

    from so101_recovery.volo.pick_gate import GATE, LAYOUTS, PickScene, PickScore

    policy, pre, _ = load_parent(cp)
    policy._groot_model.action_head.model.cpu()
    torch.cuda.empty_cache()
    coarse = [restore_coarse(coarse_dir / n) for n in ("readout.pt", "updated.pt")]
    refiners = [restore_refiner(out / f"{s}.pt") for s in ("initial", "updated")]
    w, b = [a.cuda() for a in patch_projection(cp)]
    trials = []
    with np.load(motor_file) as motor, MatchedRenderer() as renderer:
        for i in range(128, 192):
            spec = scene_spec("test", i)
            LAYOUTS[spec["id"]] = spec
            sim = PickScene(spec["id"], hz=30, width=640, height=480)
            try:
                judge = PickScore(float(sim.object_pos(GATE["target"])[2]))
                views = observations(sim, motor["clear"], judge, renderer)
                query = hashlib.sha256(sim.integration_state().tobytes()).hexdigest()
                features = image_tokens(policy, pre, views)
                positions = [
                    net(((features - m) @ axes)[None])[2][0] * features.new_tensor([640.0, 480.0])
                    for net, m, axes in coarse
                ]
                rgb = torch.from_numpy(views["front"]).cuda().permute(0, 3, 1, 2).float() / 127.5 - 1
                patches = F.conv2d(rgb, w, b, stride=16).flatten(2).transpose(1, 2)
                moments = [net((patches - m) @ axes) for net, m, axes in refiners]
                points = {
                    "coarse_updated": positions[1],
                    "refined_initial": refine(moments[0], positions[0]),
                    "initial_refiner_updated_coarse": refine(moments[0], positions[1]),
                    "refined_updated": refine(moments[1], positions[1]),
                }
            finally:
                sim.env.close()
            outcomes = {}
            for label, point in points.items():
                sim = PickScene(spec["id"], hz=30, width=640, height=480)
                try:
                    judge = PickScore(float(sim.object_pos(GATE["target"])[2]))
                    for a in motor["clear"]:
                        if judge.reason:
                            break
                        sim.step(a, judge)
                    if hashlib.sha256(sim.integration_state().tobytes()).hexdigest() != query:
                        raise ValueError("Mismatched post-clearing physics state")
                    pixel = point.cpu().numpy()
                    execute_motor(sim, judge, motor, pixel)
                    outcomes[label] = {
                        "success": judge.reason == "lifted_and_held",
                        "reason": judge.reason or "timeout",
                        "pixel": pixel.tolist(),
                        "max_lift_m": judge.max_lift_m,
                        "longest_hold_s": judge.longest_hold_s,
                        "teacher_actions": 0,
                        "ticks": sim.ticks,
                    }
                finally:
                    sim.env.close()
            trials.append(
                {
                    "layout": spec["id"],
                    "seed": spec["seed"],
                    "query_state_sha256": query,
                    "query_rgb_sha256": {
                        k: hashlib.sha256(views[k].tobytes()).hexdigest() for k in ("front", "wrist")
                    },
                    "arms": outcomes,
                }
            )
            (out / "trials.json").write_text(json.dumps(trials, indent=2))
            if len(trials) % 8 == 0:
                print(
                    len(trials), {k: sum(r["arms"][k]["success"] for r in trials) for k in points}, flush=True
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("fit", "evaluate"))
    for k in ("checkpoint", "source", "acquisition", "motor", "coarse", "output"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    if a.mode == "fit":
        fit(a.source, a.checkpoint, a.acquisition, a.output)
    else:
        evaluate(a.checkpoint, a.motor, a.coarse, a.output)
