"""Learn a target position from frozen GR00T image tokens and demonstrate it with the 96-pick motor head."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from matched_frames import MatchedRenderer
from native_pair_data import window
from native_pair_model import load_parent
from prepare_vlm_readout import observations, scene_spec, visible_label
from torch import nn
from torch.utils.data import default_collate

from so101_recovery.volo.pick_gate import GATE, LAYOUTS, PickScene, PickScore


@torch.no_grad()
def image_tokens(policy, pre, views):
    rows = [
        window(s, [o, w], GATE["instruction"])
        for s, o, w in zip(views["state"], views["front"], views["wrist"], strict=True)
    ]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        batch = pre(default_collate(rows))
        core = policy._groot_model
        inp, _ = core.prepare_input(policy._filter_groot_inputs(batch, include_action=False))
        backbone = core.action_head.process_backbone_output(core.backbone(inp))
        mask = backbone.image_mask
        grids = batch["image_grid_thw"].reshape(-1, 3)
        if not torch.all(grids == grids.new_tensor([1, 16, 22])) or not (mask.sum(-1) == 176).all():
            raise ValueError(f"Unexpected camera token grid {grids.tolist()}")
        # camera_0 is overhead. Both camera embeddings were supplied to GR00T.
        all_images = backbone.backbone_features[mask].reshape(len(rows), 176, -1)
        return all_images[:, :88].float()


class TargetReadout(nn.Module):
    def __init__(self, width):
        super().__init__()
        y, x = torch.meshgrid((torch.arange(8) + 0.5) / 8, (torch.arange(11) + 0.5) / 11, indexing="ij")
        self.register_buffer("centers", torch.stack((x.flatten(), y.flatten()), dim=-1))
        self.net = nn.Sequential(
            nn.Linear(width + 2, 128), nn.GELU(), nn.Linear(128, 96), nn.GELU(), nn.Linear(96, 3)
        )

    def forward(self, x):
        cells = self.centers.expand(*x.shape[:-1], 2)
        v = self.net(torch.cat((x, cells), dim=-1))
        scores = v[..., 0].flatten(1)
        xy = cells + v[..., 1:].tanh() * 0.18
        mean = (scores.softmax(-1).view(*xy.shape[:-1], 1) * xy).sum(dim=(1, 2))
        return scores, xy, mean


def fit(data, output, previous=None):
    target_size = torch.tensor([640.0, 480.0], device="cuda")
    splits = {}
    for split in ("train", "validation"):
        part = data[split]
        x = part["x"].cuda().float()
        labels = part["labels"].cuda().float()
        confidence = labels[:, :, 2]
        keep = confidence.max(-1).values >= 200
        centers = labels[:, :, :2] / target_size
        target = centers[torch.arange(len(x), device="cuda"), confidence.argmax(-1)]
        splits[split] = (x[keep], target[keep], confidence[keep])
    torch.manual_seed(4100)
    x, target, confidence = splits["train"]
    # Learn the feature projection on training layouts only.
    if previous is None:
        flat = x.flatten(0, 2)
        subset = flat[torch.randperm(len(flat), device="cuda")[:12000]]
        mean = subset.mean(0)
        _, sval, axes = torch.pca_lowrank(subset - mean, q=160, center=False, niter=3)
        axes = axes / (sval / (len(subset) - 1) ** 0.5).clamp_min(0.01)
    else:
        initial = torch.load(previous, weights_only=True)
        mean, axes = initial["mean"].cuda(), initial["axes"].cuda()
    x = (x - mean) @ axes
    vx, vt, _ = splits["validation"]
    vx = (vx - mean) @ axes
    model = TargetReadout(x.shape[-1]).cuda()
    if previous is not None:
        model.load_state_dict(initial["state"])
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    best = float("inf")
    for epoch in range(240):
        for idx in torch.randperm(len(x), device="cuda").split(32):
            scores, xy, pred = model(x[idx])
            truth = target[idx, None, None, :]
            d = (model.centers - truth) * x.new_tensor([11.0, 8.0])
            cell = (-d.square().sum(-1) / (0.6**2)).softmax(-1)
            visibility = confidence[idx].square()
            density = (visibility / visibility.sum(1, keepdim=True).clamp_min(1))[:, :, None] * cell
            ce = -(density.flatten(1) * scores.log_softmax(-1)).sum(-1).mean()
            local = ((xy - truth).square().sum(-1) * density).sum((1, 2)).mean()
            loss = ce + 450 * local + 350 * (pred - target[idx]).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if epoch % 10 == 9:
            with torch.no_grad():
                err = ((model(vx)[2] - vt) * target_size).norm(dim=-1).mean().item()
            if err < best:
                best = err
                torch.save(
                    {
                        "mean": mean.cpu(),
                        "axes": axes.cpu(),
                        "state": {n: t.cpu() for n, t in model.state_dict().items()},
                        "train": len(x),
                        "validation": len(vx),
                        "epoch": epoch + 1,
                        "validation_mean_px": err,
                    },
                    output,
                )
    print("selected by validation mean pixel error", best, flush=True)


def encode(policy, pre, source, cache):
    data = {}
    for split in ("train", "validation"):
        xs, labels = [], []
        paths = sorted(source.glob(f"{split}-*.npz"))[:32]
        if len(paths) != 32:
            raise ValueError("Need 32 initial and 32 validation layouts")
        for path in paths:
            with np.load(path) as item:
                xs.append(image_tokens(policy, pre, item).cpu().half())
                labels.append(torch.as_tensor(item["labels"]))
        data[split] = {"x": torch.stack(xs), "labels": torch.stack(labels)}
        print("encoded", split, len(xs), flush=True)
    torch.save(data, cache)
    return data


@torch.no_grad()
def assess(policy, pre, path, motor_file, output, acquisition=False, test_start=0, renderer=None):
    package = torch.load(path, weights_only=True)
    model = TargetReadout(package["axes"].shape[1]).cuda().eval()
    model.load_state_dict(package["state"])
    mean, axes = package["mean"].cuda(), package["axes"].cuda()
    rows = []
    lessons, labels = [], []
    with np.load(motor_file) as motor:
        for i in range(32, 192) if acquisition else range(test_start, test_start + 64):
            spec = scene_spec("train" if acquisition else "test", i)
            LAYOUTS[spec["id"]] = spec
            sim = PickScene(spec["id"], hz=30, width=640, height=480)
            try:
                score = PickScore(float(sim.object_pos(GATE["target"])[2]))
                views = observations(sim, motor["clear"], score, renderer)
                tokens = image_tokens(policy, pre, views)
                pixel = (
                    (model(((tokens - mean) @ axes)[None])[2][0] * tokens.new_tensor([640.0, 480.0]))
                    .cpu()
                    .numpy()
                )
                query_state = hashlib.sha256(sim.integration_state().tobytes()).hexdigest()
                execute_motor(sim, score, motor, pixel)
                rows.append(
                    {
                        "layout": spec["id"],
                        "query_rgb_sha256": {
                            k: hashlib.sha256(views[k].tobytes()).hexdigest() for k in ("front", "wrist")
                        },
                        "seed": spec["seed"],
                        "predicted_pixel": pixel.tolist(),
                        "success": score.reason == "lifted_and_held",
                        "reason": score.reason or "timeout",
                        "max_lift_m": score.max_lift_m,
                        "longest_hold_s": score.longest_hold_s,
                        "ticks": sim.ticks,
                        "teacher_actions": 0,
                        "query_state_sha256": query_state,
                    }
                )
            finally:
                sim.env.close()
            if acquisition and not rows[-1]["success"]:
                target = np.array([visible_label(im) for im in views["front"]])
                best = target[target[:, 2].argmax()]
                rows[-1]["lesson_verified"] = False
                if best[2] >= 200:
                    repeat = PickScene(spec["id"], hz=30, width=640, height=480)
                    try:
                        judge = PickScore(float(repeat.object_pos(GATE["target"])[2]))
                        observations(repeat, motor["clear"], judge)
                        if hashlib.sha256(repeat.integration_state().tobytes()).hexdigest() != query_state:
                            raise RuntimeError("Teacher verification began at a different state")
                        execute_motor(repeat, judge, motor, best[:2])
                        if judge.reason == "lifted_and_held":
                            lessons.append(tokens.cpu().half())
                            labels.append(torch.as_tensor(target))
                            rows[-1].update(
                                lesson_verified=True,
                                teacher_pixel=best[:2].tolist(),
                                teacher_lift_m=judge.max_lift_m,
                            )
                    finally:
                        repeat.env.close()
            output.write_text(
                json.dumps(
                    {
                        "train": package["train"],
                        "validation": package["validation"],
                        "validation_mean_px": package["validation_mean_px"],
                        "readout_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                        "motor_sha256": hashlib.sha256(motor_file.read_bytes()).hexdigest(),
                        "trials": rows,
                    },
                    indent=2,
                )
            )
            if len(rows) % 8 == 0:
                print(
                    "acquisition" if acquisition else "test",
                    sum(r["success"] for r in rows),
                    "/",
                    len(rows),
                    flush=True,
                )
    if acquisition:
        if not lessons:
            raise ValueError("No verified coordinate lessons")
        return {"x": torch.stack(lessons), "labels": torch.stack(labels)}


def execute_motor(sim, score, motor, pixel):
    x, y = (pixel - motor["center"]) / motor["scale"]
    basis = np.array([1, x, y, x * x, x * y, y * y, x**3, x * x * y, x * y * y, y**3])
    predicted = (basis @ motor["coef"]).reshape(-1, 6)
    start = sim.env.data.qpos[:6].copy()
    t = np.arange(1, 45)[:, None] / 44
    approach = start + t * t * (3 - 2 * t) * (predicted[0] - start)
    actions = np.concatenate((approach, predicted[1:], np.repeat(predicted[-1:], 240, axis=0)))
    for a in actions:
        if score.reason or sim.ticks >= 240:
            break
        sim.step(a, score)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "source", "motor", "out"):
        p.add_argument(name, type=Path)
    p.add_argument(
        "--replication", action="store_true", help="Evaluate both frozen readouts on test layouts 64–127"
    )
    p.add_argument(
        "--frozen-test", action="store_true", help="Compare both frozen readouts on both 64-layout cohorts"
    )
    a = p.parse_args()
    a.out.mkdir(exist_ok=True)
    policy, pre, _ = load_parent(a.checkpoint)
    if a.replication or a.frozen_test:
        cohorts = (("physics", 0), ("replication", 64)) if a.frozen_test else (("replication", 64),)
        with MatchedRenderer() as renderer:
            for cohort, index in cohorts:
                for label, name in (("initial", "readout.pt"), ("updated", "updated.pt")):
                    assess(
                        policy,
                        pre,
                        a.out / name,
                        a.motor,
                        a.out / f"{label}-{cohort}.json",
                        test_start=index,
                        renderer=renderer,
                    )
        raise SystemExit(0)
    cache = a.out / "features.pt"
    data = torch.load(cache, weights_only=True) if cache.exists() else encode(policy, pre, a.source, cache)
    path = a.out / "readout.pt"
    if not path.exists():
        fit(data, path)
    lessons_path = a.out / "lessons.pt"
    if not lessons_path.exists():
        lessons = assess(policy, pre, path, a.motor, a.out / "acquisition.json", acquisition=True)
        torch.save(lessons, lessons_path)
    lessons = torch.load(lessons_path, weights_only=True)
    updated = a.out / "updated.pt"
    if not updated.exists():
        data["train"] = {k: torch.cat([v, lessons[k]]) for k, v in data["train"].items()}
        fit(data, updated, previous=path)
    for label, checkpoint in (("initial", path), ("updated", updated)):
        assess(policy, pre, checkpoint, a.motor, a.out / f"{label}-physics.json")
