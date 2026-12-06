"""Supervise existing GR00T image attention with training-only spatial labels from the camera."""

import argparse
import itertools
import json
from pathlib import Path

import torch
from native_decoder_fit import image_input, processor_edge
from native_decoder_mlp import home_rows
from native_pair_model import cached_features, load_parent
from prepare_vlm_readout import visible_label
from torch.utils.data import default_collate


@torch.inference_mode()
def cache_images(runtime, windows, out):
    policy, pre, _ = runtime
    bank = []
    for group in itertools.batched(windows, 2):
        keys, examples = zip(*group)
        labels = []
        for w in examples:
            raw = (255 * w["observation.images.camera_0"].permute(1, 2, 0)).round().byte().numpy()
            crop = image_input(raw, "workcell")
            # The crop coordinates are fixed for every layout. These labels are training only.
            x, y, area = visible_label(raw[136:280, 164:476])
            labels.append(torch.tensor([x / 312, y / 144, float(area >= 120)]))
            w["observation.images.camera_0"] = torch.from_numpy(crop.copy()).permute(2, 0, 1).float() / 255
        with processor_edge(pre, 384), torch.autocast("cuda", dtype=torch.bfloat16):
            data = pre(default_collate(examples))
            grid = data["image_grid_thw"].reshape(len(group), 2, 3)
            feats = cached_features(policy, data)
        for i, key in enumerate(keys):
            first = grid[i, 0].tolist()
            if first != [1, 24, 32] or grid[i, 1].tolist() != first:
                raise ValueError(f"Unexpected GR00T camera grid {first}")
            tokens = feats["context"][i][feats["image"][i] & feats["mask"][i]]
            if tokens.shape != (384, 2048):
                raise ValueError(f"Unexpected native image token shape {tokens.shape}")
            bank.append(
                (key, tokens.detach().cpu().half(), labels[i], feats["action"][i, :, :6].cpu().float())
            )
        if len(bank) % 64 == 0:
            print("Encoded native images", len(bank), flush=True)
    torch.save(bank, out)


def fit(bank, held, out):
    torch.manual_seed(8192)
    rows = [r for r in bank if r[0][2] == 40 and r[2][2] > 0]
    ids = torch.tensor([i for i, r in enumerate(rows) if r[0][0] not in held], device="cuda")
    val = torch.tensor([i for i, r in enumerate(rows) if r[0][0] in held], device="cuda")
    x = torch.stack([r[1] for r in rows]).cuda().float()
    xy = torch.stack([r[2][:2] for r in rows]).cuda()
    actions = torch.stack([r[3] for r in rows]).cuda().flatten(1)
    center = actions[ids].mean(0)
    _, _, vt = torch.linalg.svd(actions[ids] - center, full_matrices=False)
    axes = vt[:8].T
    y = (actions - center) @ axes
    scales = y[ids].std(0).clamp_min(0.01)
    targets = torch.cat((xy, y / scales), 1)
    sample = x[ids].flatten(0, 1)[::4]
    mean = sample.mean(0)
    lam, v = torch.linalg.eigh(torch.cov(sample.T))
    proj = v[:, -256:] / lam[-256:].clamp_min(0.01).sqrt()
    z = ((x - mean) @ proj).contiguous()
    del x, sample
    # Qwen merges 2x2 patches in raster order. The active optical transform is a center
    # crop before Qwen resizing. Learn the small remaining affine calibration against
    # training labels by softly supervising a neighborhood, rather than a single cell.
    gy, gx = torch.meshgrid(torch.arange(12, device="cuda"), torch.arange(16, device="cuda"), indexing="ij")
    grid = torch.stack(((gx + 0.5) / 16, (gy + 0.5) / 12), -1).reshape(1, 192, 2)
    distance = ((grid - xy[:, None]) * torch.tensor([16.0, 12.0], device="cuda")).square().sum(-1)
    target = (-distance / 1.8).softmax(1)
    target = torch.cat((target, torch.zeros_like(target)), 1)
    model = GroundedProjection(z.shape[-1], targets.shape[-1]).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.002)
    best = float("inf")
    trace = []
    for step in range(2201):
        if step % 100 == 0:
            with torch.no_grad():
                pred, logits = model(z[val])
                delta = (pred[:, :2] - xy[val]) * pred.new_tensor([312.0, 144.0])
                px = delta.norm(dim=1)
                predicted_actions = (pred[:, 2:] * scales) @ axes.T + center
                mse = float((predicted_actions - actions[val]).square().mean())
                score = (mse, float(px.mean()))
                trace.append(
                    {
                        "step": step,
                        "mean_px": float(px.mean()),
                        "median_px": float(px.median()),
                        "action_mse": mse,
                    }
                )
                if score[0] < best:
                    best = score[0]
                    torch.save(
                        {
                            "mean": mean.cpu(),
                            "proj": proj.cpu(),
                            "state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                            "axes": axes.cpu(),
                            "center": center.cpu(),
                            "scales": scales.cpu(),
                            "validation": trace[-1],
                        },
                        out / "projection.pt",
                    )
                if step % 400 == 0:
                    print(trace[-1], flush=True)
        if step == 2200:
            break
        batch = ids[torch.randint(len(ids), (24,), device="cuda")]
        p, logits = model(z[batch])
        d = p - targets[batch]
        patch = -(target[batch] * logits[:, :, 0].log_softmax(1)).sum(1).mean()
        local_values = model.values(z[batch]).unflatten(-1, (-1, targets.shape[1]))[:, :, 0, :2]
        local = ((local_values - xy[batch, None]).square().sum(-1) * target[batch]).sum(1).mean()
        loss = (
            12 * d[:, :2].square().mean()
            + 0.4 * (d[:, 2:].square() * scales / scales.mean()).mean()
            + 0.12 * patch
            + 1.5 * local
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    (out / "validation.json").write_text(
        json.dumps(
            {
                "trace": trace,
                "training": [rows[i][0][0] for i in ids.tolist()],
                "validation": [rows[i][0][0] for i in val.tolist()],
            },
            indent=2,
        )
    )


class GroundedProjection(torch.nn.Module):
    def __init__(self, width, outputs):
        super().__init__()
        self.keys = torch.nn.Linear(width, 8, bias=False)
        self.values = torch.nn.Linear(width, 8 * outputs)
        self.outputs = outputs

    def forward(self, x):
        logits = self.keys(x)
        values = self.values(x).unflatten(-1, (8, self.outputs))
        return (logits.softmax(1)[..., None] * values).sum(1).sum(1), logits


def run(checkpoint, data, curriculum, out):
    out.mkdir(exist_ok=True, parents=True)
    cache = out / "original.context"
    if not cache.exists():
        runtime = load_parent(checkpoint)
        cache_images(
            runtime, itertools.chain(home_rows(data, "first"), home_rows(curriculum, "curriculum")), cache
        )
        del runtime
        torch.cuda.empty_cache()
    rows = torch.load(cache, weights_only=True, mmap=True)
    held = {r[0][0] for r in rows if r[0][0] >= 74000 and (r[0][0] - 74000) % 8 == 1}
    fit(rows, held, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("checkpoint", "data", "curriculum", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
