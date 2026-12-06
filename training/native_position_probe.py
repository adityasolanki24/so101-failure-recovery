"""Test nonlinear camera-token position decoding on entirely held-out native GR00T images."""

import argparse
import json
from pathlib import Path

import torch
from torch import nn


def fit(cache, red, out):
    torch.manual_seed(5642)
    rows = [r for r in torch.load(cache, mmap=True, weights_only=True) if r[0][2] == 40 and r[2][2] > 0]
    ids = torch.tensor(
        [i for i, r in enumerate(rows) if r[0][0] < 74000 or (r[0][0] - 74000) % 8 != 1], device="cuda"
    )
    val = torch.tensor([i for i in range(len(rows)) if i not in ids.tolist()], device="cuda")
    x = torch.stack([r[1] for r in rows]).cuda().float()
    xy = torch.stack([r[2][:2] for r in rows]).cuda().float()
    key = torch.load(red, weights_only=True)["key"].cuda()
    prob = (x @ key).softmax(1)
    gy, gx = torch.meshgrid(torch.arange(12, device="cuda"), torch.arange(16, device="cuda"), indexing="ij")
    grid = 0.025 + 0.95 * torch.stack(((gx + 0.5) / 16, (gy + 0.5) / 12), -1).reshape(192, 2)
    grid = grid.expand(len(x), -1, -1)
    # Fit dense coordinates on every front token, and refine them at the target using scene-level supervision.
    raw = x[ids, :192].flatten(0, 1)
    mean = raw.mean(0)
    eig, vec = torch.linalg.eigh(torch.cov(raw[::3].T))
    proj = vec[:, -384:] / eig[-384:].clamp_min(0.01).sqrt()
    z = ((x - mean) @ proj).contiguous()
    net = nn.Sequential(nn.Linear(384, 512), nn.GELU(approximate="tanh"), nn.Linear(512, 2)).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.00065, weight_decay=0.002)
    units = xy.new_tensor([312.0, 144.0])
    trace = []
    best = float("inf")
    for step in range(2001):
        if step % 100 == 0:
            with torch.no_grad():
                m = net(z[val])
                center = (m * prob[val, :, None]).sum(1)
                # Report the known-raster mean separately to locate representation losses.
                pixels = ((center - xy[val]) * units).norm(dim=-1)
                score = float(pixels.mean())
                trace.append(
                    {
                        "step": step,
                        "mean_target_px": score,
                        "dense_position_px": float(((m[:, :192] - grid[val]) * units).norm(dim=-1).mean()),
                    }
                )
                if score < best:
                    best = score
                    torch.save(
                        {
                            "state": {k: v.detach().cpu() for k, v in net.state_dict().items()},
                            "mean": mean.cpu(),
                            "proj": proj.cpu(),
                            "key": key.cpu(),
                            "validation": trace[-1],
                        },
                        out / "position.pt",
                    )
                if step % 400 == 0:
                    print(trace[-1], flush=True)
        if step == 2000:
            break
        scenes = ids[torch.randint(len(ids), (8,), device="cuda")]
        predictions = net(z[scenes])
        center = (predictions * prob[scenes, :, None]).sum(1)
        loss = (predictions[:, :192] - grid[scenes]).square().mean() + 3 * (
            center - xy[scenes]
        ).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    (out / "validation.json").write_text(
        json.dumps({"trace": trace, "validation_layouts": [rows[i][0][0] for i in val.tolist()]}, indent=2)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("cache", "red", "out"):
        p.add_argument(n, type=Path)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    fit(**vars(args))
