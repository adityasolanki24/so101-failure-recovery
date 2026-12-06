"""Measure position and target evidence in GR00T's camera tokens before tuning the native attention head."""

import argparse
import json
from pathlib import Path

import torch


def run(cache, out, refine=False):
    out.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(8360)
    bank = torch.load(cache, weights_only=True, mmap=True)
    rows = [r for r in bank if r[0][2] == 40 and r[2][2] > 0]
    ids = torch.tensor(
        [i for i, r in enumerate(rows) if r[0][0] < 74000 or (r[0][0] - 74000) % 8 != 1], device="cuda"
    )
    val = torch.tensor([i for i in range(len(rows)) if i not in ids.tolist()], device="cuda")
    x = torch.stack([r[1] for r in rows]).cuda().float()
    xy = torch.stack([r[2][:2] for r in rows]).cuda().float()
    gy, gx = torch.meshgrid(torch.arange(12, device="cuda"), torch.arange(16, device="cuda"), indexing="ij")
    # Undo the native 95% centered crop to express tile centers in original ROI coordinates.
    grid = 0.025 + 0.95 * torch.stack(((gx + 0.5) / 16, (gy + 0.5) / 12), -1).reshape(192, 2)
    ix, iy = (grid * 2 - 1).unbind(-1)
    poly = torch.stack((ix, iy, ix**2, ix * iy, iy**2, ix**3, ix**2 * iy, ix * iy**2, iy**3), -1)
    raw = x[ids, :192].flatten(0, 1)
    mean = raw.mean(0)
    scale = raw.std(0).clamp_min(0.01)
    z = (x - mean) / scale
    design = (raw - mean) / scale
    y = poly.expand(len(ids), -1, -1).flatten(0, 1)
    gram = design.T @ design / len(design)
    ev, axes = torch.linalg.eigh(gram)
    rhs = axes.T @ (design.T @ (y - y.mean(0)) / len(design))
    weights = axes @ (rhs / (ev.clamp_min(0)[:, None] + 0.001))
    bias = y.mean(0)
    vals = z @ weights + bias
    dist = ((grid - xy[:, None]) * xy.new_tensor([16.0, 12.0])).square().sum(-1)
    # Soft labels cover the target and its partially occupied neighboring cells.
    tar = (-dist / 1.0).softmax(1)
    tar = torch.cat((tar, torch.zeros_like(tar)), 1)
    red = torch.nn.Linear(z.shape[-1], 1, bias=False, device="cuda")
    opt = torch.optim.AdamW(red.parameters(), lr=3e-4, weight_decay=0.01)
    units = xy.new_tensor([312.0, 144.0])
    val_grid = float((((vals[val, :192, :2] + 1) / 2 - grid) * units).norm(dim=-1).mean())
    trace = []
    best = float("inf")
    for step in range(1201):
        if step % 100 == 0:
            with torch.no_grad():
                p = red(z[val]).squeeze(-1).softmax(1)
                grid_est = p[:, :192] @ grid
                native = (p[..., None] * vals[val]).sum(1)
                matrix = torch.eye(weights.shape[1], device=x.device)
                intercept = torch.zeros(weights.shape[1], device=x.device)
                if refine:
                    old_p = red(z[ids]).squeeze(-1).softmax(1)
                    feats = (old_p[..., None] * vals[ids]).sum(1)
                    ux, uy = (xy[ids] * 2 - 1).unbind(-1)
                    target_poly = torch.stack(
                        (ux, uy, ux**2, ux * uy, uy**2, ux**3, ux**2 * uy, ux * uy**2, uy**3), 1
                    )
                    f = feats - feats.mean(0)
                    matrix = torch.linalg.solve(
                        f.T @ f + 0.001 * len(f) * matrix, f.T @ (target_poly - target_poly.mean(0))
                    )
                    intercept = target_poly.mean(0) - feats.mean(0) @ matrix
                    native = native @ matrix + intercept
                grid_err = ((grid_est - xy[val]) * units).norm(dim=-1)
                native_err = (((native[:, :2] + 1) / 2 - xy[val]) * units).norm(dim=-1)
                trace.append(
                    {
                        "step": step,
                        "target_raster_px": float(grid_err.mean()),
                        "native_values_px": float(native_err.mean()),
                        "wrist_mass": float(p[:, 192:].sum(1).mean()),
                    }
                )
                if float(native_err.mean()) < best:
                    best = float(native_err.mean())
                    torch.save(
                        {
                            "key": red.weight[0].detach().cpu() / scale.cpu(),
                            "values": ((weights / scale[:, None]) @ matrix).T.cpu(),
                            "value_bias": ((bias - (mean / scale) @ weights) @ matrix + intercept).cpu(),
                            "validation": trace[-1],
                        },
                        out / "native-moments.pt",
                    )
                if step % 300 == 0:
                    print(trace[-1], flush=True)
        if step == 1200:
            break
        b = ids[torch.randint(len(ids), (24,), device="cuda")]
        logits = red(z[b]).squeeze(-1)
        p = logits.softmax(1)
        est = (p[..., None] * vals[b, :, :2]).sum(1)
        loss = -(tar[b] * logits.log_softmax(1)).sum(1).mean() + 2 * ((est + 1) / 2 - xy[b]).square().mean()
        if refine:
            loss += 64 * (p[:, :192] @ grid - xy[b]).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    (out / "validation.json").write_text(
        json.dumps(
            {
                "held_out_layouts": [rows[i][0][0] for i in val.tolist()],
                "dense_grid_mean_px": val_grid,
                "trace": trace,
            },
            indent=2,
        )
    )
    print("All-token native coordinate error", val_grid, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--refine", action="store_true")
    run(**vars(p.parse_args()))
