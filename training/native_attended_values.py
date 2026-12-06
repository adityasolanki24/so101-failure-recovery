"""Fit spatial values in four stock GR00T heads using the object each head actually attends."""

import argparse
import json
from pathlib import Path

import torch
from native_residual_channels import COORD_START


def calibrate(source, out):
    out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    temperatures = torch.tensor([0.5, 1.0, 2.0, 4.0])
    best = float("inf")
    trace = []
    for amplitude in (0.0, 2.0, 8.0):
        path = source / f"vision-{amplitude:g}"
        fit = torch.load(path / "native-moments.pt", weights_only=True, map_location="cpu")
        dataset = torch.load(path / "training.context", weights_only=True, mmap=True)
        rows = [r for r in dataset if r[0][2] == 40 and r[2][2] > 0]
        held = torch.tensor([r[0][0] >= 74000 and (r[0][0] - 74000) % 8 == 1 for r in rows])
        if held.sum() != 24 or any(r[0][0] >= 74064 and not h for r, h in zip(rows, held, strict=True)):
            raise ValueError("Training bank overlaps acquisition or misses validation images")
        xy = torch.stack([r[2][:2] for r in rows]) * 2 - 1
        x, y = xy.unbind(1)
        target = torch.stack((x, y, x * x, x * y, y * y, x**3, x * x * y, x * y * y, y**3), 1)
        keys = temperatures[:, None] * fit["key"][None]
        summaries = []
        for row in rows:
            context = row[1].float()
            # This is exactly the summary produced by the original scaled dot-product
            # attention when the first query coordinate is sqrt(head_dim).
            attention = (keys @ context.T).softmax(1)
            summaries.append(attention @ context)
        summary = torch.stack(summaries)
        matrix = summary.flatten(1).double()
        center = matrix[~held].mean(0)
        scale = matrix[~held].std(0, unbiased=False).clamp_min(0.15)
        design = (matrix - center) / scale
        # Center the fit on the original dense spatial-value predictor in head 1.
        prior = torch.zeros(matrix.shape[1], 9, dtype=torch.double)
        prior[2048:4096] = fit["values"].T.double()
        bias = fit["value_bias"].double()
        residual = target.double() - (matrix @ prior + bias)
        mean = residual[~held].mean(0)
        train = design[~held]
        gram = train @ train.T / train.shape[1]
        for penalty in (0.0001, 0.01, 0.3, 3.0):
            system = gram + torch.eye(len(gram), dtype=gram.dtype) * penalty
            delta = (
                (train.T @ torch.linalg.solve(system, residual[~held] - mean))
                / train.shape[1]
                / scale[:, None]
            )
            weight = prior + delta
            intercept = bias + mean - center @ delta
            pred = matrix @ weight + intercept
            error = (
                ((pred[held, :2] - target[held, :2]) * torch.tensor([156.0, 72.0])).norm(dim=1).mean().item()
            )
            trace.append({"amplitude": amplitude, "penalty": penalty, "validation_px": error})
            if error >= best:
                continue
            best = error
            values = torch.zeros(4, 10, 2048)
            values[:, :9] = weight.T.reshape(9, 4, 2048).transpose(0, 1).float()
            vb = torch.zeros(4, 10)
            vb[0, :9] = intercept.float()
            vb[0, 9] = 1
            carrier = torch.zeros(1536, 10)
            carrier[COORD_START : COORD_START + 10] = torch.eye(10)
            route = {
                "residual_channels": {"vision_amplitude": amplitude, "action_channels": True, "robot": 0},
                "native_visual_heads": {
                    "keys": keys,
                    "key_bias": torch.zeros(4),
                    "values": values,
                    "value_bias": vb,
                    "head_dim": 48,
                    "carrier": carrier,
                },
                "latent_noise": True,
                "noise_scale": 1.0,
                "crop": "workcell",
                "image_edge": 384,
            }
            torch.save(route, out / "routing.pt")
        print(
            "Attended-value calibration",
            amplitude,
            min(t["validation_px"] for t in trace if t["amplitude"] == amplitude),
            flush=True,
        )
    (out / "vision.json").write_text(json.dumps(trace, indent=2))
    print("Best native attended-value validation error", best, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "out"):
        p.add_argument(name, type=Path)
    calibrate(**vars(p.parse_args()))
