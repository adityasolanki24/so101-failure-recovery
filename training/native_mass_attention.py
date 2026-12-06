"""Use GR00T's final LayerNorm to normalize spatial moments by the attended visual mass."""

import argparse
import json
from pathlib import Path

import torch
from native_residual_channels import COORD_START


def fit(source, out):
    torch.set_num_threads(2)
    out.mkdir(parents=True, exist_ok=True)
    trace = []
    best = float("inf")
    for amplitude in (2.0, 8.0):
        path = source / f"vision-{amplitude:g}"
        data = torch.load(path / "training.context", weights_only=True, mmap=True)
        rows = [r for r in data if r[0][2] == 40 and r[2][2] > 0]
        ids = [r[0][0] for r in rows]
        validation = torch.tensor([i >= 74000 and (i - 74000) % 8 == 1 for i in ids])
        if validation.sum() != 24 or any(
            i >= 74064 and not held for i, held in zip(ids, validation, strict=True)
        ):
            raise ValueError("Unexpected image calibration split")
        coords = torch.stack([r[2][:2] for r in rows]) * 2 - 1
        x, y = coords.unbind(1)
        target = torch.stack((x, y, x * x, x * y, y * y, x**3, x * x * y, x * y * y, y**3), 1).double()
        key = torch.load(path / "native-moments.pt", weights_only=True)["key"]
        logits = torch.stack([r[1].float() @ key for r in rows])
        # Opposite channels cancel the additive shifts in stock normalizers.
        pair = torch.stack([(r[1][:, -20:-10].float() - r[1][:, -10:].float()) / 2 for r in rows])
        for temperature in (0.65, 1.0, 1.5, 2.0):
            p = (logits * temperature).softmax(1)
            weighted = (p[:, :, None] * pair).sum(1).double()
            mass = weighted[:, -1:]
            if mass.min() <= 0:
                raise ValueError("Expected positive retained visual mass")
            typical = mass[~validation].median().item()
            design = weighted / mass
            residual = target - design[:, :9]
            tr = design[~validation]
            base = torch.eye(10, dtype=torch.double)[:, :9]
            for alpha in (0.01, 0.3, 3.0):
                penalty = torch.eye(10, dtype=torch.double) * alpha
                penalty[-1, -1] = 1e-8
                correction = torch.linalg.solve(tr.T @ tr + penalty, tr.T @ residual[~validation])
                affine = base + correction
                pred = design @ affine
                error = ((pred[validation, :2] - target[validation, :2]) * torch.tensor([156.0, 72.0])).norm(
                    dim=1
                )
                score = error.mean().item()
                trace.append(
                    {
                        "amplitude": amplitude,
                        "key_scale": temperature,
                        "penalty": alpha,
                        "mean_error_px": score,
                        "median_error_px": error.median().item(),
                        "training_homes": int((~validation).sum()),
                        "validation_homes": int(validation.sum()),
                    }
                )
                if score >= best:
                    continue
                best = score
                # The last attended value contains the actual denominator. The two
                # opposite large anchors turn the final native token norm into a division.
                transform = torch.eye(10)
                transform[:9] = affine.T.float()
                values = torch.zeros(10, 2048)
                values[:, -20:-10] = transform / (2 * typical)
                values[:, -10:] = -transform / (2 * typical)
                carrier = torch.zeros(1536, 10)
                carrier[COORD_START : COORD_START + 10] = torch.eye(10)
                carrier[-2:, -1] = torch.tensor([8192.0, -8192.0])
                route = {
                    "residual_channels": {
                        "vision_amplitude": amplitude,
                        "action_channels": True,
                        "mass_normalization": True,
                        "robot": 0,
                    },
                    "native_visual_heads": {
                        "keys": key[None] * temperature,
                        "key_bias": torch.zeros(1),
                        "values": values[None],
                        "value_bias": torch.zeros(1, 10),
                        "carrier": carrier,
                        "head_dim": 48,
                    },
                    "latent_noise": True,
                    "noise_scale": 1.0,
                    "image_edge": 384,
                    "crop": "workcell",
                }
                torch.save(route, out / "routing.pt")
    (out / "vision.json").write_text(json.dumps(trace, indent=2))
    print(
        "Selected native mass-normalized attention", min(trace, key=lambda r: r["mean_error_px"]), flush=True
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "out"):
        parser.add_argument(key, type=Path)
    fit(**vars(parser.parse_args()))
