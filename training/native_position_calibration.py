"""Calibrate GR00T's existing learned vision position table against held-out native image tokens."""

import argparse
import itertools
import json
from pathlib import Path

import torch
from native_attention_weights import POSITION, position_update
from native_decoder_fit import label_rows
from native_grounded_attention import cache_images
from native_pair_model import load_parent
from native_token_localization import run as learn_moments


def position_delta(table, amplitude):
    gy, gx = torch.meshgrid(torch.linspace(-1, 1, 48), torch.linspace(-1, 1, 48), indexing="ij")
    x, y = gx.flatten(), gy.flatten()
    basis = torch.stack((x, y, x * y, x.square(), y.square(), x**3, y**3, x.square() * y, x * y.square()), 1)
    basis -= basis.mean(0)
    # The orientation comes from pretrained visual position embeddings. Orthogonal polynomial
    # modes separate coarse columns, rows and interactions without altering the token sequence.
    mode = torch.linalg.qr(basis).Q * len(basis) ** 0.5
    directions = torch.linalg.qr((table.cpu().float() - table.cpu().float().mean(0)).T @ mode).Q
    return amplitude * mode @ directions.T


def calibrate(checkpoint, data, curriculum, out):
    out.mkdir(parents=True, exist_ok=True)
    runtime = load_parent(checkpoint)
    policy = runtime[0]
    table = policy.get_parameter(POSITION).detach().cpu().clone()
    if table.shape != (2304, 1024):
        raise ValueError("Unexpected native vision position grid")
    windows = []
    for key, row in itertools.chain(
        label_rows(data, "first", 4, False), label_rows(curriculum, "curriculum", 4, False)
    ):
        layout, tick, _ = key
        if tick != 32:
            continue
        if layout < 74000 or layout < 74096 or (layout - 74000) % 8 == 1:
            windows.append((key, row))
    scores = {}
    best = float("inf")
    for amplitude in (0.0, 4.0, 16.0, 48.0):
        folder = out / f"amplitude-{amplitude:g}"
        folder.mkdir(exist_ok=True)
        delta = position_delta(table, amplitude)
        cache = folder / "images.context"
        if not cache.exists():
            with position_update(policy, delta):
                cache_images(runtime, ((k, dict(w)) for k, w in windows), cache)
        if not (folder / "validation.json").exists():
            learn_moments(cache, folder, refine=True)
        projection = torch.load(folder / "native-moments.pt", weights_only=True)
        metric = projection["validation"]["native_values_px"]
        scores[str(amplitude)] = projection["validation"]
        if metric < best:
            best = metric
            torch.save(
                {"position_delta": delta, "moments": projection, "amplitude": amplitude}, out / "selected.pt"
            )
        print("Vision position amplitude", amplitude, "held-out target error", metric, flush=True)
    (out / "calibration.json").write_text(json.dumps(scores, indent=2))
    if not (out / "gradient.json").exists():
        from finetune_native_position import train

        train(runtime, windows, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("checkpoint", "data", "curriculum", "out"):
        p.add_argument(n, type=Path)
    calibrate(**vars(p.parse_args()))
