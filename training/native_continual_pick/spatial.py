"""Fit a piecewise-linear visual residual into unused units of GR00T's native action decoder."""

import argparse
import gc
import math
from pathlib import Path

import torch
from audit import differences, replay, stats
from continual_pick import HELD, read, sha, write
from eval_native_decoder import run as evaluate
from native_decoder_lessons import OFFSETS, scene
from native_pair_model import load_parent
from run_tracker import publish
from safetensors import safe_open

SPATIAL_BANKS = {"spatial_a": 254000, "spatial_b": 255000}
HIDDEN_START = 48 * 7
BASIS_SIZE = 16


def fit(root, out):
    torch.set_num_threads(2)
    parent = out / "weights/round4.pt"
    original = torch.load(parent, weights_only=True)
    paths = [
        root / "mass-study" / name for name in ("original.features", "new.features")
    ]
    paths += [out / f"round{r}/added.features" for r in (3, 4)]
    rows = [
        row
        for path in paths
        for row in torch.load(path, weights_only=True)
        if len(row[2]) == 40
    ]
    held = torch.tensor([row[0] in HELD for row in rows])
    x = torch.stack([row[2].float() for row in rows])
    y = torch.stack([row[3].float() for row in rows])
    prefix = "_groot_model.action_head.action_decoder.layer2."
    robot = original["robot"]
    with safe_open(root / "checkpoint/model.safetensors", framework="pt") as f:
        pretrained = f.get_slice(prefix + "W")[robot, :, :6]
        pretrained_bias = f.get_slice(prefix + "b")[robot, :6]
    output = pretrained + original["weight"].to(pretrained)
    output_bias = pretrained_bias + original["bias"].to(pretrained_bias)
    w = original["input_weight"].clone()
    b = original["input_bias"].clone()
    last_unit = HIDDEN_START + 32 * BASIS_SIZE
    if (
        w[:, HIDDEN_START:last_unit].count_nonzero()
        or b[HIDDEN_START:last_unit].count_nonzero()
    ):
        raise ValueError("Expected unused native input units")
    if output[HIDDEN_START:last_unit].abs().max() > 1e-5:
        raise ValueError("Expected unused native output units")
    hidden = ((x.bfloat16() @ w.bfloat16()).float() + b).relu().bfloat16()
    native = (hidden @ output.bfloat16()).float() + output_bias.float()
    pos = x[..., 40:42]
    mu = pos[~held, 8:].reshape(-1, 2).mean(0)
    scale = pos[~held, 8:].reshape(-1, 2).std(0).clamp_min(0.03)
    theta = torch.arange(8) * math.pi / 8
    directions = torch.stack((theta.cos(), theta.sin())) / scale[:, None]
    slopes = directions.repeat_interleave(2, dim=1)
    for slot in range(8, 40):
        start = HIDDEN_START + (slot - 8) * BASIS_SIZE
        units = slice(start, start + BASIS_SIZE)
        quantiles = torch.quantile(
            (pos[~held, slot] - mu) @ directions, torch.tensor([1 / 3, 2 / 3]), dim=0
        ).T.reshape(-1)
        w[:40, units] = -64
        w[slot, units] = 0
        w[40:42, units] = slopes
        b[units] = -mu @ slopes - quantiles
    all_units = slice(HIDDEN_START, last_unit)
    activations = (
        ((x.bfloat16() @ w[:, all_units].bfloat16()).float() + b[all_units])
        .relu()
        .bfloat16()
    )
    if activations[:, :8].count_nonzero():
        raise ValueError("Added features fired during early action slots")
    baseline_mse = float((native[held] - y[held]).square().mean())
    best_score = baseline_mse
    best = original
    trace = [{"alpha": None, "validation_mse": baseline_mse}]
    for alpha in (0.001, 0.01, 0.1, 1.0):
        coeff = torch.zeros((32 * BASIS_SIZE, 6))
        for slot in range(8, 40):
            start = (slot - 8) * BASIS_SIZE
            units = slice(start, start + BASIS_SIZE)
            basis = activations[~held, slot, units].double()
            target = (y - native)[~held, slot].double()
            gram = basis.T @ basis + alpha * len(basis) * torch.eye(BASIS_SIZE)
            coeff[units] = torch.linalg.solve(gram, basis.T @ target).float()
        saved_weight = original["weight"].clone()
        saved_weight[all_units] += coeff
        folded = pretrained + saved_weight.to(pretrained)
        active = hidden[held].clone()
        active[:, :, all_units] = activations[held]
        predictions = (active @ folded.bfloat16()).float() + output_bias.float()
        score = float((predictions - y[held]).square().mean())
        trace.append({"alpha": alpha, "validation_mse": score})
        if score < best_score:
            best_score = score
            best = {
                **original,
                "input_weight": w,
                "input_bias": b,
                "weight": saved_weight,
            }
    path = out / "weights/spatial.pt"
    torch.save(best, path)
    write(
        path.with_suffix(".json"),
        {
            "parent": sha(parent),
            "checkpoint": sha(path),
            "training_windows": int((~held).sum()),
            "validation_windows": int(held.sum()),
            "validation": trace,
            "baseline_mse": baseline_mse,
            "selected_mse": best_score,
            "used_new_units": best is not original,
        },
    )
    print("Spatial decoder frozen", baseline_mse, best_score, flush=True)


def test(root, out):
    runtime = load_parent(root / "checkpoint")
    models = [
        root / "mass-study/round2.pt",
        out / "weights/round4.pt",
        out / "weights/spatial.pt",
    ]
    counts = {}
    rows = {}
    for bank, offset in SPATIAL_BANKS.items():
        split = "native-continual-pick-v1/" + bank
        OFFSETS[split] = offset
        geo = {r["id"]: r for r in (scene(split, i) for i in range(32))}
        rows[bank] = {}
        for model in models:
            arm = model.stem
            folder = out / bank / arm
            if not (folder / "actions.npz").exists():
                evaluate(
                    root / "checkpoint",
                    out / bank,
                    split,
                    32,
                    [model],
                    None,
                    runtime=runtime,
                )
            rows[bank][arm] = replay(folder, geo)
            counts.setdefault(arm, {})[bank] = sum(
                t["success"] for t in rows[bank][arm]
            )
            publish(
                out,
                "evaluate",
                "running",
                f"Replayed {arm} on {bank}",
                round_id=5,
                successes=counts[arm][bank],
                total=32,
            )
    del runtime
    gc.collect()
    torch.cuda.empty_cache()
    pairs = {
        a + " to " + b: stats([differences(row[a], row[b]) for row in rows.values()])
        for a, b in (("round4", "spatial"), ("round2", "spatial"), ("round2", "round4"))
    }
    write(
        out / "spatial-scorecard.json",
        {
            "counts": counts,
            "pairs": pairs,
            "replayed_episodes": 192,
            "model": read(out / "weights/spatial.json"),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("fit", "test"))
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    (fit if a.mode == "fit" else test)(a.root, a.out)
