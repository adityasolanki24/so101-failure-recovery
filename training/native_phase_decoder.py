"""Fit phase-dependent affine maps entirely inside GR00T's native two-layer ReLU action decoder."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from eval_native_decoder import run as evaluate
from native_decoder_fit import label_rows
from native_decoder_mlp import encode, home_rows
from native_decoder_takeovers import collect
from native_pair_model import PARENT_SHA, load_parent
from safetensors import safe_open


def flatten(rows):
    x = torch.cat([r[2] for r in rows]).double()
    y = torch.cat([r[3] for r in rows]).double()
    phases = torch.cat([torch.arange(len(r[2])) + (0 if len(r[2]) == 8 else 8) for r in rows])
    u = torch.cat([r[5].expand(len(r[2]), -1) for r in rows]).double() if len(rows[0]) > 5 else None
    return x, y, phases, u


def prepare(rows):
    x, y, phase, u = flatten(rows)
    means = torch.stack([x[phase == c].mean(0) for c in range(48)])
    mean = x.mean(0)
    residual = x - means[phase]
    scale = residual.square().mean(0).sqrt().clamp_min(0.04)
    centered = (x - mean) / scale
    labels = torch.nn.functional.one_hot(phase, 48).double()
    # Predict native action-slot identity from the DiT token only. The visual
    # branch gets exactly the same gate and never supplies the clock or actions.
    class_mean = labels.mean(0)
    gram = centered.T @ centered
    gram.diagonal().add_(len(x) * 0.002)
    gw = torch.linalg.solve(gram, centered.T @ (labels - class_mean)) / scale[:, None]
    gb = class_mean - mean @ gw
    gate = x @ gw + gb
    for c in range(48):
        lo = torch.quantile(gate[phase != c, c], 0.999)
        hi = torch.quantile(gate[phase == c, c], 0.01)
        stretch = 8 / (hi - lo).clamp_min(0.1)
        gw[:, c] *= stretch
        gb[c] = (gb[c] - (hi + lo) * 0.5) * stretch
    # Remove differences between the phase means from the local motor slopes.
    # This constrains an inactive phase's affine prediction away from its own samples.
    basis = torch.linalg.svd((means - mean) / scale, full_matrices=False).Vh[:-1].T
    groups = []
    for c in range(48):
        keep = phase == c
        z = (x[keep] - means[c]) / scale
        z = z - (z @ basis) @ basis.T
        if u is not None:
            # FiLM input already represents spatial variation. Its slopes use
            # the same three native-patch measurements at every action slot.
            z = u[keep] - u[keep].mean(0)
        target = y[keep]
        center = target.mean(0)
        target = target - center
        ev, v = torch.linalg.eigh(z @ z.T)
        groups.append((z, ev.clamp_min(0), v, v.T @ target, center))
    return x, y, phase, u, means, scale, basis, gw, gb, groups


def compile_layers(data, alpha, width):
    x, _, ph, u, means, scale, basis, gw, gb, groups = data
    if width < 336:
        raise ValueError("Native hidden layer is too narrow")
    first = torch.zeros(x.shape[1], width, dtype=torch.float64)
    bias = torch.zeros(width, dtype=torch.float64)
    visual = torch.zeros(3, width, dtype=torch.float64) if u is not None else None
    last = torch.zeros(width, 6, dtype=torch.float64)
    for c, (z, e, v, vt, center) in enumerate(groups):
        i = c * 7
        slopes = z.T @ (v @ (vt / (e[:, None] + len(z) * alpha)))
        first[:, i : i + 7] = gw[:, c : c + 1]
        if visual is None:
            slopes = (slopes - basis @ (basis.T @ slopes)) / scale[:, None]
            first[:, i + 1 : i + 7] += slopes
            intercept = center - means[c] @ slopes
        else:
            visual[:, i + 1 : i + 7] = slopes
            intercept = center - u[ph == c].mean(0) @ slopes
        bias[i] = gb[c]
        bias[i + 1 : i + 7] = gb[c] + intercept
        last[i] = -1
        last[i + 1 : i + 7] = torch.eye(6)
    return first.float(), bias.float(), last.float(), None if visual is None else visual.float()


def fit(checkpoint, rows, held, init, path, stage, misses):
    torch.set_num_threads(3)
    training = [r for r in rows if r[0] not in held]
    val = [r for r in rows if r[0] in held]
    data = prepare(training)
    vx, vy, phase, vu = flatten(val)
    prefix = "_groot_model.action_head.action_decoder."
    robot = init["robot"]
    with safe_open(checkpoint / "model.safetensors", framework="pt") as f:
        parent_w2 = f.get_slice(prefix + "layer2.W")[robot, :, :6].float()
        parent_b2 = f.get_slice(prefix + "layer2.b")[robot, :6].float()
        parent_w1 = f.get_slice(prefix + "layer1.W")[robot, :, :].float()
        parent_b1 = f.get_slice(prefix + "layer1.b")[robot, :].float()
    scores = []
    best = float("inf")
    logits = vx @ data[7] + data[8]
    routing = float((logits.argmax(1) == phase).double().mean())
    active = ((logits > 0) == torch.nn.functional.one_hot(phase, 48).bool()).all(1).double().mean().item()
    for alpha in (0.0001, 0.003, 0.03, 0.3, 3.0, 30.0):
        w, b, last, side = compile_layers(data, alpha, len(parent_w2))
        output_bias = torch.zeros(6)
        if init.get("latent_noise"):
            # Keep the other original hidden units and solve for the remaining
            # motor error after phase-dependent regression, in the native basis.
            w[:, 336:] = parent_w1[:, 336:]
            b[336:] = parent_b1[336:]
            h = (data[0].float() @ w + b).relu().double()
            resid = data[1] - h @ last.double()
            mean = h.mean(0)
            scale = h.std(0, unbiased=False).clamp_min(0.02)
            z = (h - mean) / scale
            gram = z.T @ z
            gram.diagonal().add_(len(z) * 0.005)
            delta = torch.linalg.solve(gram, z.T @ (resid - resid.mean(0))) / scale[:, None]
            last += delta.float()
            output_bias = (resid.mean(0) - mean @ delta).float()
        hidden = vx.float() @ w + b
        if side is not None:
            hidden += vu.float() @ side
        pred = hidden.relu() @ last + output_bias
        err = (pred - vy).square()
        score = float(err.mean())
        scores.append(
            {
                "alpha": alpha,
                "mse": score,
                "opening_mse": float(err[phase < 8].mean()),
                "pick_mse": float(err[phase >= 8].mean()),
            }
        )
        if score < best:
            best = score
            package = {
                "parent": PARENT_SHA,
                "robot": robot,
                "stride": 4,
                "crop": False,
                "inference_steps": 1,
                "noise_scale": 0.0,
                "input_weight": w,
                "input_bias": b,
                "weight": last - parent_w2,
                "bias": output_bias - parent_b2,
            }
            if init.get("latent_noise"):
                package.update(latent_noise=True, noise_scale=1.0, crop="workcell", image_edge=384)
            if side is not None:
                package.update(visual_weight=side, patch_model=init["patch_model"])
            torch.save(package, path)
    receipt = {
        "stage": stage,
        "checkpoint": hashlib.sha256(path.read_bytes()).hexdigest(),
        "validation": scores,
        "validation_slot_accuracy": routing,
        "validation_exact_active_set": active,
        "training_layouts": len({r[0] for r in training}),
        "old_validation_layouts": sorted(held),
        "admitted_misses": sorted(misses),
    }
    path.with_suffix(".json").write_text(json.dumps(receipt, indent=2))
    print(stage, "validation", best, "routing", routing, "exact active set", active, flush=True)


def run(checkpoint, source, data, curriculum, out, fit_only=False, optics=False):
    out.mkdir(exist_ok=True, parents=True)
    runtime = None
    if optics:
        runtime = load_parent(checkpoint)
        cache = out / "original.features"
        if not cache.exists():
            rows = encode(
                runtime,
                itertools.chain(home_rows(data, "first"), home_rows(curriculum, "curriculum")),
                optics=True,
            )
            torch.save(rows, cache)
        old = torch.load(cache, weights_only=True)
        initial = {"robot": old[0][4], "latent_noise": True}
    else:
        initial = torch.load(source / "round1.pt", weights_only=True)
        old = torch.load(source / "original.features", weights_only=True)
    held = {r[0] for r in old if r[0] >= 74000 and (r[0] - 74000) % 8 == 1}
    first = out / "round1.pt"
    if not first.with_suffix(".json").exists():
        fit(checkpoint, old, held, initial, first, "round1", set())
    if fit_only:
        return
    runtime = runtime or load_parent(checkpoint)
    visual = None
    if "patch_model" in initial:
        from native_visual_conditioning import PatchCondition

        visual = PatchCondition(checkpoint, initial["patch_model"])
    visit = out / "acquisition" / "round1"
    if not (visit / "actions.npz").exists():
        evaluate(
            checkpoint, out / "acquisition", "acquisition", 24, [first], data, snapshots=True, runtime=runtime
        )
    doc = json.loads((visit / "trials.json").read_bytes())
    if doc["checkpoint"] != hashlib.sha256(first.read_bytes()).hexdigest():
        raise ValueError("Incorrect acquisition checkpoint")
    failed = {r["layout"] for r in doc["trials"] if not r["success"]}
    fixes = out / "takeovers"
    if not (fixes / "verified.json").is_file():
        collect(visit, data, fixes)
    extra_path = out / "new.features"
    if not extra_path.exists():
        new = encode(
            runtime,
            itertools.chain(home_rows(data, "second", failed), label_rows(fixes, "verified", 4, False)),
            visual,
            optics=optics,
        )
        torch.save(new, extra_path)
    new = torch.load(extra_path, weights_only=True)
    pool = [r for r in old if r[0] not in held]
    replay = []
    rng = np.random.default_rng(2027)
    for r in new:
        same = [a for a in pool if len(a[2]) == len(r[2])]
        replay.append(same[rng.integers(len(same))])
    for name, extra in (("round2", new), ("replay", replay)):
        path = out / f"{name}.pt"
        if not path.with_suffix(".json").exists():
            fit(checkpoint, old + extra, held, initial, path, name, failed if name == "round2" else set())
    paths = [first, out / "round2.pt", out / "replay.pt"]
    for split in ("phase_test", "phase_repeat"):
        if not all((out / split / p.stem / "actions.npz").exists() for p in paths):
            evaluate(checkpoint, out / split, split, 32, paths, data, controls=True, runtime=runtime)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("checkpoint", "source", "data", "curriculum", "out"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--fit-only", action="store_true")
    parser.add_argument("--optics", action="store_true")
    run(**vars(parser.parse_args()))
