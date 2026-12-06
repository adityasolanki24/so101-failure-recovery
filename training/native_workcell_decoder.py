"""Fit a GR00T decoder with a learned spatial and action-position connection; evaluate its own misses."""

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
from native_phase_decoder import flatten
from native_visual_conditioning import PatchCondition
from safetensors import safe_open


def ridge(x, y, alpha):
    # Solve in sample space when a native DiT token is wider than the cohort.
    gram = x @ x.T
    gram.diagonal().add_(len(x) * alpha)
    return x.T @ torch.linalg.solve(gram, y)


def fit(checkpoint, rows, held, init, path, stage, misses):
    torch.set_num_threads(3)
    x, y, c, u = flatten([r for r in rows if r[0] not in held])
    vx, vy, vc, vu = flatten([r for r in rows if r[0] in held])
    ids = torch.where(c < 8, c, c - 8)
    v_ids = torch.where(vc < 8, vc, vc - 8)
    robot = init["robot"]
    with safe_open(checkpoint / "model.safetensors", framework="pt") as f:
        name = "_groot_model.action_head.action_decoder.layer2."
        base_w = f.get_slice(name + "W")[robot, :, :6].float()
        base_b = f.get_slice(name + "b")[robot, :6].float()
    width = len(base_w)
    if width < 336:
        raise ValueError("Expected at least seven native units per phase")
    # Each of the first eight slots occurs at home and after clearing. Learn
    # this distinction from native DiT tokens at that slot. Slots 8..39 are
    # executed only following re-observation under the four-tick action clock.
    gates = []
    for j in range(8):
        keep = ids == j
        features = x[keep]
        mean = features.mean(0)
        spread = features.std(0, unbiased=False).clamp_min(0.05)
        target = (c[keep] < 8).double() * 2 - 1
        weight = ridge((features - mean) / spread, (target - target.mean())[:, None], 0.3)[:, 0] / spread
        intercept = target.mean() - mean @ weight
        gates.append((4 * weight, 4 * intercept))
    best = float("inf")
    trace = []
    for spatial_alpha in (0.00001, 0.001, 0.03):
        for native_alpha in (1.0, 100.0):
            w = torch.zeros(x.shape[1], width, dtype=torch.double)
            b = torch.zeros(width, dtype=torch.double)
            vis = torch.zeros(u.shape[1], width, dtype=torch.double)
            pos = torch.zeros(40, width, dtype=torch.double)
            last = torch.zeros(width, 6)
            for phase in range(48):
                slot = phase if phase < 8 else phase - 8
                i = phase * 7
                keep = c == phase
                xx, uu, yy = x[keep], u[keep], y[keep]
                mean = xx.mean(0)
                center = uu.mean(0)
                target = yy.mean(0)
                us = uu.std(0, unbiased=False).clamp_min(0.03)
                xs = xx.std(0, unbiased=False).clamp_min(0.05)
                spatial = ridge((uu - center) / us, yy - target, spatial_alpha) / us[:, None]
                residual = yy - target - (uu - center) @ spatial
                motor = ridge((xx - mean) / xs, residual, native_alpha) / xs[:, None]
                if slot < 8:
                    gate, offset = gates[slot]
                    if phase >= 8:
                        gate, offset = -gate, -offset
                else:
                    gate, offset = torch.zeros_like(mean), torch.tensor(3.0)
                w[:, i : i + 7] = gate[:, None]
                b[i : i + 7] = offset
                w[:, i + 1 : i + 7] += motor
                b[i + 1 : i + 7] += target - mean @ motor - center @ spatial
                vis[:, i + 1 : i + 7] = spatial
                # This is an action-slot bias before the native ReLU. It never
                # writes a joint target and is shared by every layout.
                pos[:, i : i + 7] = -64
                pos[slot, i : i + 7] = 0
                last[i] = -1
                last[i + 1 : i + 7] = torch.eye(6)
            # Match native bfloat16 matrix products and float biases during validation.
            protected = init.get("deployment", {}).get("residual_channels", {}).get("action_channels")
            if protected:
                w[:40] += pos
                w[40:50] += vis
                h = (vx.bfloat16() @ w.bfloat16()).float() + b.float()
            else:
                h = (
                    (vx.bfloat16() @ w.bfloat16()).float()
                    + b.float()
                    + vu.float() @ vis.float()
                    + pos[v_ids].float()
                )
            actual = (h.relu().bfloat16() @ last.bfloat16()).float()
            error = (actual - vy).square()
            score = float(error.mean())
            trace.append(
                [
                    spatial_alpha,
                    native_alpha,
                    score,
                    float(error[vc < 8].mean()),
                    float(error[vc >= 8].mean()),
                ]
            )
            if score < best:
                best = score
                torch.save(
                    {
                        "parent": PARENT_SHA,
                        "stride": 4,
                        "robot": robot,
                        "crop": False,
                        "noise_scale": 0.0,
                        "inference_steps": 1,
                        "input_weight": w.float(),
                        "input_bias": b.float(),
                        "weight": last - base_w,
                        "bias": -base_b,
                        **(
                            init["deployment"]
                            if "deployment" in init
                            else {"patch_model": init["patch_model"]}
                        ),
                        **(
                            {}
                            if protected
                            else {
                                "visual_weight": vis.float(),
                                "workcell_moments": True,
                                "slot_bias": pos.float(),
                            }
                        ),
                    },
                    path,
                )
    path.with_suffix(".json").write_text(
        json.dumps(
            {
                "checkpoint": hashlib.sha256(path.read_bytes()).hexdigest(),
                "stage": stage,
                "validation": trace,
                "best_validation_mse": best,
                "admitted_misses": sorted(misses),
                "training_layouts": len({r[0] for r in rows if r[0] not in held}),
                "validation_layouts": sorted(held),
            },
            indent=2,
        )
    )
    print(stage, "validation", best, flush=True)


def acquisition_lessons(curriculum, out, already):
    lessons = out / "lessons"
    lessons.mkdir(exist_ok=True)
    manifest = json.loads((curriculum / "curriculum.json").read_bytes())
    fresh = [r for r in manifest["lessons"] if 74064 <= r["layout"] < 74192 and r["layout"] not in already]
    if len(fresh) != 112:
        raise ValueError("Incorrect independent acquisition cohort")
    for r in fresh:
        path = lessons / r["file"]
        if not path.exists():
            path.symlink_to((curriculum / r["file"]).resolve())
    (lessons / "second.json").write_text(json.dumps({**manifest, "lessons": fresh}, indent=2))
    homes = lessons / "original-homes.npz"
    if not homes.exists():
        homes.symlink_to((curriculum / "original-homes.npz").resolve())
    return lessons, len(fresh)


def run(checkpoint, source, data, curriculum, out, fit_only=False, initial_misses=None):
    out.mkdir(parents=True, exist_ok=True)
    init = torch.load(source / "round1.pt", weights_only=True)
    visual = PatchCondition(checkpoint, init["patch_model"], True)
    cache = out / "original.features"
    if not cache.exists():
        prior = torch.load(source / "original.features", weights_only=True)
        keyed = {(r[0], r[1]): r for r in prior}
        ids = {r[0] for r in prior}
        bank = []
        for (layout, t, _), w in itertools.chain(
            home_rows(data, "first", ids), home_rows(curriculum, "curriculum", ids)
        ):
            row = keyed[layout, t]
            coords = visual(w["observation.images.camera_0"].unsqueeze(0))[0].detach().cpu()
            bank.append(row[:5] + (coords,))
        if len(bank) != len(prior):
            raise ValueError("Missing native feature window")
        torch.save(bank, cache)
    old = torch.load(cache, weights_only=True)
    held = {r[0] for r in old if r[0] >= 74000 and (r[0] - 74000) % 8 == 1}
    if initial_misses is not None:
        failures = sorted({r[0] for r in old if 62000 <= r[0] < 63000})
        if not 1 <= initial_misses <= len(failures):
            raise ValueError("Initial correction budget exceeds observed parent misses")
        keep = held | set(failures[:initial_misses])
        old = [r for r in old if r[0] in keep]
    first = out / "round1.pt"
    if not first.with_suffix(".json").exists():
        parent_failures = {r[0] for r in old if 62000 <= r[0] < 63000}
        fit(checkpoint, old, held, init, first, "round1", parent_failures)
    if fit_only:
        return
    runtime = load_parent(checkpoint)
    lessons, count = acquisition_lessons(curriculum, out, {r[0] for r in old})
    visit = out / "acquisition" / "round1"
    if not (visit / "actions.npz").exists():
        evaluate(
            checkpoint,
            out / "acquisition",
            "acquisition",
            count,
            [first],
            lessons,
            snapshots=True,
            runtime=runtime,
        )
    doc = json.loads((visit / "trials.json").read_bytes())
    if doc["checkpoint"] != hashlib.sha256(first.read_bytes()).hexdigest():
        raise ValueError("Mismatched acquisition policy")
    failed = {r["layout"] for r in doc["trials"] if not r["success"]}
    corrections = out / "takeovers"
    if not (corrections / "verified.json").is_file():
        collect(visit, lessons, corrections)
    new_file = out / "new.features"
    if not new_file.exists():
        new = encode(
            runtime,
            itertools.chain(
                home_rows(lessons, "second", failed), label_rows(corrections, "verified", 4, False)
            ),
            visual,
        )
        torch.save(new, new_file)
    new = torch.load(new_file, weights_only=True)
    pool = [r for r in old if r[0] not in held]
    rng = np.random.default_rng(5572)
    replay = []
    for r in new:
        same = [a for a in pool if len(a[2]) == len(r[2])]
        replay.append(same[rng.integers(len(same))])
    for name, extra in (("round2", new), ("replay", replay)):
        path = out / f"{name}.pt"
        if not path.with_suffix(".json").exists():
            fit(checkpoint, old + extra, held, init, path, name, failed if name == "round2" else set())
    paths = [first, out / "round2.pt", out / "replay.pt"]
    splits = ("phase_test", "phase_repeat") if initial_misses is None else ("few_test", "few_repeat")
    for split in splits:
        if not all((out / split / p.stem / "actions.npz").exists() for p in paths):
            evaluate(checkpoint, out / split, split, 32, paths, lessons, controls=True, runtime=runtime)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "source", "data", "curriculum", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--fit-only", action="store_true")
    parser.add_argument("--initial-misses", type=int)
    run(**vars(parser.parse_args()))
