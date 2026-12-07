"""Tune native decoder biases with simulator feedback on cached historic query states."""

import argparse
import hashlib
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from native_decoder_lessons import commands
from native_decoder_takeovers import restore
from safetensors import safe_open
from safetensors.torch import load_file

from so101_recovery.volo.learned_client import to_sim_units
from so101_recovery.volo.pick_gate import LAYOUTS, PickScene


def score_home(job):
    row, snapshots, tapes = job
    key = row["id"]
    LAYOUTS[key] = row
    sim = PickScene(key, hz=30, width=640, height=480)
    verdicts = []
    try:
        for knots in tapes:
            gate = restore(sim, snapshots, key)
            if sim.ticks != 32:
                raise ValueError("Unexpected training query clock")
            for cmd in commands(knots, sim.env.data.ctrl.copy(), 4):
                sim.step(cmd, gate)
                if gate.reason:
                    break
            verdicts.append(
                (
                    int(gate.reason == "lifted_and_held"),
                    float(min(0.03, gate.max_lift_m)),
                )
            )
    finally:
        sim.env.close()
    return key, verdicts


def shifts(start):
    variants = [start.copy()]
    for joint in range(6):
        for amount in (-0.035, -0.015, 0.015, 0.035):
            diff = start.copy()
            diff[joint] += amount
            variants.append(diff)
    return variants


def offset(vector, width):
    d = torch.zeros(width)
    for slot in range(8, 40):
        index = (slot + 8) * 7 + 1
        d[index : index + 6] = torch.as_tensor(vector) * min(1.0, (slot - 7) / 2)
    return d


def run(root, out, workers):
    torch.set_num_threads(1)
    src = root / "mass-study"
    base = torch.load(src / "round2.pt", weights_only=True)
    if (
        hashlib.sha256((src / "round2.pt").read_bytes()).hexdigest()
        != "97d8346d3c940a9e2d1f4085c2e6437c8c8b5f598699ac4428869c3896053e8a"
    ):
        raise ValueError("Wrong native starting weights")
    bank = torch.load(src / "new.features", weights_only=True)
    inputs = {r[0]: r[2].float() for r in bank if r[1] == 0 and len(r[2]) == 40}
    keys = sorted(inputs)
    if len(keys) != 54:
        raise ValueError(f"Expected 54 historical states, found {len(keys)}")
    geometries = {
        r["layout"]: r["geometry"]
        for r in json.loads((src / "lessons/second.json").read_bytes())["lessons"]
    }
    snapshots = src / "acquisition/round1/snapshots"
    model = root / "exported-mass"
    prefix = "_groot_model.action_head.action_decoder."
    with safe_open(model / "model.safetensors", framework="pt") as f:
        w = f.get_slice(prefix + "layer1.W")[0].bfloat16()
        b = f.get_slice(prefix + "layer1.b")[0].float()
        last = f.get_slice(prefix + "layer2.W")[0, :, :6].bfloat16()
        bias = f.get_slice(prefix + "layer2.b")[0, :6].float()
    post = load_file(next(model.glob("policy_postprocessor*safe*")))
    low, high = post["action.min"], post["action.max"]
    xx = torch.stack([inputs[k] for k in keys])
    pre = (xx.bfloat16() @ w).float()
    dest = out / "weights"
    dest.mkdir(exist_ok=True, parents=True)
    picked = np.zeros(6, dtype=np.float32)
    for round_id in (3, 4):
        eligible = keys[::2] if round_id == 3 else keys
        variants = shifts(picked)
        tapes = []
        for vec in variants:
            hidden = (pre + b + offset(vec, len(b))).relu().bfloat16()
            normalized = (hidden @ last).float() + bias
            actions = (normalized + 1) * (high - low) / 2 + low
            tapes.append(to_sim_units(actions.numpy()))
        tapes = np.stack(tapes)
        jobs = [(geometries[k], snapshots, tapes[:, keys.index(k)]) for k in eligible]
        # Fork workers execute only MuJoCo and NumPy. No CUDA context is needed.
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=multiprocessing.get_context("fork")
        ) as pool:
            records = dict(pool.map(score_home, jobs))
        by_home = np.array([records[k] for k in eligible])
        sums = by_home.sum(axis=0)
        previous = by_home[[k in keys[::2] for k in eligible]].sum(axis=0)
        allowed = [i for i in range(len(variants)) if previous[i, 0] >= previous[0, 0]]
        winner = max(
            allowed,
            key=lambda i: (sums[i, 0], sums[i, 1], -float(np.linalg.norm(variants[i]))),
        )
        picked = variants[winner]
        saved = {**base, "input_bias": base["input_bias"] + offset(picked, len(b))}
        path = dest / f"reward{round_id}.pt"
        torch.save(saved, path)
        report = {
            "stage": path.stem,
            "source_states": eligible,
            "parameters": picked.tolist(),
            "winner": winner,
            "identity_success": int(sums[0, 0]),
            "selected_success": int(sums[winner, 0]),
            "checkpoint": hashlib.sha256(path.read_bytes()).hexdigest(),
            "candidates": [
                {
                    "parameters": v.tolist(),
                    "success": int(sums[i, 0]),
                    "mean_capped_lift": sums[i, 1] / len(eligible),
                }
                for i, v in enumerate(variants)
            ],
            "physical_rewards": records,
        }
        path.with_suffix(".json").write_text(json.dumps(report))
        print(
            path.stem,
            report["identity_success"],
            report["selected_success"],
            len(eligible),
            picked,
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    run(a.root, a.out, a.workers)
