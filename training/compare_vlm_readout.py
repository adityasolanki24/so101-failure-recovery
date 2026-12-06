"""Audit both frozen-readout cohorts and compare paired teacher-off outcomes."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def summarize(directory):
    outcomes = {}
    model_hashes = {}
    for cohort, start in (("physics", 0), ("replication", 64)):
        trials = []
        for stage in ("initial", "updated"):
            package = json.loads((directory / f"{stage}-{cohort}.json").read_text())
            rows = package["trials"]
            if len(rows) != 64 or [r["layout"] for r in rows] != list(range(67000 + start, 67064 + start)):
                raise ValueError("Incomplete or reordered test cohort")
            identity = (package["readout_sha256"], package["motor_sha256"])
            if stage in model_hashes and identity != model_hashes[stage]:
                raise ValueError("Weights changed between cohorts")
            model_hashes[stage] = identity
            trials.append(rows)
        for before, after in zip(*trials, strict=True):
            if before["teacher_actions"] or after["teacher_actions"]:
                raise ValueError("Teacher used during evaluation")
            for key in ("seed", "query_state_sha256", "query_rgb_sha256"):
                if before[key] != after[key]:
                    raise ValueError(f"Mismatched {key} on layout {before['layout']}")
        outcomes[cohort] = np.array([[r["success"] for r in rows] for rows in trials], dtype=bool)
    if (
        model_hashes["initial"][1] != model_hashes["updated"][1]
        or model_hashes["initial"][0] == model_hashes["updated"][0]
    ):
        raise ValueError("Expected one fixed motor decoder and two distinct readouts")
    outcomes["combined"] = np.concatenate(list(outcomes.values()), axis=1)
    summaries = {}
    for name, (before, after) in outcomes.items():
        gain = int((~before & after).sum())
        loss = int((before & ~after).sum())
        diff = after.astype(int) - before.astype(int)
        n = gain + loss
        exact = min(1.0, 2 * sum(math.comb(n, j) for j in range(min(gain, loss) + 1)) / 2**n)
        # Each consecutive block of 32 includes every workspace grid cell once.
        # Resample matched before/after differences within each cell.
        grid = diff.reshape(-1, 32)
        rng = np.random.default_rng(4100)
        sample = rng.integers(len(grid), size=(20000, len(grid), 32))
        interval = np.quantile(grid[sample, np.arange(32)].mean(axis=(1, 2)), [0.025, 0.975])
        summaries[name] = {
            "layouts": len(diff),
            "initial_picks": int(before.sum()),
            "updated_picks": int(after.sum()),
            "gained": gain,
            "lost": loss,
            "retained": int((before & after).sum()),
            "difference_pp": 100 * diff.mean(),
            "paired_stratified_bootstrap_95pp": (100 * interval).tolist(),
            "exact_p": exact,
        }
    return {
        "cohorts": summaries,
        "weights": model_hashes,
        "trial_hashes": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(directory.glob("*.json"))
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(summarize(args.directory), indent=2) + "\n")
