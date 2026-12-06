"""Audit all 50 benchmark tasks without dropping a failed or unsupported method."""

import argparse
import json
from pathlib import Path

import numpy as np
from metaworld.policies import ENV_POLICY_MAP
from transfer_audit import paired, replay
from transfer_metaworld import atomic, digest


def run(protocol, out):
    cfg = json.loads(protocol.read_bytes())["full_metaworld"]
    rows = {arm: {} for arm in cfg["arms"]}
    counts = {}
    training = {}
    replays = 0
    seeds = list(range(cfg["test_seeds"][0], cfg["test_seeds"][1] + 1))
    for i, task in enumerate(sorted(ENV_POLICY_MAP)):
        folder = out / "mt50" / task
        counts[task] = {}
        if (folder / "model.json").exists():
            demo = json.loads((folder / "model.json").read_bytes())["seeds"]
            if len(set(demo)) != len(demo) or set(seeds) & set(demo):
                raise ValueError("Bad training cohort")
            training[task] = {"demos": demo}
        else:
            training[task] = json.loads((folder / "unavailable.json").read_bytes())
        for arm in cfg["arms"]:
            result = json.loads((folder / (arm + ".json")).read_bytes())
            if [r["seed"] for r in result] != seeds:
                raise ValueError(f"Incomplete {task} {arm}")
            counts[task][arm] = sum(r["success"] for r in result)
            for row in result:
                seed = row["seed"]
                rows[arm][(task, seed)] = row
                with np.load(folder / f"first-{seed}.npz") as z:
                    if (
                        digest(z["rgb"]) != row["image"]
                        or str(z["initial"]) != row["initial"]
                    ):
                        raise ValueError("Mismatched first observation")
                if row.get("unavailable"):
                    if row["success"] or "reason" not in training[task]:
                        raise ValueError("Invalid unavailable policy score")
                    continue
                trace = folder / f"{arm}-{seed}.npz"
                with np.load(trace) as z:
                    acts = z["actions"]
                if acts.shape != (row["ticks"], 4) or not np.isfinite(acts).all():
                    raise ValueError("Invalid controls")
                if seed == seeds[i % len(seeds)]:
                    replay(task, row, trace)
                    replays += 1
    comparisons = {}
    for arm in ("absolute", "smolvla", "expert"):
        a, b = rows["rgb-landmark"], rows[arm]
        comp = paired(a, b, lambda k: k[0])
        comp["tasks_won_tied_lost"] = [
            sum(
                np.sign(v["rgb-landmark"] - v[arm]) == s for v in counts.values()
            ).item()
            for s in (1, 0, -1)
        ]
        comparisons["rgb-landmark vs " + arm] = comp
    report = {
        "counts": counts,
        "training": training,
        "audited_replays": replays,
        "comparisons": comparisons,
        "rows": {k: list(v.values()) for k, v in rows.items()},
    }
    atomic(out / "mt50-audit.json", report)
    print({a: sum(v[a] for v in counts.values()) for a in cfg["arms"]}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("protocol", type=Path)
    p.add_argument("out", type=Path)
    run(**vars(p.parse_args()))
