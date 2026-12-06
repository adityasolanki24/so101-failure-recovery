"""Compare matched physical outcomes using layout-level discordances."""

import argparse
import hashlib
import json
import math
from pathlib import Path


def summarize(directory, adapters=None):
    arms = ("parent", "ordinary", "paired", "ordinary-r2", "paired-r2")
    packages = {a: json.loads((directory / f"{a}-physics.json").read_text()) for a in arms}
    protocol = json.loads(Path(__file__).with_name("native_pairs_pilot.json").read_text())
    for package in packages.values():
        if (
            package["parent"] != protocol["parent_weights"]
            or package["gate"] != protocol["gate_sha256"]
            or package["renderer"] != "osmesa-worker"
            or package["mujoco"] != "4.1.0"
        ):
            raise ValueError("Unexpected parent, scoring gate or renderer")
    if packages["parent"]["identity"] != protocol["parent_weights"] or len(
        {p["identity"] for p in packages.values()}
    ) != len(arms):
        raise ValueError("Expected frozen V3 and four distinct adapters")
    cohorts = {"development": 7, "retention": 16, "fresh": 32}
    rows = {a: {(r["cohort"], r["layout"]): r for r in p["trials"]} for a, p in packages.items()}
    keys = rows["parent"].keys()
    if any(len(p["trials"]) != sum(cohorts.values()) for p in packages.values()):
        raise ValueError("Incomplete physics cohort")
    for subset in rows.values():
        if subset.keys() != keys:
            raise ValueError("Unmatched layout")
        for k, r in subset.items():
            if r["success"] != (r["reason"] == "lifted_and_held") or (
                r["success"] and (r["max_lift_m"] < 0.03 or r["longest_hold_s"] < 0.4 - 1e-9)
            ):
                raise ValueError("Native trial failed its recorded physical gate")
            if r["teacher_actions"] or any(
                r[n] != rows["parent"][k][n]
                for n in ("layout_seed", "noise_seed", "initial_state_sha256", "initial_cameras_sha256")
            ):
                raise ValueError("Unmatched observation, reset, rollout seed or teacher gate")
    summary = {}
    for c, size in cohorts.items():
        cohort = sorted(k for k in keys if k[0] == c)
        if len(cohort) != size:
            raise ValueError("Unexpected cohort size")
        summary[c] = {
            "layouts": size,
            "successes": {a: sum(rows[a][k]["success"] for k in cohort) for a in arms},
        }
        comparison = {}
        for a, b in (
            ("parent", "ordinary"),
            ("parent", "paired"),
            ("ordinary", "paired"),
            ("ordinary", "ordinary-r2"),
            ("paired", "paired-r2"),
            ("ordinary-r2", "paired-r2"),
            ("parent", "paired-r2"),
        ):
            wins = sum(rows[b][k]["success"] and not rows[a][k]["success"] for k in cohort)
            losses = sum(rows[a][k]["success"] and not rows[b][k]["success"] for k in cohort)
            n = wins + losses
            pval = min(1.0, 2 * sum(math.comb(n, j) for j in range(min(wins, losses) + 1)) / 2**n)
            comparison[f"{b}_vs_{a}"] = {
                "gained": wins,
                "lost": losses,
                "difference_pp": 100 * (wins - losses) / size,
                "exact_p": pval,
            }
        summary[c]["paired_comparisons"] = comparison
    result = {
        "schema": "recoverarm.native_pairs_pilot_results.v1",
        "cohorts": summary,
        "traces": {
            a: hashlib.sha256((directory / f"{a}-physics.json").read_bytes()).hexdigest() for a in arms
        },
    }
    if adapters:
        receipts = {}
        for arm in arms[1:]:
            folder = adapters / arm
            receipt = json.loads((folder / "receipt.json").read_bytes())
            digest = hashlib.sha256((folder / "adapter.pt").read_bytes()).hexdigest()
            if (
                digest != receipt["adapter_sha256"]
                or digest != packages[arm]["identity"]
                or receipt["parent"] != protocol["parent_weights"]
            ):
                raise ValueError(f"Training receipt or evaluation uses different weights for {arm}")
            receipts[arm] = {
                key: receipt[key]
                for key in (
                    "seed",
                    "steps",
                    "trainable",
                    "pair_weight",
                    "train_pairs",
                    "heldout_pairs",
                    "probe_before",
                    "probe_after",
                    "adapter_sha256",
                )
            }
        result["training"] = receipts
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--adapters", type=Path, help="Directory with adapter weights and training receipts for each arm"
    )
    args = parser.parse_args()
    args.output.write_text(json.dumps(summarize(args.directory, args.adapters), indent=2) + "\n")
