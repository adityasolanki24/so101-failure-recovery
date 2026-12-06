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
    trial_hashes = {}
    validation = {}
    for cohort, start in (("physics", 0), ("replication", 64)):
        trials = []
        for stage in ("initial", "updated"):
            path = directory / f"{stage}-{cohort}.json"
            raw = path.read_bytes()
            package = json.loads(raw)
            trial_hashes[path.name] = hashlib.sha256(raw).hexdigest()
            rows = package["trials"]
            if len(rows) != 64 or [r["layout"] for r in rows] != list(range(67000 + start, 67064 + start)):
                raise ValueError("Incomplete or reordered test cohort")
            identity = (package["readout_sha256"], package["motor_sha256"])
            validation[stage] = {k: package[k] for k in ("train", "validation", "validation_mean_px")}
            for row in rows:
                validate_trial(row)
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
    summaries = {name: paired(*values) for name, values in outcomes.items()}
    return {
        "cohorts": summaries,
        "weights": model_hashes,
        "validation": validation,
        "trial_hashes": trial_hashes,
    }


def paired(before, after):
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
    return {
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


def validate_trial(trial):
    if trial["teacher_actions"] or trial["success"] != (trial["reason"] == "lifted_and_held"):
        raise ValueError("Invalid teacher-off verdict")
    if trial["success"] and (trial["max_lift_m"] < 0.03 or trial["longest_hold_s"] < 0.4 - 1e-9):
        raise ValueError("Recorded pick failed its physical gate")


def refinement(rows, start, control=False, own_misses=False):
    if [r["layout"] for r in rows] != list(range(start, start + len(rows))) or len(rows) not in (64, 128):
        raise ValueError("Unexpected refinement cohort or layout order")
    names = (
        ("initial", "replay-control", "verified-control")
        if control
        else ("coarse_updated", "refined_initial", "initial_refiner_updated_coarse", "refined_updated")
    )
    if own_misses:
        names = ("initial", "old-replay", "random-new", "own-misses")
    outcomes = {name: [] for name in names}
    for row in rows:
        if (
            set(row["arms"]) != set(names)
            or set(row["query_rgb_sha256"]) != {"front", "wrist"}
            or any(len(h) != 64 for h in (row["query_state_sha256"], *row["query_rgb_sha256"].values()))
        ):
            raise ValueError("Incomplete architecture comparison")
        for name, trial in row["arms"].items():
            validate_trial(trial)
            outcomes[name].append(trial["success"])
    final = np.array(outcomes[names[-1]])
    comparison = "comparisons_to_verified" if control else "comparisons_to_refined_updated"
    if own_misses:
        comparison = "comparisons_to_own_misses"
    return {
        "picks": {k: sum(v) for k, v in outcomes.items()},
        "layouts": len(rows),
        comparison: {k: paired(np.array(outcomes[k]), final) for k in names[:-1]},
    }


def self_correction(directory, pilot):
    raw = (directory / "trials-own-misses.json").read_bytes()
    rows = json.loads(raw)
    if len(rows) != 128:
        raise ValueError("Incomplete own-miss cohort")
    receipt = json.loads((directory / "training.json").read_bytes())
    parent = (pilot / "trials.json").read_bytes()
    if hashlib.sha256(parent).hexdigest() != receipt["source_trial_sha256"]:
        raise ValueError("Changed acquisition cohort")
    original = {r["layout"]: r for r in json.loads(parent)}
    checks = {r["layout"]: r for r in receipt["teacher_checks"]}
    misses = {i for i, r in original.items() if not r["arms"]["refined_initial"]["success"]}
    if not misses <= checks.keys() or set(receipt["own_misses"]) != {
        i for i in misses if checks[i]["verified"]
    }:
        raise ValueError("Unverified or missing failure records")
    random_ids = [i for i in receipt["random_layout_order"] if i in checks and checks[i]["verified"]][
        : len(receipt["own_misses"])
    ]
    if random_ids != receipt["random_new"]:
        raise ValueError("Unexpected random-lesson selection")
    for i, c in checks.items():
        if (
            any(c[k] != original[i][k] for k in ("query_rgb_sha256", "query_state_sha256"))
            or c["student_success"] != original[i]["arms"]["refined_initial"]["success"]
        ):
            raise ValueError("Teacher input or student verdict differs from acquisition")
        if c["verified"] and (c["max_lift_m"] < 0.03 or c["longest_hold_s"] < 0.4 - 1e-9):
            raise ValueError("Unverified teacher correction")
    for name, digest in receipt["weights"].items():
        if hashlib.sha256((directory / f"{name}.pt").read_bytes()).hexdigest() != digest:
            raise ValueError("Own-miss checkpoint checksum mismatch")
    if receipt["weights"]["initial"] != hashlib.sha256((pilot / "initial.pt").read_bytes()).hexdigest():
        raise ValueError("Own-miss training started from a different refiner")
    return {
        "first": refinement(rows[:64], 67320, own_misses=True),
        "replication": refinement(rows[64:], 67384, own_misses=True),
        "combined": refinement(rows, 67320, own_misses=True),
        "trial_sha256": hashlib.sha256(raw).hexdigest(),
        "training": {k: v for k, v in receipt.items() if k not in ("teacher_checks", "random_layout_order")},
        "shared_lesson_ids": sorted(set(random_ids) & set(receipt["own_misses"])),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--refinement", type=Path, help="Directory containing both patch-refinement trial records")
    p.add_argument(
        "--acquisition", type=Path, help="Verified coordinate lessons and the original learner's attempts"
    )
    p.add_argument("--replay-control", action="store_true", help="Include the independent old-data control")
    p.add_argument(
        "--own-misses", type=Path, help="Directory containing the own-failure lessons, weights and trials"
    )
    args = p.parse_args()
    summary = summarize(args.directory)
    if args.acquisition:
        raw = args.acquisition.read_bytes()
        package = json.loads(raw)
        rows = package["trials"]
        if [r["layout"] for r in rows] != list(range(65032, 65192)) or list(
            summary["weights"]["initial"]
        ) != [package["readout_sha256"], package["motor_sha256"]]:
            raise ValueError("Unmatched acquisition policy or cohort")
        accepted = [r for r in rows if r.get("lesson_verified")]
        if any(r["success"] or r["teacher_lift_m"] < 0.03 for r in accepted):
            raise ValueError("Invalid acquisition lesson")
        summary["acquisition"] = {
            "layouts": len(rows),
            "initial_picks": sum(r["success"] for r in rows),
            "verified_lessons": len(accepted),
            "trace_sha256": hashlib.sha256(raw).hexdigest(),
        }
    if (args.replay_control or args.own_misses) and not args.refinement:
        p.error("The control studies require --refinement")
    if args.refinement:
        cohorts = []
        patch = {}
        for name, filename, start in (
            ("first", "trials.json", 67128),
            ("replication", "trials-replication.json", 67192),
        ):
            raw = (args.refinement / filename).read_bytes()
            rows = json.loads(raw)
            if len(rows) != 64:
                raise ValueError("Incomplete refinement cohort")
            patch[name] = refinement(rows, start)
            patch[name]["trial_sha256"] = hashlib.sha256(raw).hexdigest()
            cohorts.extend(rows)
        patch["combined"] = refinement(cohorts, 67128)
        if args.replay_control:
            raw = (args.refinement / "trials-control.json").read_bytes()
            rows = json.loads(raw)
            if len(rows) != 64:
                raise ValueError("Incomplete replay-control cohort")
            patch["replay_control"] = refinement(rows, 67256, control=True)
            patch["replay_control"]["trial_sha256"] = hashlib.sha256(raw).hexdigest()
            receipt = json.loads((args.refinement / "control-receipt.json").read_text())
            for label, digest in {
                **receipt["checkpoint_sha256"],
                "initial": receipt["initial_checkpoint_sha256"],
            }.items():
                if hashlib.sha256((args.refinement / f"{label}.pt").read_bytes()).hexdigest() != digest:
                    raise ValueError("Control weight checksum mismatch")
            patch["replay_control"]["training"] = receipt
        patch["weights"] = {
            stage: hashlib.sha256((args.refinement / f"{stage}.pt").read_bytes()).hexdigest()
            for stage in ("initial", "updated")
        }
        summary["patch_refinement"] = patch
    if args.own_misses:
        summary["self_correction"] = self_correction(args.own_misses, args.refinement)
    args.output.write_text(json.dumps(summary, indent=2) + "\n")
