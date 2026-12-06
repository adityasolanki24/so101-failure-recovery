"""Recompute the three-task scorecard from recorded controls without loading a policy or rendering."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from continual_tasks import TASKS, TaskScore, geometry, new_scene


def trial(job):
    folder, label, split, idx, snapshot = job
    saved = json.loads((folder / (label + ".json")).read_bytes())
    case = geometry(split, idx // 2)
    if case["id"] != saved["layout"] or saved["teacher_actions"] != 0:
        raise ValueError(f"Bad trial provenance for {label}")
    sim = new_scene(case)
    try:
        score = TaskScore(sim, saved["task"], saved["color"])
        if snapshot:
            sim.restore_state(folder / snapshot)
        if hashlib.sha256(sim.integration_state().tobytes()).hexdigest() != saved["initial_state"]:
            raise ValueError(f"Initial physics mismatch for {label}")
        with np.load(folder / (label + ".npz")) as z:
            for action in z["actions"]:
                sim.step(action, score)
        if sim.ticks != saved["ticks"] or any(saved[k] != v for k, v in score.metrics().items()):
            raise ValueError(f"Independent simulation did not reproduce {label}")
        return saved
    finally:
        sim.env.close()


def audit(folder, workers):
    result = json.loads((folder / "result.json").read_bytes())
    recovery = json.loads((folder / "recovery-results.json").read_bytes())
    jobs = []
    groups = []
    for round_ in result["rounds"]:
        if not round_.get("lessons_per_arm"):
            continue
        split = f"r{round_['round']}-validation"
        groups.append((split, ["parent", "corrections", "ordinary"], round_))
    groups.append(("untouched-confirmation", ["accepted", "initial"], result["confirmation"]))
    n = result["trials_per_task"]
    for split, arms, scores in groups:
        starts = {}
        for arm in arms:
            totals = []
            for task in TASKS:
                good = 0
                for i in range(n):
                    label = f"paired-{split}-{arm}-{task}-{i}"
                    entry = json.loads((folder / (label + ".json")).read_bytes())
                    identity = (entry["initial_state"], tuple(entry["initial_images"]))
                    if starts.setdefault(i // 2, identity) != identity:
                        raise ValueError(
                            "Matched tasks, target colors or checkpoints saw different starts"
                        )
                    good += entry["success"]
                    jobs.append((folder, label, split, i, None))
                totals.append(good)
            expected = scores[arm]
            if isinstance(expected, dict):
                expected = [expected[t] for t in TASKS]
            if totals != expected:
                raise ValueError(f"Recorded totals differ for {split} {arm}")
    for row in recovery:
        index = int(Path(row["source"]).stem.split("-")[-1])
        jobs.append(
            (
                folder,
                f"audit-r{row['round']}-{row['arm']}-{index}",
                f"r{row['round']}-acquire",
                index,
                row["source"],
            )
        )
    with ProcessPoolExecutor(max_workers=workers) as pool:
        replayed = list(pool.map(trial, jobs))
    return {
        "teacher_off_trials_replayed": len(replayed),
        "home_trials": len(jobs) - len(recovery),
        "recovery_trials": len(recovery),
        "home_successes_across_all_models": sum(
            r["success"] for r in replayed[: len(jobs) - len(recovery)]
        ),
        "independent_score_and_physics_match": True,
        "matched_starting_images": True,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    proof = audit(args.folder, args.workers)
    (args.folder / "independent-replay.json").write_text(json.dumps(proof, indent=2))
    print(proof)
