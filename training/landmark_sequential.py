"""Add skill heads from native failures one task at a time, preserving earlier modules byte-for-byte."""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from continual_tasks import COLORS, TASKS, geometry
from landmark_experiment import clean_trial, digest, teach, write
from landmark_policy import fit
from run_tracker import publish


def wait(path):
    until = time.monotonic() + 3600
    while not path.exists():
        if time.monotonic() > until:
            raise TimeoutError(str(path))
        time.sleep(2)


def run(folder, prior, protocol, workers, repeat=False):
    out = folder.resolve()
    seq = out / ("sequential-repeat" if repeat else "sequential")
    source = "replication" if repeat else "acquisition"
    cohort = "seq-repeat" if repeat else "seq"
    seq.mkdir(exist_ok=True)
    wait(out / "native" / (source + ".ready"))
    models = {"misses": {}, "uniform": {}}
    stages = []
    used = {"misses": [], "uniform": []}
    for rnd, task in enumerate(TASKS, 1):
        before = {
            f"{arm}-{t}": digest(seq / f"{arm}-{t}.json")
            for arm in models
            for t in models[arm]
        }
        program = (prior / f"round-{rnd}-program.py").read_text()
        banks = {arm: [] for arm in models}
        attempts = 0
        for i in range(protocol["splits"][source]):
            for color in COLORS:
                key = f"{source}-{i}-{task}-{color}"
                native = json.loads((out / "native" / (key + ".json")).read_bytes())
                snap = out / "native" / (key + "-prefix.npz")
                if native["success"] or not snap.exists():
                    continue
                if attempts >= 6:
                    break
                attempts += 1
                row = geometry(protocol["name"] + "/" + source, i)
                label = cohort + "-" + key
                sample = teach(task, color, row, snap, program, out / "lessons", label)
                if sample["verified"]:
                    sample["label"] = label
                    banks["misses"].append(sample)
        for j in range(30):
            if len(banks["uniform"]) >= len(banks["misses"]):
                break
            color = banks["misses"][len(banks["uniform"])]["color"]
            row = geometry(protocol["name"] + "/" + cohort + "-ordinary-" + task, j)
            label = f"{cohort}-fresh-{task}-{j}"
            sample = teach(task, color, row, None, program, out / "lessons", label)
            if sample["verified"]:
                sample["label"] = label
                banks["uniform"].append(sample)
        n = min(map(len, banks.values()))
        if n < 1:
            raise ValueError("No verified pair for " + task)
        for arm, task_models in models.items():
            # Earlier modules keep their own sensor and motor parameters. Only the
            # new module may use verified observations seen up to and including now.
            used[arm].extend(banks[arm][:n])
            whole = fit(used[arm])
            model = {
                "world": False,
                "sensor": whole["sensor"],
                "tasks": {task: whole["tasks"][task]},
            }
            write(seq / f"{arm}-{task}.json", model)
            task_models[task] = model
        for k, h in before.items():
            if h != digest(seq / (k + ".json")):
                raise ValueError("Earlier skill weights changed")
        stage = {
            "round": rnd,
            "task": task,
            "attempted_takeovers": attempts,
            "per_arm": n,
            "frozen_earlier": before,
            "weights": {a: digest(seq / f"{a}-{task}.json") for a in models},
            "lessons": {
                k: [v["label"] for v in values[:n]] for k, values in banks.items()
            },
        }
        stages.append(stage)
        write(seq / "stages.json", stages)
        publish(
            out,
            "train",
            "complete",
            f"Sequential update · admitted {task} after native failures",
            round_id=rnd,
            verified_per_arm=n,
            older_modules_unchanged=len(before),
            weights=stage["weights"],
        )
    if repeat:
        (seq / "trained").write_text("complete")
        return
    # Every module is now fixed. Reconstruct earlier stages using their unchanged
    # modules and the native baseline where a skill had yet to be taught.
    results = {}
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=get_context("spawn")
    ) as pool:
        for split in ("confirmation", "replication"):
            wait(out / "native" / (split + ".ready"))
            jobs = []
            for i in range(protocol["splits"][split]):
                row = geometry(protocol["name"] + "/" + split, i)
                for task in TASKS:
                    for color in COLORS:
                        for arm in models:
                            jobs.append(
                                (
                                    out,
                                    row,
                                    split,
                                    i,
                                    task,
                                    color,
                                    "sequential-" + arm,
                                    models[arm][task],
                                )
                            )
            rows = []
            for item in pool.map(clean_trial, jobs):
                rows.append(item)
                if len(rows) % 12 == 0:
                    publish(
                        out,
                        "evaluate",
                        "running",
                        f"Sequential skills · {split}",
                        round_id=4 if split == "confirmation" else 5,
                        done=len(rows),
                        total=len(jobs),
                        unit="teacher-off trials",
                    )
            results[split] = rows
            write(seq / "results.json", results)
    # Repeat two matched cases for each older skill at the final checkpoint to
    # check physical retention in addition to the frozen module hashes.
    retention = []
    for task in TASKS[:-1]:
        for color in COLORS:
            row = geometry(protocol["name"] + "/replication", 0)
            path = (
                out / "scores" / f"replication-0-{task}-{color}-sequential-misses.npz"
            )
            original = digest(path)
            new = clean_trial(
                (
                    out,
                    row,
                    "replication",
                    0,
                    task,
                    color,
                    "retention",
                    models["misses"][task],
                )
            )
            from numpy import array_equal, load

            with (
                load(path) as a,
                load(
                    out / "scores" / f"replication-0-{task}-{color}-retention.npz"
                ) as b,
            ):
                if not array_equal(a["actions"], b["actions"]):
                    raise ValueError("Retention controls changed")
            retention.append(
                {
                    "task": task,
                    "color": color,
                    "success": new["success"],
                    "original_sha256": original,
                    "identical_actions": True,
                }
            )
    write(seq / "retention.json", retention)
    (seq / "done").write_text("complete")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("out", "prior", "protocol"):
        p.add_argument(arg, type=Path)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--repeat-training", action="store_true")
    args = p.parse_args()
    run(
        args.out,
        args.prior,
        json.loads(args.protocol.read_bytes()),
        args.workers,
        args.repeat_training,
    )
