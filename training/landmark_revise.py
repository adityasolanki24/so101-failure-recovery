"""Distill a newly authored placement teacher on the hybrid student's own acquisition misses."""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from continual_tasks import COLORS, geometry
from landmark_experiment import clean_trial, digest, teach, write
from landmark_policy import fit, fit_sensor
from run_tracker import publish


def collect(out, program_file, protocol):
    folder = out / "revision"
    program = program_file.read_text()
    rows = json.loads((folder / "diagnostic.json").read_bytes())
    matched = {"revision": [], "revision-fresh": []}
    for r in rows:
        key = r["key"]
        _, index, _, color = key.split("-")
        case = geometry(protocol["name"] + "/acquisition", int(index))
        lesson = teach(
            "place",
            color,
            case,
            out / "native" / (key + "-prefix.npz"),
            program,
            out / "lessons",
            "revision-" + key,
        )
        if lesson["verified"]:
            lesson["label"] = "revision-" + key
            matched["revision"].append(lesson)
        publish(
            out,
            "verify",
            "running",
            "Testing Astra's revised placement from a student miss",
            round_id=2,
            trial=key,
            verified=lesson["verified"],
            reason=lesson["verdict"]["reason"],
        )
    for j in range(30):
        if len(matched["revision-fresh"]) >= len(matched["revision"]):
            break
        color = matched["revision"][len(matched["revision-fresh"])]["color"]
        case = geometry(protocol["name"] + "/revision-fresh", j)
        label = f"revision-fresh-{j}"
        example = teach("place", color, case, None, program, out / "lessons", label)
        if example["verified"]:
            example["label"] = label
            matched["revision-fresh"].append(example)
    n = min(map(len, matched.values()))
    budget = {arm: [r["label"] for r in v[:n]] for arm, v in matched.items()}
    write(folder / "new-lessons.json", budget)
    return budget


def run(out, program_file, protocol, workers, blend):
    folder = out / ("revision-blend" if blend else "revision")
    folder.mkdir(exist_ok=True)
    rows = json.loads((out / "revision/diagnostic.json").read_bytes())
    budget = (
        json.loads((out / "revision/new-lessons.json").read_bytes())
        if blend
        else collect(out, program_file, protocol)
    )
    matched = {
        arm: [
            json.loads((out / "lessons" / (label + ".json")).read_bytes())
            for label in labels
        ]
        for arm, labels in budget.items()
    }
    n = min(map(len, matched.values()))
    if not n:
        write(
            folder / "outcome.json",
            {
                "admitted": 0,
                "decision": "retain",
                "reason": "No verified matched revision",
            },
        )
        (folder / "done").write_text("complete")
        return
    prior = json.loads((out / "training-manifest.json").read_bytes())
    old = [
        json.loads((out / "lessons" / (label + ".json")).read_bytes())
        for label in prior["corrections"]
    ]
    models = {}
    for arm, v in matched.items():
        # Fit one consistent phase sequence to the revised program's verified actions.
        model = fit(v[:n], blend=blend)
        model["sensor"] = fit_sensor(old + v[:n])
        write(folder / (arm + "-weights.json"), model)
        models[arm + ("-blend" if blend else "")] = model
    write(
        folder / "frozen.json",
        {arm: digest(folder / (arm + "-weights.json")) for arm in matched},
    )
    results = {}
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=get_context("spawn")
    ) as pool:
        for split in ("acquisition", "confirmation", "replication"):
            limit = time.monotonic() + 3600
            while not (out / "native" / (split + ".ready")).exists():
                if time.monotonic() > limit:
                    raise TimeoutError(split)
                time.sleep(3)
            jobs = []
            for i in range(protocol["splits"][split]):
                row = geometry(protocol["name"] + "/" + split, i)
                for color in COLORS:
                    for arm, model in models.items():
                        jobs.append((out, row, split, i, "place", color, arm, model))
            result = list(pool.map(clean_trial, jobs))
            results[split] = result
            write(folder / "scores.json", results)
            publish(
                out,
                "evaluate",
                "complete",
                f"Revised placement · {split}",
                round_id={"acquisition": 2, "confirmation": 4, "replication": 5}[split],
                corrected=sum(
                    r["success"]
                    for r in result
                    if r["arm"] == ("revision-blend" if blend else "revision")
                ),
                fresh=sum(
                    r["success"]
                    for r in result
                    if r["arm"]
                    == ("revision-fresh-blend" if blend else "revision-fresh")
                ),
                per_arm=2 * protocol["splits"][split],
            )
    write(
        folder / "outcome.json",
        {
            "admitted": n,
            "before_acquisition": 8 - len(rows),
            "after_acquisition": sum(
                r["success"]
                for r in results["acquisition"]
                if r["arm"] == ("revision-blend" if blend else "revision")
            ),
        },
    )
    (folder / "done").write_text("complete")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("program", type=Path)
    p.add_argument("protocol", type=Path)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--blend", action="store_true")
    a = p.parse_args()
    run(
        a.out.resolve(),
        a.program,
        json.loads(a.protocol.read_bytes()),
        a.workers,
        a.blend,
    )
