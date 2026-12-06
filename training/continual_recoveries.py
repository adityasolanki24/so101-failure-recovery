"""Replay teacher-off GR00T on the acquisition states that received verified takeover lessons."""

import argparse
import json
from pathlib import Path

import torch
from continual_rounds import Experiment, write
from continual_student import Student
from continual_tasks import TASKS, geometry
from run_tracker import publish


def audit(checkpoint, folder, student=None):
    exp = Experiment(folder)
    exp.round = 5
    exp.event(
        "evaluate", "running", "Opening the accepted checkpoints for the taught-state recovery test"
    )
    exp.student = student or Student(checkpoint)
    parent = exp.student.initial
    all_rows = []
    decisions = json.loads((folder / "result.json").read_bytes())["rounds"]
    cases = []
    for decision in decisions:
        rnd = decision["round"]
        task = TASKS[rnd - 1]
        verified = [
            v
            for v in sorted(folder.glob(f"r{rnd}-corrections-lesson*.json"))
            if v.with_suffix(".npz").exists()
        ]
        for path in verified[: decision.get("lessons_per_arm", 0)]:
            info = json.loads(path.read_bytes())
            if info["source"] == "home" or not info["verdict"]["success"]:
                continue
            cases.append((rnd, task, info))
    for decision in decisions:
        rnd = decision["round"]
        if not decision.get("lessons_per_arm"):
            continue
        for arm in ("parent", "corrections", "ordinary"):
            if arm == "parent":
                state = parent
            else:
                state = torch.load(
                    folder / f"round-{rnd}-{arm}.pt", map_location="cpu", weights_only=True
                )
            exp.student.restore(state)
            for n, task, case in cases:
                if n != rnd:
                    continue
                snap = folder / case["source"]
                index = int(snap.stem.split("-")[-1])
                layout = geometry(f"r{rnd}-acquire", index // 2)
                if layout != case["geometry"]:
                    raise ValueError("Acquisition geometry changed")
                label = f"audit-r{rnd}-{arm}-{index}"
                result = exp.run_trial(task, case["color"], layout, label, resume=snap)
                all_rows.append(dict(round=rnd, arm=arm, source=snap.name, **result))
                exp.event(
                    "evaluate",
                    "running",
                    f"{arm} attempts the taught {task} recovery",
                    done=len(all_rows),
                    total=len(cases) * 3,
                    unit="trials",
                    reason=result["reason"],
                    camera=result["camera"],
                )
        if decision["decision"] == "promote":
            parent = torch.load(
                folder / f"round-{rnd}-corrections.pt", map_location="cpu", weights_only=True
            )
    matched = {}
    for row in all_rows:
        key = (row["round"], row["source"])
        start = (row["initial_state"], row["initial_images"])
        if key in matched and matched[key] != start:
            raise ValueError("Recovery comparisons started at different states")
        matched[key] = start
    write(folder / "recovery-results.json", all_rows)
    outcome = {
        arm: sum(r["success"] for r in all_rows if r["arm"] == arm)
        for arm in ("parent", "corrections", "ordinary")
    }
    exp.event(
        "evaluate",
        "complete",
        "Matched saved-state recoveries scored",
        verified_teaching_states=len(matched),
        **outcome,
    )
    exp.event(
        "decision",
        "complete",
        "Run and recovery audit complete",
        run_finished=True,
        output="result.json and recovery-results.json",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    try:
        audit(args.checkpoint, args.folder)
    except Exception as exc:
        publish(args.folder, "evaluate", "failed", f"{type(exc).__name__}: {exc}", round_id=5)
        raise
