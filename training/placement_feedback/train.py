"""Select genuine student misses, collect budget-matched teacher rollouts and freeze both fits."""

import argparse
import hashlib
import time
from pathlib import Path

import numpy as np
from contexts import advance, files, read
from continual_tasks import COLORS
from controller import begin, digest, finish, fit_head, rollout
from landmark_experiment import Recorder, write
from live_candidate import execute_program
from run_tracker import publish

RETRACT = """p = get_robot_state()['tool_position_m']
x0 = p[0]
y0 = p[1]
if x0 < .101:
    x0 = .101
if x0 > .329:
    x0 = .329
if y0 < -.199:
    y0 = -.199
if y0 > .199:
    y0 = .199
move_to_pose((x0, y0, .13), gripper_rad=.52, seconds=.55)
"""


def wait(path):
    for _ in range(720):
        if path.exists():
            return
        time.sleep(3)
    raise TimeoutError(f"Missing worker input: {path}")


def teach(cfg, out, bank, split, index, color, program):
    folder = out / "teaching" / bank / split
    folder.mkdir(parents=True, exist_ok=True)
    record = folder / f"{index}-{color}.json"
    if record.is_file():
        return read(record)
    sim, home, origins, gate, pushed, prefix = begin(
        cfg, out, bank, split, index, color, cfg["prefix_ticks"]
    )
    try:
        handoff = digest(sim.integration_state())
        lesson = Recorder(sim, "place", color, origins)
        lesson.score = gate
        answer = execute_program(lesson, program)
        all_actions = prefix + lesson.actions
        while sim.ticks < 2 * cfg["stage_ticks"]:
            action = sim.env.data.ctrl.copy()
            sim.step(action, gate)
            all_actions.append(action)
        if sim.ticks > 2 * cfg["stage_ticks"]:
            raise ValueError("Teacher exceeded the placement deadline")
        result = finish(sim, home, origins, gate, pushed, color)
        sample = dict(
            task="place",
            color=color,
            bank=bank,
            split=split,
            index=index,
            handoff=handoff,
            start=lesson.start.tolist(),
            target=lesson.target,
            pixel=lesson.xy,
            pre=lesson.pre,
            post=lesson.post,
            **result,
        )
        sample["error"] = str(answer.error) if getattr(answer, "error", None) else None
        sample["verified"] = bool(
            result["primary"]
            and lesson.xy
            and lesson.pre
            and lesson.post
            and not sample["error"]
        )
    finally:
        sim.env.close()
    if sample["verified"]:
        sim, home, origins, gate, pushed, _ = begin(
            cfg, out, bank, split, index, color, 0
        )
        try:
            advance(sim, all_actions, gate)
            if finish(sim, home, origins, gate, pushed, color) != result:
                raise ValueError("Teacher placement failed physical replay")
        finally:
            sim.env.close()
    np.savez_compressed(record.with_suffix(".npz"), actions=np.stack(all_actions))
    write(record, sample)
    return sample


def train(cfg, out, bank, program):
    directory = out / "models" / bank
    directory.mkdir(exist_ok=True, parents=True)
    base = []
    for color in COLORS:
        cases = []
        for i in range(cfg["layouts"]["base"]):
            wait(files(out, bank, "base", i, color))
            s = teach(cfg, out, bank, "base", i, color, program)
            if s["verified"]:
                cases.append(s)
            if len(cases) == cfg["base_per_color"]:
                break
        if len(cases) < cfg["base_per_color"]:
            raise ValueError(
                f"Insufficient base teaching in {bank} {color}: {len(cases)}"
            )
        base.extend(cases)
    parent = fit_head(base)
    write(directory / "base.json", parent)
    publish(
        out,
        "train",
        "complete",
        f"Fit visual placement parent for bank {bank}",
        round_id=1,
        examples=len(base),
    )
    groups = {"corrections": [], "fresh": []}
    scans = []
    for color in COLORS:
        misses = []
        for i in range(cfg["layouts"]["misses"]):
            wait(files(out, bank, "misses", i, color))
            case, actions, _ = rollout(
                cfg, out, bank, "misses", i, color, "base", parent
            )
            path = out / "acquisition" / bank / f"{i}-{color}.npz"
            path.parent.mkdir(exist_ok=True, parents=True)
            np.savez_compressed(path, actions=actions)
            scans.append(case)
            if case["push"] and not case["primary"]:
                s = teach(cfg, out, bank, "misses", i, color, program)
                if s["handoff"] != case["handoff"]:
                    raise ValueError("Different teacher handoff")
                if s["verified"]:
                    misses.append(s)
            if len(misses) >= cfg["added_per_color"]:
                break
        fresh = []
        for i in range(cfg["layouts"]["fresh"]):
            if len(fresh) == len(misses):
                break
            wait(files(out, bank, "fresh", i, color))
            s = teach(cfg, out, bank, "fresh", i, color, program)
            if s["verified"]:
                fresh.append(s)
        n = min(len(misses), len(fresh))
        groups["corrections"].extend(misses[:n])
        groups["fresh"].extend(fresh[:n])
    receipt = {
        "program_sha256": hashlib.sha256(program.encode()).hexdigest(),
        "scans": scans,
        "base": [(s["index"], s["color"]) for s in base],
        "added": {},
        "weights": {},
    }
    for arm, added in groups.items():
        write(directory / (arm + ".json"), fit_head(base + added))
        receipt["added"][arm] = [(s["index"], s["color"]) for s in added]
    for arm in ("base", *groups):
        receipt["weights"][arm] = hashlib.sha256(
            (directory / (arm + ".json")).read_bytes()
        ).hexdigest()
    write(directory / "frozen.json", receipt)
    publish(
        out,
        "train",
        "complete",
        f"Frozen placement fits for independent bank {bank}",
        round_id=2,
        base=len(base),
        added_per_arm=len(groups["corrections"]),
        weights_sha256=receipt["weights"],
    )
    print(bank, receipt["added"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("config", "out", "program"):
        p.add_argument(k, type=Path)
    p.add_argument("bank")
    a = p.parse_args()
    train(read(a.config), a.out, a.bank, RETRACT + a.program.read_text())
