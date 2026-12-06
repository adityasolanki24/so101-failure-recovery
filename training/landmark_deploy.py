"""Export an acquisition-selected policy and run its native VoLo prefix and learned head from home."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from continual_rounds import LiveTrial
from continual_student import Student
from continual_tasks import (
    COLORS,
    HORIZON,
    TASKS,
    TaskScore,
    geometry,
    instruction,
    new_scene,
)
from landmark_experiment import clean_trial, digest, write
from landmark_policy import execute
from run_tracker import publish

from so101_recovery.volo.learned_client import CAMERAS


def read(path):
    return json.loads(path.read_bytes())


def select(out, protocol):
    folder = out / "deployment"
    folder.mkdir(exist_ok=True)
    for branch, updated, revision_arm in (
        ("corrections", "after", "revision"),
        ("fresh", "equal-fresh", "revision-fresh"),
    ):
        base = read(out / "weights/before.json")
        candidates = {
            "before": base,
            updated: read(out / "weights" / (updated + ".json")),
        }
        for kind, suffix in (("revision", ""), ("revision-blend", "-blend")):
            path = out / kind / (revision_arm + "-weights.json")
            if path.exists():
                candidates[revision_arm + suffix] = read(path)
        performance = {}
        for label, model in candidates.items():
            trials = []
            for i in range(protocol["splits"]["acquisition"]):
                row = geometry(protocol["name"] + "/acquisition", i)
                for color in COLORS:
                    key = f"acquisition-{i}-place-{color}"
                    scorefile = out / "scores" / (key + "-" + label + ".json")
                    if scorefile.exists():
                        r = read(scorefile)
                    else:
                        r = clean_trial(
                            (out, row, "acquisition", i, "place", color, label, model)
                        )
                    trials.append(bool(r["success"]))
            performance[label] = trials
        # Preserve any placement previously successful on the acquisition set. Ties
        # retain the earlier model in the candidate list. Pick and push stay frozen.
        old = performance["before"]
        eligible = [
            name
            for name, seq in performance.items()
            if all(not a or b for a, b in zip(old, seq))
        ]
        chosen = max(eligible, key=lambda name: sum(performance[name]))
        model = {t: (candidates[chosen] if t == "place" else base) for t in TASKS}
        write(folder / (branch + ".json"), model)
        write(
            folder / (branch + "-selection.json"),
            {
                "acquisition": performance,
                "chosen_place": chosen,
                "eligible": eligible,
                "sha256": digest(folder / (branch + ".json")),
            },
        )
    (folder / "selected").write_text("complete")


def live(policy, models, task, color, row, pair, folder, key):
    def simulate(query):
        sim = new_scene(row)
        try:
            judge = TaskScore(sim, task, color)
            observation = sim.observation()
            if not pair:
                pair.extend(observation[k].copy() for k in CAMERAS)
            observation.update(zip(CAMERAS, pair, strict=True))
            prompt = instruction(task, color)
            actions = []
            for action in query(observation, prompt, 0):
                sim.step(action, judge)
                actions.append(sim.env.data.ctrl.copy())
                if judge.reason:
                    break
            prefix = len(actions)
            if not judge.reason:
                execute(models[task], prompt, sim, judge, HORIZON, actions)
            verdict = judge.metrics()
        finally:
            sim.env.close()
        sim = new_scene(row)
        try:
            independent = TaskScore(sim, task, color)
            for a in actions:
                sim.step(a, independent)
            if independent.metrics() != verdict:
                raise ValueError("Live rollout failed physical replay")
        finally:
            sim.env.close()
        np.savez_compressed(folder / (key + ".npz"), actions=actions)
        return dict(
            task=task,
            color=color,
            layout=row["id"],
            prefix_ticks=prefix,
            ticks=len(actions),
            initial_camera_sha256=[
                hashlib.sha256(v.tobytes()).hexdigest() for v in pair
            ],
            teacher_calls=0,
            native_queries=1,
            **verdict,
        )

    return LiveTrial(row, simulate).execute(policy)


def confirm(out, checkpoint, protocol):
    folder = out / "deployment"
    policy = Student(checkpoint)
    arms = {a: read(folder / (a + ".json")) for a in ("corrections", "fresh")}
    trials = []
    for i in range(4):
        row = geometry(protocol["name"] + "/live-system-confirmation", i)
        pair = []
        for t in TASKS:
            for c in COLORS:
                recordings = []
                for a, model in arms.items():
                    label = f"live-{i}-{t}-{c}-{a}"
                    r = live(policy, model, t, c, row, pair, folder, label)
                    trials.append(dict(arm=a, index=i, **r))
                    with np.load(folder / (label + ".npz")) as z:
                        recordings.append(z["actions"][:40])
                if not np.array_equal(*recordings):
                    raise ValueError("Different live native prefix")
        write(folder / "live-trials.json", trials)
        publish(
            out,
            "evaluate",
            "running",
            "Fresh end-to-end run through VoLo and selected heads",
            round_id=5,
            done=len(trials),
            total=48,
            unit="teacher-off trials",
        )
    (folder / "done").write_text("complete")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("protocol", type=Path)
    p.add_argument("--select-only", action="store_true")
    a = p.parse_args()
    protocol = read(a.protocol)
    if a.select_only:
        select(a.out.resolve(), protocol)
    else:
        confirm(a.out.resolve(), a.checkpoint, protocol)
