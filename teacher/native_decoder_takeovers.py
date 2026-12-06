"""Teach at the native learner's exact re-observation following an unsuccessful pick."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from matched_frames import MatchedRenderer
from native_decoder_lessons import CLEAR, Lesson, commands

from so101_recovery.volo.learned_client import CAMERAS, to_model_units
from so101_recovery.volo.pick_gate import GATE_SHA, LAYOUTS, PickScene, PickScore


def restore(sim, source, layout):
    sim.restore_state(source / f"{layout}.npz")
    history = json.loads((source / f"{layout}.json").read_text())
    score = PickScore(history["initial_z"])
    if set(history) != set(vars(score)):
        raise ValueError("Unexpected gate history")
    vars(score).update(history)
    return score


def collect(run, lessons, out, selected=None):
    receipt = json.loads((run / "trials.json").read_bytes())
    if receipt["gate"] != GATE_SHA or receipt["split"] != "acquisition":
        raise ValueError("Expected the scored acquisition cohort")
    geometries = {
        r["layout"]: r["geometry"] for r in json.loads((lessons / "second.json").read_bytes())["lessons"]
    }
    out.mkdir(exist_ok=True, parents=True)
    source = run / "snapshots"
    episodes = []
    with MatchedRenderer() as renderer:
        for r in receipt["trials"]:
            layout = r["layout"]
            if (selected is None and r["success"]) or (selected is not None and layout not in selected):
                continue
            record = {"layout": layout, "takeover": True}
            if selected is None:
                record["student_failure"] = r["reason"]
            else:
                record.update(
                    student_success=r["success"],
                    student_verdict=r["reason"],
                    selection="uniform acquisition sample",
                )
            episodes.append(record)
            if not (source / f"{layout}.npz").exists():
                record["rejected"] = "Trial ended before its second query"
                continue
            LAYOUTS[layout] = geometries[layout]
            sim = PickScene(layout, hz=30, width=640, height=480)
            try:
                score = restore(sim, source, layout)
                expected = r["queries"][1]
                obs = renderer.observation(sim)
                measured = [hashlib.sha256(obs[k].tobytes()).hexdigest() for k in CAMERAS]
                state = hashlib.sha256(sim.integration_state().astype("<f8").tobytes()).hexdigest()
                if state != expected["state_sha256"] or measured != expected["camera_sha256"]:
                    raise ValueError("Restored learner state or teacher views differ")
                record.update(
                    takeover_tick=sim.ticks, query_state_sha256=state, query_cameras_sha256=measured
                )
                lesson = Lesson(sim, renderer)
                lesson.score = score
                try:
                    try:
                        position = lesson.localize_object("red block")["top_center_m"]
                    except ValueError:
                        lesson.move_to_pose(CLEAR, 0.52, 1.0)
                        position = lesson.localize_object("red block")["top_center_m"]
                    x, y, z = position
                    radius = np.hypot(x, y)
                    x, y = x - 0.0025 * x / radius, y - 0.0025 * y / radius
                    for dz, grip, seconds in (
                        (0.05, 0.52, 1.45),
                        (-0.005, 0.52, 1.1),
                        (-0.005, -0.13, 0.75),
                        (0.06, -0.13, 1.5),
                    ):
                        lesson.move_to_pose((x, y, z + dz), grip, seconds)
                except ValueError as err:
                    record["rejected"] = str(err)
                    continue
                if score.reason != "lifted_and_held":
                    record["rejected"] = score.reason or "timeout"
                    continue
                actions = np.stack(lesson.actions)
                actions = np.concatenate((actions, np.repeat(actions[-1:], 240, axis=0)))
                record.update(lift_m=score.max_lift_m, hold_s=score.longest_hold_s)
                repeated = restore(sim, source, layout)
                knots = actions[3:160:4]
                for cmd in commands(knots, sim.env.data.ctrl.copy(), 4):
                    sim.step(cmd, repeated)
                    if repeated.reason or sim.ticks >= 240:
                        break
                record["stride4_verified"] = repeated.reason == "lifted_and_held"
                record["stride4_lift_m"] = repeated.max_lift_m
                record["stride4_hold_s"] = repeated.longest_hold_s
                ticks = sorted(lesson.views)
                file = out / f"visit-{layout}.npz"
                np.savez_compressed(
                    file,
                    ticks=ticks,
                    actions=to_model_units(actions),
                    **{
                        name: np.stack([lesson.views[t][i] for t in ticks])
                        for i, name in enumerate(("state", "front", "wrist"))
                    },
                )
                record.update(file=file.name, sha256=hashlib.sha256(file.read_bytes()).hexdigest())
            finally:
                sim.env.close()
    print("Verified takeover corrections", sum("file" in e for e in episodes), "/", len(episodes), flush=True)
    (out / "verified.json").write_text(
        json.dumps({"checkpoint": receipt["checkpoint"], "gate": GATE_SHA, "lessons": episodes}, indent=2)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "lessons", "out"):
        p.add_argument(name, type=Path)
    collect(**vars(p.parse_args()))
