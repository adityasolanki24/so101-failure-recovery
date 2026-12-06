"""Generate independent pick-domain layouts and verified placement demonstrations."""

import hashlib
import json
from pathlib import Path

import numpy as np
from continual_tasks import TaskLesson, TaskScore, new_scene
from live_candidate import execute_program
from native_decoder_lessons import OFFSETS, commands, scene

from so101_recovery.volo.learned_client import CAMERAS
from so101_recovery.volo.pick_gate import GATE, PickScore

CFG = json.loads(Path(__file__).with_name("protocol.json").read_bytes())
SPLITS = ("misses", "fresh", "replay", "test")
TICKS = (0, 32, 192)
USED = (8, 40, 27)


def layout(bank, split, index):
    name = f"{CFG['study']}/{bank}/{split}"
    OFFSETS[name] = (
        180000 + 10000 * CFG["banks"].index(bank) + 1000 * SPLITS.index(split)
    )
    return scene(name, index)


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".pending")
    temp.write_text(json.dumps(value, allow_nan=False))
    temp.replace(path)


def read(path):
    return json.loads(path.read_bytes())


def judge(sim, task):
    if task == "pick":
        return PickScore(float(sim.object_pos(GATE["target"])[2]))
    return TaskScore(sim, "place", "red", bowl_xy=sim.layout["bowl_xy"])


class PlacementLesson(TaskLesson):
    def localize_object(self, name):
        """Localize the named block or return the calibrated bowl fixture center."""
        if name == "bowl":
            return {"top_center_m": [*self.sim.layout["bowl_xy"], 0.01]}
        return super().localize_object(name)


def teach(row, directory, program, camera, required_start=None):
    path = directory / f"{row['id']}.json"
    if path.exists():
        data = read(path)
        if required_start and data["start"] != required_start:
            raise ValueError("Different acquisition and teaching states")
        return data
    directory.mkdir(parents=True, exist_ok=True)
    sim = new_scene(row)
    try:
        start = digest(sim.integration_state())
        if required_start and start != required_start:
            raise ValueError("Teacher did not start at the student's failed home")
        lesson = PlacementLesson(sim, "place", "red", None)
        lesson.score = judge(sim, "place")
        result = execute_program(lesson, program)
        actions = np.asarray(lesson.actions)
        metrics = lesson.score.metrics()
        data = {
            "layout": row,
            "start": start,
            "raw": metrics,
            "verified": False,
            "error": str(result.error) if getattr(result, "error", None) else None,
        }
    finally:
        sim.env.close()
    if data["error"] or not metrics["success"]:
        write(path, data)
        return data
    # Match the action clock exactly. Capture training images in the states
    # reached by those same interpolated joint targets.
    padded = np.concatenate([actions, np.repeat(actions[-1:], 300, axis=0)])
    sim = new_scene(row)
    views, knots, applied = [], [], []
    try:
        score = judge(sim, "place")
        for tick, n in zip(TICKS, USED, strict=True):
            if sim.ticks != tick or score.reason:
                break
            obs = camera.observation(sim)
            views.append([obs["observation.state"], *[obs[k] for k in CAMERAS]])
            labels = padded[tick + 3 : tick + 160 : 4]
            knots.append(labels.copy())
            for command in commands(labels[:n], sim.env.data.ctrl.copy(), 4):
                sim.step(command, score)
                applied.append(sim.env.data.ctrl.copy())
                if score.reason:
                    break
        data["replayed"] = score.metrics()
        data["verified"] = score.metrics()["success"] and len(views) == len(TICKS)
        if data["verified"]:
            np.savez_compressed(
                path.with_suffix(".npz"),
                raw=actions,
                actions=np.stack(applied),
                knots=knots,
                state=[v[0] for v in views],
                front=[v[1] for v in views],
                wrist=[v[2] for v in views],
            )
    finally:
        sim.env.close()
    write(path, data)
    return data
