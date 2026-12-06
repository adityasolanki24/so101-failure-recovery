"""Collect target-shift demonstration pairs with identical distractors and robot state."""

import argparse
import hashlib
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
from aspire_pick import TeachingSession
from aux_scenes import CONFIG, _sample
from cap_harness import registry, runtime

from so101_recovery.volo.learned_client import CAMERAS, to_model_units
from so101_recovery.volo.pick_gate import GATE, LAYOUTS, PickScene, PickScore


def layout(split, index):
    seed = int.from_bytes(
        hashlib.sha256(f"recoverarm-native-pairs-v1/{split}/{index}".encode()).digest()[:4], "big"
    )
    domain = {"train": 61000, "fresh": 62000}
    return _sample(index, seed, domain[split] + index, split)


def shifted_pair(index):
    original = layout("train", index)
    other = deepcopy(original)
    target = other["blocks_xy_yaw"]["red_block"]
    for dx, dy in [(0, 0.055), (0, -0.055), (0.035, 0.035), (-0.035, -0.035)]:
        xy = np.array(target[:2]) + [dx, dy]
        if not (
            CONFIG["target_x_m"][0] <= xy[0] <= CONFIG["target_x_m"][1]
            and CONFIG["target_y_m"][0] <= xy[1] <= CONFIG["target_y_m"][1]
        ):
            continue
        if any(
            np.linalg.norm(xy - pos[:2]) < CONFIG["cube_clearance_m"]
            for name, pos in other["blocks_xy_yaw"].items()
            if name != "red_block"
        ):
            continue
        if np.linalg.norm(xy - other["bowl_xy"]) < CONFIG["bowl_center_clearance_m"]:
            continue
        target[:2] = xy.tolist()
        other["id"] += 500
        return original, other
    return None


class SparseSession(TeachingSession):
    def __init__(self, scene, initial_z=None):
        self.sim = scene
        self.score = PickScore(float(scene.object_pos("red_block")[2]) if initial_z is None else initial_z)
        self.start = scene.ticks
        self.localizations = []
        self.anchors = {}
        self.actions = []

    def record_step(self, action):
        tick = self.sim.ticks - self.start
        if tick in (0, 33, 72, 104, 130):
            obs = self.sim.observation()
            self.anchors[tick] = (
                to_model_units(obs["observation.state"]),
                self.sim.env.data.qvel[:6].copy(),
                self.sim.env.data.ctrl.copy(),
                *[obs[k].copy() for k in CAMERAS],
            )
        self.sim.step(action, self.score)
        self.actions.append(to_model_units(self.sim.env.data.ctrl))


def demonstrate(row, snapshot=None):
    LAYOUTS[row["id"]] = row
    scene = PickScene(row["id"], hz=30, width=640, height=480)
    try:
        initial_z = float(scene.object_pos("red_block")[2])
        if snapshot is not None:
            scene.restore_state(snapshot)
        s = SparseSession(scene, initial_z)
        program = Path(__file__).with_name("pick_red.cap.py").read_text(encoding="utf-8")
        tools = registry.ToolRegistry(public_extension_allowlist=[])
        for tool in (s.move_to_pose, s.localize_object):
            tools.register(tool, layer="embodiment", capability="so101_sim", public=True)
        result = runtime.ProgramExecutor(tools).execute_program(program)
        if not result.ok:
            raise ValueError(str(result.error))
        if s.score.reason != "lifted_and_held":
            return None
        actions = np.stack(s.actions)
        anchors = {
            tick: (state, qvel, ctrl, cam0, cam1, actions[tick : tick + 40])
            for tick, (state, qvel, ctrl, cam0, cam1) in s.anchors.items()
            if tick + 40 <= len(actions)
        }
        return anchors, {
            "layout": row,
            "gate": s.score.reason,
            "lift_m": s.score.max_lift_m,
            "hold_s": s.score.longest_hold_s,
        }
    finally:
        scene.env.close()
        del LAYOUTS[row["id"]]


def collect(out, count):
    out.mkdir(parents=True, exist_ok=False)
    manifest = []
    rejected = []
    for i in range(count):
        pair = shifted_pair(i)
        if pair is None:
            rejected.append([i, "no feasible shift"])
            continue
        try:
            a, b = map(demonstrate, pair)
        except ValueError as err:
            rejected.append([i, str(err)])
            continue
        if a is None or b is None:
            rejected.append([i, "teacher missed"])
            continue
        for k in range(3):
            np.testing.assert_allclose(a[0][33][k], b[0][33][k], rtol=0, atol=1e-7)
        for side, (rows, verdict) in enumerate((a, b)):
            files = []
            for tick, (state, _, _, cam0, cam1, action) in rows.items():
                name = f"pair{i:03d}-{side}-{tick}.npz"
                np.savez_compressed(out / name, state=state, front=cam0, wrist=cam1, action=action)
                files.append({"tick": tick, "file": name})
            manifest.append({"pair": i, "side": side, **verdict, "windows": files})
        print(f"verified pair {i}", flush=True)
    if not manifest:
        raise RuntimeError("No complete verified pairs")
    (out / "manifest.json").write_text(
        json.dumps({"episodes": manifest, "rejected": rejected, "instruction": GATE["instruction"]}, indent=2)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--candidates", type=int, default=32)
    arguments = parser.parse_args()
    collect(arguments.output, arguments.candidates)
