"""Instruction-conditioned SO-101 tasks and independent, force-aware simulation scoring."""

import hashlib
from pathlib import Path

import cv2
import numpy as np
from physical_ai.control import end_effector_pose
from physical_ai.perception import back_project

from so101_recovery.volo.pick_gate import LAYOUTS, PickScene

TASKS = ("pick", "place", "push")
COLORS = ("red", "blue")
BOWL = (0.225, -0.095)
HZ = 30
HORIZON = 300


def instruction(task, color):
    return {
        "pick": f"pick up the {color} block and hold it",
        "place": f"put the {color} block in the white bowl and release it",
        "push": f"push the {color} block three centimeters toward the negative y edge of the table",
    }[task]


def geometry(split, index):
    seed = int.from_bytes(
        hashlib.sha256(f"so101-three-task-v1/{split}/{index}".encode()).digest()[:4], "big"
    )
    rng = np.random.default_rng(seed)
    left = [rng.uniform(0.185, 0.219), rng.uniform(0.043, 0.093), rng.uniform(-0.45, 0.45)]
    right = [rng.uniform(0.25, 0.277), rng.uniform(0.032, 0.087), rng.uniform(-0.45, 0.45)]
    if index % 2:
        left, right = right, left
    return {
        "id": seed,
        "seed": seed,
        "split": split,
        "bowl_xy": list(BOWL),
        "blocks_xy_yaw": {"red_block": left, "blue_block": right, "green_block": [0.292, 0.15, 0.0]},
    }


def new_scene(row):
    LAYOUTS[row["id"]] = row
    return PickScene(row["id"], hz=HZ, width=640, height=480)


class TaskScore:
    def __init__(self, sim, task, color, origins=None, *, bowl_xy=BOWL):
        self.sim, self.task, self.name = sim, task, color + "_block"
        self.bowl_xy = bowl_xy
        sim._red = sim.env.model.geom(self.name).id
        self.origins = origins or {n: sim.object_pos(n).tolist() for n in sim.objects}
        self.reason = None
        self.lift = self.max_other = self.push = self.hold = 0.0
        self.since = None
        self.bilateral_lift = False

    def observe(self, t, _red_height, fixed, moving, aperture):
        sim = self.sim
        pos = sim.object_pos(self.name)
        displacement = pos - self.origins[self.name]
        self.lift = max(self.lift, float(displacement[2]))
        self.push = max(self.push, float(-displacement[1]))
        self.max_other = max(
            self.max_other,
            *(
                float(np.linalg.norm(sim.object_pos(n) - self.origins[n]))
                for n in sim.objects
                if n != self.name
            ),
        )
        self.bilateral_lift |= bool(fixed and moving and displacement[2] >= 0.03)
        if self.max_other > 0.025:
            self.reason = "moved another block"
            return
        if self.task == "pick":
            good = fixed and moving and displacement[2] >= 0.03
        elif self.task == "place":
            good = (
                self.bilateral_lift
                and np.linalg.norm(pos[:2] - self.bowl_xy) <= 0.032
                and pos[2] < 0.018
                and not fixed
                and not moving
                and aperture > 0.55
            )
        else:
            good = (
                -displacement[1] >= 0.03
                and abs(displacement[0]) < 0.022
                and self.lift < 0.012
                and self.max_other < 0.025
            )
        if good:
            if self.since is None:
                self.since = t
            self.hold = max(self.hold, t - self.since)
            if t - self.since >= 0.4 - 1e-9:
                self.reason = "goal reached"
        else:
            self.since = None

    def metrics(self):
        return {
            "success": self.reason == "goal reached",
            "reason": self.reason or "timeout",
            "peak_lift_mm": round(self.lift * 1000, 2),
            "push_mm": round(self.push * 1000, 2),
            "other_displacement_mm": round(self.max_other * 1000, 2),
            "hold_s": round(self.hold, 3),
        }


class TaskLesson:
    def __init__(self, sim, task, color, origins):
        self.sim, self.color = sim, color
        self.score = TaskScore(sim, task, color, origins)
        self.actions, self.views = [], {}
        self.started = sim.ticks

    def localize_object(self, name):
        """Locate the named block from overhead RGB-D, or return the fixed calibrated bowl fixture."""
        if name == "bowl":
            return {"top_center_m": [*BOWL, 0.01]}
        if name not in ("target", self.color + " block"):
            raise ValueError("Expected target or bowl")
        v = self.sim.env.camera_observation(640, 480, camera="overhead")
        channels = v["rgb"].astype(np.int16)
        axis = 0 if self.color == "red" else 2
        intensity = channels[:, :, axis]
        mask = intensity > 55
        for i in range(3):
            if i != axis:
                mask &= intensity > 1.55 * channels[:, :, i]
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
        if count < 2:
            raise ValueError("Target occluded")
        iy, ix = np.nonzero(labels == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        xyz = back_project(
            np.stack((ix, iy), 1), v["depth"][iy, ix], v["intrinsics"], v["world_from_camera"]
        )
        xyz = xyz[
            (xyz[:, 0] > 0.12) & (xyz[:, 0] < 0.33) & (np.abs(xyz[:, 1]) < 0.2) & (xyz[:, 2] < 0.14)
        ]
        if len(xyz) < 45:
            raise ValueError("Target occluded")
        top = xyz[xyz[:, 2] >= np.quantile(xyz[:, 2], 0.90) - 0.001]
        return {
            "top_center_m": np.median(top, 0).tolist(),
            "pixels": len(xyz),
            "visible_extent_xy_m": np.ptp(top[:, :2], 0).tolist(),
        }

    def move_to_pose(self, position, gripper_rad, seconds):
        """Move the simulated arm's top-down jaw midpoint, with positions in metres."""
        p = np.asarray(position)
        if (
            p.shape != (3,)
            or not np.all((p >= [0.1, -0.20, 0.005]) & (p <= [0.33, 0.20, 0.20]))
            or not -0.17453 <= gripper_rad <= 1.74533
            or not 0.03 <= seconds <= 2.5
        ):
            raise ValueError("Out of bounds")
        start = self.sim.tool_pos()
        n = round(seconds * HZ)
        for i in range(n):
            if self.score.reason or len(self.actions) >= HORIZON:
                break
            tick = len(self.actions)
            if tick % 20 == 0:
                self.views[tick] = self.sim.observation()
            goal = start + min(1.0, (i + 1) / max(1, int(0.72 * n))) * (p - start)
            action = end_effector_pose(
                self.sim.env, goal, gripper=gripper_rad, tool_z=[0, 0, 1], max_delta=0.06
            )
            self.sim.step(action, self.score)
            self.actions.append(self.sim.env.data.ctrl.copy())
        return {"tool_position_m": self.sim.tool_pos().tolist()}


def replay(row, task, color, snapshot, actions, expected):
    sim = new_scene(row)
    try:
        score = TaskScore(sim, task, color)
        if snapshot:
            sim.restore_state(Path(snapshot))
        for a in actions:
            sim.step(a, score)
            if score.reason:
                break
        if score.metrics() != expected:
            raise ValueError("Teacher verification replay disagrees with rollout")
        return score.metrics()["success"]
    finally:
        sim.env.close()
