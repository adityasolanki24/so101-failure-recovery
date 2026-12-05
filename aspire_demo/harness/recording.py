"""Lossless, pre-action observations paired with actual held joint commands."""

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from env.world import CONTROL_FPS, JOINTS, REVISION, write_json


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class TrajectoryRecorder:
    def __init__(self, world, directory, snapshot, code, provenance, split):
        self.directory = Path(directory)
        self.directory.mkdir()
        self.period_steps = world.control_steps
        self.steps = 0
        self.states, self.actions, self.starts, self.ends = [], [], [], []
        self.image_hashes = []
        self.metadata = {
            "schema": "so101.recovery_transitions.v1",
            "fps": CONTROL_FPS,
            "joint_order": JOINTS,
            "state_units": "radians, including gripper",
            "action_semantics": "absolute actuator joint targets in radians, held for one control period",
            "camera_keys": ["observation.images.top", "observation.images.wrist"],
            "image_shape": [world.height, world.width, 3],
            "provenance": provenance,
            "split": split,
            "seed": world.seed,
            "snapshot_fingerprint": world.fingerprint(),
            "asset_revision": REVISION,
            "policy_sha256": hashlib.sha256(code.encode()).hexdigest(),
            "task": json.loads((Path(snapshot) / "metadata.json").read_text())["task"],
            "initial_sim_time_s": float(world.data.time),
            "simulation_only": True,
        }
        for camera in ("top", "wrist"):
            (self.directory / camera).mkdir()

    def before_step(self, world):
        command = world.data.ctrl[world.aids].astype(np.float32)
        if self.steps % self.period_steps:
            if not np.array_equal(command, self.actions[-1]):
                raise ValueError(
                    "Actuator command changed inside a recorded control period"
                )
            return
        self.states.append(world.data.qpos[world.qadr].astype(np.float32))
        self.actions.append(command)
        self.starts.append(float(world.data.time))
        hashes = {}
        for camera in ("top", "wrist"):
            path = self.directory / camera / f"frame_{len(self.starts) - 1:06d}.png"
            Image.fromarray(world.render(camera)).save(path, compress_level=1)
            hashes[path.relative_to(self.directory).as_posix()] = sha256(path)
        self.image_hashes.append(hashes)

    def after_step(self, world):
        self.steps += 1
        if self.steps % self.period_steps == 0:
            self.ends.append(float(world.data.time))

    def save(self, result_path):
        # An interrupted partial period is retained on disk but cannot enter training.
        count = len(self.ends)
        path = self.directory / "transitions.npz"
        np.savez_compressed(
            path,
            state=np.asarray(self.states[:count], dtype=np.float32).reshape(count, 6),
            action=np.asarray(self.actions[:count], dtype=np.float32).reshape(count, 6),
            observation_time_s=np.asarray(self.starts[:count], dtype=np.float64),
            action_end_time_s=np.asarray(self.ends, dtype=np.float64),
        )
        result = json.loads(Path(result_path).read_text())
        self.metadata.update(
            frames=count,
            complete_control_periods=self.steps % self.period_steps == 0,
            physical_success=result["success"],
            result_sha256=sha256(result_path),
            transitions_sha256=sha256(path),
            image_sha256=self.image_hashes[:count],
        )
        write_json(self.directory / "manifest.json", self.metadata)
        return str(self.directory.resolve())
