"""Physical VLA control through the separately installed so101_interface package.

Only the control thread touches the robot. The inference worker receives copied
observations and can never write to the bus. All motor writes remain guarded by
SO101Robot; neither this module nor a model can arm a session automatically.
"""

from __future__ import annotations

import hashlib
import json
import math
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .learned_client import CAMERAS, IMAGE_SHAPE, JOINTS, STATE, unit_profile_metadata


def vector(values):
    data = np.asarray(values)
    if (
        data.dtype.kind not in "fiu"
        or data.shape != (6,)
        or not np.isfinite(data).all()
    ):
        raise ValueError(
            "Expected six finite absolute joint positions (degrees, gripper percent)"
        )
    return data.astype(np.float64)


@dataclass(frozen=True)
class HardwareMapping:
    """Reviewed physical calibration -> modern policy frame; checkpoint transforms follow it."""

    values: dict

    @classmethod
    def load(cls, path):
        values = json.loads(Path(path).read_text(encoding="utf-8"))
        if (
            values.get("schema") != "so101.hardware-policy.v1"
            or values.get("validated") is not True
        ):
            raise ValueError("A validated so101.hardware-policy.v1 mapping is required")
        if values.get("joint_names") != list(JOINTS):
            raise ValueError("Mapping must name all six joints in canonical order")
        signs = vector(values["physical_to_policy_signs"])
        vector(values["physical_to_policy_offsets"])
        if not np.isin(signs, [-1, 1]).all():
            raise ValueError("Mapping signs must be -1 or +1")
        for key in ("robot_id", "calibration_sha256", "artifact_identity"):
            if not isinstance(values.get(key), str) or not values[key].strip():
                raise ValueError(f"Mapping requires {key}")
        unit_profile_metadata(values["unit_profile"])
        cameras = values.get("cameras", {})
        if (
            set(cameras) != {"overhead", "wrist"}
            or any(not isinstance(v, str) or not v for v in cameras.values())
            or len(set(cameras.values())) != 2
        ):
            raise ValueError("Map distinct physical camera names to overhead and wrist")
        return cls(values)

    @property
    def cameras(self):
        return self.values["cameras"]

    def encode(self, observation):
        state = vector(observation[STATE])
        mapped = (
            state * self.values["physical_to_policy_signs"]
            + self.values["physical_to_policy_offsets"]
        )
        if not 0 <= mapped[5] <= 100:
            raise ValueError("Mapped observation gripper is outside [0,100] percent")
        return {**observation, STATE: mapped.astype(np.float32)}

    def decode(self, chunk):
        data = np.asarray(chunk)
        if (
            data.dtype.kind not in "fiu"
            or data.ndim != 2
            or data.shape[1] != 6
            or not 1 <= len(data) <= 256
            or not np.isfinite(data).all()
        ):
            raise ValueError(
                "Policy must return a finite (1..256,6) absolute action chunk"
            )
        if not ((data[:, 5] >= 0) & (data[:, 5] <= 100)).all():
            raise ValueError("Policy gripper target is outside [0,100] percent")
        return (data - self.values["physical_to_policy_offsets"]) * self.values[
            "physical_to_policy_signs"
        ]

    def validate_robot(self, arm):
        report = arm.readiness()
        if (
            report["robot_id"] != self.values["robot_id"]
            or report["calibration_sha256"] != self.values["calibration_sha256"]
        ):
            raise ValueError(
                "Policy mapping belongs to a different robot/calibration file"
            )
        if not report["inside_limits"]:
            raise ValueError("Current pose is outside configured safety margins")
        if set(self.cameras.values()) - set(arm.config.cameras):
            raise ValueError(
                "Configure both mapped physical cameras in the hardware configuration"
            )
        return report

    def validate_source(self, source, hz):
        meta = source.metadata
        profile = unit_profile_metadata(self.values["unit_profile"])
        if (
            meta.get("artifact_identity") != self.values["artifact_identity"]
            or meta.get("unit_profile_sha256") != profile["unit_profile_sha256"]
            or meta.get("coordinate_space") != "hardware"
            or meta.get("action_hz") != hz
        ):
            raise ValueError(
                "Policy artifact, units or action rate differ from the hardware mapping/config"
            )


class SO101Arm:
    """Thin adapter; connection is read-only and send_action retains every interface guard."""

    def __init__(self, config, *, cameras=None, robot=None):
        if robot is None:
            from so101_interface import SO101Robot

            robot = SO101Robot(config)
        self.robot, self.config = robot, config
        self.cameras = cameras or {"overhead": "overhead", "wrist": "wrist"}
        self.hz = config.control_hz
        self.last_cmd = None

    def connect(self):
        self.robot.connect()
        return self

    def readiness(self):
        calibration = self.robot.check_calibration()
        positions = self.robot.get_joint_positions()
        limits = self.robot.joint_limits
        return {
            "robot_id": self.config.robot_id,
            "calibration_sha256": hashlib.sha256(
                Path(calibration["file"]).read_bytes()
            ).hexdigest(),
            "positions": positions,
            "joint_limits": limits,
            "inside_limits": all(
                limits[k][0] <= positions[k] <= limits[k][1] for k in JOINTS
            ),
            "configured_cameras": list(self.config.cameras),
            "motion_enabled": self.robot.motion_enabled,
        }

    def observation(self, images=True):
        raw = (
            self.robot.get_observation() if images else self.robot.get_joint_positions()
        )
        out = {STATE: vector([raw[k] for k in JOINTS]).astype(np.float32)}
        if images:
            for role, key in zip(("overhead", "wrist"), CAMERAS, strict=True):
                frame = np.asarray(raw[self.cameras[role]])
                if frame.shape != IMAGE_SHAPE or frame.dtype != np.uint8:
                    raise ValueError(
                        f"Physical {role} camera must be uint8 RGB {IMAGE_SHAPE}"
                    )
                out[key] = frame.copy()
        return out

    def validate_actions(self, actions):
        for row in actions:
            row = vector(row)
            for key, value in zip(JOINTS, row, strict=True):
                low, high = self.robot.joint_limits[key]
                if not low <= value <= high:
                    raise ValueError(
                        f"Policy target {key}={value} outside hardware limits [{low},{high}]"
                    )

    def step(self, action, *, timestamp):
        try:
            values = vector(action)
            self.validate_actions([values])
            sent = self.robot.send_action(
                dict(zip(JOINTS, values.tolist(), strict=True)), timestamp=timestamp
            )
            self.last_cmd = vector([sent[k] for k in JOINTS])
            return self.last_cmd.copy()
        except BaseException:
            self.stop("Physical policy action rejected")
            raise

    def stop(self, reason):
        self.robot.stop(reason)

    def close(self):
        self.robot.disconnect()


class InferenceWorker:
    """One outstanding request. A hung policy never owns robot I/O or blocks stop()."""

    def __init__(self, source, mapping, instruction):
        self.source, self.mapping, self.instruction = source, mapping, instruction
        self.requests, self.results = queue.Queue(maxsize=1), queue.Queue(maxsize=1)
        self.stopping = threading.Event()
        self.thread = threading.Thread(
            target=self._run, daemon=True, name="so101-vla-inference"
        )
        self.thread.start()

    def _run(self):
        try:
            while not self.stopping.is_set():
                try:
                    captured, observation = self.requests.get(timeout=0.1)
                except queue.Empty:
                    continue
                if self.stopping.is_set():
                    break
                try:
                    chunk = self.mapping.decode(
                        self.source.act(
                            self.mapping.encode(observation), self.instruction
                        )
                    )
                    result = (captured, chunk, None)
                except Exception as error:
                    result = (captured, None, error)
                if not self.stopping.is_set():
                    self.results.put_nowait(result)
        finally:
            self.source.close()

    def close(self):
        self.stopping.set()
        self.thread.join(timeout=1)


def preflight(arm, source, mapping, instruction, max_age_s):
    """Read-only warmup; reject incompatible/slow policies before any arming prompt."""
    report = mapping.validate_robot(arm)
    mapping.validate_source(source, arm.hz)
    started = time.monotonic()
    observation = arm.observation()
    chunk = mapping.decode(source.act(mapping.encode(observation), instruction))
    elapsed = time.monotonic() - started
    arm.validate_actions(chunk)
    if elapsed >= max_age_s:
        raise TimeoutError(
            f"Read-only inference took {elapsed:.3f}s, exceeding {max_age_s:.3f}s action freshness"
        )
    source.reset()  # Discard warmup state before the operator's confirmation pause.
    return {**report, "warmup_seconds": elapsed, "warmup_actions": len(chunk)}


def run_policy(
    arm,
    source,
    mapping,
    instruction,
    *,
    duration_s=30,
    max_age_s=0.5,
    emit=lambda event: None,
    should_stop=lambda: False,
):
    """Run an already armed session; always stop before waiting for policy cleanup.

    Waiting sends only the last SENT target as an explicit hold, never a stale
    model target. Inference and buffered chunks have bounded age. Model timestamps
    retain observation acquisition time; they are never refreshed on dequeue.
    """
    worker = None
    try:
        if (
            not math.isfinite(duration_s)
            or not 0 < duration_s <= 300
            or not math.isfinite(max_age_s)
            or not 0 < max_age_s <= arm.config.command_timeout_s
        ):
            raise ValueError(
                "Use duration in (0,300] and action freshness within the interface timeout"
            )
        if not arm.robot.motion_enabled:
            raise RuntimeError(
                "Operator must arm the interface before starting the VLA loop"
            )
        mapping.validate_source(source, arm.hz)
        positions = arm.robot.get_joint_positions()
        held = vector([positions[k] for k in JOINTS])
        worker = InferenceWorker(source, mapping, instruction)
        started = time.monotonic()
        pending, actions, captured = None, deque(), None
        counts = {"model_commands": 0, "hold_commands": 0, "chunks": 0}
        termination = "duration_limit"
        while time.monotonic() - started < duration_s:
            tick = time.monotonic()
            if should_stop():
                termination = "operator_stop"
                break
            if not arm.robot.motion_enabled:
                raise RuntimeError(
                    f"Hardware stopped: {arm.robot.stop_reason}; {arm.robot.stop_error}"
                )
            try:
                stamp, chunk, error = worker.results.get_nowait()
            except queue.Empty:
                pass
            else:
                pending = None
                if error is not None:
                    raise error
                if tick - stamp >= max_age_s:
                    raise TimeoutError("Stale inference result; no model action sent")
                # Reject the whole chunk before its first write.
                arm.validate_actions(chunk)
                captured, actions = stamp, deque(chunk)
                counts["chunks"] += 1
                emit(
                    {
                        "kind": "policy_chunk",
                        "captured_monotonic": stamp,
                        "actions": chunk.tolist(),
                    }
                )
            if pending is not None and tick - pending >= max_age_s:
                raise TimeoutError("Policy inference exceeded action freshness limit")
            if actions and tick - captured >= max_age_s:
                emit({"kind": "discard_expired_tail", "count": len(actions)})
                actions.clear()
            if not actions and pending is None:
                pending = time.monotonic()  # Stamp before acquiring joints/cameras.
                observation = arm.observation()
                emit(
                    {
                        "kind": "policy_request",
                        "captured_monotonic": pending,
                        "state_physical": observation[STATE].tolist(),
                    }
                )
                worker.requests.put_nowait((pending, observation))
            if actions:
                requested, stamp, kind = actions.popleft(), captured, "model"
            else:
                requested, stamp, kind = held, time.monotonic(), "hold"
            held = arm.step(requested, timestamp=stamp)
            counts[f"{kind}_commands"] += 1
            emit(
                {
                    "kind": kind,
                    "observation_monotonic": stamp,
                    "requested": requested.tolist(),
                    "sent": held.tolist(),
                }
            )
            time.sleep(max(0, 1 / arm.hz - (time.monotonic() - tick)))
        return {
            **counts,
            "duration_s": time.monotonic() - started,
            "termination": termination,
            "task_success": None,
        }
    finally:
        try:
            arm.stop("VLA controller exited")
        finally:
            if worker is not None:
                worker.close()
            else:
                source.close()
