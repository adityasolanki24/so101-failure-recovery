"""Run the Singapore GR00T deployment on SO-101 MuJoCo observations.

With LeRobot 0.7.0 and its remote extra, connect directly to Zenoh. For a sim
environment without LeRobot, set VOLO_VLA_CLIENT_COMMAND to a JSON argv array
that starts this file with --stdio in the LeRobot environment (e.g. via SSH).
Both paths use LeRobot's official client and send identical pixels and state.
"""
from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
import time
import uuid
import zlib

import numpy as np

STATE = "observation.state"
CAMERAS = ("observation.images.overhead", "observation.images.wrist")
SERVER_CAMERAS = ("observation.images.camera_0", "observation.images.camera_1")
JOINTS = tuple(f"{name}.pos" for name in (
    "shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"
))
SEMANTICS = "so101-degrees-gripper-percent-v1"
IMAGE_SHAPE = (480, 640, 3)
# The actual SO-101 Menagerie actuator ctrlrange, also used by the team's LeRobot rollout.
GRIPPER_MIN, GRIPPER_MAX = -0.17453, 1.74533
GRIPPER_SPAN = GRIPPER_MAX - GRIPPER_MIN


def to_model_units(radians):
    """Convert an observation or label from simulator radians to checkpoint units."""
    q = np.asarray(radians, dtype=np.float32)
    if q.ndim == 0 or q.shape[-1] != 6 or not np.isfinite(q).all():
        raise ValueError("Expected six finite simulator joints per sample")
    model = np.rad2deg(q)
    model[..., 5] = 100 * (q[..., 5] - GRIPPER_MIN) / GRIPPER_SPAN
    return model


def to_sim_units(model):
    model = np.asarray(model, dtype=np.float32)
    if model.ndim == 0 or model.shape[-1] != 6 or not np.isfinite(model).all():
        raise ValueError("Expected six finite model joints per sample")
    radians = np.deg2rad(model)
    radians[..., 5] = GRIPPER_MIN + np.clip(model[..., 5], 0, 100) * GRIPPER_SPAN / 100
    return radians


def _frame(obs, key):
    frame = np.asarray(obs[key])
    if frame.shape != IMAGE_SHAPE or frame.dtype != np.uint8:
        raise ValueError(f"{key} must be HWC uint8 RGB {IMAGE_SHAPE}, got {frame.shape} {frame.dtype}")
    return frame


class _RemotePolicy:
    def __init__(self, endpoint, deployment, expected_artifact):
        from lerobot.inference import FeatureSpec, RemoteInferenceConfig
        from lerobot.remote_inference import RemoteClient

        config = RemoteInferenceConfig(endpoint=endpoint, deployment=deployment, mode="chunk",
                                      semantics=SEMANTICS, chunk_merge="append",
                                      expected_artifact=expected_artifact)
        self.client = RemoteClient.connect(config)
        try:
            joint_spec = dict(shape=(6,), dtype="float32", names=JOINTS, semantics=SEMANTICS)
            features = [FeatureSpec(STATE, **joint_spec)]
            for name, semantics in zip(SERVER_CAMERAS, ("rgb-front-table-v1", "rgb-wrist-v1")):
                features.append(FeatureSpec(name, IMAGE_SHAPE, "uint8", kind="rgb", semantics=semantics))
            self.client.admit(features=tuple(features), action_feature=FeatureSpec("action", **joint_spec),
                              semantics=SEMANTICS, mode="chunk", action_interval=1 / 30)
            self.metadata = {
                "deployment": deployment, "instance": self.client.instance_id,
                "artifact_identity": self.client.artifact_identity,
                "action_hz": 30, "horizon": self.client.capabilities.execution_steps,
                "semantics": SEMANTICS, "gripper_ctrlrange_rad": [GRIPPER_MIN, GRIPPER_MAX],
                "model_cameras": list(SERVER_CAMERAS),
                "client_software": self.client.descriptor.get("software"),
            }
        except BaseException:
            self.client.close()
            raise

    def reset(self, seed=None):
        # The remote protocol resets policy state but does not expose the server RNG.
        self.client.control("reset", self.client.generation + 1)

    def act(self, obs, instruction):
        from lerobot.inference import ChunkRequest, ExecutionMode, ObservationSnapshot
        from lerobot.policies import QueueSnapshot

        state = to_model_units(obs[STATE])
        if state.shape != (6,):
            raise ValueError("Expected one six-joint observation")
        features = {STATE: state, **{dst: _frame(obs, src) for src, dst in zip(CAMERAS, SERVER_CAMERAS)}}
        request_id = uuid.uuid4().hex
        now = time.monotonic()
        generation = self.client.generation
        frame = ObservationSnapshot(features=features, capture_time=now, task=instruction, observation_id=request_id)
        queue = QueueSnapshot(generation=generation, cursor=0, index=0, model_actions=None,
                              canonical_actions=None, provenance=())
        chunk = self.client.infer(ChunkRequest(frame, queue, request_id, generation, ExecutionMode.CHUNK, 0, now))
        return to_sim_units(chunk.canonical_actions.detach().cpu().numpy())

    def close(self):
        self.client.close()


class LearnedPolicyClient:
    """Action source for the real GR00T policy. Inputs and outputs use MuJoCo radians."""
    name = "groot_lerobot_remote"
    needs_images = True

    def __init__(self, endpoint=None, deployment=None, *, expected_artifact=None):
        opts = dict(endpoint=endpoint or os.getenv("VOLO_VLA_ENDPOINT", "tcp/100.114.92.99:7447"),
                    deployment=deployment or os.getenv("VOLO_VLA_DEPLOYMENT", "groot"),
                    expected_artifact=expected_artifact or os.getenv("VOLO_VLA_EXPECTED_ARTIFACT"))
        self._process = self._policy = None
        command = os.getenv("VOLO_VLA_CLIENT_COMMAND")
        if command:
            argv = json.loads(command)
            if not isinstance(argv, list) or not argv or not all(isinstance(arg, str) for arg in argv):
                raise ValueError("VOLO_VLA_CLIENT_COMMAND must be a nonempty JSON string array")
            self._process = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
            try:
                self.metadata = self._exchange({"operation": "open", **opts})
            except BaseException:
                self.close()
                raise
        else:
            self._policy = _RemotePolicy(**opts)
            self.metadata = self._policy.metadata

    def _exchange(self, message):
        process = self._process
        process.stdin.write(json.dumps(message, allow_nan=False).encode() + b"\n")
        process.stdin.flush()
        line = process.stdout.readline()
        if not line:
            raise ConnectionError(f"LeRobot stdio client exited ({process.poll()})")
        response = json.loads(line)
        if "error" in response:
            raise RuntimeError(response["error"])
        return response["result"]

    def reset(self, seed=None):
        if self._policy is not None:
            self._policy.reset(seed)
        else:
            self._exchange({"operation": "reset"})

    def act(self, obs, instruction):
        if self._policy is not None:
            return self._policy.act(obs, instruction)
        frames = [base64.b64encode(zlib.compress(_frame(obs, key).tobytes(), 1)).decode() for key in CAMERAS]
        reply = self._exchange({"operation": "act", "task": instruction, "state": np.asarray(obs[STATE]).tolist(),
                                "frames": frames})
        return np.asarray(reply, dtype=np.float32)

    def close(self):
        if self._policy is not None:
            self._policy.close()
            self._policy = None
        if self._process is not None:
            process, self._process = self._process, None
            try:
                process.stdin.close()  # EOF releases the exclusive Zenoh session.
                process.wait(timeout=10)
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()
                process.stdout.close()


def _serve_stdio():
    policy = None
    try:
        for line in sys.stdin.buffer:
            try:
                message = json.loads(line)
                op = message.pop("operation")
                if op == "open" and policy is None:
                    policy = _RemotePolicy(**message)
                    result = policy.metadata
                elif op == "reset" and policy is not None:
                    result = policy.reset()
                elif op == "act" and policy is not None:
                    obs = {STATE: message["state"]}
                    for key, packed in zip(CAMERAS, message["frames"], strict=True):
                        raw = zlib.decompress(base64.b64decode(packed))
                        obs[key] = np.frombuffer(raw, dtype=np.uint8).reshape(IMAGE_SHAPE)
                    result = policy.act(obs, message["task"]).tolist()
                else:
                    raise ValueError(f"Unexpected operation {op!r}")
                print(json.dumps({"result": result}, allow_nan=False), flush=True)
            except Exception as exc:
                print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}), flush=True)
                break
    finally:
        if policy is not None:
            policy.close()


if __name__ == "__main__" and sys.argv[1:] == ["--stdio"]:
    _serve_stdio()
