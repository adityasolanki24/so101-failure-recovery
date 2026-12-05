"""Run learned SO-101 deployments with explicit simulation or hardware coordinates.

Simulator radians remain the default. Hardware mode uses modern degrees/percent
at the client boundary; a reviewed physical calibration map is applied by hardware.py.

With LeRobot 0.7.0 and its remote extra, connect directly to Zenoh. For a sim
environment without LeRobot, set VOLO_VLA_CLIENT_COMMAND to a JSON argv array
that starts this file with --stdio in the LeRobot environment (e.g. via SSH).
Both paths use LeRobot's official client and send identical pixels and state.
"""
from __future__ import annotations

import base64
import hashlib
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
LEGACY_PROFILE = "hqfang-molmoact2-so101-legacy-v1"
MODERN_PROFILE = "menagerie-modern-degrees-v1"
# The simulator's MJCF uses LeRobot's centered zero. The hqfang checkpoint was
# trained on the legacy MolmoAct2 SO-100/101 corpus, and its saved processors
# normalize those native values without a joint-frame step.
# https://huggingface.co/docs/lerobot/main/en/molmoact2#joint-frame-transform-so-100101-zero-shot
_PROFILES = {
    LEGACY_PROFILE: ([1, -1, 1, 1, 1, 1], [0, 90, 90, 0, 0, 0]),
    MODERN_PROFILE: ([1, 1, 1, 1, 1, 1], [0, 0, 0, 0, 0, 0]),
}


def unit_profile_metadata(profile=LEGACY_PROFILE):
    """Return the frame definition and digest for dataset and evaluation manifests."""
    if profile not in _PROFILES:
        raise ValueError(f"Unknown SO-101 unit profile {profile!r}")
    signs, offsets = _PROFILES[profile]
    values = {"unit_profile": profile, "joint_names": list(JOINTS),
              "model_signs": signs, "model_offsets": offsets,
              "gripper_ctrlrange_rad": [GRIPPER_MIN, GRIPPER_MAX]}
    digest = hashlib.sha256(json.dumps(values, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return dict(values, unit_profile_sha256=digest)


def modern_to_model_units(values, *, profile=LEGACY_PROFILE):
    """Map modern LeRobot degrees/percent to checkpoint-native degrees/percent."""
    if profile not in _PROFILES:
        raise ValueError(f"Unknown SO-101 unit profile {profile!r}")
    values = np.asarray(values, dtype=np.float32)
    if values.ndim == 0 or values.shape[-1] != 6 or not np.isfinite(values).all():
        raise ValueError("Expected six finite modern LeRobot joints per sample")
    signs, offsets = _PROFILES[profile]
    return values * np.asarray(signs, np.float32) + np.asarray(offsets, np.float32)


def to_model_units(radians, *, profile=LEGACY_PROFILE):
    """Convert a simulator observation or absolute action label to model-native units."""
    q = np.asarray(radians, dtype=np.float32)
    if q.ndim == 0 or q.shape[-1] != 6 or not np.isfinite(q).all():
        raise ValueError("Expected six finite simulator joints per sample")
    model = np.rad2deg(q)
    model[..., 5] = 100 * (q[..., 5] - GRIPPER_MIN) / GRIPPER_SPAN
    return modern_to_model_units(model, profile=profile)


def to_sim_units(model, *, profile=LEGACY_PROFILE):
    modern = model_to_modern_units(model, profile=profile)
    radians = np.deg2rad(modern)
    radians[..., 5] = GRIPPER_MIN + np.clip(modern[..., 5], 0, 100) * GRIPPER_SPAN / 100
    return radians


def model_to_modern_units(model, *, profile=LEGACY_PROFILE):
    """Decode degrees/percent without hiding an invalid physical gripper target."""
    if profile not in _PROFILES:
        raise ValueError(f"Unknown SO-101 unit profile {profile!r}")
    model = np.asarray(model, dtype=np.float32)
    if model.ndim == 0 or model.shape[-1] != 6 or not np.isfinite(model).all():
        raise ValueError("Expected six finite model joints per sample")
    signs, offsets = _PROFILES[profile]
    modern = (model - np.asarray(offsets, np.float32)) * np.asarray(signs, np.float32)
    return modern


def _frame(obs, key):
    frame = np.asarray(obs[key])
    if frame.shape != IMAGE_SHAPE or frame.dtype != np.uint8:
        raise ValueError(f"{key} must be HWC uint8 RGB {IMAGE_SHAPE}, got {frame.shape} {frame.dtype}")
    return frame


class _RemotePolicy:
    def __init__(self, endpoint, deployment, expected_artifact, unit_profile, action_timeout_s=5.0,
                 state_names=None, state_semantics=None, coordinate_space="simulation"):
        if coordinate_space not in {"simulation", "hardware"}:
            raise ValueError("coordinate_space must be simulation or hardware")
        from lerobot.inference import FeatureSpec, RemoteInferenceConfig
        from lerobot.remote_inference import RemoteClient

        self.profile = unit_profile
        self.coordinate_space = coordinate_space
        self.state_names = tuple(state_names or JOINTS)
        self.last_model_state = None
        profile_info = unit_profile_metadata(unit_profile)
        config = RemoteInferenceConfig(endpoint=endpoint, deployment=deployment, mode="chunk",
                                      semantics=SEMANTICS, chunk_merge="append",
                                      expected_artifact=expected_artifact, action_timeout_s=action_timeout_s)
        self.client = RemoteClient.connect(config)
        try:
            joint_spec = dict(shape=(6,), dtype="float32", names=JOINTS, semantics=SEMANTICS)
            features = [FeatureSpec(STATE, shape=(len(self.state_names),), dtype="float32", names=self.state_names,
                                    semantics=state_semantics or SEMANTICS)]
            for name, semantics in zip(SERVER_CAMERAS, ("rgb-front-table-v1", "rgb-wrist-v1")):
                features.append(FeatureSpec(name, IMAGE_SHAPE, "uint8", kind="rgb", semantics=semantics))
            self.client.admit(features=tuple(features), action_feature=FeatureSpec("action", **joint_spec),
                              semantics=SEMANTICS, mode="chunk", action_interval=1 / 30)
            self.metadata = {
                "deployment": deployment, "instance": self.client.instance_id,
                "artifact_identity": self.client.artifact_identity,
                "action_hz": 30, "horizon": self.client.capabilities.execution_steps,
                "semantics": SEMANTICS, **profile_info,
                "model_cameras": list(SERVER_CAMERAS),
                "client_software": self.client.descriptor.get("software"),
            }
            # Existing simulation runs compare the entire saved policy manifest on resume.
            if coordinate_space == "hardware":
                self.metadata["coordinate_space"] = coordinate_space
        except BaseException:
            self.client.close()
            raise

    def reset(self, seed=None):
        # The remote protocol resets policy state but does not expose the server RNG.
        self.client.control("reset", self.client.generation + 1)

    def act(self, obs, instruction, *, model_state=None):
        from lerobot.inference import ChunkRequest, ExecutionMode, ObservationSnapshot
        from lerobot.policies import QueueSnapshot

        encode = modern_to_model_units if self.coordinate_space == "hardware" else to_model_units
        state = (encode(obs[STATE], profile=self.profile) if model_state is None
                 else np.asarray(model_state, dtype=np.float32))
        if state.shape != (len(self.state_names),) or not np.isfinite(state).all():
            raise ValueError("Observation state differs from the admitted wire contract")
        features = {STATE: state, **{dst: _frame(obs, src) for src, dst in zip(CAMERAS, SERVER_CAMERAS)}}
        request_id = uuid.uuid4().hex
        now = time.monotonic()
        generation = self.client.generation
        frame = ObservationSnapshot(features=features, capture_time=now, task=instruction, observation_id=request_id)
        queue = QueueSnapshot(generation=generation, cursor=0, index=0, model_actions=None,
                              canonical_actions=None, provenance=())
        chunk = self.client.infer(ChunkRequest(frame, queue, request_id, generation, ExecutionMode.CHUNK, 0, now))
        self.last_model_state = frame.features[STATE].copy()
        decode = model_to_modern_units if self.coordinate_space == "hardware" else to_sim_units
        return decode(chunk.canonical_actions.detach().cpu().numpy(), profile=self.profile)

    def close(self):
        self.client.close()


class LearnedPolicyClient:
    """GR00T source: simulator radians by default; explicit hardware mode uses degrees/percent."""
    name = "groot_lerobot_remote"
    needs_images = True

    def __init__(self, endpoint=None, deployment=None, *, expected_artifact=None, unit_profile=None,
                 action_timeout_s=5.0, state_names=None, state_semantics=None, coordinate_space="simulation"):
        if coordinate_space not in {"simulation", "hardware"}:
            raise ValueError("coordinate_space must be simulation or hardware")
        deployment = deployment or os.getenv("VOLO_VLA_DEPLOYMENT", "groot")
        unit_profile = unit_profile or os.getenv("VOLO_VLA_UNIT_PROFILE")
        if unit_profile is None:
            if deployment not in {"groot", "groot-candidate"}:
                raise ValueError(f"Set a checkpoint-specific unit profile for deployment {deployment!r}")
            unit_profile = LEGACY_PROFILE
        profile_info = unit_profile_metadata(unit_profile)
        opts = dict(endpoint=endpoint or os.getenv("VOLO_VLA_ENDPOINT", "tcp/100.114.92.99:7447"),
                    deployment=deployment, unit_profile=unit_profile,
                    expected_artifact=expected_artifact or os.getenv("VOLO_VLA_EXPECTED_ARTIFACT"))
        if action_timeout_s != 5.0:
            opts["action_timeout_s"] = action_timeout_s
        if coordinate_space != "simulation":
            opts["coordinate_space"] = coordinate_space
        if state_names is not None:
            opts.update(state_names=list(state_names), state_semantics=state_semantics)
        self.last_model_state = None
        self._process = self._policy = None
        command = os.getenv("VOLO_VLA_CLIENT_COMMAND")
        if command:
            argv = json.loads(command)
            if not isinstance(argv, list) or not argv or not all(isinstance(arg, str) for arg in argv):
                raise ValueError("VOLO_VLA_CLIENT_COMMAND must be a nonempty JSON string array")
            self._process = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
            try:
                self.metadata = self._exchange({"operation": "open", **opts})
                if self.metadata.get("unit_profile_sha256") != profile_info["unit_profile_sha256"]:
                    raise ValueError("The stdio worker's calibration profile differs from the local client")
                if coordinate_space == "hardware" and self.metadata.get("coordinate_space") != "hardware":
                    raise ValueError("The stdio worker does not support physical degrees/percent")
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

    def act(self, obs, instruction, *, model_state=None):
        self.last_model_state = None
        if self._policy is not None:
            result = self._policy.act(obs, instruction, model_state=model_state)
            self.last_model_state = self._policy.last_model_state.copy()
            return result
        frames = [base64.b64encode(zlib.compress(_frame(obs, key).tobytes(), 1)).decode() for key in CAMERAS]
        request = {"operation": "act", "task": instruction, "state": np.asarray(obs[STATE]).tolist(), "frames": frames}
        if model_state is not None:
            request["model_state"] = np.asarray(model_state, dtype=np.float32).tolist()
        reply = self._exchange(request)
        if model_state is not None:
            returned_state = np.asarray(reply["model_state"], dtype=np.float32)
            if not np.array_equal(returned_state, model_state):
                raise RuntimeError("Returned policy-input trace differs from the submitted model state")
            self.last_model_state = returned_state
            reply = reply["actions"]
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
                    model_state = message.get("model_state")
                    result = policy.act(obs, message["task"], model_state=model_state).tolist()
                    if model_state is not None:
                        result = {"actions": result, "model_state": policy.last_model_state.tolist()}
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
