"""Physical control contracts with fake I/O only. No serial device or cloud is opened."""

import hashlib
import json
import sys
import threading
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from so101_recovery.volo.hardware import (
    HardwareMapping,
    SO101Arm,
    preflight,
    run_policy,
)
from so101_recovery.volo.learned_client import (
    CAMERAS,
    IMAGE_SHAPE,
    JOINTS,
    LEGACY_PROFILE,
    STATE,
    _RemotePolicy,
    modern_to_model_units,
    unit_profile_metadata,
)


class FakeInterface:
    def __init__(self, tmp_path):
        self.config = SimpleNamespace(
            control_hz=30,
            command_timeout_s=0.5,
            robot_id="offline",
            cameras={"front": {}, "hand": {}},
            action_log=str(tmp_path / "actions.jsonl"),
        )
        self.calibration = tmp_path / "calibration.json"
        self.calibration.write_text("offline calibration fixture")
        self.joint_limits = {k: (-100, 100) for k in JOINTS}
        self.joint_limits[JOINTS[5]] = (1, 99)
        self.positions = dict(zip(JOINTS, [1, 2, 3, 4, 5, 50], strict=True))
        self.motion_enabled = False
        self.stop_reason = self.stop_error = None
        self.sent = []
        self.stopped = threading.Event()

    def connect(self):
        return self

    def check_calibration(self):
        return {"file": str(self.calibration)}

    def get_joint_positions(self):
        return self.positions.copy()

    def get_observation(self):
        return {
            **self.positions,
            "front": np.full(IMAGE_SHAPE, 7, np.uint8),
            "hand": np.full(IMAGE_SHAPE, 23, np.uint8),
        }

    def send_action(self, action, timestamp=None):
        assert self.motion_enabled
        assert time.monotonic() - timestamp <= self.config.command_timeout_s
        # A requested target and a limited setpoint deliberately differ.
        self.positions = {
            k: self.positions[k]
            + float(np.clip(action[k] - self.positions[k], -0.05, 0.05))
            for k in JOINTS
        }
        self.sent.append((dict(action), self.positions.copy(), timestamp))
        return self.positions.copy()

    def stop(self, reason="test"):
        self.motion_enabled = False
        self.stop_reason = reason
        self.stopped.set()

    def disconnect(self):
        self.stop("disconnect")


@pytest.fixture
def setup(tmp_path):
    robot = FakeInterface(tmp_path)
    values = {
        "schema": "so101.hardware-policy.v1",
        "validated": True,
        "robot_id": "offline",
        "calibration_sha256": hashlib.sha256(
            robot.calibration.read_bytes()
        ).hexdigest(),
        "artifact_identity": "fixture-artifact",
        "unit_profile": LEGACY_PROFILE,
        "joint_names": list(JOINTS),
        "physical_to_policy_signs": [1, -1, 1, 1, 1, 1],
        "physical_to_policy_offsets": [0, 10, 0, 0, 0, 0],
        "cameras": {"overhead": "front", "wrist": "hand"},
    }
    path = tmp_path / "mapping.json"
    path.write_text(json.dumps(values))
    mapping = HardwareMapping.load(path)
    arm = SO101Arm(robot.config, cameras=mapping.cameras, robot=robot).connect()
    return arm, mapping, path


class FakePolicy:
    def __init__(self, chunk=None, delay=0):
        self.chunk = chunk
        self.delay = delay
        self.closed = threading.Event()
        self.metadata = {
            "artifact_identity": "fixture-artifact",
            "coordinate_space": "hardware",
            "action_hz": 30,
            **unit_profile_metadata(LEGACY_PROFILE),
        }
        self.reset_calls = 0

    def act(self, obs, instruction):
        time.sleep(self.delay)
        return np.asarray([obs[STATE]]) if self.chunk is None else self.chunk

    def reset(self):
        self.reset_calls += 1

    def close(self):
        self.closed.set()


def test_mapping_preserves_physical_state_camera_roles_and_inverse(setup):
    arm, mapping, _ = setup
    obs = arm.observation()
    np.testing.assert_array_equal(obs[STATE], [1, 2, 3, 4, 5, 50])
    assert obs[CAMERAS[0]][0, 0, 0] == 7
    assert obs[CAMERAS[1]][0, 0, 0] == 23
    mapped = mapping.encode(obs)
    np.testing.assert_array_equal(mapped[STATE], [1, 8, 3, 4, 5, 50])
    np.testing.assert_array_equal(mapping.decode([mapped[STATE]])[0], obs[STATE])
    assert not arm.robot.sent and not arm.robot.motion_enabled


@pytest.mark.parametrize(
    "change",
    [
        {"validated": False},
        {"joint_names": list(reversed(JOINTS))},
        {"physical_to_policy_signs": [1, 1, 1, 1, 1, 0]},
        {"cameras": {"overhead": "front", "wrist": "front"}},
    ],
)
def test_unreviewed_or_ambiguous_mapping_rejected(setup, change):
    _, mapping, path = setup
    path.write_text(json.dumps({**mapping.values, **change}))
    with pytest.raises(ValueError):
        HardwareMapping.load(path)


def test_robot_and_checkpoint_binding_fail_closed(setup):
    arm, mapping, _ = setup
    source = FakePolicy()
    preflight(arm, source, mapping, "pick", 0.5)
    assert source.reset_calls == 1 and not arm.robot.sent
    source.metadata["coordinate_space"] = "simulation"
    with pytest.raises(ValueError, match="units"):
        preflight(arm, source, mapping, "pick", 0.5)
    arm.robot.calibration.write_text("different calibration")
    with pytest.raises(ValueError, match="calibration"):
        mapping.validate_robot(arm)


def test_slow_read_only_warmup_does_not_arm(setup):
    arm, mapping, _ = setup
    with pytest.raises(TimeoutError, match="Read-only inference"):
        preflight(arm, FakePolicy(delay=0.02), mapping, "pick", 0.01)
    assert not arm.robot.sent and not arm.robot.motion_enabled


def test_requested_and_sent_targets_remain_distinct_during_async_holds(setup):
    arm, mapping, _ = setup
    source = FakePolicy(chunk=np.array([[20, 8, 3, 4, 5, 50]]), delay=0.04)
    events = []
    arm.robot.motion_enabled = True
    result = run_policy(
        arm, source, mapping, "pick", duration_s=0.2, emit=events.append
    )
    assert result["chunks"] >= 1 and result["model_commands"] >= 1
    assert result["hold_commands"] >= 2
    model = next(event for event in events if event["kind"] == "model")
    assert model["requested"][0] == 20 and model["sent"][0] < 2
    for previous, current in zip(events, events[1:]):
        if previous["kind"] == "model" and current["kind"] == "hold":
            assert current["requested"] == previous["sent"]
    assert arm.robot.stopped.is_set() and source.closed.is_set()
    assert result["task_success"] is None


@pytest.mark.parametrize(
    "chunk",
    [
        [[1, 8, 3, 4, 5, 120]],
        [[1, 8, 3, 4, 5, float("nan")]],
        [[1, 8, 3, 4, 5, 50], [999, 8, 3, 4, 5, 50]],
        [[1, 2]],
        [],
        [[True] * 6],
    ],
)
def test_bad_chunk_stops_before_any_model_command(setup, chunk):
    arm, mapping, _ = setup
    source = FakePolicy(chunk=np.asarray(chunk))
    arm.robot.motion_enabled = True
    events = []
    with pytest.raises(ValueError):
        run_policy(arm, source, mapping, "pick", duration_s=0.15, emit=events.append)
    assert not any(e["kind"] == "model" for e in events)
    assert arm.robot.stopped.is_set() and source.closed.is_set()


def test_stale_or_hung_inference_stops_without_retiming_policy(setup):
    arm, mapping, _ = setup
    source = FakePolicy(delay=0.13)
    arm.robot.motion_enabled = True
    events = []
    with pytest.raises(TimeoutError):
        run_policy(
            arm,
            source,
            mapping,
            "pick",
            duration_s=0.3,
            max_age_s=0.06,
            emit=events.append,
        )
    assert not any(e["kind"] == "model" for e in events)
    assert arm.robot.stopped.is_set()


def test_log_failure_and_keyboard_stop_close_motion(setup):
    arm, mapping, _ = setup
    arm.robot.motion_enabled = True

    def disk_full(_):
        raise OSError("fixture disk full")

    with pytest.raises(OSError):
        run_policy(arm, FakePolicy(), mapping, "pick", emit=disk_full)
    assert arm.robot.stopped.is_set()
    arm.robot.motion_enabled = True
    result = run_policy(arm, FakePolicy(), mapping, "pick", should_stop=lambda: True)
    assert result["model_commands"] == 0 and not arm.robot.motion_enabled
    assert result["termination"] == "operator_stop"


def test_simulation_policy_manifest_still_matches_recorded_run(monkeypatch):
    evidence = Path(__file__).resolve().parents[1] / "docs/evidence/groot-v3-expert-frame-errors.json"
    saved = json.loads(evidence.read_bytes())["policy"]
    client = Mock(
        instance_id=saved["instance"], artifact_identity=saved["artifact_identity"],
        capabilities=SimpleNamespace(execution_steps=saved["horizon"]),
        descriptor={"software": saved["client_software"]},
    )
    monkeypatch.setitem(sys.modules, "lerobot.inference", SimpleNamespace(
        FeatureSpec=Mock(), RemoteInferenceConfig=Mock(),
    ))
    monkeypatch.setitem(sys.modules, "lerobot.remote_inference", SimpleNamespace(
        RemoteClient=SimpleNamespace(connect=Mock(return_value=client)),
    ))
    args = ("offline", saved["deployment"], saved["artifact_identity"], saved["unit_profile"])
    assert _RemotePolicy(*args).metadata == saved
    assert _RemotePolicy(*args, coordinate_space="hardware").metadata == {
        **saved, "coordinate_space": "hardware",
    }


def test_native_policy_wire_encodes_degrees_and_never_clips_gripper(monkeypatch):
    inference = ModuleType("lerobot.inference")
    inference.ObservationSnapshot = lambda **kw: SimpleNamespace(**kw)
    inference.ChunkRequest = lambda *args: SimpleNamespace(observation=args[0])
    inference.ExecutionMode = SimpleNamespace(CHUNK="chunk")
    policies = ModuleType("lerobot.policies")
    policies.QueueSnapshot = lambda **kw: SimpleNamespace(**kw)
    monkeypatch.setitem(sys.modules, "lerobot.inference", inference)
    monkeypatch.setitem(sys.modules, "lerobot.policies", policies)
    source = _RemotePolicy.__new__(_RemotePolicy)
    source.coordinate_space, source.profile, source.state_names = (
        "hardware",
        LEGACY_PROFILE,
        JOINTS,
    )
    state = np.array([1, 2, 3, 4, 5, 50], np.float32)
    wire = modern_to_model_units(state)

    class Tensor:
        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return np.array([[*wire[:5], 120]])

    def infer(request):
        np.testing.assert_array_equal(request.observation.features[STATE], wire)
        assert request.observation.features["observation.images.camera_0"][0, 0, 0] == 7
        return SimpleNamespace(canonical_actions=Tensor())

    source.client = SimpleNamespace(generation=1, infer=infer)
    obs = {
        STATE: state,
        CAMERAS[0]: np.full(IMAGE_SHAPE, 7, np.uint8),
        CAMERAS[1]: np.zeros(IMAGE_SHAPE, np.uint8),
    }
    action = source.act(obs, "pick")
    np.testing.assert_array_equal(action[0, :5], state[:5])
    assert (
        action[0, 5] == 120
    )  # Rejected at the hardware boundary; never silently clipped.


def test_actual_interface_guards_are_used_with_fake_serial_bus(tmp_path):
    interface = pytest.importorskip("so101_interface")
    names = tuple(k.removesuffix(".pos") for k in JOINTS)

    class Bus:
        is_connected = False
        is_calibrated = True
        default_timeout = 0.05

        def __init__(self):
            self.motors = {
                name: SimpleNamespace(id=i) for i, name in enumerate(names, 1)
            }
            self.raw = {name: 2000 for name in names}
            self.torque = {name: 0 for name in names}
            self._connected_bus = self
            self.writes = []

        def _normalize(self, values):
            return {
                i: (v - 1000) / 20 if i == 6 else (v - 2000) * 360 / 4095
                for i, v in values.items()
            }

        def _unnormalize(self, values):
            return {
                i: round(v * 20 + 1000 if i == 6 else v * 4095 / 360 + 2000)
                for i, v in values.items()
            }

        def connect(self):
            self.is_connected = True

        def disconnect(self, **kw):
            self.is_connected = False

        def read_calibration(self):
            return self.calibration

        def set_timeout(self, value):
            pass

        def enable_torque(self, **kw):
            self.torque = {name: 1 for name in names}

        def disable_torque(self, **kw):
            self.torque = {name: 0 for name in names}

        def sync_read(self, register, **kw):
            if register == "Present_Position":
                return dict(self.raw)
            if register == "Torque_Enable":
                return dict(self.torque)
            if register == "Operating_Mode":
                return {name: 0 for name in names}
            raise AssertionError(register)

        def sync_write(self, register, values, **kw):
            assert register == "Goal_Position"
            self.raw.update(values)
            self.writes.append(dict(values))

    from lerobot.motors import MotorCalibration

    class Camera:
        is_connected = False

        def connect(self):
            self.is_connected = True

        def disconnect(self):
            self.is_connected = False

        def read_latest(self, **kw):
            return np.zeros(IMAGE_SHAPE, np.uint8)

    bus = Bus()
    bus.calibration = {
        n: MotorCalibration(i, 0, 0, 1000, 3000) for i, n in enumerate(names, 1)
    }
    config = interface.InterfaceConfig(
        port=f"offline-vla-{tmp_path.name}",
        action_log=str(tmp_path / "actions.jsonl"),
        cameras={"front": {}, "hand": {}},
    )
    calibration_path = tmp_path / "cal.json"
    calibration_path.write_text("offline fake calibration")
    backend = SimpleNamespace(
        bus=bus,
        calibration=bus.calibration,
        cameras={"front": Camera(), "hand": Camera()},
        calibration_fpath=calibration_path,
    )
    robot = interface.SO101Robot(config, _backend=backend)
    arm = SO101Arm(config, cameras={"overhead": "front", "wrist": "hand"}, robot=robot)
    try:
        arm.connect()
        positions = robot.get_joint_positions()
        with pytest.raises(interface.SafetyError, match="locked"):
            arm.step(list(positions.values()), timestamp=time.monotonic())
        assert not bus.writes and not robot.motion_enabled
        # Reconnect after the intentional stop latch; all I/O remains the fake bus.
        arm.close()
        arm.connect()
        robot.arm("MOVE arm1")
        time.sleep(1 / 30)
        requested = np.array(list(positions.values()))
        requested[0] += 5
        sent = arm.step(requested, timestamp=time.monotonic())
        assert positions[JOINTS[0]] < sent[0] < requested[0]
        rows = [
            json.loads(line)
            for line in Path(config.action_log).read_text().splitlines()
        ]
        action = next(
            r for r in rows if r["kind"] == "action" and r["status"] == "sent"
        )
        assert action["requested"][JOINTS[0]] == requested[0]
        assert action["executed"][JOINTS[0]] == sent[0]
        assert len(bus.writes) == 2  # Arming seed, then one guarded policy setpoint.
        mapping_path = tmp_path / "map.json"
        mapping_path.write_text(
            json.dumps(
                {
                    "schema": "so101.hardware-policy.v1",
                    "validated": True,
                    "robot_id": "arm1",
                    "calibration_sha256": hashlib.sha256(
                        calibration_path.read_bytes()
                    ).hexdigest(),
                    "artifact_identity": "fixture-artifact",
                    "unit_profile": LEGACY_PROFILE,
                    "joint_names": list(JOINTS),
                    "physical_to_policy_signs": [1] * 6,
                    "physical_to_policy_offsets": [0] * 6,
                    "cameras": {"overhead": "front", "wrist": "hand"},
                }
            )
        )
        mapping = HardwareMapping.load(mapping_path)
        result = run_policy(arm, FakePolicy(), mapping, "pick", duration_s=0.15)
        assert result["model_commands"] > 0 and len(bus.writes) > 2
        assert not robot.motion_enabled and not any(bus.torque.values())
    finally:
        arm.close()
    assert not any(bus.torque.values()) and not bus.is_connected


@pytest.mark.parametrize("family", ["smolvla", "pi05"])
def test_pinned_model_clients_forward_hardware_units(monkeypatch, tmp_path, family):
    from so101_recovery.volo.learned_client import LearnedPolicyClient
    from so101_recovery.volo.pi05_client import Pi05PolicyClient
    from so101_recovery.volo.smolvla_client import SmolVLAPolicyClient

    metadata = {
        "artifact_identity": "fixture",
        "instance": "offline-instance",
        "horizon": 50,
        "action_hz": 30,
        **unit_profile_metadata(LEGACY_PROFILE),
    }

    def fake_init(self, *args, **kwargs):
        assert kwargs["coordinate_space"] == "hardware"
        self._policy = self._process = None
        self.metadata = {**metadata, "coordinate_space": "hardware"}

    monkeypatch.setattr(LearnedPolicyClient, "__init__", fake_init)
    receipt = {
        "artifact_identity": "fixture",
        "server_instance": "offline-instance",
        "execution_device": "fixture",
        "optimizer_updates": 0,
        "model_contract": {
            "family": family,
            "horizon": 50,
            "action_hz": 30,
            "unit_profile_sha256": metadata["unit_profile_sha256"],
            "camera_slots": ["overhead", "wrist", "masked"],
        },
    }
    path = tmp_path / "receipt.json"
    path.write_text(json.dumps(receipt))
    cls = SmolVLAPolicyClient if family == "smolvla" else Pi05PolicyClient
    source = cls(
        expected_artifact="fixture", contract_file=path, coordinate_space="hardware"
    )
    assert source.metadata["model_contract"]["family"] == family


@pytest.mark.parametrize("check_only", [True, False])
def test_cli_readiness_or_cancelled_confirmation_never_sends(
    monkeypatch, setup, tmp_path, check_only
):
    from so101_recovery.volo import hardware_cli

    arm, _, path = setup
    source = FakePolicy()
    fake_package = ModuleType("so101_interface")
    fake_package.InterfaceConfig = SimpleNamespace(load=lambda _: arm.config)
    monkeypatch.setitem(sys.modules, "so101_interface", fake_package)
    monkeypatch.setattr(hardware_cli, "SO101Arm", lambda *a, **kw: arm)
    source_calls = []

    def make_source(*a):
        source_calls.append(True)
        return source

    monkeypatch.setattr(hardware_cli, "make_source", make_source)
    monkeypatch.setattr(hardware_cli.sys, "stdin", SimpleNamespace(isatty=lambda: True))

    def cancel(_):
        raise EOFError("Operator closed terminal")

    monkeypatch.setattr("builtins.input", cancel)
    args = SimpleNamespace(
        hardware_config="unused",
        check_only=check_only,
        instruction="pick",
        policy_map=path,
        out=tmp_path / "output",
        run_id="offline",
        max_action_age=0.5,
        duration=1,
    )
    if check_only:
        report = hardware_cli.cmd_run_arm(args)
        assert report["motion_enabled"] is False and not source_calls
    else:
        with pytest.raises(EOFError):
            hardware_cli.cmd_run_arm(args)
        assert source.closed.is_set()
        metadata = json.loads((args.out / "offline/metadata.json").read_text())
        assert metadata["status"] == "failed" and metadata["task_success"] is None
    assert not arm.robot.sent and not arm.robot.motion_enabled
