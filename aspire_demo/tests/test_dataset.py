"""Dataset integrity, eligibility and real SDK round trips; no model/API calls."""

import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from env.world import JOINTS, write_json
from harness.dataset import export_recordings, read_recording
from harness.recording import TrajectoryRecorder, sha256


@pytest.fixture
def recording(tmp_path):
    # Small sensor fixture exercises the actual recorder and official writer.
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    write_json(snapshot / "metadata.json", {"task": "Put the red cube in the box"})
    attempt = tmp_path / "attempt"
    attempt.mkdir()
    code = "observe()\n"
    (attempt / "manual_policy.py").write_text(code, newline="\n")
    world = SimpleNamespace(
        control_steps=10,
        height=6,
        width=8,
        seed=7,
        data=SimpleNamespace(
            time=2.0,
            ctrl=np.arange(6, dtype=float),
            qpos=np.arange(6, dtype=float) / 10,
        ),
        aids=np.arange(6),
        qadr=np.arange(6),
        fingerprint=lambda: "fixture-fingerprint",
        render=lambda camera: np.full(
            (6, 8, 3), 50 if camera == "top" else 150, dtype=np.uint8
        ),
    )
    recorder = TrajectoryRecorder(
        world, attempt / "trajectory", snapshot, code, "manual", "manual"
    )
    expected = []
    for frame in range(4):
        expected.append(world.data.qpos.astype(np.float32).copy())
        for _ in range(10):
            recorder.before_step(world)
            world.data.qpos += 0.001
            world.data.time += 0.005
            recorder.after_step(world)
        world.data.ctrl += 0.1
    write_json(
        attempt / "start.json",
        {
            "exact_match": True,
            "reset_called": False,
            "actual_fingerprint": "fixture-fingerprint",
        },
    )
    write_json(
        attempt / "result.json",
        {
            "success": True,
            "execution": {"completed": True},
            "physical_result": {"success": True},
            "start_fingerprint": "fixture-fingerprint",
        },
    )
    recorder.save(attempt / "result.json")
    return recorder.directory, expected


def test_pre_action_state_and_actual_command_are_synchronized(recording):
    directory, expected = recording
    manifest, arrays = read_recording(directory, "manual")
    np.testing.assert_array_equal(arrays["state"], expected)
    assert manifest["joint_order"] == JOINTS
    assert manifest["fps"] == 20
    np.testing.assert_allclose(arrays["action"][:, 0], [0, 0.1, 0.2, 0.3])
    np.testing.assert_allclose(arrays["observation_time_s"], [2, 2.05, 2.1, 2.15])
    np.testing.assert_allclose(arrays["action_end_time_s"], [2.05, 2.1, 2.15, 2.2])


def test_official_lerobot_writer_and_reader_round_trip(recording, tmp_path):
    pytest.importorskip("lerobot")
    directory, _ = recording
    result = export_recordings([directory], tmp_path / "lerobot", split="manual")
    assert result["episodes"] == 1 and result["frames"] == 4
    meta = tmp_path / "lerobot/meta"
    assert json.loads((meta / "info.json").read_text())["codebase_version"] == "v3.0"
    assert (meta / "stats.json").exists()
    assert list((meta / "episodes").rglob("*.parquet"))
    assert list((tmp_path / "lerobot/data").rglob("*.parquet"))
    sources = json.loads((meta / "recovery_sources.json").read_text())
    assert sources["training_eligible"] is False
    assert sources["split"] == "manual"
    # Also read from the published path after the temporary dataset was moved.
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    saved = LeRobotDataset(
        "local/so101-aspire-recovery", root=tmp_path / "lerobot", video_backend="pyav"
    )
    assert len(saved) == 4
    np.testing.assert_array_equal(
        saved[0]["observation.state"].numpy(), recording[1][0]
    )
    np.testing.assert_allclose(saved[-1]["observation.images.wrist"].numpy(), 150 / 255)
    assert (
        sources["sources"][0]["policy_sha256"]
        == hashlib.sha256(b"observe()\n").hexdigest()
    )
    with pytest.raises(FileExistsError):
        export_recordings([directory], tmp_path / "lerobot", split="manual")


@pytest.mark.parametrize("split", ["train", "validation"])
def test_manual_demonstrations_cannot_enter_llm_splits(recording, split):
    with pytest.raises(ValueError, match="eligible"):
        read_recording(recording[0], split)


def test_failed_candidate_cannot_be_exported(recording):
    directory, _ = recording
    manifest = json.loads((directory / "manifest.json").read_text())
    manifest["physical_success"] = False
    write_json(directory / "manifest.json", manifest)
    with pytest.raises(ValueError, match="eligible"):
        read_recording(directory, "manual")


def test_training_export_requires_alloy_admission(recording, tmp_path):
    with pytest.raises(ValueError, match="Alloy admission"):
        export_recordings([recording[0]], tmp_path / "unverified-train", split="train")


def test_modified_camera_frame_is_rejected(recording):
    directory, _ = recording
    (directory / "top/frame_000000.png").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Camera integrity"):
        read_recording(directory, "manual")


def test_misaligned_action_period_is_rejected(recording):
    directory, _ = recording
    archive = directory / "transitions.npz"
    with np.load(archive) as f:
        arrays = {key: f[key].copy() for key in f.files}
    arrays["action_end_time_s"][0] += 0.01
    np.savez_compressed(archive, **arrays)
    manifest = json.loads((directory / "manifest.json").read_text())
    manifest["transitions_sha256"] = sha256(archive)
    write_json(directory / "manifest.json", manifest)
    with pytest.raises(ValueError, match="aligned"):
        read_recording(directory, "manual")


def test_verified_result_cannot_be_replaced(recording):
    directory, _ = recording
    (directory.parent / "result.json").write_text(
        '{"success":false,"execution":{"completed":true},"physical_result":{"success":false},"start_fingerprint":"fixture-fingerprint"}'
    )
    with pytest.raises(ValueError, match="integrity"):
        read_recording(directory, "manual")


def test_commands_cannot_change_during_a_recorded_period():
    recorder = object.__new__(TrajectoryRecorder)
    recorder.steps, recorder.period_steps = 1, 10
    recorder.actions = [np.zeros(6, dtype=np.float32)]
    world = SimpleNamespace(data=SimpleNamespace(ctrl=np.ones(6)), aids=np.arange(6))
    with pytest.raises(ValueError, match="changed inside"):
        recorder.before_step(world)
