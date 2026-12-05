import json
from pathlib import Path

import mujoco as mj
import numpy as np
import pytest

from env import World
from env.scenarios import missed_grasp
from tools import RobotTools
from harness.runner import run_attempt


@pytest.fixture
def world():
    w = World()
    yield w
    w.close()


def snapshot(w, path):
    return w.save_snapshot(
        path,
        task="Put the red cube in the box",
        failure="missed",
        attempted_action="closed above cube",
        observed_failure="cube remained on table",
    )


def test_exact_state_and_future_trajectory(world, tmp_path):
    w = world
    w.reset(7)
    w.data.ctrl[w.aids[0]] = 0.2
    w.advance(13)  # nonzero velocity and transient warmstart
    original = w.integration_state().copy()
    robot = w.robot_state()
    top = w.render().copy()
    meta = snapshot(w, tmp_path / "snapshot")
    w.advance(50)
    expected = w.integration_state().copy()
    w.restore_snapshot(tmp_path / "snapshot")
    np.testing.assert_array_equal(w.integration_state(), original)
    np.testing.assert_array_equal(w.render(), top)
    assert w.robot_state() == robot
    assert w.fingerprint() == meta["fingerprint"]
    w.advance(50)
    np.testing.assert_array_equal(w.integration_state(), expected)
    # Fresh instance loads actual model and objects, without needing a seed reset.
    other = World()
    try:
        other.restore_snapshot(tmp_path / "snapshot")
        np.testing.assert_array_equal(other.integration_state(), original)
    finally:
        other.close()


def test_failed_snapshot_is_used_for_first_and_second_candidates(world, tmp_path):
    w = world
    report = missed_grasp(w, 7)
    assert report["cube_on_table"] and report["gripper_closed"]
    assert report["gripper_above_cube_top_m"] > 0.035
    meta = snapshot(w, tmp_path / "failed")

    def forbidden_reset(*a, **k):
        raise AssertionError("reset called during recovery")

    w.reset = forbidden_reset
    a, _ = run_attempt(w, tmp_path / "failed", "set_gripper(1.0)", tmp_path / "a")
    b, _ = run_attempt(w, tmp_path / "failed", "observe()", tmp_path / "b")
    assert a["start_fingerprint"] == b["start_fingerprint"] == meta["fingerprint"]
    assert not a["success"] and not b["success"]
    assert json.loads((tmp_path / "a/start.json").read_text())["reset_called"] is False


@pytest.mark.parametrize("seed", [7, 8, 9, 10])
def test_detector_uses_depth_and_real_camera_pose(world, seed):
    w = world
    w.reset(seed)
    t = RobotTools(w)
    truth = w.data.xpos[w.model.body("red_cube").id].copy()
    top = t.localize_object("red cube")
    assert np.linalg.norm(np.array(top["xyz"]) - w.world_to_base(truth)) < 0.003
    missed_grasp(w, seed)
    wrist = t.localize_object("red cube")
    assert wrist["source"].startswith("wrist")
    truth = w.data.xpos[w.model.body("red_cube").id].copy()
    assert np.linalg.norm(np.array(wrist["xyz"]) - w.world_to_base(truth)) < 0.003
    assert not np.allclose(top["T_base_camera"], wrist["T_base_camera"])


def test_unreachable_and_table_targets_are_reported(world):
    w = world
    w.reset(7)
    t = RobotTools(w)
    with pytest.raises(RuntimeError, match="unreachable_target"):
        t.move_to_pose([1, 1, 1])
    assert w.events[-1]["kind"] == "unreachable_target"
    with pytest.raises(ValueError, match="table"):
        t.move_to_pose([0.2, 0, 0])


def test_verifier_rejects_table_and_wrong_colour(world):
    w = world
    w.reset(7)
    assert not w.verify_task_success()["success"]
    box = w.data.xpos[w.model.body("box").id].copy()
    a = w.model.jnt_qposadr[w.model.body("green_cube").jntadr[0]]
    w.data.qpos[a : a + 3] = box + [0, 0, 0.019]
    mj.mj_forward(w.model, w.data)
    assert not w.verify_task_success()["success"]


def test_manual_physical_recovery_and_closed_gripper_rejection(world, tmp_path):
    w = world
    missed_grasp(w, 7)
    snapshot(w, tmp_path / "failed")
    code = Path("examples/manual_recovery.py").read_text()
    result, _ = run_attempt(w, tmp_path / "failed", code, tmp_path / "attempt")
    assert result["success"], result
    w.data.ctrl[w.aids[5]] = w.limits[5, 0]
    w.advance(300)
    assert not w.verify_task_success()["success"]


def test_snapshot_tampering_rejected(world, tmp_path):
    w = world
    w.reset(7)
    snapshot(w, tmp_path / "failed")
    with np.load(tmp_path / "failed/state.npz") as f:
        state = f["integration"].copy()
    state[0] += 0.1
    np.savez_compressed(tmp_path / "failed/state.npz", integration=state)
    with pytest.raises(ValueError, match="integrity"):
        w.restore_snapshot(tmp_path / "failed")


def test_control_recording_preserves_physics_and_pre_action_observations(
    world, tmp_path
):
    from harness.recording import TrajectoryRecorder

    w = world
    w.reset(7)
    w.data.ctrl[w.aids[0]] = 0.2
    w.advance(13)
    snapshot(w, tmp_path / "source")
    initial_qpos = w.data.qpos[w.qadr].astype(np.float32).copy()
    w.advance(20)
    expected = w.integration_state().copy()
    w.restore_snapshot(tmp_path / "source")
    recorder = TrajectoryRecorder(
        w, tmp_path / "trajectory", tmp_path / "source", "observe()", "manual", "manual"
    )
    w.transition_recorder = recorder
    try:
        w.advance(20)
    finally:
        w.transition_recorder = None
    np.testing.assert_array_equal(w.integration_state(), expected)
    np.testing.assert_array_equal(recorder.states[0], initial_qpos)
    assert len(recorder.states) == len(recorder.ends) == 2
    np.testing.assert_allclose(np.array(recorder.ends) - recorder.starts, 0.05)
