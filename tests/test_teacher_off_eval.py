import base64
import json
import runpy
from pathlib import Path

import cv2
import numpy as np
import pytest

from so101_recovery.volo.episode_log import read_mcap
from so101_recovery.volo.pick_gate import GATE, LAYOUTS, PickScene, PickScore
from so101_recovery.volo.teacher_off_eval import CHUNK, PickTrial, audit_recording, compare, contract
from so101_recovery.volo import teacher_off_eval


def test_episode_publication_retries_only_windows_access_denied(tmp_path, monkeypatch):
    staged = tmp_path / "stage"
    staged.mkdir()
    (staged / "evidence").write_bytes(b"finished")
    target = tmp_path / "complete"
    real_rename = Path.rename
    calls = []
    def transient(self, dest):
        calls.append(dest)
        if len(calls) == 1:
            exc = PermissionError("temporary sharing denial")
            exc.winerror = 5
            raise exc
        return real_rename(self, dest)
    monkeypatch.setattr(Path, "rename", transient)
    monkeypatch.setattr(teacher_off_eval.time, "sleep", lambda _: None)
    teacher_off_eval.publish_episode(staged, target)
    assert calls == [target, target] and (target / "evidence").read_bytes() == b"finished"
    staged.mkdir()
    with pytest.raises(FileExistsError):
        teacher_off_eval.publish_episode(staged, target)
    assert len(calls) == 2 and staged.exists()


@pytest.mark.parametrize("winerror", [5, 32])
def test_episode_publication_bounds_wait_and_preserves_staging(tmp_path, monkeypatch, winerror):
    staged = tmp_path / "stage"
    staged.mkdir()
    target = tmp_path / "complete"
    elapsed = 0.
    def sleep(delay):
        nonlocal elapsed
        elapsed += delay
    def deny(self, dest):
        exc = PermissionError("injected failure")
        exc.winerror = winerror
        raise exc
    monkeypatch.setattr(teacher_off_eval.time, "monotonic", lambda: elapsed)
    monkeypatch.setattr(teacher_off_eval.time, "sleep", sleep)
    monkeypatch.setattr(Path, "rename", deny)
    with pytest.raises(PermissionError, match="injected failure"):
        teacher_off_eval.publish_episode(staged, target)
    assert elapsed == (2 if winerror == 5 else 0)
    assert staged.exists() and not target.exists()


def test_layout_manifest_matches_existing_canonical_gate():
    root = Path(__file__).resolve().parents[1]
    gate = runpy.run_path(str(root / GATE["layout_source"]))["LAYOUTS"]
    assert set(LAYOUTS) == {l.layout_id for l in gate}
    for other in gate:
        row = LAYOUTS[other.layout_id]
        assert row["blocks_xy_yaw"] == {name: list(pose) for name, pose in other.blocks.items()}
        assert row["bowl_xy"] == list(other.bowl)
        assert row["split"] == ("development" if other.split == "seen" else "held_out")
    assert len({tuple(l["blocks_xy_yaw"]["red_block"]) for l in LAYOUTS.values()}) == 10


def test_physics_score_requires_unbroken_bilateral_lift_and_stops_on_reopen():
    score = PickScore(.0101)
    for t, z, fixed, moving in [(0., .035, True, True), (.5, .09, False, True), (.6, .1, True, True),
                                (.9, .1, True, True), (.91, .1, True, False), (1.1, .1, True, True)]:
        score.observe(t, z, fixed, moving, 0.)
    assert score.reason is None
    assert score.longest_hold_s == pytest.approx(.3)
    score.observe(1.5, .1, True, True, 0.)
    assert score.reason == "lifted_and_held"
    failed = PickScore(.01)
    failed.observe(0., .01, False, False, 0.)
    failed.observe(.01, .01, False, False, 1.)
    failed.observe(1., .1, True, True, 0.)
    failed.observe(2., .1, True, True, 0.)
    assert failed.reason == "reopened_before_hold"


def test_historical_profile_can_never_be_a_candidate_comparator(tmp_path):
    profiles = (None, "hqfang-molmoact2-so101-legacy-v1")
    runs = []
    for i, profile in enumerate(profiles):
        run = tmp_path / str(i)
        run.mkdir()
        manifest = {"contract": {"unit_profile": profile}, "policy": {"unit_profile": profile}, "gate": GATE}
        (run / "run.json").write_text(json.dumps(manifest))
        runs.append(run)
    with pytest.raises(ValueError, match="checkpoint-native"):
        compare(*runs)


def test_layout_30hz_and_handoff_snapshot(tmp_path):
    scene = PickScene(4, hz=30)
    resumed = PickScene(4, hz=30)
    try:
        for name, (x, y, yaw) in LAYOUTS[4]["blocks_xy_yaw"].items():
            np.testing.assert_allclose(scene.object_pos(name)[:2], [x, y])
            np.testing.assert_allclose(scene.env.data.joint(name).qpos[3:], [np.cos(yaw/2), 0, 0, np.sin(yaw/2)])
        action = scene.env.data.ctrl.copy()
        for _ in range(30):
            scene.step(action)
        assert scene.env.data.time == pytest.approx(1.)
        scene.save_state(tmp_path / "final_state.npz")
        resumed.restore_state(tmp_path / "final_state.npz")
        scene.step(action)
        resumed.step(action)
        np.testing.assert_allclose(resumed.integration_state(), scene.integration_state(), atol=1e-12, rtol=0)
    finally:
        scene.env.close()
        resumed.env.close()


class _RecordingProbe:
    """Test-only fixed commands; never instantiated by the evaluator CLI."""
    def reset(self, seed):
        self.seed = seed

    def act(self, observation, instruction):
        assert set(observation) == {"observation.state", "observation.images.overhead", "observation.images.wrist"}
        assert instruction == GATE["instruction"]
        self.obs = observation
        return np.array([[0., 0., 0., 0., 0., -.13], [0., 0., 0., 0., 0., .75]])


class _ChunkProbe(_RecordingProbe):
    def act(self, observation, instruction):
        # With the shorter prefix, the second query opens the jaw and ends the attempt.
        actions = np.tile(observation["observation.state"], (CHUNK, 1))
        actions[:, 5] = .75
        if not hasattr(self, "first_chunk"):
            actions[:8, 5] = -.13
            self.first_chunk = actions.copy()
        return actions


def test_short_execution_logs_full_chunks_and_audits_reobservation(tmp_path):
    probe = _ChunkProbe()
    result = PickTrial(0, tmp_path, execute_steps=8).execute(probe)
    assert result["control_ticks"] == 9 and result["execute_steps"] == 8
    assert result["reason"] == "reopened_before_hold"
    path = tmp_path / "episode.mcap"
    audit_recording(path, result)
    rows = list(read_mcap(path, ["/so101/learned_chunk", "/so101/control"]))
    chunks = [r for k, _, r in rows if k == "/so101/learned_chunk"]
    assert [r["tick"] for r in chunks] == [0, 8]
    assert [len(r["actions_rad"]) for r in chunks] == [40, 40]
    np.testing.assert_array_equal(chunks[0]["actions_rad"], probe.first_chunk)
    controls = [r for k, _, r in rows if k == "/so101/control"]
    assert [r["chunk_index"] for r in controls] == [*range(8), 0]
    with pytest.raises(ValueError, match="required prefix"):
        audit_recording(path, {**result, "execute_steps": 40})


def test_full_and_short_contracts_cannot_be_paired(tmp_path):
    full = contract()
    assert "execute_steps" not in full
    short = contract(8)
    policy = {k: full[k] for k in ("unit_profile", "joint_names", "model_signs", "model_offsets",
                                    "gripper_ctrlrange_rad", "unit_profile_sha256")}
    paths = []
    for i, cfg in enumerate((full, short)):
        path = tmp_path / str(i)
        path.mkdir()
        (path / "run.json").write_text(json.dumps({"contract": cfg, "policy": policy, "gate": GATE}))
        paths.append(path)
    with pytest.raises(ValueError, match="control contract"):
        compare(*paths)


def test_real_proxy_preserves_observation_and_applied_actions(tmp_path):
    probe = _RecordingProbe()
    outcome = PickTrial(0, tmp_path).execute(probe)
    assert probe.seed == LAYOUTS[0]["seed"]
    assert outcome["reason"] == "reopened_before_hold"
    assert outcome["teacher_actions"] == 0
    assert outcome["model_queries"] == 1
    assert outcome["control_ticks"] == 2
    audit_recording(tmp_path / "episode.mcap", outcome)
    with pytest.raises(ValueError, match="physical outcome"):
        audit_recording(tmp_path / "episode.mcap", {**outcome, "success": True})
    rows = list(read_mcap(tmp_path / "episode.mcap"))
    for eye in ("overhead", "wrist"):
        _, stamp, frame = next(row for row in rows if row[0] == f"/camera/{eye}")
        img = cv2.imdecode(np.frombuffer(base64.b64decode(frame["data"]), np.uint8), cv2.IMREAD_COLOR)
        np.testing.assert_array_equal(img[..., ::-1], probe.obs[f"observation.images.{eye}"])
    _, start, chunk = next(row for row in rows if row[0] == "/so101/learned_chunk")
    assert start == stamp
    np.testing.assert_array_equal(chunk["state_rad"], probe.obs["observation.state"])
    controls = [r for _, _, r in rows if "physics_samples" in r]
    np.testing.assert_array_equal([r["requested_action_rad"] for r in controls], chunk["actions_rad"])
    assert all(r["applied_action_rad"] == r["requested_action_rad"] for r in controls)
    assert (tmp_path / "final_state.npz").is_file()
