"""Synthetic test clients exercise the evaluator only. No model serving or blind scenes."""
import copy
from collections import Counter
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "teacher"))
import eval_alternative as alternative
from alternative_seeds import verified_manifest
from prefix10_transfer_seeds import verified_transfer
from so101_recovery.volo.episode_log import read_mcap
from so101_recovery.volo.learned_client import SEMANTICS, SERVER_CAMERAS, unit_profile_metadata
from so101_recovery.volo.pick_gate import digest
from so101_recovery.volo.teacher_off_eval import PickTrial, audit_recording, contract, sha
from so101_recovery.volo.spatial_observation import STATE_NAMES, conditioning, model_input_trace, spatial_state


def policy_metadata(digit):
    calibration = unit_profile_metadata()
    return {"artifact_identity": "sha256:" + digit*64, "execution_device": "cpu", "action_hz": 30, "horizon": 50,
            "model_cameras": list(SERVER_CAMERAS), "semantics": SEMANTICS, **calibration,
            "model_contract": {"family": "smolvla", "base_checkpoint": alternative.BASE_REPO,
                "base_revision": alternative.BASE_REV, "action_hz": 30, "horizon": 50,
                "model_camera_map": dict(zip(("overhead", "wrist"), SERVER_CAMERAS, strict=True)),
                "pretrained_camera_slots": {"overhead": "camera1", "wrist": "camera2"},
                "action_representation": "absolute calibrated degrees and gripper percent; native MEAN_STD",
                "model_joints": calibration["joint_names"], "unit_profile": calibration["unit_profile"],
                "unit_profile_sha256": calibration["unit_profile_sha256"], "normalization_sha256": "b"*64}}


def test_blind_selection_uses_seed_manifest_only(tmp_path, monkeypatch):
    def no_scenes(*args):
        raise AssertionError("Blind scene requested during registration")
    monkeypatch.setattr(alternative, "_sample", no_scenes)
    registration = alternative.registered_ranking()
    paths = {}
    cards = {}
    for digit, step, count in zip("0123", (0, *alternative.MILESTONES), (0, 1, 2, 2), strict=True):
        path = tmp_path / str(step)
        path.mkdir()
        p = policy_metadata(digit)
        p["model_contract"]["normalization_sha256"] = registration["normalization_sha256"]
        if step:
            p["optimizer_updates"] = step
        else:
            p["artifact_identity"] = registration["base_served_artifact"]
            base_policy = p
        r = alternative.manifest(p, "development")
        (path / "run.json").write_text(json.dumps(r))
        paths[step] = path
        cards[path] = {"run_sha256": digest(r), "trials": 7, "successes": count,
                       "layouts": [{"initial_state_sha256": str(i)} for i in range(7)]}
    monkeypatch.setattr(alternative, "audit", cards.__getitem__)
    base = paths.pop(0)
    chosen = alternative.selection(base, paths)
    assert chosen["selected_optimizer_updates"] == 1500
    assert chosen["split_sha256"] == digest(verified_manifest()) == "aa31326df95b4f275910e99378197531166e5f87ca38b6f5938d8eab46afe61a"
    with pytest.raises(ValueError, match="all registered milestones"):
        alternative.selection(base, {500: paths[500]})
    with pytest.raises(ValueError, match="before constructing blind"):
        alternative.manifest(base_policy, alternative.BLIND)
    outsider = {**base_policy, "artifact_identity": "sha256:" + "f"*64}
    with pytest.raises(ValueError, match="outside the selected pair"):
        alternative.manifest(outsider, alternative.BLIND, chosen)
    with pytest.raises(ValueError, match="matched CUDA"):
        alternative.manifest(base_policy, alternative.BLIND, chosen)
    with pytest.raises(ValueError, match="differs from registered"):
        alternative.manifest({**base_policy, "execution_device":"cuda"}, alternative.BLIND, {**chosen, "selected_optimizer_updates": 3000})
    manifest_path = paths[500] / "run.json"
    altered = copy.deepcopy(json.loads(manifest_path.read_text()))
    for m in (altered["policy"]["model_contract"], altered["contract"]["model_contract"]):
        m["normalization_sha256"] = "a"*64
    manifest_path.write_text(json.dumps(altered))
    with pytest.raises(ValueError, match="identical camera"):
        alternative.selection(base, paths)


def test_model_mapping_full_horizon_and_legacy_contract_are_separate():
    p = policy_metadata("0")
    settings = alternative.model_settings(p)
    assert settings["native_horizon"] == 50
    assert {k: settings[k] for k in ("gate_sha256", "scorer_sha256", "action_order", "physics_dt_s", "camera")} == {
        k: contract()[k] for k in ("gate_sha256", "scorer_sha256", "action_order", "physics_dt_s", "camera")}
    assert "native_horizon" not in contract() and "model_contract" not in contract()
    p["model_contract"]["model_camera_map"]["wrist"] = p["model_contract"]["model_camera_map"]["overhead"]
    with pytest.raises(ValueError, match="camera, joint"):
        alternative.model_settings(p)


def test_pi05_accepts_its_masked_third_slot_and_pilot_only_quantiles_on_development():
    p = policy_metadata("4")
    m = p["model_contract"]
    del m["pretrained_camera_slots"]
    m.update(family="pi05", base_checkpoint="lerobot/pi05_base", base_revision="22c30e5b34f9e7ab738b1b34fc2fc5ecfe2d28f0",
             camera_slots=["overhead", "wrist", "masked"], source_manifest_sha256=alternative.PI05_SOURCE_SHA,
             source_episode_indices=alternative.PI05_SOURCE_INDICES, normalization_sha256=alternative.PI05_NORMALIZATION_SHA,
             action_representation="absolute calibrated degrees and gripper percent; native QUANTILES")
    r = alternative.manifest(p, alternative.PI05_DEV)
    assert [l["id"] for l in r["layouts"]] == list(range(7))
    assert r["contract"]["native_horizon"] == 50
    assert r["contract"]["gate_sha256"] == contract()["gate_sha256"]
    with pytest.raises(ValueError, match="camera, joint"):
        alternative.manifest(p, alternative.BLIND)
    with pytest.raises(ValueError, match="requires a frozen source"):
        alternative.manifest({**p, "model_contract":{**m, "source_episode_indices":[8, 8]}}, alternative.PI05_DEV)


def test_registered_smol_prefix10_preserves_all_fifty_and_reobserves_at_ten(tmp_path):
    selected = alternative.prefix10_protocol()
    p = policy_metadata("9")
    public = Path(__file__).resolve().parents[1] / "docs/evidence/smolvla-base112-dev.json"
    p.update(artifact_identity=selected["artifacts"]["base"], model_contract=json.loads(public.read_text())["model_contract"])
    with pytest.raises(ValueError, match="frozen base/500"):
        alternative.manifest(p, alternative.PREFIX10_DEV)
    with pytest.raises(ValueError, match="matching CUDA"):
        alternative.manifest(p, alternative.PREFIX10_DEV, selected)
    p["execution_device"] = "cuda"
    settings = alternative.manifest(p, alternative.PREFIX10_DEV, selected)["contract"]
    assert settings["native_horizon"] == 50 and settings["execute_steps"] == 10
    class Fixture:
        def reset(self, seed):
            self.calls = 0
        def act(self, obs, instruction):
            self.calls += 1
            a = np.tile(obs["observation.state"], (50, 1))
            a[:, 5] = -.13 if self.calls == 1 else .75
            return a
    r = PickTrial(0, tmp_path, native_horizon=50, execute_steps=10).execute(Fixture())
    path = tmp_path / "episode.mcap"
    audit_recording(path, r)
    assert r["control_ticks"] == 11 and r["model_queries"] == 2 and r["execute_steps"] == 10
    assert [(q["tick"], len(q["actions_rad"])) for _, _, q in read_mcap(path, ["/so101/learned_chunk"])] == [(0, 50), (10, 50)]


def test_prefix10_transfer_stays_sealed_without_a_complete_net_gain(monkeypatch):
    reg = verified_transfer()
    assignments = reg["assignments"]
    assert digest(reg) == "0bbd6b9298fefc99d35d24f4e11455a267c0b787c235f5a04f07ac75e44ad957"
    assert list(Counter(a["grid_cell"][0] for a in assignments).values()) == [4]*4
    assert list(Counter(a["grid_cell"][1] for a in assignments).values()) == [2]*8
    assert set(a["seed"] for a in assignments).isdisjoint(verified_manifest()["evaluation"])
    rows = [{"layout_id": i, "initial_state_sha256": format(i, "064x"),
             "base": {"success": False, "mcap_sha256": format(2*i, "064x")},
             "tuned": {"success": False, "mcap_sha256": format(2*i+1, "064x")}} for i in range(7)]
    chosen = {"schema": "so101.prefix10_transfer_release.v1", "prefix10_protocol": alternative.prefix10_protocol(),
              "split_sha256": digest(reg), "development_comparison_sha256": "a"*64, "development_evidence": rows}
    monkeypatch.setattr(alternative, "_sample", lambda *_: pytest.fail("sealed transfer geometry was generated"))
    with pytest.raises(ValueError, match="stay sealed"):
        alternative.transfer_geometry(chosen)
    monkeypatch.setattr(alternative, "compare", lambda *_: {"cohort": alternative.PREFIX10_DEV, "trials": 7, "base": 0, "tuned": 0})
    with pytest.raises(ValueError, match="positive release condition"):
        alternative.transfer_release(None, None)


def test_real_proxy_executes_and_audits_exact_fifty_action_horizon(tmp_path):
    class Fixture:
        def reset(self, seed):
            self.observations = 0

        def act(self, observation, instruction):
            self.observations += 1
            actions = np.tile(observation["observation.state"], (50, 1))
            actions[:, 5] = -.13 if self.observations == 1 else .75
            return actions

    source = tmp_path / "source"
    episode = source / "layout-0"
    episode.mkdir(parents=True)
    r = PickTrial(0, episode, native_horizon=50, execute_steps=50).execute(Fixture())
    assert (r["native_horizon"], r["control_ticks"], r["model_queries"], r["teacher_actions"]) == (50, 51, 2, 0)
    audit_recording(episode / "episode.mcap", r)
    queried = [row for _, _, row in read_mcap(episode / "episode.mcap", ["/so101/learned_chunk"])]
    assert [(q["tick"], len(q["actions_rad"])) for q in queried] == [(0, 50), (50, 50)]
    with pytest.raises(ValueError, match="Invalid recorded model chunk"):
        audit_recording(episode / "episode.mcap", {**r, "native_horizon": 40})
    # Exercise the from-run integrity check with one locally available reference episode.
    ref = alternative.manifest(policy_metadata("0"), "development")
    (source / "run.json").write_text(json.dumps(ref))
    report = {**r, "unit_profile": ref["contract"]["unit_profile"], "unit_profile_sha256": ref["contract"]["unit_profile_sha256"],
              "run_sha256": digest(ref), "mcap_sha256": sha(episode / "episode.mcap"),
              "final_state_sha256": sha(episode / "final_state.npz")}
    (episode / "metadata.json").write_text(json.dumps(report))
    replica = tmp_path / "replica"
    shutil.copytree(source, replica)
    receipt = alternative.verify_reproduction(source, replica, ref)
    checked, = receipt["reference_layouts_available_and_checked"]
    assert checked["initial_state_sha256"] == r["initial_state_sha256"]
    assert set(checked["first_rgb_sha256"]) == {"/camera/overhead", "/camera/wrist"}


def test_spatial_receipt_is_separate_and_every_feature_traces_through_the_proxy(tmp_path):
    p = policy_metadata("2")
    p["model_contract"].update(spatial_conditioning=conditioning(), model_state_names=list(STATE_NAMES))
    for cohort in ("development", alternative.BLIND):
        with pytest.raises(ValueError, match="requires a six-state"):
            alternative.manifest(p, cohort)
    with pytest.raises(ValueError, match="verified nine-input"):
        alternative.manifest(policy_metadata("1"), alternative.SPATIAL_DEV)
    r = alternative.manifest(p, alternative.SPATIAL_DEV)
    assert [row["id"] for row in r["layouts"]] == list(range(7))
    assert r["contract"]["spatial_transform_sha256"] == conditioning()["transform_sha256"]
    class Fixture:
        def reset(self, seed):
            self.obs = None

        def act(self, obs, instruction):
            self.obs = obs
            self.last_model_state = spatial_state(obs["observation.state"], obs["observation.images.overhead"])
            actions = np.tile(obs["observation.state"], (50, 1))
            actions[0, 5], actions[1:, 5] = -.13, .75
            return actions
    model = Fixture()
    result = PickTrial(0, tmp_path, native_horizon=50, execute_steps=50,
                       spatial_transform_sha=conditioning()["transform_sha256"]).execute(model)
    assert result["teacher_actions"] == 0 and result["control_ticks"] == 2
    path = tmp_path / "episode.mcap"
    audit_recording(path, result)
    (_topic, _stamp, q), = list(read_mcap(path, ["/so101/learned_chunk"]))
    assert q["model_state_native"] == model.last_model_state.tolist()
    assert q["overhead_rgb_sha256"] == model_input_trace(q["state_rad"], model.obs["observation.images.overhead"],
                                                         q["model_state_native"])["overhead_rgb_sha256"]
    with pytest.raises(ValueError, match="Transmitted spatial state differs"):
        model_input_trace(q["state_rad"], model.obs["observation.images.overhead"], q["model_state_native"][:6])
