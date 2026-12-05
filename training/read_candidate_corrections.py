"""Load a physically replayed GR00T v1 intervention for a later mixed dataset."""
import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from so101_recovery.volo.learned_client import LEGACY_PROFILE, to_model_units, unit_profile_metadata

V1_ARTIFACT = "sha256:10b979a199c2304ea68567c5f558e2ace0da8aa3dc2acc0c2648cbf3fb35d65c"
CASES = {"pregrasp-0": (0, 90), "pregrasp-1": (1, 49), "pregrasp-2": (2, 100), "lift-1": (1, 96)}
ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def state_hash(state):
    return hashlib.sha256(state.astype("<f8").tobytes()).hexdigest()


def audit(folder, candidate_run):
    """Recompute both the candidate prefix and teacher suffix from the original initial state."""
    from mcap.reader import make_reader
    from so101_recovery.volo.pick_gate import GATE, GATE_SHA, PickScene, PickScore, digest
    from so101_recovery.volo.teacher_off_eval import read_result

    m = json.loads((folder / "manifest.json").read_text())
    run = json.loads((candidate_run / "run.json").read_text())
    profile = unit_profile_metadata(LEGACY_PROFILE)
    layout, offset = CASES[folder.name]
    if (m["schema"] != "so101.aspire_candidate_correction.v1" or m["case"] != folder.name
            or m["approved"] is not True or m["split"] != "development" or m["layout_id"] != layout
            or m["source_tick_offset"] != offset or m["instruction"] != GATE["instruction"]
            or m["gate_sha256"] != GATE_SHA or m["hz"] != 30 or m["units"] != "absolute radians"
            or run["gate"] != GATE or run["policy"]["artifact_identity"] != V1_ARTIFACT
            or any(run["policy"].get(k) != v or run["contract"].get(k) != v for k, v in profile.items())):
        raise ValueError("Candidate, calibration, layout or correction provenance mismatch")
    # Also audits every recorded policy query, applied action and final verdict.
    original = read_result(candidate_run, layout, digest(run))
    if (original["success"] or original["teacher_actions"] != 0 or original["model_queries"] < 1
            or m["parent"] != {"policy": run["policy"], **original}):
        raise ValueError("Correction is not linked to a genuine miss by the specified candidate")
    required = {"candidate_state.npz", "physics.npy", "transitions.npz", "rgb_sha256.json", "program.py", "aspire_trace.json"}
    if not required.issubset(m["sha256"]) or any(sha(folder / k) != v for k, v in m["sha256"].items()):
        raise ValueError("Incomplete or modified source recording")
    if m["teacher"]["agent_program_sha256"] != m["sha256"]["program.py"]:
        raise ValueError("ASPIRE program digest mismatch")
    sim = PickScene(layout, hz=30, width=640, height=480)
    try:
        initial = state_hash(sim.integration_state())
        if initial != original["initial_state_sha256"] or initial != m["initial_state_sha256"]:
            raise ValueError("Candidate initial integration state mismatch")
        score = PickScore(float(sim.object_pos(GATE["target"])[2]))
        with (candidate_run / f"layout-{layout}" / "episode.mcap").open("rb") as f:
            for _, _, msg in make_reader(f).iter_messages(topics=["/so101/control"]):
                row = json.loads(msg.data)
                if row["tick"] != sim.ticks:
                    raise ValueError("Candidate MCAP has a missing control tick")
                np.testing.assert_array_equal(sim.step(row["applied_action_rad"], score), row["physics_samples"])
                np.testing.assert_array_equal(sim.env.data.qpos[:6], row["state_after_rad"])
                if sim.ticks == offset:
                    break
        snapshot = folder / "candidate_state.npz"
        with np.load(snapshot, allow_pickle=False) as saved:
            np.testing.assert_array_equal(sim.integration_state(), saved["state"])
            if (int(saved["ticks"]) != offset or int(saved["layout_id"]) != layout or float(saved["hz"]) != 30
                    or str(saved["gate_sha256"]) != GATE_SHA):
                raise ValueError("Incorrect snapshot metadata")
        fixed, moving = sim.red_jaw_contacts()
        if (sim.ticks != offset or score.reason or float(sim.env.data.time) != m["observation_start_s"]
                or state_hash(sim.integration_state()) != m["offset_integration_state_sha256"]
                or sha(snapshot) != m["source_snapshot_sha256"]
                or m["candidate_state"]["fixed_jaw"] != fixed or m["candidate_state"]["moving_jaw"] != moving):
            raise ValueError("Replayed prefix differs from the recorded offset")
        lift = folder.name.startswith("lift-")
        if bool(score.closed) != lift or bool(fixed and moving) != lift:
            raise ValueError("Contact phase differs from the requested intervention")
        samples = []
        with np.load(folder / "transitions.npz", allow_pickle=False) as rows:
            if rows["action"].shape != (m["ticks"], 6) or m["ticks"] <= 0:
                raise ValueError("Unexpected teacher action dimensions")
            for i, target in enumerate(rows["requested_action"]):
                if score.reason or sim.env.data.time != rows["observation_time_s"][i]:
                    raise ValueError("Teacher action is not aligned with the pre-action observation")
                np.testing.assert_array_equal(sim.env.data.qpos[:6].astype("float32"), rows["observation.state"][i])
                samples.extend(sim.step(target, score))
                np.testing.assert_array_equal(sim.env.data.ctrl, rows["action"][i])
                if sim.env.data.time != rows["action_end_time_s"][i]:
                    raise ValueError("Teacher control period mismatch")
        np.testing.assert_array_equal(samples, np.load(folder / "physics.npy", allow_pickle=False))
        v = m["verdict"]
        if (score.reason != "lifted_and_held" or v["reason"] != score.reason or score.max_lift_m != v["lift_m"]
                or score.longest_hold_s != v["hold_s"] or sim.env.data.time != v["original_clock_end_s"]
                or sim.env.data.time > GATE["horizon_s"] + 1e-8):
            raise ValueError("Independent MuJoCo gate failed")
        return {"candidate_mcap_sha256": original["mcap_sha256"], "source_snapshot_sha256": sha(snapshot),
                "offset_integration_state_sha256": m["offset_integration_state_sha256"],
                "source_manifest_sha256": sha(folder / "manifest.json"), "source_ticks_replayed": offset,
                "teacher_ticks_replayed": m["ticks"], "teacher_physics_samples_replayed": len(samples),
                "verdict": v}
    finally:
        sim.env.close()


def read_candidate_correction(folder, candidate_run, episode_index, *, sim_python=None):
    """Return (source directory, native joint rows, native labels, RGB digests, provenance)."""
    folder, candidate_run = Path(folder).resolve(), Path(candidate_run).resolve()
    if sim_python is None and importlib.util.find_spec("mujoco"):
        receipt = audit(folder, candidate_run)
    else:
        default = ROOT / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        interpreter = sim_python or os.environ.get("SO101_SIM_PYTHON") or default
        proc = subprocess.run([str(interpreter), str(Path(__file__).resolve()), str(folder), str(candidate_run)],
                              check=True, capture_output=True, text=True)
        receipt = json.loads(proc.stdout)
    m = json.loads((folder / "manifest.json").read_text())
    if sha(folder / "manifest.json") != receipt["source_manifest_sha256"]:
        raise ValueError("Source manifest changed during audit")
    offset = m["source_tick_offset"]
    pixels = json.loads((folder / "rgb_sha256.json").read_text())
    with np.load(folder / "transitions.npz", allow_pickle=False) as rows:
        states = to_model_units(rows["observation.state"], profile=LEGACY_PROFILE)
        actions = to_model_units(rows["action"], profile=LEGACY_PROFILE)
    if len(pixels) != len(states) or states.shape != actions.shape or actions.shape != (m["ticks"], 6):
        raise ValueError("Inconsistent row lengths")
    for i, pair in enumerate(pixels):
        if set(pair) != {f"{camera}/frame_{i + offset:06d}.png" for camera in ("overhead", "wrist")}:
            raise ValueError("Incorrect per-frame camera index")
    info = {"episode_index": episode_index, "layout_id": m["layout_id"], "frames": m["ticks"],
            "source_kind": f"v1_near_miss_{folder.name.replace('-', '_')}", "source_tick_offset": offset,
            "offset_s": m["observation_start_s"], "initial_state_sha256": m["offset_integration_state_sha256"],
            "baseline_initial_state_sha256": m["initial_state_sha256"], "parent_artifact": V1_ARTIFACT,
            "candidate_mcap_sha256": receipt["candidate_mcap_sha256"], "source_snapshot_sha256": receipt["source_snapshot_sha256"],
            "teacher_manifest_sha256": receipt["source_manifest_sha256"], "transitions_sha256": m["sha256"]["transitions.npz"],
            "replay": receipt}
    return folder, states, actions, pixels, info


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Independently audit one candidate correction in the simulation environment")
    p.add_argument("folder", type=Path)
    p.add_argument("candidate_run", type=Path)
    args = p.parse_args()
    print(json.dumps(audit(args.folder, args.candidate_run)))
