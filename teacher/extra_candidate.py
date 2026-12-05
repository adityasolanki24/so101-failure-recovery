"""Run ASPIRE from hash-verified GR00T v1 near-miss states on three development layouts."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from cap_harness import registry, runtime
from mcap.reader import make_reader
from aspire_pick import ASPIRE, TeachingSession, write_json
from so101_recovery.volo.learned_client import LEGACY_PROFILE, unit_profile_metadata
from so101_recovery.volo.pick_gate import GATE, GATE_SHA, PickScene, PickScore, digest
from so101_recovery.volo.teacher_off_eval import HEIGHT, HZ, WIDTH, read_result, sha

V1 = "sha256:10b979a199c2304ea68567c5f558e2ace0da8aa3dc2acc0c2648cbf3fb35d65c"
BRANCHES = {
    "pregrasp-0": (0, 90, "grasp"),
    "pregrasp-1": (1, 49, "grasp"),
    "pregrasp-2": (2, 100, "grasp"),
    "lift-1": (1, 96, "lift"),
    "lift-2": (2, 136, "lift"),
}


def collect(source, output, case):
    layout, offset, phase = BRANCHES[case]
    run = json.loads((source / "run.json").read_text())
    profile = unit_profile_metadata(LEGACY_PROFILE)
    if (run["policy"]["artifact_identity"] != V1 or run["gate"] != GATE
            or any(run["policy"].get(k) != v or run["contract"].get(k) != v for k, v in profile.items())):
        raise ValueError("Expected the calibrated v1 deployment and original gate")
    original = read_result(source, layout, digest(run))
    if original["success"] or original["teacher_actions"] or original["split"] != "development":
        raise ValueError("Expected a genuine teacher-off development miss")
    dest = output / "accepted" / case
    if dest.exists():
        raise FileExistsError(dest)
    output.mkdir(exist_ok=True, parents=True)
    sim = PickScene(layout, hz=HZ, width=WIDTH, height=HEIGHT)
    try:
        score = PickScore(float(sim.object_pos("red_block")[2]))
        initial = hashlib.sha256(sim.integration_state().astype("<f8").tobytes()).hexdigest()
        if initial != original["initial_state_sha256"]:
            raise ValueError("Original initial state differs")
        with (source / f"layout-{layout}" / "episode.mcap").open("rb") as f:
            for _, _, message in make_reader(f).iter_messages(topics=["/so101/control"]):
                row = json.loads(message.data)
                if row["tick"] != sim.ticks:
                    raise ValueError("Missing candidate action")
                samples = sim.step(row["applied_action_rad"], score)
                np.testing.assert_array_equal(samples, row["physics_samples"])
                np.testing.assert_array_equal(sim.env.data.qpos[:6], row["state_after_rad"])
                if sim.ticks == offset:
                    break
        fixed, moving = (bool(c) for c in sim.red_jaw_contacts())
        if sim.ticks != offset or score.reason:
            raise ValueError("Candidate prefix was incomplete or already terminated")
        if (phase == "lift" and not (fixed and moving and score.closed)
                or phase == "grasp" and (fixed or moving or score.closed)):
            raise ValueError("Recorded offset does not match the intended grasp phase")
        offset_s = float(sim.env.data.time)
        offset_hash = hashlib.sha256(sim.integration_state().astype("<f8").tobytes()).hexdigest()
        program = Path(__file__).with_name(f"extra_candidate_{phase}.cap.py")
        with TemporaryDirectory(dir=output) as tmp:
            stage = Path(tmp) / case
            stage.mkdir()
            sim.save_state(stage / "candidate_state.npz")
            shutil.copyfile(program, stage / "program.py")
            shutil.copyfile(Path(__file__), stage / "adapter.py")
            program_hash = sha(stage / "program.py")
            session = TeachingSession(sim, stage)
            session.score = score
            tools = registry.ToolRegistry(public_extension_allowlist=[])
            for method in (session.localize_object, session.move_to_pose):
                tools.register(method, layer="embodiment", capability="so101_sim", public=True)
            tools.register(lambda: {"tool_position_m": sim.tool_pos().tolist()}, name="get_robot_state",
                           layer="embodiment", capability="so101_kinematics", public=True)
            result = runtime.ProgramExecutor(tools).execute_program((stage / "program.py").read_text(encoding="utf8"))
            session.finish()
            trace = [{"tool": call.tool, "ok": call.ok, "inputs": dict(call.inputs_summary), "error": call.error_message}
                     for call in result.calls]
            write_json(stage / "aspire_trace.json", {"calls": trace, "localizations": session.localizations,
                       "error": str(result.error) if result.error else None})
            ok = result.ok and score.reason == "lifted_and_held"
            previous = {"fixed_jaw": fixed, "moving_jaw": moving, "phase": phase}
            report = {"schema": "so101.aspire_candidate_correction.v1", "layout_id": layout, "split": "development",
                      "approved": ok, "case": case, "source_tick_offset": offset, "observation_start_s": offset_s,
                      "start": f"candidate_{phase}", "candidate_state": previous, "initial_state_sha256": initial,
                      "offset_integration_state_sha256": offset_hash, "source_snapshot_sha256": sha(stage / "candidate_state.npz"),
                      "parent": {"policy": run["policy"], **original}, "gate_sha256": GATE_SHA, "instruction": GATE["instruction"],
                      "teacher": {"framework": "NVlabs/ASPIRE", "revision": ASPIRE, "backend": "Codex",
                                  "agent_program_sha256": program_hash, "adapter_sha256": sha(stage / "adapter.py")},
                      "hz": HZ, "units": "absolute radians", "ticks": len(session.frame_hashes),
                      "verdict": {"reason": score.reason or "program_ended_without_hold", "lift_m": score.max_lift_m,
                                  "hold_s": score.longest_hold_s, "original_clock_end_s": float(sim.env.data.time)},
                      "sha256": {f.name: sha(f) for f in stage.iterdir() if f.is_file()}}
            write_json(stage / "manifest.json", report)
            target = dest if ok else output / "rejected" / f"{case}-{program_hash[:12]}"
            target.parent.mkdir(exist_ok=True, parents=True)
            stage.rename(target)
            print(target, report["verdict"], flush=True)
            return ok
    finally:
        sim.env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("case", choices=BRANCHES)
    args = parser.parse_args()
    raise SystemExit(0 if collect(args.source, args.output, args.case) else 1)
