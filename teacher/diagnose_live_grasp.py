"""Branch a recorded V5 trial at contact and test two ASPIRE recovery programs."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np

from aspire_pick import TeachingSession, write_json
from live_candidate import Recovery, execute_program
from live_teacher_off import LESSON, OUTPUT, PROTOCOL, integration_sha, scene, validate_trial
from so101_recovery.volo.episode_log import read_mcap
from so101_recovery.volo.pick_gate import GATE, GATE_SHA, PickScore
from so101_recovery.volo.teacher_off_eval import sha

V5 = "sha256:b9e3285787df2da04e976b7b5d59b1f205f647ce6725e47dc8875592f7c1970f"
REGRASP_PROGRAM_SHA = "4e519ec81af895b9bf8d0c00ddf7ce8483e842bf2ab9b3e4c074388dbf12c931"
DIRECT = """x, y, z = get_robot_state()['tool_position_m']
move_to_pose((x, y, z + 0.010), gripper_rad=-0.13, seconds=0.50)
move_to_pose((x, y, z + 0.050), gripper_rad=-0.13, seconds=1.10)
move_to_pose((x, y, z + 0.050), gripper_rad=-0.13, seconds=0.70)
"""


class DiagnosticSession(TeachingSession):
    """Record controls and physics. Only the regrasp tool requests RGB-D."""
    def record_step(self, action):
        self.rows["requested_action"].append(np.asarray(action).copy())
        self.physics.extend(self.sim.step(action, self.score))
        self.rows["action"].append(self.sim.env.data.ctrl.copy())


def save_branch(folder, destination, slot):
    verified = validate_trial(folder, "v5", V5, slot)
    if verified["success"] or verified["teacher_actions"]:
        raise ValueError("The diagnostic requires a genuine teacher-off V5 miss")
    rows = [r for _, _, r in read_mcap(folder / "episode.mcap", ["/so101/control"])]
    samples = [s for row in rows for s in row["physics_samples"]]
    target = next((s for s in samples if s[2] and s[3]), None)
    rule = "first simultaneous force-bearing jaw contact"
    if target is None:
        target = next(s for s in samples if s[4] < GATE["closed_cmd_aperture"])
        rule = "first closure command in trial without bilateral contact"

    class StopAtSample:
        reason = None

        def observe(self, t, *fields):
            if t == target[0]:
                self.reason = "takeover"

    with scene() as sim:
        stop = StopAtSample()
        for row in rows:
            actual = sim.step(row["requested_action_rad"], stop)
            np.testing.assert_array_equal(actual, row["physics_samples"][:len(actual)])
            if stop.reason:
                np.testing.assert_array_equal(actual[-1], target)
                sim.save_state(destination)
                return {"rule": rule, "source_mcap_sha256": sha(folder / "episode.mcap"),
                        "source_control_tick": row["tick"], "takeover_physics_sample": target,
                        "integration_sha256": integration_sha(sim)}
    raise ValueError("Failed to reproduce the specified takeover")


def evaluate(snapshot, code, directory, state_pin):
    directory.mkdir()
    (directory / "program.py").write_text(code, encoding="utf8")
    with scene(restore=False) as sim:
        sim.restore_state(snapshot)
        if integration_sha(sim) != state_pin:
            raise ValueError("Branch starting integration state differs")
        session = DiagnosticSession(Recovery(sim), directory)
        session.score = PickScore(PROTOCOL["original_red_z_m"])
        result = execute_program(session, code)
        np.savez_compressed(directory / "trace.npz", requested=session.rows["requested_action"],
                            applied=session.rows["action"], physics=session.physics)
        report = {"success": bool(result.ok and session.score.reason == "lifted_and_held"),
                  "reason": session.score.reason or "program_finished_without_hold",
                  "error": str(result.error) if result.error else None,
                  "rise_m": session.score.max_lift_m, "hold_s": session.score.longest_hold_s,
                  "controls": session.sim.ticks, "final_integration_sha256": integration_sha(sim),
                  "rgbd_localizations": session.localizations}
    with scene(restore=False) as replay:
        replay.restore_state(snapshot)
        judge = PickScore(PROTOCOL["original_red_z_m"])
        with np.load(directory / "trace.npz", allow_pickle=False) as trace:
            physics = []
            for command, applied in zip(trace["requested"], trace["applied"], strict=True):
                physics.extend(replay.step(command, judge))
                np.testing.assert_array_equal(replay.env.data.ctrl, applied)
            np.testing.assert_array_equal(physics, trace["physics"])
        if (integration_sha(replay) != report["final_integration_sha256"] or
                (judge.reason or "program_finished_without_hold") != report["reason"]):
            raise ValueError("Independent rollout differs")
    report.update(program_sha256=sha(directory / "program.py"), trace_sha256=sha(directory / "trace.npz"))
    return report


def diagnose(source, lesson, out):
    manifest = json.loads((lesson / "manifest.json").read_bytes())
    if (not manifest["verdict"]["success"] or sha(lesson / "program.py") != manifest["sha256"]["program.py"]
            or manifest["sha256"]["program.py"] != REGRASP_PROGRAM_SHA):
        raise ValueError("Expected the original verified model-authored camera-guided regrasp")
    codes = {"direct_lift": DIRECT, "camera_regrasp": (lesson / "program.py").read_text(encoding="utf8")}
    out.mkdir(parents=True, exist_ok=False)
    report = {"schema": "so101.v5_grasp_diagnostic.v1", "source_checkpoint": V5, "gate_sha256": GATE_SHA,
              "split": "development", "layout": 2, "training_examples": 0, "trials": []}
    for slot in (1, 2, 3):
        trial = out / f"trial-{slot}"
        trial.mkdir()
        snapshot = trial / "takeover.npz"
        origin = save_branch(source / f"trial-{slot}", snapshot, slot)
        branches = {name: evaluate(snapshot, code, trial / name, origin["integration_sha256"])
                    for name, code in codes.items()}
        report["trials"].append({"slot": slot, "origin": origin, "branches": branches})
        write_json(out / "summary.json", report)
    return report


def record_approved(diagnostic, output, lesson):
    """Capture aligned images and commands for the three successful teacher interventions."""
    result = json.loads((diagnostic / "summary.json").read_bytes())
    if (result["source_checkpoint"] != V5 or result["gate_sha256"] != GATE_SHA
            or [r["slot"] for r in result["trials"]] != [1, 2, 3]):
        raise ValueError("Unexpected diagnostic cohort")
    output.mkdir(parents=True, exist_ok=False)
    for row in result["trials"]:
        origin = diagnostic / f"trial-{row['slot']}"
        target = output / origin.name
        target.mkdir()
        previous = row["branches"]["camera_regrasp"]
        if (not previous["success"] or previous["program_sha256"] != REGRASP_PROGRAM_SHA
                or sha(origin / "camera_regrasp/trace.npz") != previous["trace_sha256"]):
            raise ValueError("Expected the verified successful regrasp")
        with scene(restore=False) as sim:
            sim.restore_state(origin / "takeover.npz")
            if integration_sha(sim) != row["origin"]["integration_sha256"]:
                raise ValueError("Learner state differs from the approved branch")
            session = TeachingSession(Recovery(sim), target)
            session.score = PickScore(PROTOCOL["original_red_z_m"])
            code = origin / "camera_regrasp/program.py"
            if sha(code) != REGRASP_PROGRAM_SHA:
                raise ValueError("Recovery program changed")
            program = execute_program(session, code.read_text(encoding="utf8"))
            if not program.ok or session.score.reason != "lifted_and_held":
                raise ValueError("Teacher did not reproduce its pick")
            with np.load(origin / "camera_regrasp/trace.npz") as trace:
                np.testing.assert_array_equal(session.rows["action"], trace["applied"])
                np.testing.assert_array_equal(session.physics, trace["physics"])
            session.finish()
            for name in ("program.py", "response.json", "authorship.json"):
                shutil.copyfile(lesson / name, target / name)
            if sha(target / "program.py") != REGRASP_PROGRAM_SHA:
                raise ValueError("Model authorship archive does not match the replayed teacher")
            shutil.copyfile(origin / "takeover.npz", target / "takeover.npz")
            write_json(target / "failure.json", row["origin"])
            write_json(target / "aspire_trace.json", {"calls": [
                {"tool": c.tool, "ok": c.ok, "inputs": dict(c.inputs_summary), "error": c.error_message}
                for c in program.calls], "localizations": session.localizations})
            manifest = {"schema": "so101.grasp_branch_demo.v1", "layout_id": 2, "split": "development",
                        "model": "gpt-6.2-astra", "source_policy": V5, "source": row["origin"],
                        "slot": row["slot"], "gate_sha256": GATE_SHA,
                        "verdict": {"success": True, "reason": session.score.reason, "lift_m": session.score.max_lift_m,
                                    "hold_s": session.score.longest_hold_s},
                        "program_origin": "Reused the verified model-authored V3 layout-2 revision on a new V5 state",
                        "teacher_ticks": session.sim.ticks, "sha256": {f.name: sha(f) for f in target.iterdir() if f.is_file()}}
            write_json(target / "manifest.json", manifest)
    return {"episodes": len(result["trials"]), "output": str(output)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--source", type=Path, default=OUTPUT / "v5")
    parser.add_argument("--lesson", type=Path, default=LESSON)
    parser.add_argument("--record-approved", type=Path, help="Record the approved branches from this completed diagnostic")
    args = parser.parse_args()
    result = record_approved(args.record_approved, args.out, args.lesson) if args.record_approved else diagnose(args.source, args.lesson, args.out)
    print(json.dumps(result, indent=2))
