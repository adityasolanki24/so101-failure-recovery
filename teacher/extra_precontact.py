"""Collect a separate ASPIRE suffix after an exact pre-contact base-policy prefix."""
import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
from mcap.reader import make_reader
from cap_harness import registry, runtime
from aspire_pick import ASPIRE, TeachingSession, qualifying_miss, write_json
from so101_recovery.volo.backend import JOINTS
from so101_recovery.volo.pick_gate import GATE, GATE_SHA, PickScene, PickScore
from so101_recovery.volo.teacher_off_eval import HEIGHT, HZ, WIDTH, sha

PREFIX_TICKS = {0: 15, 1: 30, 2: 45, 3: 15, 4: 30, 6: 45}
PROGRAM = Path(__file__).with_name("extra_pick.cap.py")


def replay_prefix(sim, episode, count):
    """Keep the original score origin and stop while neither jaw has touched the red block."""
    score = PickScore(float(sim.object_pos("red_block")[2]))
    with (episode / "episode.mcap").open("rb") as stream:
        for _, _, msg in make_reader(stream).iter_messages(topics=["/so101/control"]):
            row = json.loads(msg.data)
            if row["tick"] != sim.ticks:
                raise ValueError("Noncontiguous base-policy actions")
            samples = sim.step(row["applied_action_rad"], score)
            np.testing.assert_array_equal(samples, row["physics_samples"])
            np.testing.assert_array_equal(sim.env.data.qpos[:6], row["state_after_rad"])
            if score.reason or score.closed or any(s[2] or s[3] for s in samples):
                raise ValueError("Prefix reached closure, jaw contact or a terminal outcome")
            if sim.ticks == count:
                return score
    raise ValueError("Incomplete prefix")


def collect(baseline, starts, output, layout, program=PROGRAM):
    count = PREFIX_TICKS[layout]
    original, settings = qualifying_miss(baseline, layout)
    selected = json.loads((starts / "manifest.json").read_text())
    branch = next(b for b in selected["branches"] if b["layout_id"] == layout)
    snapshot = starts / branch["snapshot"]
    if (selected["gate_sha256"] != GATE_SHA or branch["completed_base_actions"] != count
            or sha(snapshot) != branch["snapshot_sha256"] or original["mcap_sha256"] != branch["source_mcap_sha256"]):
        raise ValueError("Branch snapshot or base recording differs from the staged source")
    accepted = output / "accepted" / f"layout-{layout}"
    if accepted.exists():
        raise FileExistsError(accepted)
    output.mkdir(parents=True, exist_ok=True)
    sim = PickScene(layout, hz=HZ, width=WIDTH, height=HEIGHT)
    try:
        initial = hashlib.sha256(sim.integration_state().astype("<f8").tobytes()).hexdigest()
        if original["initial_state_sha256"] != initial or branch["source_initial_state_sha256"] != initial:
            raise ValueError("Original integration state differs")
        score = replay_prefix(sim, baseline / f"layout-{layout}", count)
        state = sim.integration_state().astype("<f8")
        with np.load(snapshot, allow_pickle=False) as staged:
            np.testing.assert_array_equal(staged["state"], state)
        state_hash = hashlib.sha256(state.tobytes()).hexdigest()
        with tempfile.TemporaryDirectory(dir=output) as tmp:
            stage = Path(tmp) / accepted.name
            stage.mkdir()
            shutil.copyfile(snapshot, stage / "precontact_state.npz")
            shutil.copyfile(program, stage / "program.py")
            session = TeachingSession(sim, stage)
            session.score = score
            tools = registry.ToolRegistry(public_extension_allowlist=[])
            for method in (session.localize_object, session.move_to_pose):
                tools.register(method, layer="embodiment", capability="so101_sim", public=True)
            outcome = runtime.ProgramExecutor(tools).execute_program(program.read_text(encoding="utf8"))
            trace = [{"tool": call.tool, "ok": call.ok, "inputs": dict(call.inputs_summary),
                      "error": call.error_message} for call in outcome.calls]
            write_json(stage / "aspire_trace.json", {"calls": trace, "localizations": session.localizations,
                       "error": str(outcome.error) if outcome.error else None})
            session.finish()
            passed = outcome.ok and score.reason == "lifted_and_held"
            files = ["precontact_state.npz", "program.py", "aspire_trace.json", "transitions.npz",
                     "physics.npy", "rgb_sha256.json"]
            manifest = {
                "schema": "so101.aspire_precontact.v1", "layout_id": layout, "split": "development", "approved": passed,
                "start": "baseline_precontact_state", "initial_state_sha256": initial, "gate_sha256": GATE_SHA,
                "offset_integration_state_sha256": state_hash, "source_tick_offset": count,
                "observation_start_s": branch["simulation_time_s"], "branch_snapshot_sha256": sha(snapshot),
                "baseline": {"policy": settings["policy"], **original}, "instruction": GATE["instruction"], "hz": HZ,
                "joint_order": list(JOINTS), "units": "absolute radians", "ticks": len(session.frame_hashes),
                "teacher": {"framework": "NVlabs/ASPIRE", "revision": ASPIRE, "backend": "Codex",
                            "adapter_sha256": sha(Path(__file__)), "station_sha256": sha(Path(__file__).with_name("aspire_pick.py")),
                            "agent_program_sha256": sha(program)},
                "verdict": {"reason": score.reason or "program_ended_without_hold", "lift_m": score.max_lift_m,
                            "hold_s": score.longest_hold_s, "original_clock_end_s": float(sim.env.data.time)},
                "sha256": {filename: sha(stage / filename) for filename in files},
            }
            write_json(stage / "manifest.json", manifest)
            target = accepted if passed else output / "rejected" / f"layout-{layout}-{sha(program)[:12]}"
            target.parent.mkdir(exist_ok=True, parents=True)
            stage.rename(target)
            print(target, manifest["verdict"], flush=True)
            return passed
    finally:
        sim.env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("starts", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--layout", type=int, choices=list(PREFIX_TICKS), required=True)
    parser.add_argument("--program", type=lambda p: Path(p).resolve(), default=PROGRAM,
                        choices=[PROGRAM, Path(__file__).with_name("corner_grasp.cap.py"), Path(__file__).with_name("pick_red.cap.py")])
    args = parser.parse_args()
    raise SystemExit(0 if collect(args.baseline, args.starts, args.output, args.layout, args.program) else 1)
