"""Record and independently replay first-attempt ASPIRE auxiliary training demonstrations."""
import argparse
import hashlib
import json
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np
from cap_harness import registry, runtime

from aspire_pick import ASPIRE, TeachingSession, module_hash, write_json
from aux_expansion_seeds import SHA256 as EXPANSION_SHA
from aux_scenes import SPLIT_SHA, training_scene
from so101_recovery.volo.learned_client import LEGACY_PROFILE, unit_profile_metadata
from so101_recovery.volo.pick_gate import GATE, GATE_SHA, LAYOUTS, PickScene, PickScore
from so101_recovery.volo.teacher_off_eval import HZ, HEIGHT, WIDTH, sha

PROGRAM = Path(__file__).with_name("aux_pick.cap.py")


class FullPeriod:
    reason = None

    def __init__(self, score):
        self.score = score

    def observe(self, *sample):
        self.score.observe(*sample)


class AuxScene(PickScene):
    def __init__(self, index):
        layout = training_scene(index)
        key = layout["id"]
        if key in LAYOUTS:
            raise ValueError("Auxiliary layout ID is already in use")
        LAYOUTS[key] = layout
        try:
            super().__init__(key, hz=HZ, width=WIDTH, height=HEIGHT)
        finally:
            del LAYOUTS[key]

    def step(self, action, score):
        # Finish every 30 Hz command period, including the period in which the judge first passes.
        return super().step(action, FullPeriod(score))


def check_replay(folder, index, gate_tick, count, initial_state_hash):
    scene = AuxScene(index)
    try:
        if initial_hash(scene) != initial_state_hash:
            raise ValueError("Fresh simulation state differs from recording")
        score = PickScore(float(scene.object_pos(GATE["target"])[2]))
        recorded = np.load(folder / "physics.npy", allow_pickle=False)
        with np.load(folder / "transitions.npz", allow_pickle=False) as z:
            offset = 0
            for i in range(count):
                np.testing.assert_array_equal(scene.env.data.qpos[:6].astype(np.float32), z["observation.state"][i])
                if float(scene.env.data.time) != z["observation_time_s"][i]:
                    raise ValueError("Sensor time differs")
                samples = np.array(scene.step(z["requested_action"][i], score))
                np.testing.assert_array_equal(scene.env.data.ctrl, z["action"][i])
                np.testing.assert_array_equal(samples, recorded[offset:offset + len(samples)])
                offset += len(samples)
                if float(scene.env.data.time) != z["action_end_time_s"][i]:
                    raise ValueError("Command end differs")
                if i + 1 < gate_tick and score.reason is not None:
                    raise ValueError("Verifier ended before recorded successful pick")
                if i + 1 >= gate_tick and score.reason != "lifted_and_held":
                    raise ValueError("Verifier missed the 5 ms lift and hold gate")
                if i >= gate_tick:
                    np.testing.assert_array_equal(z["action"][i], z["action"][gate_tick - 1])
                    if not np.all((samples[:, 1] - score.initial_z >= GATE["lift_m"]) &
                                  (samples[:, 2] == 1) & (samples[:, 3] == 1)):
                        raise ValueError("Block lost lift or bilateral support during the hold")
            if count != gate_tick + 40 or offset != len(recorded):
                raise ValueError("Incomplete post-success hold or unexpected physics samples")
        return {"physics_samples": offset, "gate_tick": gate_tick, "verified_hold_ticks": 40,
                "lift_m": score.max_lift_m, "hold_s": score.longest_hold_s}
    finally:
        scene.env.close()


def initial_hash(scene):
    return hashlib.sha256(scene.integration_state().astype("<f8").tobytes()).hexdigest()


def collect(args):
    output, index = args
    name = f"scene-{index:03d}"
    if any((output / kind / name).exists() for kind in ("accepted", "rejected")):
        raise FileExistsError(name)
    scene = AuxScene(index)
    try:
        with TemporaryDirectory(dir=output) as tmp:
            stage = Path(tmp) / name
            stage.mkdir()
            shutil.copyfile(PROGRAM, stage / "program.py")
            session = TeachingSession(scene, stage)
            registry_ = registry.ToolRegistry(public_extension_allowlist=[])
            for tool in (session.localize_object, session.move_to_pose):
                registry_.register(tool, layer="embodiment", capability="so101_sim", public=True)
            start = initial_hash(scene)
            scene.save_state(stage / "initial_state.npz")
            result = runtime.ProgramExecutor(registry_).execute_program((stage / "program.py").read_text(encoding="utf8"))
            gate_tick = scene.ticks
            pass_before_tail = result.ok and session.score.reason == "lifted_and_held"
            approved = False
            replay = None
            reason = session.score.reason or "program_ended_without_hold"
            if pass_before_tail:
                target = scene.env.data.ctrl.copy()
                n = len(session.physics)
                for _ in range(40):
                    session.record_step(target)
                samples = np.array(session.physics[n:])
                approved = bool(np.all((samples[:, 1] - session.score.initial_z >= GATE["lift_m"]) &
                                       (samples[:, 2] == 1) & (samples[:, 3] == 1)))
                if not approved:
                    reason = "unstable_post_success_hold"
            session.finish()
            if approved:
                replay = check_replay(stage, index, gate_tick, scene.ticks, start)
            write_json(stage / "aspire_trace.json", {"calls": [{"tool": c.tool, "ok": c.ok, "inputs": dict(c.inputs_summary),
                       "error": c.error_message} for c in result.calls], "localizations": session.localizations,
                       "error": str(result.error) if result.error else None})
            write_json(stage / "manifest.json", {
                "schema": "so101.auxiliary_expert.v1", "source_kind": "auxiliary_synthetic_expert_first_attempt",
                "split": "auxiliary_training", "matched_prior_miss": False, "approved": approved,
                "scene": scene.layout, "split_sha256": SPLIT_SHA if index < 32 else EXPANSION_SHA, "gate_sha256": GATE_SHA,
                "initial_state_sha256": start, "hz": HZ, "dt_s": scene.dt, "mujoco_version": mujoco.__version__,
                "units": "absolute radians", "model_conversion": unit_profile_metadata(LEGACY_PROFILE),
                "cameras": {"overhead": "camera_0", "wrist": "camera_1"}, "instruction": GATE["instruction"],
                "teacher": {"framework": "NVlabs/ASPIRE", "revision": ASPIRE, "backend": "Codex",
                            "runtime_source_sha256": module_hash(runtime), "program_sha256": sha(stage / "program.py"),
                            "collector_sha256": sha(Path(__file__)), "generator_sha256": sha(Path(__file__).with_name("aux_scenes.py")),
                            "station_sha256": sha(Path(__file__).with_name("aspire_pick.py"))},
                "ticks": scene.ticks, "ticks_to_gate_or_end": gate_tick, "ticks_after_success": scene.ticks - gate_tick,
                "verdict": {"reason": reason, "lift_m": session.score.max_lift_m, "hold_s": session.score.longest_hold_s},
                "independent_replay": replay, "sha256": {p.name: sha(p) for p in stage.iterdir() if p.is_file()}})
            dest = output / ("accepted" if approved else "rejected") / name
            dest.parent.mkdir(exist_ok=True, parents=True)
            stage.rename(dest)
            print(name, reason, scene.ticks, flush=True)
    finally:
        scene.env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--cohort", choices=("primary", "expansion"), default="primary")
    parser.add_argument("--indices", type=int, choices=range(96), nargs="+")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cohort = range(32) if args.cohort == "primary" else range(32, 96)
    indices = args.indices if args.indices is not None else list(cohort)
    if len(set(indices)) != len(indices) or not set(indices) <= set(cohort):
        parser.error("Expected distinct training indices within the selected cohort")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(collect, [(args.output, i) for i in indices]))
