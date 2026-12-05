"""Continue the accepted live Codex recovery from its exact gated post-action state."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from aspire_pick import TeachingSession, write_json
from live_candidate import Recovery, V3
from record_hold_tail import ContinuingJudge
from so101_recovery.volo.pick_gate import GATE, GATE_SHA, PickScene, PickScore
from so101_recovery.volo.teacher_off_eval import sha


def record(source, output):
    m = json.loads((source / "manifest.json").read_bytes())
    parent = json.loads((source / "v3_metadata.json").read_bytes())
    if (m["schema"] != "so101.live_model_aspire_recovery.v1" or not m["verdict"]["success"]
            or m["layout_id"] != 2 or m["source"]["policy"] != V3 or m["gate_sha256"] != GATE_SHA
            or parent["success"] or parent["split"] != "development"):
        raise ValueError("Expected the successful live intervention on the V3 miss")
    for name, expected in m["sha256"].items():
        if sha(source / name) != expected:
            raise ValueError(f"Changed live source file {name}")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    sim = PickScene(2, hz=30, width=640, height=480)
    try:
        sim.restore_state(source / "v3_final_state.npz")
        relative = Recovery(sim)
        z0 = parent["initial_red_xyz_m"][2]
        score = PickScore(z0)
        physics = []
        first_train_state = None
        with np.load(source / "transitions.npz", allow_pickle=False) as r:
            for i in range(m["teacher_ticks"]):
                np.testing.assert_array_equal(sim.env.data.qpos[:6].astype(np.float32), r["observation.state"][i])
                if sim.env.data.time != r["observation_time_s"][i]:
                    raise ValueError("Live pre-action clock differs")
                physics.extend(sim.step(r["requested_action"][i], score))
                np.testing.assert_array_equal(sim.env.data.ctrl, r["action"][i])
                if sim.env.data.time != r["action_end_time_s"][i]:
                    raise ValueError("Live post-action clock differs")
                if i == 0:
                    first_train_state = sim.integration_state().astype("<f8")
        np.testing.assert_array_equal(physics, np.load(source / "physics.npy", allow_pickle=False))
        if score.reason != "lifted_and_held":
            raise ValueError("Original model-authored pick failed the independent gate")
        with TemporaryDirectory(dir=output.parent) as temp:
            stage = Path(temp) / "hold"
            stage.mkdir()
            sim.save_state(stage / "post_success_start.npz")
            start_hash = hashlib.sha256(sim.integration_state().astype("<f8").tobytes()).hexdigest()
            start = float(sim.env.data.time)
            np.save(stage / "first_training_state.npy", first_train_state)
            session = TeachingSession(relative, stage)
            session.score = ContinuingJudge(z0)
            target = sim.env.data.ctrl.copy()
            for _ in range(40):
                session.record_step(target)
            session.finish()
            recorded = np.array(session.physics)
            if not np.all((recorded[:, 1] - z0 >= GATE["lift_m"]) & (recorded[:, 2] == 1) & (recorded[:, 3] == 1)):
                raise ValueError("Lift or jaw support dropped during the measured hold")
            verify = PickScene(2, hz=30, width=640, height=480)
            try:
                verify.restore_state(stage / "post_success_start.npz")
                replay = []
                observer = ContinuingJudge(z0)
                with np.load(stage / "transitions.npz", allow_pickle=False) as tail:
                    for i, applied in enumerate(tail["action"]):
                        np.testing.assert_array_equal(verify.env.data.qpos[:6].astype(np.float32), tail["observation.state"][i])
                        np.testing.assert_array_equal(applied, target)
                        replay.extend(verify.step(applied, observer))
                np.testing.assert_array_equal(replay, recorded)
            finally:
                verify.env.close()
            out = {"schema": "so101.live_post_recovery_hold.v1", "source_manifest_sha256": sha(source / "manifest.json"),
                   "source_program_sha256": m["sha256"]["program.py"], "source_tick": m["teacher_ticks"],
                   "start_integration_sha256": start_hash, "gate_sha256": GATE_SHA, "ticks": 40,
                   "first_training_integration_sha256": hashlib.sha256(first_train_state.tobytes()).hexdigest(),
                   "observation_start_s": start, "end_clock_s": float(sim.env.data.time), "physics_samples": len(replay),
                   "min_lift_m": float(np.min(recorded[:, 1]) - z0), "bilateral_all_samples": True,
                   "sha256": {p.name: sha(p) for p in stage.iterdir() if p.is_file()}}
            write_json(stage / "manifest.json", out)
            stage.rename(output)
            print(json.dumps(out), flush=True)
    finally:
        sim.env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    record(args.source, args.output)
