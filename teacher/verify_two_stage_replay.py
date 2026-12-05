"""Replay the original GR00T attempt and its learned recovery in one continuous MuJoCo scene."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from aux_scenes import evaluation_scene
from eval_auxiliary import registered
from live_teacher_off import integration_sha

from so101_recovery.volo.episode_log import read_mcap
from so101_recovery.volo.pick_gate import GATE, PickScene, PickScore
from so101_recovery.volo.teacher_off_eval import HEIGHT, HZ, WIDTH, sha, write_json


def replay(job):
    i, source, recoveries = job
    row = evaluation_scene(i)
    p = source / f"layout-{row['id']}"
    m = json.loads((p / "metadata.json").read_bytes())
    f = recoveries / "transfer" / str(i) / "parent"
    r = json.loads((f / "result.json").read_bytes())
    if sha(p / "episode.mcap") != m["mcap_sha256"] or sha(f / "trace.npz") != r["trace_sha256"]:
        raise ValueError("Changed recording")
    with registered([row]):
        sim = PickScene(row["id"], hz=HZ, width=WIDTH, height=HEIGHT)
    try:
        if integration_sha(sim) != m["initial_state_sha256"]:
            raise ValueError("Original initial state differs")
        score = PickScore(m["initial_red_xyz_m"][2])
        for _, _, control in read_mcap(p / "episode.mcap", ["/so101/control"]):
            actual = sim.step(control["requested_action_rad"], score)
            np.testing.assert_array_equal(actual, control["physics_samples"])
        if m["success"] or score.reason == "lifted_and_held":
            raise ValueError("An original GR00T miss is required")
        with np.load(p / "final_state.npz") as z:
            np.testing.assert_array_equal(sim.integration_state(), z["state"])
        first_ticks = sim.ticks
        first_end = float(sim.env.data.time)
        # Match the registered handoff's forward-kinematics refresh at the same instant.
        import mujoco

        mujoco.mj_forward(sim.env.model, sim.env.data)
        if integration_sha(sim) != r["initial_state_sha256"]:
            raise ValueError("Handoff state differs after replaying all original commands")
        second = PickScore(m["initial_red_xyz_m"][2])

        class Judge:
            @property
            def reason(self):
                return second.reason

            def observe(self, t, *sample):
                second.observe(t, *sample)
                if not second.reason and t >= first_end + GATE["horizon_s"] - 1e-10:
                    second.reason = "timeout"

        judge = Judge()
        with np.load(f / "trace.npz") as z:
            actual_physics = []
            queries = dict(zip(z["query_ticks"], z["camera_sha256"], strict=True))
            for a, applied in zip(z["requested"], z["applied"], strict=True):
                if sim.ticks in queries:
                    obs = sim.frames()
                    expected = queries[sim.ticks]
                    assert [
                        hashlib.sha256(obs[c].tobytes()).hexdigest() for c in ("overhead", "wrist")
                    ] == list(expected)
                actual_physics.extend(sim.step(a, judge))
                np.testing.assert_array_equal(sim.env.data.ctrl, applied)
            np.testing.assert_array_equal(actual_physics, z["physics"])
        assert (second.reason == "lifted_and_held") == r["success"] and second.reason == r["reason"]
        return {
            "layout": row["id"],
            "source_mcap_sha256": m["mcap_sha256"],
            "recovery_trace_sha256": r["trace_sha256"],
            "matched_handoff_state": r["initial_state_sha256"],
            "original_ticks": first_ticks,
            "recovery_ticks": sim.ticks - first_ticks,
            "original_success": False,
            "recovery_success": r["success"],
            "handoff_s": first_end,
            "end_s": float(sim.env.data.time),
            "recovery_lift_mm": r["peak_lift_mm"],
        }
    finally:
        sim.env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "recoveries", "receipt"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        trials = list(pool.map(replay, [(i, args.source, args.recoveries) for i in range(32)]))
    result = {
        "method": "Deterministic replay from home of all recorded native GR00T V3 commands, then all learned visual fallback commands in the same live MuJoCo scene. All original and recovery physics samples and every recovery query camera pair matched their recordings.",
        "additional_budget_s": GATE["horizon_s"],
        "teacher_actions": 0,
        "original_picks": 0,
        "recovered": sum(r["recovery_success"] for r in trials),
        "trials": trials,
    }
    write_json(args.receipt, result)
    print(
        f"Verified original and recovery phases for all 32 attempts. Picks after fallback: {result['recovered']}."
    )
