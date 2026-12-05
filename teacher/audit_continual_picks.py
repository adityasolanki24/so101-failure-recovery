"""Re-score both continual-learning experiments from logged 5 ms physics traces."""

import argparse
import json
from pathlib import Path

import numpy as np
from grounded_pick import COLORS, SPEC, instruction, layout
from scipy.stats import binomtest

from so101_recovery.volo.pick_gate import PickScore, digest
from so101_recovery.volo.teacher_off_eval import sha, write_json


def read(path):
    return json.loads(path.read_bytes())


def check_score(score, row):
    assert row["success"] == (score.reason == "lifted_and_held")
    assert row["reason"] == (score.reason or "timeout")
    assert np.isclose(row["hold_s"], score.longest_hold_s) and np.isclose(
        row["peak_lift_mm"], 1000 * score.max_lift_m
    )
    assert row["teacher_actions"] == 0


def score_grounded(path, row):
    with np.load(path) as z:
        assert sha(path) == row["trace_sha256"] and len(z["applied"]) == len(z["requested"]) == row["ticks"]
        assert z["camera_sha256"][0].tolist() == row["first_camera_sha256"]
        scores = {c: PickScore(row["initial_height_m"][c]) for c in COLORS}
        samples = z["physics"]
        np.testing.assert_allclose(np.diff(samples[:, 0]), 0.005, rtol=0, atol=1e-12)
        for j, c in enumerate(COLORS):
            for t, cmd, h, f, m in samples[:, [0, 1, 2 + 3 * j, 3 + 3 * j, 4 + 3 * j]]:
                scores[c].observe(t, h, bool(f), bool(m), cmd)
        assert [c for c in COLORS if scores[c].reason == "lifted_and_held"] == row["cubes_picked"]
        check_score(scores[row["target"]], row)


def paired(before, after):
    gains = sum(not a and b for a, b in zip(before, after, strict=True))
    losses = sum(a and not b for a, b in zip(before, after, strict=True))
    return {
        "before": sum(before),
        "after": sum(after),
        "n": len(before),
        "gains": gains,
        "losses": losses,
        "exact_p_two_sided": float(binomtest(gains, gains + losses, 0.5).pvalue) if gains + losses else 1.0,
    }


def grounding(out):
    arms = [*SPEC["model_order"], "permuted"]
    states = {arm: read(out / (arm + ".json")) for arm in SPEC["model_order"]}
    rows = []
    matrix = {arm: {c: [] for c in COLORS} for arm in arms}
    for i in range(SPEC["splits"]["blind"]):
        physical, pictures = set(), set()
        entry = {"scene": layout("blind", i)["id"], "seed": layout("blind", i)["seed"], "arms": {}}
        for arm in arms:
            entry["arms"][arm] = {}
            for k, c in enumerate(COLORS):
                folder = out / "blind" / arm / str(i) / c
                row = read(folder / "result.json")
                expected = instruction(COLORS[(k + 1) % 3] if arm == "permuted" else c)
                model = states["after-blue" if arm == "permuted" else arm]
                assert (
                    row["target"],
                    row["instruction"],
                    row["seed"],
                    row["scene"],
                    row["model_sha256"],
                ) == (c, expected, entry["seed"], entry["scene"], digest(model))
                score_grounded(folder / "trace.npz", row)
                physical.add(row["initial_state_sha256"])
                pictures.add(tuple(row["first_camera_sha256"]))
                matrix[arm][c].append(row["success"])
                entry["arms"][arm][c] = {
                    key: row[key]
                    for key in ["success", "reason", "peak_lift_mm", "hold_s", "cubes_picked", "trace_sha256"]
                }
        assert len(physical) == len(pictures) == 1
        entry.update(initial_state_sha256=physical.pop(), first_camera_sha256=pictures.pop())
        rows.append(entry)
    assert (
        len(
            {row["seed"] for row in rows}
            | {layout("acquisition", i)["seed"] for i in range(SPEC["splits"]["acquisition"])}
        )
        == len(rows) + SPEC["splits"]["acquisition"]
    )
    every = {arm: list(map(all, zip(*(matrix[arm][c] for c in COLORS), strict=True))) for arm in arms}
    counts = {arm: {c: sum(v) for c, v in matrix[arm].items()} for arm in arms}
    teaching = []
    for c in ("green", "blue"):
        for i in range(SPEC["splits"]["acquisition"]):
            p = out / c / str(i)
            m = read(p / "student/result.json")
            if m["success"]:
                continue
            r = read(p / "teacher/lesson.json")
            assert r["source_miss_trace"] == m["trace_sha256"] == sha(p / "student/trace.npz")
            assert r["trace_sha256"] == sha(p / "teacher/trace.npz")
            teaching.append(dict(color=c, **r))
    return {
        "protocol": "training/grounded_pick_protocol.json",
        "motor_sha256": states["red-parent"]["motor_sha256"],
        "checkpoints": {name: digest(state) for name, state in states.items()},
        "layouts": len(rows),
        "scores": counts,
        "all_three": {a: sum(s) for a, s in every.items()},
        "paired_all_three": paired(every["red-parent"], every["after-blue"]),
        "paired_by_color": {c: paired(matrix["red-parent"][c], matrix["after-blue"][c]) for c in COLORS},
        "acquisition_teacher_attempts": teaching,
        "action_evidence": "Archived traces contain the applied controls, target heights, bilateral contacts, camera hashes and clock.",
        "trials": rows,
    }


def recovery(out):
    counts, rows = {}, []
    for cohort, n in [("fit-check", 3), ("earlier", 1), ("transfer", 32)]:
        before, after = [], []
        for i in range(n):
            pair = {}
            for a in ("parent", "taught"):
                p = out / cohort / str(i) / a
                r = read(p / "result.json")
                assert (r["cohort"], r["index"], r["arm"]) == (cohort, i, a) and sha(p / "trace.npz") == r[
                    "trace_sha256"
                ]
                with np.load(p / "trace.npz") as trace:
                    score = PickScore(r["original_z"])
                    assert len(trace["requested"]) == len(trace["applied"]) == r["recovery_ticks"]
                    assert trace["camera_sha256"][0].tolist() == r["first_camera_sha256"]
                    for t, z, f, m, cmd in trace["physics"]:
                        score.observe(t, z, bool(f), bool(m), cmd)
                    check_score(score, r)
                pair[a] = r
            for key in ("source_snapshot", "initial_state_sha256", "first_camera_sha256", "original_z"):
                assert pair["parent"][key] == pair["taught"][key]
            before.append(pair["parent"]["success"])
            after.append(pair["taught"]["success"])
            rows.append(pair)
        counts[cohort] = paired(before, after)
    return {
        "protocol": "training/recovery_transfer_protocol.json",
        "adapter_sha256": sha(out / "adapter.npz"),
        "scores": counts,
        "trials": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=["grounding", "recovery"])
    parser.add_argument("run", type=Path)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    value = grounding(args.run) if args.experiment == "grounding" else recovery(args.run)
    write_json(args.receipt, value)
    print(json.dumps(value["scores"], indent=2))
