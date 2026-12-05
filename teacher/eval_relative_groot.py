"""Score the state-relative GR00T against the historical absolute V3 on matched resets."""

import argparse
import json
from pathlib import Path

from eval_auxiliary import protocol, registered

from so101_recovery.volo.learned_client import LearnedPolicyClient
from so101_recovery.volo.pick_gate import LAYOUTS, digest
from so101_recovery.volo.teacher_off_eval import run, write_json

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs/evidence"
PLAN = ROOT / "training/groot_relative_v3_protocol.json"


def compare(row, baseline, *, wide):
    if row["seed"] != baseline["seed"] or row["initial_state_sha256"] != baseline["initial_state_sha256"]:
        raise ValueError(f"Reset differs from absolute V3 on layout {row['layout_id']}")
    if row["teacher_actions"] != 0:
        raise ValueError("Teacher action in native evaluation")
    fields = (
        "success",
        "reason",
        "max_lift_m",
        "longest_hold_s",
        "teacher_actions",
        "mcap_sha256",
        "model_queries",
    )
    original = (
        baseline["v3"]
        if wide
        else {
            "reason": baseline["v3_reason"],
            "max_lift_m": baseline["max_rise_mm"] / 1000,
            "longest_hold_s": baseline["longest_bilateral_hold_above_30mm_s"],
            "mcap_sha256": baseline["v3_mcap_sha256"],
            "teacher_actions": baseline["teacher_actions"],
        }
    )
    return {
        "layout_id": row["layout_id"],
        "seed": row["seed"],
        "initial_state_sha256": row["initial_state_sha256"],
        "split": row["split"],
        "absolute": {**original, "success": original["reason"] == "lifted_and_held"},
        "relative": {k: row[k] for k in fields},
    }


def evaluate(pin, out):
    main = json.loads((EVIDENCE / "groot-v3-evaluation.json").read_bytes())
    wide = json.loads((EVIDENCE / "groot-blind32-comparison.json").read_bytes())
    absolute_pin = main["serving_artifacts"]["selected"]
    if pin == absolute_pin:
        raise ValueError("Expected the trained relative model")
    source = LearnedPolicyClient(expected_artifact=pin)
    try:
        if source.metadata["artifact_identity"] != pin:
            raise ValueError("Served model differs from the verified training identity")
        main_rows = run(out / "original-layouts", list(LAYOUTS), source)
        geometry = protocol()
        with registered(geometry["layouts"]) as ids:
            wide_rows = run(out / "wide", ids, source)
    finally:
        source.close()
    base = {r["layout"]: r for r in main["layouts"]}
    bank = {r["layout_id"]: r for r in wide["layouts"]}
    rows = [compare(r, base[r["layout_id"]], wide=False) for r in main_rows]
    rows.extend(compare(r, bank[r["layout_id"]], wide=True) for r in wide_rows)
    scores = {}
    for split in ("development", "held_out", "auxiliary_evaluation"):
        cohort = [r for r in rows if r["split"] == split]
        scores[split] = {
            "layouts": len(cohort),
            **{arm: sum(r[arm]["success"] for r in cohort) for arm in ("absolute", "relative")},
        }
    if [r["layouts"] for r in scores.values()] != [7, 3, 32]:
        raise ValueError("Incomplete registered cohorts")
    write_json(
        out / "summary.json",
        {
            "protocol": PLAN.relative_to(ROOT).as_posix(),
            "protocol_sha256": digest(json.loads(PLAN.read_bytes())),
            "absolute_identity": absolute_pin,
            "relative_identity": pin,
            "scores": scores,
            "trials": rows,
        },
    )
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("pin", help="Verified relative serving artifact identity")
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    evaluate(args.pin, args.output)
