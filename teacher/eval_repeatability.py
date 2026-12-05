"""Three fresh GR00T trials per policy on each of two post-selected development layouts."""
import argparse
import json
from pathlib import Path

from so101_recovery.volo.learned_client import LearnedPolicyClient
from so101_recovery.volo.pick_gate import GATE, digest
from so101_recovery.volo.teacher_off_eval import contract, evaluate_layout_set, read_result, validate_admission, write_json

ROOT = Path(__file__).resolve().parents[1]
PRIOR = ROOT / "docs/evidence/groot-v3-evaluation.json"
SELECTION = ROOT / "docs/evidence/groot-repeatability-selection.json"
CONTROL = "a8033a13199114ec8be1f3e8d3fb0e68e98b5398a4151851d39681a35be95b28"
ARMS = ("v3", "original")
ORDER = (0, 1, 1, 0, 0, 1)


def protocol():
    prior = json.loads(PRIOR.read_text(encoding="utf8"))
    rows = [r for r in prior["layouts"] if r["v3_success"]]
    if [r["layout"] for r in rows] != [0, 1] or any(r["original_success"] or r["split"] != "development" for r in rows):
        raise ValueError("Post-selection differs from the two original V3 development wins")
    return {"schema": "so101.groot_post_selected_repeatability.v1", "control_contract_sha256": CONTROL,
            "gate_sha256": prior["gate_sha256"], "unit_profile_sha256": prior["unit_profile_sha256"],
            "primary_receipt_sha256": digest(prior), "artifacts": {"v3": prior["serving_artifacts"]["selected"],
                "original": prior["serving_artifacts"]["original"]}, "arm_order": list(ARMS), "layout_order_per_arm": list(ORDER),
            "layout_origins": {str(r["layout"]): {k:r[k] for k in ("initial_state_sha256", "original_mcap_sha256",
                                                                 "v3_mcap_sha256")} for r in rows},
            "analysis": "All fresh outcomes and success counts per policy per layout. The two layouts were selected "
                        "because V3 succeeded in its original development trial. Inference sampling is stochastic and "
                        "the server exposes no RNG seed. The four primary observations are excluded. "
                        "This check concerns repetition on these two fixed initial states."}


def verified():
    registered = json.loads(SELECTION.read_text(encoding="utf8"))
    if registered != protocol() or digest(contract()) != CONTROL:
        raise ValueError("Frozen repeatability protocol or original full-chunk control/physics changed")
    return registered


def slot_settings(p, arm, ordinal, policy):
    validate_admission(policy)
    if policy["artifact_identity"] != p["artifacts"][arm]:
        raise ValueError(f"Unexpected pinned checkpoint for {arm}")
    return {"schema": "so101.groot_repeatability_slot.v1", "gate": GATE, "contract": contract(), "policy": policy,
            "repeatability": {"protocol_sha256": digest(p), "arm": arm, "ordinal": ordinal,
                              "repetition": 1 + ordinal//2, "layout_id": ORDER[ordinal]}}


def slot_dir(root, arm, ordinal):
    return root / arm / f"trial-{ordinal+1:02d}-layout-{ORDER[ordinal]}"


def read_slot(root, p, arm, ordinal):
    d = slot_dir(root, arm, ordinal)
    r = json.loads((d / "run.json").read_text(encoding="utf8"))
    if r != slot_settings(p, arm, ordinal, r["policy"]):
        raise ValueError("Run manifest belongs to another policy, layout or repetition slot")
    id_ = ORDER[ordinal]
    result = read_result(d, id_, digest(r))
    original = p["layout_origins"][str(id_)]
    if (result["initial_state_sha256"] != original["initial_state_sha256"]
            or result["mcap_sha256"] in (original["original_mcap_sha256"], original["v3_mcap_sha256"])):
        raise ValueError("Repeat must contain a new recording from the exact primary home state")
    fields = ("layout_id", "initial_state_sha256", "success", "reason", "max_lift_m", "longest_hold_s",
              "control_ticks", "model_queries", "teacher_actions", "mcap_sha256")
    return {**r["repeatability"], **{k: result[k] for k in fields}}


def audit_arm(root, p, arm):
    return [read_slot(root, p, arm, n) for n in range(len(ORDER))]


def evaluate(root, p, arm):
    if arm == "original":
        audit_arm(root, p, "v3")
    missing = [n for n, id_ in enumerate(ORDER) if not (slot_dir(root, arm, n) / f"layout-{id_}").exists()]
    if missing:
        client = LearnedPolicyClient(expected_artifact=p["artifacts"][arm])
        try:
            for n, id_ in enumerate(ORDER):
                if n in missing:
                    evaluate_layout_set(slot_dir(root, arm, n), [id_], client, slot_settings(p, arm, n, client.metadata))
                read_slot(root, p, arm, n)
        finally:
            client.close()
    return audit_arm(root, p, arm)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="cmd", required=True)
    commands.add_parser("freeze")
    run = commands.add_parser("run")
    run.add_argument("--policy", choices=ARMS, required=True)
    run.add_argument("--root", required=True, type=Path)
    audit = commands.add_parser("audit")
    audit.add_argument("--root", required=True, type=Path)
    audit.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    if args.cmd == "freeze":
        with SELECTION.open("x", encoding="utf8", newline="\n") as f:
            f.write(json.dumps(protocol(), indent=2) + "\n")
        return
    p = verified()
    if args.cmd == "run":
        rows = evaluate(args.root, p, args.policy)
        print(f"{args.policy}: {sum(r['success'] for r in rows)}/{len(rows)} across the two post-selected layouts")
        return
    rows = [r for arm in ARMS for r in audit_arm(args.root, p, arm)]
    if len({r["mcap_sha256"] for r in rows}) != 12:
        raise ValueError("Expected 12 independent recordings")
    totals = {arm: {str(id_): sum(r["success"] for r in rows if r["arm"] == arm and r["layout_id"] == id_)
                     for id_ in (0, 1)} for arm in ARMS}
    write_json(args.out, {"protocol": p, "fresh_successes_out_of_three": totals, "trials": rows})
    print(json.dumps(totals, indent=2))


if __name__ == "__main__":
    main()
