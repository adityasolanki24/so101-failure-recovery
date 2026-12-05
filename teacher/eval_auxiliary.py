"""Full teacher-off comparison on the 32 pre-registered auxiliary evaluation seeds."""
import argparse
from contextlib import contextmanager
import hashlib
from itertools import combinations
import json
from pathlib import Path
import re

import aux_scenes
from scipy.stats import binomtest
from so101_recovery.volo.learned_client import LearnedPolicyClient
from so101_recovery.volo.pick_gate import GATE, LAYOUTS, digest
from so101_recovery.volo.teacher_off_eval import contract, evaluate_layout_set, read_result, validate_admission, write_json

SPLIT_SHA = "19179da97aa1418ed4d6c7565657228458f07bfaaa2c6c80d25b66d97b58ddf2"
LAYOUT_SET_SHA = "2d178f319e0f16f12171f1f7ddb7184d9513bc6f8e5f4188a9b230d113de8272"
SCHEMA = "so101.auxiliary_blind_eval.v1"
BASE = "sha256:04a1e21e24989cd7a80ba978dc6203462c37c0b8074dd815ec5d8a3e8f7bd3e2"
V3 = "sha256:539008dd5a7d2a9fe2a2277c62557e58d3288af1aaa6847b789777213b6fb2b2"
NAMES = ("original", "v3", "v4")


@contextmanager
def registered(layouts):
    keys = [row["id"] for row in layouts]
    if len(set(keys)) != len(keys) or any(key in LAYOUTS for key in keys):
        raise ValueError("Auxiliary IDs overlap an existing layout")
    LAYOUTS.update(zip(keys, layouts, strict=True))
    try:
        yield keys
    finally:
        for key in keys:
            del LAYOUTS[key]


def protocol():
    manifest_text = aux_scenes.SPLIT.read_text(encoding="utf-8")
    if hashlib.sha256(manifest_text.encode()).hexdigest() != SPLIT_SHA:
        raise ValueError("Auxiliary seed manifest changed after pre-registration")
    seeds = json.loads(manifest_text)
    if len(seeds["evaluation"]) != 32 or len(set(seeds["evaluation"] + seeds["train"])) != 64:
        raise ValueError("Expected 32 distinct evaluation seeds disjoint from 32 training seeds")
    layouts = [aux_scenes.evaluation_scene(i) for i in range(32)]
    if (any(row["split"] != "auxiliary_evaluation" or row["index"] != i or row["id"] != 20000+i
            or row["seed"] != seeds["evaluation"][i] for i, row in enumerate(layouts))
            or len({tuple(r["grid_cell"]) for r in layouts}) != 32):
        raise ValueError("Generated layout identity differs from frozen seed, index or grid")
    if digest(layouts) != LAYOUT_SET_SHA:
        raise ValueError("Blind layout geometry changed after pre-registration")
    return {"schema": SCHEMA, "gate": GATE, "contract": contract(), "split_sha256": SPLIT_SHA,
            "layout_set_sha256": LAYOUT_SET_SHA, "layouts": layouts}


def run(output, settings, policy):
    validate_admission(policy.metadata)
    with registered(settings["layouts"]) as ids:
        rows = evaluate_layout_set(output, ids, policy, {**settings, "policy": policy.metadata})
    return {"successes": sum(r["success"] for r in rows), "trials": len(rows), "teacher_actions": sum(r["teacher_actions"] for r in rows)}


def selection(v4):
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", v4) or v4 in (BASE, V3):
        raise ValueError("A distinct immutable v4 serving artifact is required before blind evaluation")
    return {"schema": "so101.blind_selection.v1", "layout_set_sha256": LAYOUT_SET_SHA, "split_sha256": SPLIT_SHA,
            "artifacts": dict(zip(NAMES, (BASE,V3,v4), strict=True)),
            "recipe": "v4 starts from the same v2 parent with the v3 optimizer schedule and adds the 32 auxiliary training scenes",
            "protocol": "one full-chunk teacher-off pick attempt per checkpoint per seed; no retries after a scored attempt",
            "analysis": "paired gains/losses on identical seeds; per-policy exact binomial 95% intervals"}


def aggregate(results):
    totals = {}
    pairs = {}
    for name in NAMES:
        count = sum(row[name]["success"] for row in results)
        n = len(results)
        ci = binomtest(count, n).proportion_ci(confidence_level=.95, method="exact")
        totals[name] = {"successes":count, "trials":n, "rate":count/n, "binomial_95pct":[ci.low,ci.high]}
    for a, b in combinations(NAMES, 2):
        gained = sum(row[b]["success"] and not row[a]["success"] for row in results)
        lost = sum(row[a]["success"] and not row[b]["success"] for row in results)
        pairs[f"{a}_to_{b}"] = {"gained":gained, "lost":lost, "rate_delta":(gained-lost)/len(results)}
    return totals, pairs


def compare(directories, settings):
    runs = {name:json.loads((d / "run.json").read_text()) for name,d in directories.items()}
    for name, r in runs.items():
        if ({k:v for k,v in r.items() if k != "policy"} != settings
                or r["policy"]["artifact_identity"] != settings["selection"]["artifacts"][name]):
            raise ValueError("Comparison requires the same frozen scenes, selected checkpoints and full control protocol")
        validate_admission(r["policy"])
    results = []
    with registered(settings["layouts"]) as ids:
        for i, key in enumerate(ids):
            rows = {name:read_result(d, key, digest(runs[name])) for name,d in directories.items()}
            if len({r["initial_state_sha256"] for r in rows.values()}) != 1:
                raise ValueError(f"Different initial simulator state at blind index {i}")
            results.append({"index":i,"seed":rows["original"]["seed"],**rows})
    totals,pairs = aggregate(results)
    return {"schema":"so101.auxiliary_blind_comparison.v1", "layout_set_sha256":settings["layout_set_sha256"],
            "split_sha256":SPLIT_SHA, "selection":settings["selection"], "totals":totals, "paired":pairs,
            "interval_assumption":"Clopper-Pearson intervals describe binomial sampling uncertainty under independent draws with a common success probability. The 32 fixed layouts are stratified; the exact empirical counts apply to this test set.",
            "results":results}


def public_receipt(comparison):
    """Keep paired first-attempt outcomes and recording hashes for independent lookup."""
    receipt = {k: v for k, v in comparison.items() if k != "results"}
    receipt["schema"] = "so101.auxiliary_blind_receipt.v1"
    receipt["full_comparison_sha256"] = digest(comparison)
    receipt["layouts"] = []
    for result in comparison["results"]:
        entry = {"layout_id": result["original"]["layout_id"], "seed": result["seed"],
                 "initial_state_sha256": result["original"]["initial_state_sha256"]}
        for name in NAMES:
            r = result[name]
            entry[name] = {k: r[k] for k in ("reason", "max_lift_m", "longest_hold_s", "teacher_actions", "mcap_sha256")}
        receipt["layouts"].append(entry)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="operation", required=True)
    freeze = sub.add_parser("freeze")
    freeze.add_argument("--v4-artifact", required=True)
    freeze.add_argument("--out", required=True, type=Path)
    evaluate = sub.add_parser("run")
    evaluate.add_argument("--out", required=True, type=Path)
    evaluate.add_argument("--policy", required=True, choices=NAMES)
    evaluate.add_argument("--selection", required=True, type=Path)
    paired = sub.add_parser("compare")
    for name in NAMES:
        paired.add_argument(name, type=Path)
    paired.add_argument("--selection", required=True, type=Path)
    paired.add_argument("--out", required=True, type=Path)
    paired.add_argument("--receipt", type=Path, help="Compact paired outcomes and MCAP digests")
    args = parser.parse_args()
    if args.operation == "freeze":
        chosen = selection(args.v4_artifact)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8") as out:
            json.dump(chosen, out, indent=2)
            out.write("\n")
        return
    chosen = json.loads(args.selection.read_text(encoding="utf-8"))
    if chosen != selection(chosen["artifacts"]["v4"]):
        raise ValueError("Blind selection receipt differs from registered design")
    settings = {**protocol(), "selection":chosen}
    if args.operation == "run":
        policy = LearnedPolicyClient(expected_artifact=chosen["artifacts"][args.policy])
        try:
            if policy.metadata["artifact_identity"] != chosen["artifacts"][args.policy]:
                raise ValueError("Unexpected served checkpoint for selected policy")
            print(json.dumps(run(args.out, settings, policy), indent=2))
        finally:
            policy.close()
    else:
        comparison = compare({name:getattr(args,name) for name in NAMES}, settings)
        write_json(args.out, comparison)
        if args.receipt:
            write_json(args.receipt, public_receipt(comparison))
        print(json.dumps(comparison["totals"], indent=2))


if __name__ == "__main__":
    main()
