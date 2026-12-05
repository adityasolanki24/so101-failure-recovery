"""Test native GR00T on a fixed tolerance grid around its two selected development picks."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np

from aux_scenes import training_scene
from eval_auxiliary import registered
from so101_recovery.volo.learned_client import LearnedPolicyClient
from so101_recovery.volo.pick_gate import GATE, GATE_SHA, LAYOUTS, PickScene, digest
from so101_recovery.volo.teacher_off_eval import compare, contract, evaluate_layout_set, validate_admission, write_json

ROOT = Path(__file__).resolve().parents[1]
REGISTRATION = ROOT / "training/groot_local_tolerance.json"
SPLIT = "local_tolerance_around_selected_development"


def config():
    p = json.loads(REGISTRATION.read_bytes())
    control = contract()
    if p["gate_sha256"] != GATE_SHA or p["control_sha256"] != digest(control):
        raise ValueError("Pick criterion, camera, native horizon or timing changed")
    known_targets = {tuple(row["blocks_xy_yaw"]["red_block"][:2]) for row in GATE["layouts"]}
    known_targets.update(tuple(training_scene(i)["blocks_xy_yaw"]["red_block"][:2]) for i in range(96))
    layouts = []
    for dx, dy in p["offsets_mm"]:
        for anchor in p["anchors"]:
            row = deepcopy(LAYOUTS[anchor])
            red = row["blocks_xy_yaw"]["red_block"]
            red[:2] = [round(red[0] + dx / 1000, 7), round(red[1] + dy / 1000, 7)]
            if tuple(red[:2]) in known_targets:
                raise ValueError("A tested target duplicates training, an anchor or another variant")
            known_targets.add(tuple(red[:2]))
            row.update(id=p["first_layout_id"] + len(layouts), split=SPLIT, anchor=anchor, offset_mm=[dx, dy])
            layouts.append(row)
    return {"gate": GATE, "contract": control, "registration": p, "layouts": layouts}


def initial_state(id_):
    sim = PickScene(id_, hz=30, width=640, height=480)
    try:
        return sim.integration_state().copy()
    finally:
        sim.env.close()


def verify_geometry(settings):
    anchors = {i: initial_state(i) for i in settings["registration"]["anchors"]}
    for row in settings["layouts"]:
        state = initial_state(row["id"])
        original = anchors[row["anchor"]]
        changes = (state - original)[state != original]
        intended = [d / 1000 for d in row["offset_mm"] if d != 0]
        np.testing.assert_allclose(changes, intended, rtol=0, atol=1e-12)


def execute(settings, arm, directory):
    expected = settings["registration"]["arms"][arm]
    client = LearnedPolicyClient(expected_artifact=expected)
    try:
        validate_admission(client.metadata)
        if client.metadata["artifact_identity"] != expected:
            raise ValueError("Unexpected policy for local tolerance arm")
        rows = evaluate_layout_set(directory, [row["id"] for row in settings["layouts"]], client,
                                   {**settings, "policy": client.metadata})
        return {"arm": arm, "successes": sum(r["success"] for r in rows), "trials": len(rows)}
    finally:
        client.close()


def paired(settings, root):
    for arm, pin in settings["registration"]["arms"].items():
        run = json.loads((root / arm / "run.json").read_bytes())
        if run != {**settings, "policy": run["policy"]} or run["policy"]["artifact_identity"] != pin:
            raise ValueError("Run differs from the pre-registered arm")
        validate_admission(run["policy"])
    result = compare(root / "original", root / "v3", split=SPLIT)
    cohort = {r["id"]: r for r in settings["layouts"]}
    rows = []
    for outcome in result["layouts"]:
        variant = cohort[outcome["id"]]
        entry = {k: variant[k] for k in ("id", "anchor", "offset_mm")}
        entry["initial_state_sha256"] = outcome["before"]["initial_state_sha256"]
        for label, source in (("original", "before"), ("v3", "after")):
            entry[label] = {k: outcome[source][k] for k in
                            ("success", "reason", "max_lift_m", "longest_hold_s", "teacher_actions", "mcap_sha256")}
        rows.append(entry)
    if len({row["initial_state_sha256"] for row in rows}) != 16:
        raise ValueError("Expected 16 distinct paired starting states")
    def counts(subset):
        return {"trials": len(subset), "original": sum(r["original"]["success"] for r in subset),
                "v3": sum(r["v3"]["success"] for r in subset)}

    return {"registration": settings["registration"], "totals": result["splits"][SPLIT],
            "by_anchor": [{"anchor": anchor, **counts([r for r in rows if r["anchor"] == anchor])}
                          for anchor in settings["registration"]["anchors"]],
            "by_offset": [{"offset_mm": offset, **counts([r for r in rows if r["offset_mm"] == offset])}
                          for offset in settings["registration"]["offsets_mm"]], "layouts": rows}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="command", required=True)
    sub.add_parser("check")
    run = sub.add_parser("run")
    run.add_argument("arm", choices=("original", "v3"))
    run.add_argument("root", type=Path)
    audit = sub.add_parser("compare")
    audit.add_argument("root", type=Path)
    audit.add_argument("out", type=Path)
    args = cli.parse_args()
    settings = config()
    with registered(settings["layouts"]) as ids:
        verify_geometry(settings)
        if args.command == "check":
            print(f"Verified {len(ids)} distinct single-coordinate changes; protocol {digest(settings['registration'])}")
        elif args.command == "run":
            print(json.dumps(execute(settings, args.arm, args.root / args.arm)))
        else:
            result = paired(settings, args.root)
            write_json(args.out, result)
            print(json.dumps(result["totals"], indent=2))
