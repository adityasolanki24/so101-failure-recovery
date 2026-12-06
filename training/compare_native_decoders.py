"""Audit frozen native decoder comparisons against matched physics and applied action traces."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def load(path, count):
    doc = json.loads((path / "trials.json").read_bytes())
    trials = doc["trials"]
    if len(trials) != count or len({r["layout"] for r in trials}) != count:
        raise ValueError(f"Incomplete or duplicate layout at {path}")
    with np.load(path / "actions.npz", allow_pickle=False) as traces:
        if set(traces.files) != {str(r["layout"]) for r in trials}:
            raise ValueError(f"Missing actions at {path}")
        for r in trials:
            a = traces[str(r["layout"])]
            if (
                a.shape != (r["ticks"], 6)
                or hashlib.sha256(a.tobytes()).hexdigest() != r["applied_actions_sha256"]
            ):
                raise ValueError(f"Applied commands differ at {path}")
            ok = r["reason"] == "lifted_and_held"
            if (
                r["success"] != ok
                or r["teacher_actions"]
                or r["ticks"] > 240
                or (ok and (r["max_lift_m"] < 0.03 or r["hold_s"] < 0.4 - 1e-9))
            ):
                raise ValueError(f"Invalid physical verdict at {path}")
    return doc, {r["layout"]: r for r in trials}


def paired(a, b):
    if a.keys() != b.keys():
        raise ValueError("Unpaired layouts")
    delta = np.array([int(b[i]["success"]) - int(a[i]["success"]) for i in sorted(a)])
    gain = int((delta == 1).sum())
    loss = int((delta == -1).sum())
    n = gain + loss
    exact = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(gain, loss) + 1)) / 2**n)
    return {
        "layouts": len(delta),
        "gained": gain,
        "lost": loss,
        "net_points": round(100 * delta.mean(), 3),
        "exact_p": exact,
    }


def check(study):
    expected = None
    both = {}
    summary = {}
    meta = {}
    prior_hashes = {}
    scaled = (study / "confirm").is_dir()
    splits = (
        (("confirm", 75000, 64), ("confirm_repeat", 76000, 64))
        if scaled
        else (("test", 72000, 32), ("repeat", 73000, 32))
    )
    protocol = json.loads(Path(__file__).with_name("native_pairs_pilot.json").read_bytes())
    for split, start, size in splits:
        by_arm = {}
        for path in sorted((study / split).iterdir()):
            if not path.is_dir():
                continue
            doc, rows = load(path, size)
            label = path.name
            if doc["parent"] != protocol["parent_weights"] or doc["gate"] != protocol["gate_sha256"]:
                raise ValueError("Unexpected parent or physical scoring gate")
            if label in ("parent", "matched-control"):
                identity = protocol["parent_weights"]
            else:
                folder = study / "weights" if (study / "weights").is_dir() else study
                identity = hashlib.sha256((folder / f"{label}.pt").read_bytes()).hexdigest()
            if identity != doc["checkpoint"]:
                raise ValueError(f"Frozen checkpoint differs at {path}")
            if set(rows) != set(range(start, start + size)) or doc["split"] != split:
                raise ValueError("Wrong cohort")
            if prior_hashes and prior_hashes.get(label) != doc["checkpoint"]:
                raise ValueError("Changed frozen checkpoint")
            meta[label] = {
                k: doc[k]
                for k in ("parent", "checkpoint", "gate", "stride", "crop", "noise", "inference_steps")
            }
            keys = {
                i: (r["seed"], r["initial_state_sha256"], r["initial_cameras_sha256"])
                for i, r in rows.items()
            }
            if expected is None:
                expected = keys
            if expected != keys:
                raise ValueError(f"Different starts at {path}")
            both.setdefault(label, {}).update(rows)
            by_arm[label] = rows
        required = {"round2", "round3", "replay"} if scaled else {"parent", "round1", "round2"}
        if not required <= by_arm.keys() or (prior_hashes and prior_hashes.keys() != by_arm.keys()):
            raise ValueError("Missing controls or round snapshots")
        summary[split] = describe(by_arm)
        prior_hashes = {a: meta[a]["checkpoint"] for a in by_arm}
        expected = None
    summary["combined"] = describe(both)
    return {"metadata": meta, "scores": summary}


def describe(arms):
    comparisons = (
        [("round2", "round3"), ("round2", "replay"), ("replay", "round3")]
        if "round3" in arms
        else [("parent", "round1"), ("parent", "round2"), ("round1", "round2")]
    )
    if "replay" in arms and "round3" not in arms:
        comparisons.extend([("round1", "replay"), ("replay", "round2")])
    if "matched-control" in arms:
        comparisons.append(("matched-control", "round2"))
    return {
        "counts": {
            label: {
                "picked": sum(r["success"] for r in rows.values()),
                "attempts": len(rows),
                "successful_layouts": [i for i, r in rows.items() if r["success"]],
            }
            for label, rows in arms.items()
        },
        "paired": {f"{b}_vs_{a}": paired(arms[a], arms[b]) for a, b in comparisons},
    }


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("output", type=Path)
    args.add_argument("studies", nargs="+", type=Path)
    args = args.parse_args()
    result = {path.name: check(path) for path in args.studies}
    args.output.write_text(json.dumps(result, indent=2) + "\n")
