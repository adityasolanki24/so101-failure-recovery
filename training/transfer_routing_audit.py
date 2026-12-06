"""Audit the five-seed task selection and the selected test trajectories on all 50 tasks."""

import argparse
import hashlib
from pathlib import Path

from metaworld.policies import ENV_POLICY_MAP
from transfer_audit import paired, read, replay
from transfer_metaworld import atomic


def run(protocol, out):
    cfg = read(protocol)["full_metaworld"]
    seeds = list(
        range(
            cfg["routing_calibration_seeds"][0], cfg["routing_calibration_seeds"][1] + 1
        )
    )
    full = read(out / "mt50-audit.json")
    calibrated = {}
    selected = {}
    control = {}
    control_counts = {}
    count = {}
    replayed = 0
    trace_hashes = {}
    reference = {
        a: {(r["task"], r["seed"]): r for r in cases}
        for a, cases in full["rows"].items()
    }
    for i, t in enumerate(sorted(ENV_POLICY_MAP)):
        folder = out / "routing" / t
        records = {
            a: read(folder / (a + ".json"))
            for a in ("rgb-landmark", "smolvla", "absolute")
        }
        for rows in records.values():
            if [r["seed"] for r in rows] != seeds:
                raise ValueError("Incomplete router calibration")
        for matched in zip(*records.values(), strict=True):
            if len({(a["initial"], a["image"]) for a in matched}) != 1:
                raise ValueError("Unmatched calibration")
        totals = {a: sum(r["success"] for r in rows) for a, rows in records.items()}
        choice = (
            "rgb-landmark" if totals["rgb-landmark"] > totals["smolvla"] else "smolvla"
        )
        control_choice = (
            "absolute" if totals["absolute"] > totals["smolvla"] else "smolvla"
        )
        calibrated[t] = {
            "counts": totals,
            "selected": choice,
            "control_selected": control_choice,
        }
        control_counts[t] = full["counts"][t][control_choice]
        count[t] = 0
        for key, row in reference[choice].items():
            if key[0] != t:
                continue
            if key[1] in seeds:
                raise ValueError("Test leakage")
            count[t] += int(row["success"])
            trace = out / "mt50" / t / f"{choice}-{key[1]}.npz"
            selected[key] = dict(row, selected=choice)
            control[key] = reference[control_choice][key]
            trace_hashes[f"{t}/{key[1]}"] = hashlib.sha256(
                trace.read_bytes()
            ).hexdigest()
            if key[1] == cfg["test_seeds"][0] + i % 10:
                replay(t, row, trace)
                replayed += 1
    if len(selected) != 500 or replayed != 50:
        raise ValueError("Incomplete deployment")
    comparisons = {
        a: paired(selected, reference[a], lambda k: k[0])
        for a in ("smolvla", "rgb-landmark", "expert")
    }
    comparisons["absolute selector"] = paired(selected, control, lambda k: k[0])
    atomic(
        out / "router-audit.json",
        {
            "calibration": calibrated,
            "counts": count,
            "control_counts": control_counts,
            "comparisons": comparisons,
            "audited_replays": replayed,
            "trace_sha256": trace_hashes,
        },
    )
    print(sum(count.values()), len(selected), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("protocol", type=Path)
    p.add_argument("out", type=Path)
    run(**vars(p.parse_args()))
