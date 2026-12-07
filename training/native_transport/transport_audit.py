"""Independently replay both native instructions and all matched placement conditions."""

import argparse
import hashlib
import math
import time
from pathlib import Path

import numpy as np
from audit import replay
from continual_tasks import new_scene
from episodes import digest, read, write
from handoff import advance, place_gate
from run_tracker import publish

ARMS = (
    "direct-pick",
    "direct-place",
    "parent",
    "previous_fit",
    "new_fit",
    "mean",
    "teacher",
)
BANKS = ("a", "b")


def paired(a, b):
    diff = a.astype(float) - b.astype(float)
    rng = np.random.default_rng(8049)
    samples = np.mean(
        [row[rng.integers(0, len(row), (20000, len(row)))].mean(1) for row in diff],
        axis=0,
    )
    wins = int((diff > 0).sum())
    losses = int((diff < 0).sum())
    n = wins + losses
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(wins, losses) + 1)) / 2**n)
    return {
        "wins": wins,
        "losses": losses,
        "delta": float(diff.mean()),
        "ci95": np.quantile(samples, [0.025, 0.975]).tolist(),
        "p": p,
        "passed": bool(np.all(diff.sum(1) > 0) and p < 0.05),
    }


def replay_home(folder):
    shared = np.load(folder / "shared.npz")["prefix"]
    if digest(shared) != read(folder / "complete.json")["prefix_sha256"]:
        raise ValueError("Invalid prefix hash")
    records = {}
    for arm in ARMS:
        path = folder / (arm + ".json")
        r = read(path)
        if arm.startswith("direct-"):
            replay(path)
            if arm == "direct-pick":
                direct = np.load(path.with_suffix(".npz"))["actions"]
                n = min(len(direct), len(shared))
                if not np.array_equal(direct[:n], shared[:n]):
                    raise ValueError("Pick and transport prefix differ")
        else:
            sim = new_scene(r["layout"])
            try:
                gate = place_gate(sim)
                advance(sim, gate, shared)
                if digest(sim.integration_state()) != r["handoff"]:
                    raise ValueError("Different handoff")
                early_lift = bool(gate.bilateral_lift)
                suffix = np.load(path.with_suffix(".npz"))["actions"]
                used = advance(sim, gate, suffix)
                metrics = {
                    **gate.metrics(),
                    "lifted_by_handoff": early_lift,
                    "lifted": bool(gate.bilateral_lift),
                }
                if len(used) != len(suffix) or metrics != r["metrics"]:
                    raise ValueError(f"Replay differs: {path}")
            finally:
                sim.env.close()
        records[arm] = r["metrics"]
    return {"layout": r["layout"], "arms": records}


def summarize(out, wait):
    rows = []
    test_seeds = set()
    training = {}
    for i in range(32):
        for bank in BANKS:
            folder = out / "test" / bank / str(i)
            while wait and not (folder / "complete.json").exists():
                time.sleep(3)
            record = replay_home(folder)
            seed = record["layout"]["seed"]
            if seed in test_seeds:
                raise ValueError("Repeated test geometry")
            test_seeds.add(seed)
            rows.append({"bank": bank, "index": i, **record})
    for bank in BANKS:
        frozen = read(out / "models" / bank / "frozen.json")
        if (
            hashlib.sha256(
                (out / "models" / bank / "native.pt").read_bytes()
            ).hexdigest()
            != frozen["sha256"]
        ):
            raise ValueError("Invalid fitted weights")
        candidates = [read(p) for p in (out / "teaching" / bank).glob("*.json")]
        for c in candidates:
            if c["layout"]["seed"] in test_seeds:
                raise ValueError("Repeated train/test seed")
            test_seeds.add(c["layout"]["seed"])
        accepted = [c for c in candidates if c["accepted"]]
        if len(accepted) != 8 or any(
            c["parent"]["success"] or not c["teacher"]["success"] for c in accepted
        ):
            raise ValueError("Invalid correction selection")
        training[bank] = {
            "screened": len(candidates),
            "failed": sum(not c["parent"]["success"] for c in candidates),
            **frozen,
        }
    data = {
        arm: np.array(
            [
                [r["arms"][arm]["success"] for r in rows if r["bank"] == bank]
                for bank in BANKS
            ]
        )
        for arm in ARMS
    }
    reached = np.array(
        [
            [
                r["arms"]["parent"]["lifted_by_handoff"]
                for r in rows
                if r["bank"] == bank
            ]
            for bank in BANKS
        ]
    )
    counts = {a: v.sum(1).tolist() for a, v in data.items()}
    lifted_counts = {
        a: (v & reached).sum(1).tolist()
        for a, v in data.items()
        if not a.startswith("direct-")
    }
    results = {
        "counts": counts,
        "training": training,
        "trials": rows,
        "paired": {
            a: paired(data["new_fit"], data[a])
            for a in ARMS
            if a not in ("direct-pick", "new_fit")
        },
        "replayed": len(rows) * len(ARMS),
        "lifted_by_handoff": reached.sum(1).tolist(),
        "placed_after_lift_by_handoff": lifted_counts,
        "phase_replay": read(out / "phase-swaps.json")["counts"],
    }
    write(out / "scorecard.json", results)
    publish(
        out,
        "decision",
        "complete",
        "Verified all 448 physical replays and compared the frozen controllers",
        round_id=4,
        run_finished=True,
        counts=counts,
        paired=results["paired"]["parent"],
    )
    print(counts, results["paired"]["parent"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--wait", action="store_true")
    a = p.parse_args()
    summarize(a.out, a.wait)
