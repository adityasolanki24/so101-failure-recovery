"""Replay saved controls in physics and compare native policies on exactly matched layouts."""

import argparse
import hashlib
import json
from math import comb
from pathlib import Path

import numpy as np
from native_decoder_lessons import OFFSETS, scene

from so101_recovery.volo.pick_gate import GATE, GATE_SHA, LAYOUTS, PickScene, PickScore

BANKS = {"confirm_a": 252000, "confirm_b": 253000}
ARMS = (
    "round1",
    "round2",
    "round3",
    "round4",
    "replay4",
    "reward3",
    "reward4",
    "public-default",
    "public-matched",
)


def read(path):
    return json.loads(path.read_bytes())


def write(path, payload):
    tmp = path.with_suffix(".pending")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False))
    tmp.replace(path)


def digest(arr):
    return hashlib.sha256(arr.tobytes()).hexdigest()


def replay(folder, geometries):
    doc = read(folder / "trials.json")
    if doc["gate"] != GATE_SHA or [t["layout"] for t in doc["trials"]] != list(
        geometries
    ):
        raise ValueError(f"Wrong layouts or gate in {folder}")
    with np.load(folder / "actions.npz", allow_pickle=False) as traces:
        if set(traces.files) != {str(k) for k in geometries}:
            raise ValueError("Incomplete action tapes")
        for t in doc["trials"]:
            key = t["layout"]
            LAYOUTS[key] = geometries[key]
            sim = PickScene(key, hz=30, width=640, height=480)
            try:
                cmds = traces[str(key)]
                if (
                    t["teacher_actions"]
                    or not t["queries"]
                    or cmds.shape != (t["ticks"], 6)
                ):
                    raise ValueError(f"Invalid native trajectory for {key}")
                if (
                    digest(cmds) != t["applied_actions_sha256"]
                    or digest(sim.integration_state().astype("<f8"))
                    != t["initial_state_sha256"]
                ):
                    raise ValueError(f"Trajectory identity mismatch for {key}")
                score = PickScore(float(sim.object_pos(GATE["target"])[2]))
                states = {q["tick"]: q["state_sha256"] for q in t["queries"]}
                for tick, cmd in enumerate(cmds):
                    if (
                        tick in states
                        and digest(sim.integration_state().astype("<f8"))
                        != states[tick]
                    ):
                        raise ValueError(f"Query state mismatch for {key} at {tick}")
                    if score.reason:
                        raise ValueError("Saved motor controls extend past verdict")
                    sim.step(cmd, score)
                expect = (
                    t["reason"],
                    t["success"],
                    t["max_lift_m"],
                    t["hold_s"],
                    t["ticks"],
                )
                actual = (
                    score.reason or "timeout",
                    score.reason == "lifted_and_held",
                    score.max_lift_m,
                    score.longest_hold_s,
                    sim.ticks,
                )
                if expect != actual:
                    raise ValueError(
                        f"Physics replay mismatch for {key}: {expect} vs {actual}"
                    )
            finally:
                sim.env.close()
    return doc["trials"]


def differences(a, b):
    for left, right in zip(a, b, strict=True):
        for field in (
            "layout",
            "seed",
            "initial_state_sha256",
            "initial_cameras_sha256",
        ):
            if left[field] != right[field]:
                raise ValueError(f"Unpaired initial {field}")
    return np.array(
        [
            int(right["success"]) - int(left["success"])
            for left, right in zip(a, b, strict=True)
        ]
    )


def stats(banks):
    all_d = np.concatenate(banks)
    wins, losses = int(sum(all_d == 1)), int(sum(all_d == -1))
    n = wins + losses
    p = min(1.0, 2 * sum(comb(n, k) for k in range(min(wins, losses) + 1)) / 2**n)
    rng = np.random.default_rng(8049)
    bs = sum(
        rng.choice(d, (20000, len(d)), replace=True).sum(axis=1) for d in banks
    ) / len(all_d)
    return {
        "n": len(all_d),
        "gained": wins,
        "lost": losses,
        "net": wins - losses,
        "delta_pp": round(100 * float(all_d.mean()), 3),
        "bank_net": [int(d.sum()) for d in banks],
        "exact_p": p,
        "ci95_pp": np.round(100 * np.quantile(bs, [0.025, 0.975]), 3).tolist(),
        "passes_rule": bool(p < 0.05 and all(d.sum() > 0 for d in banks)),
    }


def main(out, ready_only=False):
    cache = out / "physics-audits"
    cache.mkdir(exist_ok=True)
    counts, bank_trials, receipts, signatures = {}, {}, {}, {}

    def check(folder, geometry):
        name = str(folder.relative_to(out)).replace("/", "_")
        marker = cache / (name + ".json")
        hashes = {
            f: hashlib.sha256((folder / f).read_bytes()).hexdigest()
            for f in ("trials.json", "actions.npz")
        }
        if marker.exists() and hashes == read(marker)["sha256"]:
            return read(folder / "trials.json")["trials"]
        trials = replay(folder, geometry)
        write(marker, {"sha256": hashes, "replayed": len(trials)})
        print("Replayed", name, len(trials), flush=True)
        return trials

    for bank, offset in BANKS.items():
        split = "native-continual-pick-v1/" + bank
        OFFSETS[split] = offset
        geom = {r["id"]: r for r in (scene(split, i) for i in range(32))}
        bank_trials[bank] = {}
        for arm in ARMS:
            folder = out / bank / arm
            if ready_only and not (folder / "actions.npz").is_file():
                continue
            doc = read(folder / "trials.json")
            if (
                doc["split"] != split
                or signatures.setdefault(arm, doc["checkpoint"]) != doc["checkpoint"]
            ):
                raise ValueError("Test arm changed between banks")
            bank_trials[bank][arm] = check(folder, geom)
            counts.setdefault(arm, {})[bank] = sum(
                t["success"] for t in bank_trials[bank][arm]
            )
    for round_id, names in (
        (3, ("round2", "round3", "round4")),
        (4, ("round3", "round4")),
    ):
        stage = out / f"round{round_id}"
        if ready_only and not (stage / "receipt.json").exists():
            continue
        rec = read(stage / "receipt.json")
        geom = {
            r["layout"]: r["geometry"]
            for r in read(stage / "layouts/second.json")["lessons"]
        }
        parent = check(stage / "acquisition" / names[0], geom)
        if rec["misses"] != sorted(t["layout"] for t in parent if not t["success"]):
            raise ValueError("Training data and parent failure receipts disagree")
        if (
            rec["parent"]
            != read(stage / "acquisition" / names[0] / "trials.json")["checkpoint"]
        ):
            raise ValueError("Parent identity mismatch")
        results = {}
        for arm in names[1:]:
            folder = stage / "revisit" / arm
            if ready_only and not (folder / "actions.npz").is_file():
                continue
            trials = check(folder, geom)
            d = differences(parent, trials)
            results[arm] = {
                "picked": sum(t["success"] for t in trials),
                "rescued_misses": int(sum(d == 1)),
                "lost_picks": int(sum(d == -1)),
            }
        receipts[str(round_id)] = {
            "starting_picks": rec["starting_successes"],
            "attempts": len(parent),
            "verified_corrections": len(rec["taught"]),
            "training_knots": rec["added_knots"],
            "revisits": results,
        }
    if ready_only:
        return
    pairs = (
        ("round1", "round2"),
        ("round2", "round3"),
        ("round3", "round4"),
        ("round2", "round4"),
        ("round2", "replay4"),
        ("replay4", "round4"),
        ("round2", "reward3"),
        ("reward3", "reward4"),
        ("round2", "reward4"),
        ("public-default", "round2"),
        ("public-matched", "round2"),
        ("public-default", "round4"),
        ("public-default", "reward4"),
    )
    results = {
        a + " to " + b: stats(
            [differences(table[a], table[b]) for table in bank_trials.values()]
        )
        for a, b in pairs
    }
    replayed = sum(read(p)["replayed"] for p in cache.glob("*.json"))
    assert replayed == len(BANKS) * 32 * len(ARMS) + 5 * 48
    write(
        out / "scorecard.json",
        {
            "study": "native-continual-pick-v1",
            "counts": counts,
            "pairs": results,
            "training": receipts,
            "checkpoints": signatures,
            "replayed_episodes": replayed,
            "exports": {
                arm: read(out / f"export-{arm}.json") for arm in ("round4", "reward4")
            },
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--ready-only", action="store_true")
    a = p.parse_args()
    main(**vars(a))
