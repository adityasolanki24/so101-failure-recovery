"""Confirm the frozen reward checkpoint on 128 independent homes with full native inference."""

import argparse
from pathlib import Path

import numpy as np
from audit import differences, replay, stats
from continual_pick import read, sha, write
from eval_native_decoder import run as evaluate
from native_decoder_lessons import OFFSETS, scene
from native_pair_model import load_parent


def test(root, out, protocol):
    spec = read(protocol)
    base = root / "mass-study/round2.pt"
    trained = out / "weights/reward4.pt"
    if sha(base) != spec["frozen_baseline"] or sha(trained) != spec["frozen_candidate"]:
        raise ValueError("The two preregistered checkpoint hashes must match")
    runtime = load_parent(root / "checkpoint")
    counts, banks = {}, []
    study = out / "reward-confirmation"
    for bank, offset in spec["cohorts"].items():
        split = "native-continual-pick-v1/" + bank
        OFFSETS[split] = offset
        geo = {r["id"]: r for r in (scene(split, i) for i in range(32))}
        checked = {}
        for model in (base, trained):
            dest = study / bank / model.stem
            if not (dest / "actions.npz").exists():
                evaluate(
                    root / "checkpoint",
                    study / bank,
                    split,
                    32,
                    [model],
                    None,
                    runtime=runtime,
                )
            receipt = read(dest / "trials.json")
            if receipt["checkpoint"] != sha(model) or receipt["split"] != split:
                raise ValueError("Mismatched confirmation model or split")
            checked[model.stem] = replay(dest, geo)
        counts[bank] = {
            arm: sum(t["success"] for t in rows) for arm, rows in checked.items()
        }
        banks.append(differences(checked["round2"], checked["reward4"]))
    result = stats(banks)
    halves = [int(sum(d.sum() for d in c)) for c in (banks[:2], banks[2:])]
    result["half_net"] = halves
    result["passes_rule"] = bool(
        all(n > 0 for n in halves) and result["exact_p"] < 0.05
    )
    write(
        study / "result.json",
        {
            "counts": counts,
            "comparison": result,
            "replays": 256,
            "baseline": sha(base),
            "candidate": sha(trained),
            "protocol_sha256": sha(protocol),
        },
    )


def verify(out):
    study = out / "reward-confirmation"
    result = read(study / "result.json")
    matched = 0
    for bank in ("spatial_a", "spatial_b"):
        a = out / bank / "round2"
        b = study / bank / "round2"
        if read(a / "trials.json") != read(b / "trials.json"):
            raise ValueError(f"Independent R2 forward passes differ on {bank}")
        with np.load(a / "actions.npz") as left, np.load(b / "actions.npz") as right:
            if set(left.files) != set(right.files):
                raise ValueError("Different baseline layouts on the two workers")
            for k in left.files:
                np.testing.assert_array_equal(left[k], right[k])
                matched += 1
    if matched != 64:
        raise ValueError("Expected 64 independent baseline repeats")
    write(
        out / "reward-confirmation.json",
        {**result, "cross_worker_identical_trajectories": matched},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("test", "verify"))
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    if a.mode == "verify":
        verify(a.out)
    else:
        test(
            a.root, a.out, Path(__file__).with_name("reward-confirmation-protocol.json")
        )
