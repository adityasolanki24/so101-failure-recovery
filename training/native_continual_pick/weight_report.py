"""Measure the changes to each stored native motor tensor between two frozen checkpoints."""

import argparse
import math
from pathlib import Path

import torch
from continual_pick import sha, write

FIELDS = {
    "input_weight": "layer1.W",
    "input_bias": "layer1.b",
    "weight": "layer2.W",
    "bias": "layer2.b",
}


def report(root, run):
    files = {
        name: run / "weights" / (name + ".pt")
        for name in ("round3", "round4", "reward3", "reward4", "spatial")
    }
    files["round2"] = root / "mass-study/round2.pt"
    pairs = (
        ("round2", "round3"),
        ("round3", "round4"),
        ("round2", "reward3"),
        ("reward3", "reward4"),
        ("round4", "spatial"),
    )
    records = {}
    for before, after in pairs:
        parent = torch.load(files[before], weights_only=True)
        child = torch.load(files[after], weights_only=True)
        tensors = {}
        for field, name in FIELDS.items():
            difference = child[field].double() - parent[field].double()
            tensors[name] = {
                "changed_entries": int(difference.count_nonzero()),
                "entries": difference.numel(),
                "change_l2": float(torch.linalg.vector_norm(difference)),
            }
        records[after] = {
            "parent": before,
            "parent_sha256": sha(files[before]),
            "sha256": sha(files[after]),
            "tensors": tensors,
            "total_change_l2": math.sqrt(
                sum(v["change_l2"] ** 2 for v in tensors.values())
            ),
        }
    write(run / "decoder-changes.json", records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("run", type=Path)
    a = p.parse_args()
    report(a.root, a.run)
