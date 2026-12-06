"""Teach the same native output projection from a larger cohort of the round-two student's own misses."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from eval_native_decoder import run as evaluate
from native_decoder_fit import encode, error, fit, label_rows
from native_decoder_takeovers import collect
from native_pair_model import PARENT_SHA, load_parent


def run(checkpoint, first, curriculum, out):
    out.mkdir(exist_ok=True, parents=True)
    runtime = load_parent(checkpoint)
    steps = runtime[0]._groot_model.action_head.num_inference_timesteps
    initial = torch.load(first, weights_only=True)
    old = torch.load(first.with_suffix(".features"), weights_only=True)
    if initial["parent"] != PARENT_SHA or not initial["crop"] or initial["stride"] != 4:
        raise ValueError("Expected selected native clock")
    # The clock model has seen only the earlier 32 and 24 failures.
    if {r["layout"] for r in old} & set(range(74000, 74128)):
        raise ValueError("Acquisition leaks into the old training bank")
    weights = out / "weights"
    weights.mkdir(exist_ok=True)
    prior = weights / "round2.pt"
    shutil.copyfile(first, prior)
    data = out / "lessons"
    data.mkdir(exist_ok=True)
    manifest = json.loads((curriculum / "curriculum.json").read_bytes())
    grouped = [r for r in manifest["lessons"] if 74000 <= r["layout"] < 74128]
    if len(grouped) != 128 or not all(r["stride4_verified"] for r in grouped):
        raise ValueError("Incomplete training cohort")
    for r in grouped:
        dest = data / r["file"]
        if not dest.exists():
            dest.symlink_to((curriculum / r["file"]).resolve())
    (data / "second.json").write_text(json.dumps({**manifest, "lessons": grouped}, indent=2))
    acquisition = out / "acquisition"
    visited = acquisition / "round2"
    if not (visited / "actions.npz").exists():
        evaluate(checkpoint, acquisition, "acquisition", 128, [prior], data, snapshots=True, runtime=runtime)
    doc = json.loads((visited / "trials.json").read_bytes())
    if doc["checkpoint"] != hashlib.sha256(first.read_bytes()).hexdigest():
        raise ValueError("Changed acquisition model")
    failed = {r["layout"] for r in doc["trials"] if not r["success"]}
    fixes = out / "takeovers"
    if not (fixes / "verified.json").exists():
        collect(visited, data, fixes)
    updates = out / "new.features"
    if not updates.exists():
        home = (r for r in label_rows(data, "second", 4, True) if r[0][0] in failed)
        corrections = label_rows(fixes, "verified", 4, True)
        import itertools

        bank = encode(runtime[0], runtime[1], itertools.chain(home, corrections))
        torch.save(bank, updates)
    new = torch.load(updates, weights_only=True)
    gen = np.random.default_rng(1362)
    replay = []
    for row in new:
        # Match a home first query to a home first query, and a 40-knot
        # correction window to an old window of the same length and origin.
        same = [r for r in old if len(r["x"]) == len(row["x"]) and r["tick"] == row["tick"]]
        if not same:
            raise ValueError("Cannot construct a phase-matched old replay")
        replay.append(same[gen.integers(len(same))])
    for name, extra in (("round3", new), ("replay", replay)):
        path = weights / f"{name}.pt"
        if not path.with_suffix(".json").exists():
            all_rows = old + extra
            w, b = fit(all_rows, initial["alpha"])
            torch.save({**initial, "weight": w, "bias": b}, path)
            path.with_suffix(".json").write_text(
                json.dumps(
                    {
                        "parent": PARENT_SHA,
                        "from_checkpoint": doc["checkpoint"],
                        "checkpoint": hashlib.sha256(path.read_bytes()).hexdigest(),
                        "old_layouts": len({r["layout"] for r in old}),
                        "new_admitted_misses": sorted(failed) if name == "round3" else [],
                        "added_windows": len(extra),
                        "added_tokens": sum(len(r["x"]) for r in extra),
                        "train_mse": error(all_rows, w, b),
                        "alpha": initial["alpha"],
                    },
                    indent=2,
                )
            )
    runtime[0]._groot_model.action_head.num_inference_timesteps = steps
    arms = [prior, weights / "round3.pt", weights / "replay.pt"]
    for split, count in (("confirm", 64), ("confirm_repeat", 64), ("retention", 16)):
        if not all((out / split / a.stem / "actions.npz").exists() for a in arms):
            evaluate(checkpoint, out / split, split, count, arms, data, runtime=runtime)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "first", "curriculum", "out"):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
