"""Test a frozen native learner on the same homes it missed before correction and on older homes."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from eval_native_decoder import run as evaluate
from native_pair_model import load_parent


def run(checkpoint, study, lessons, out):
    out.mkdir(parents=True, exist_ok=True)
    first = study / "acquisition" / "round1"
    outcomes = json.loads((first / "trials.json").read_bytes())
    later = [study / f"{name}.pt" for name in ("round2", "replay")]
    original = study / "round1.pt"
    if hashlib.sha256(original.read_bytes()).hexdigest() != outcomes["checkpoint"]:
        raise ValueError("Wrong original student")
    failed = [r for r in outcomes["trials"] if not r["success"]]
    ids = {r["layout"] for r in failed}
    source = json.loads((lessons / "second.json").read_bytes())
    selected = [r for r in source["lessons"] if r["layout"] in ids]
    if len(selected) != len(ids):
        raise ValueError("Missing acquisition geometry")
    pool = out / "homes"
    pool.mkdir(exist_ok=True)
    # Only simulator layout specifications are available to this evaluator.
    (pool / "second.json").write_text(
        json.dumps({"lessons": [{"geometry": r["geometry"]} for r in selected]}, indent=2)
    )
    before = out / "revisit" / "round1"
    before.mkdir(exist_ok=True, parents=True)
    doc = {**outcomes, "trials": failed}
    (before / "trials.json").write_text(json.dumps(doc, indent=2))
    with np.load(first / "actions.npz") as traces:
        np.savez_compressed(before / "actions.npz", **{str(i): traces[str(i)] for i in sorted(ids)})
    runtime = load_parent(checkpoint)
    if ids and not all((out / "revisit" / p.stem / "actions.npz").exists() for p in later):
        evaluate(checkpoint, out / "revisit", "acquisition", len(ids), later, pool, runtime=runtime)
    paths = [original, *later]
    if not all((out / "retention" / p.stem / "actions.npz").exists() for p in paths):
        evaluate(checkpoint, out / "retention", "retention", 16, paths, None, runtime=runtime)
    (out / "source.json").write_text(
        json.dumps(
            {
                "study": study.name,
                "original_acquisition": len(outcomes["trials"]),
                "revisited_misses": sorted(ids),
                "policy_hashes": {p.stem: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for n in ("checkpoint", "study", "lessons", "out"):
        parser.add_argument(n, type=Path)
    run(**vars(parser.parse_args()))
