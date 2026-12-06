"""Compare learning from the learner's misses with labeling equally many uniformly sampled new scenes."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from eval_native_decoder import run as evaluate
from native_decoder_fit import label_rows
from native_decoder_mlp import encode, home_rows
from native_decoder_takeovers import collect
from native_pair_model import load_parent
from native_visual_conditioning import PatchCondition
from native_workcell_decoder import acquisition_lessons, fit


def run(checkpoint, study, curriculum, features, out, prepare_only=False):
    out.mkdir(exist_ok=True, parents=True)
    source = study / "acquisition" / "round1"
    doc = json.loads((source / "trials.json").read_bytes())
    first = study / "round1.pt"
    if doc["checkpoint"] != hashlib.sha256(first.read_bytes()).hexdigest():
        raise ValueError("Wrong acquisition snapshot")
    held = {74000 + i for i in range(192) if i % 8 == 1}
    initial = set(range(62000, 62008))
    old = [r for r in torch.load(features, weights_only=True) if r[0] in initial | held]
    lessons, _ = acquisition_lessons(curriculum, out, initial | held)
    ids = sorted(r["layout"] for r in doc["trials"])
    failed = {r["layout"] for r in doc["trials"] if not r["success"]}
    selected = set(np.random.default_rng(90831).choice(ids, len(failed), replace=False).tolist())
    native = (study / "routing.pt").is_file()
    if len(ids) != 112 or len(selected) != len(failed) or (not native and len(selected) != 65):
        raise ValueError("Unexpected original acquisition cohort")
    fixes = out / "takeovers"
    if not (fixes / "verified.json").exists():
        collect(source, lessons, fixes, selected)
    verified = json.loads((fixes / "verified.json").read_bytes())
    if {r["layout"] for r in verified["lessons"]} != selected:
        raise ValueError("Missing uniformly sampled acquisition scene")
    if prepare_only:
        return
    runtime = load_parent(checkpoint)
    package = torch.load(first, weights_only=True)
    file = out / "random.pt"
    if not file.with_suffix(".json").exists():
        examples = itertools.chain(
            home_rows(lessons, "second", selected), label_rows(fixes, "verified", 4, False)
        )
        if native:
            from native_residual_study import record

            route = torch.load(study / "routing.pt", weights_only=True)
            if not route["residual_channels"].get("mass_normalization"):
                raise ValueError("Expected the mass-normalized stock model")
            rows = record(runtime, examples, route)
            init = {"deployment": route, "robot": package["robot"]}
        else:
            visual = PatchCondition(checkpoint, package["patch_model"], True)
            rows = encode(runtime, examples, visual)
            init = package
        fit(checkpoint, old + rows, held, init, file, "uniform new scenes", set())
        receipt = file.with_suffix(".json")
        result = json.loads(receipt.read_bytes())
        result.update(
            selected_layouts=sorted(selected),
            selected_were_misses=sorted(selected & failed),
            verified_new_takeovers=sum(bool(r.get("stride4_verified")) for r in verified["lessons"]),
            added_windows=len(rows),
            added_tokens=sum(len(r[2]) for r in rows),
        )
        receipt.write_text(json.dumps(result, indent=2))
    splits = ("mass_test", "mass_repeat") if native else ("few_test", "few_repeat")
    for split in splits:
        if not (out / split / "random" / "actions.npz").exists():
            evaluate(checkpoint, out / split, split, 32, [file], lessons, runtime=runtime)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "study", "curriculum", "features", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--prepare-only", action="store_true")
    run(**vars(p.parse_args()))
