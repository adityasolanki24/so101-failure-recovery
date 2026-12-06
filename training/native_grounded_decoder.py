"""Train the native SO-101 decoder after distilling image grounding into eight existing attention heads."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from eval_native_decoder import run as evaluate
from native_attention_weights import compile_projection, installed_model
from native_decoder_fit import label_rows
from native_decoder_mlp import encode, home_rows, train
from native_decoder_takeovers import collect
from native_pair_model import load_parent


def run(checkpoint, data, curriculum, projection, out):
    out.mkdir(exist_ok=True, parents=True)
    runtime = load_parent(checkpoint)
    fit = torch.load(projection, weights_only=True)
    recipe = compile_projection(fit)
    deployment = {
        "latent_noise": True,
        "noise_scale": 1.0,
        "image_edge": 384,
        "crop": "workcell",
        "native_visual_heads": recipe,
    }
    if "position_delta" in fit:
        deployment["position_delta"] = fit["position_delta"]
    old_file = out / "original.features"
    if not old_file.exists():
        with installed_model(runtime[0], deployment):
            bank = encode(
                runtime,
                itertools.chain(home_rows(data, "first"), home_rows(curriculum, "curriculum")),
                optics=True,
            )
        torch.save(bank, old_file)
    old = torch.load(old_file, weights_only=True)
    held = {r[0] for r in old if r[0] >= 74000 and (r[0] - 74000) % 8 == 1}
    first = out / "round1.pt"
    if not first.with_suffix(".json").exists():
        train(
            runtime,
            old,
            first,
            held,
            {r[0] for r in old if 62000 <= r[0] < 63000},
            "round1",
            deployment=deployment,
        )
    visit = out / "acquisition" / "round1"
    if not (visit / "actions.npz").exists():
        evaluate(
            checkpoint, out / "acquisition", "acquisition", 24, [first], data, snapshots=True, runtime=runtime
        )
    doc = json.loads((visit / "trials.json").read_bytes())
    if doc["checkpoint"] != hashlib.sha256(first.read_bytes()).hexdigest():
        raise ValueError("Acquisition weights changed")
    misses = {r["layout"] for r in doc["trials"] if not r["success"]}
    fixes = out / "takeovers"
    if not (fixes / "verified.json").exists():
        collect(visit, data, fixes)
    file = out / "new.features"
    if not file.exists():
        with installed_model(runtime[0], deployment):
            new = encode(
                runtime,
                itertools.chain(home_rows(data, "second", misses), label_rows(fixes, "verified", 4, False)),
                optics=True,
            )
        torch.save(new, file)
    new = torch.load(file, weights_only=True)
    pool = [r for r in old if r[0] not in held]
    rng = np.random.default_rng(37212)
    replay = []
    for row in new:
        same = [r for r in pool if len(r[2]) == len(row[2])]
        replay.append(same[rng.integers(len(same))])
    initial = torch.load(first.with_suffix(".latent"), weights_only=True)
    for name, extra in (("round2", new), ("replay", replay)):
        dest = out / f"{name}.pt"
        if not dest.with_suffix(".json").exists():
            train(
                runtime,
                old + 4 * extra,
                dest,
                held,
                misses if name == "round2" else set(),
                name,
                initial,
                deployment=deployment,
            )
    paths = [first, out / "round2.pt", out / "replay.pt"]
    splits = (
        ("position_test", "position_repeat") if "position_delta" in fit else ("ground_test", "ground_repeat")
    )
    for split in splits:
        if not all((out / split / p.stem / "actions.npz").exists() for p in paths):
            evaluate(checkpoint, out / split, split, 32, paths, data, controls=True, runtime=runtime)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "data", "curriculum", "projection", "out"):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
