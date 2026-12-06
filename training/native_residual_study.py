"""Test a stock GR00T whose original residual-stream weights preserve camera and action positions."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from eval_native_decoder import run as evaluate
from native_attention_weights import installed_model
from native_decoder_fit import label_rows
from native_decoder_mlp import encode, home_rows
from native_decoder_takeovers import collect
from native_grounded_attention import cache_images
from native_pair_model import load_parent
from native_residual_channels import COORD_START, installed
from native_token_localization import run as learn_moments
from native_workcell_decoder import acquisition_lessons, fit


def prepare(runtime, data, curriculum, out, held):
    windows = []
    for key, row in itertools.chain(
        label_rows(data, "first", 4, False), label_rows(curriculum, "curriculum", 4, False)
    ):
        layout, tick, _ = key
        if tick == 32 and (layout < 74032 or layout in held):
            windows.append((key, row))
    best = float("inf")
    trace = []
    for amp in (0.0, 2.0, 8.0):
        folder = out / f"vision-{amp:g}"
        folder.mkdir(exist_ok=True)
        cache = folder / "training.context"
        if not cache.exists():
            with installed(runtime[0], {"vision_amplitude": amp}):
                cache_images(runtime, ((key, dict(row)) for key, row in windows), cache)
        if not (folder / "validation.json").exists():
            learn_moments(cache, folder, refine=True)
        moments = torch.load(folder / "native-moments.pt", weights_only=True)
        score = moments["validation"]["native_values_px"]
        trace.append(
            {"amplitude": amp, "target_px": score, "raster_px": moments["validation"]["target_raster_px"]}
        )
        if score < best:
            best = score
            # Nine learned polynomial values plus a constant reference. This is one
            # existing native head. Its outputs are written to protected action channels.
            values = torch.cat((moments["values"], torch.zeros(1, 2048)), 0)
            vb = torch.cat((moments["value_bias"], torch.ones(1)))
            carrier = torch.zeros(1536, 10)
            carrier[COORD_START : COORD_START + 10] = torch.eye(10)
            attention = {
                "keys": moments["key"][None],
                "key_bias": torch.zeros(1),
                "values": values[None],
                "value_bias": vb[None],
                "head_dim": 48,
                "carrier": carrier,
            }
            torch.save(
                {
                    "residual_channels": {"vision_amplitude": amp, "action_channels": True, "robot": 0},
                    "native_visual_heads": attention,
                    "latent_noise": True,
                    "noise_scale": 1.0,
                    "crop": "workcell",
                    "image_edge": 384,
                },
                out / "routing.pt",
            )
        print("Native position preservation", trace[-1], flush=True)
    (out / "vision.json").write_text(json.dumps(trace, indent=2))


def record(runtime, rows, route):
    with installed_model(runtime[0], route):
        bank = encode(runtime, rows, optics=True)
    result = []
    for r in bank:
        t = r[2].float()
        target = torch.eye(40)[: len(t)]
        slots = t[:, :40]
        if route["residual_channels"].get("mass_normalization"):
            # Final LayerNorm scales all slots by the same positive image mass.
            scale = slots.sum(1, keepdim=True)
            if torch.any(scale < 0.05):
                raise ValueError("Native slot amplitude vanished")
            slots = slots / scale
        error = float((slots - target).abs().max())
        if error > 0.06:
            raise ValueError(f"Native action-slot coordinates changed by {error}")
        # The native final LayerNorm and mixed-precision kernels can change the
        # last few bits per slot. Fit the deployed folded matrix in that arithmetic.
        result.append(r + (t[:, 40:50].mean(0),))
    return result


def run(checkpoint, data, curriculum, out):
    out.mkdir(exist_ok=True, parents=True)
    runtime = load_parent(checkpoint)
    held = {74000 + i for i in range(192) if i % 8 == 1}
    initial = set(range(62000, 62008))
    if not (out / "vision.json").exists():
        prepare(runtime, data, curriculum, out, held)
    route = torch.load(out / "routing.pt", weights_only=True)
    first = out / "round1.pt"
    cache = out / "original.features"
    if not cache.exists():
        old = record(
            runtime,
            itertools.chain(home_rows(data, "first", initial), home_rows(curriculum, "curriculum", held)),
            route,
        )
        torch.save(old, cache)
    old = torch.load(cache, weights_only=True)
    init = {"robot": old[0][4], "deployment": route}
    if init["robot"] != route["residual_channels"]["robot"]:
        raise ValueError("Unexpected embodiment")
    if not first.with_suffix(".json").exists():
        fit(checkpoint, old, held, init, first, "round1", initial)
    lessons, count = acquisition_lessons(curriculum, out, initial | held)
    visit = out / "acquisition" / "round1"
    if not (visit / "actions.npz").exists():
        evaluate(
            checkpoint,
            out / "acquisition",
            "acquisition",
            count,
            [first],
            lessons,
            snapshots=True,
            runtime=runtime,
        )
    doc = json.loads((visit / "trials.json").read_bytes())
    if doc["checkpoint"] != hashlib.sha256(first.read_bytes()).hexdigest():
        raise ValueError("Wrong acquisition learner")
    failed = {r["layout"] for r in doc["trials"] if not r["success"]}
    corrections = out / "takeovers"
    if not (corrections / "verified.json").exists():
        collect(visit, lessons, corrections)
    cache = out / "new.features"
    if not cache.exists():
        new = record(
            runtime,
            itertools.chain(
                home_rows(lessons, "second", failed), label_rows(corrections, "verified", 4, False)
            ),
            route,
        )
        torch.save(new, cache)
    new = torch.load(cache, weights_only=True)
    pool = [r for r in old if r[0] not in held]
    rng = np.random.default_rng(9224)
    replay = []
    for row in new:
        same = [r for r in pool if len(r[2]) == len(row[2])]
        replay.append(same[rng.integers(len(same))])
    for label, extra in (("round2", new), ("replay", replay)):
        path = out / f"{label}.pt"
        if not path.with_suffix(".json").exists():
            fit(checkpoint, old + extra, held, init, path, label, failed if label == "round2" else set())
    paths = [first, out / "round2.pt", out / "replay.pt"]
    splits = (
        ("mass_test", "mass_repeat")
        if route["residual_channels"].get("mass_normalization")
        else ("residual_test", "residual_repeat")
    )
    for split in splits:
        if not all((out / split / p.stem / "actions.npz").exists() for p in paths):
            evaluate(checkpoint, out / split, split, 32, paths, lessons, controls=True, runtime=runtime)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("checkpoint", "data", "curriculum", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
