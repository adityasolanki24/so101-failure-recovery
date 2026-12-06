"""Retrain and execute GR00T on a receding eight-knot horizon throughout each pick."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from eval_native_decoder import run as evaluate
from matched_frames import MatchedRenderer
from native_decoder_lessons import commands
from native_decoder_mlp import encode, train
from native_decoder_takeovers import collect, restore
from native_pair_data import window
from native_pair_model import load_parent

from so101_recovery.volo.learned_client import CAMERAS, to_model_units, to_sim_units
from so101_recovery.volo.pick_gate import GATE, LAYOUTS, PickScene, PickScore

DEPLOYMENT = {
    "crop": "workcell",
    "image_edge": 384,
    "latent_noise": True,
    "noise_scale": 1.0,
    "execution_knots": 8,
}


def examples(folder, group, accepted=None, acquisition=None, visit=None):
    records = json.loads((folder / f"{group}.json").read_bytes())["lessons"]
    geometries = {}
    if acquisition is not None:
        geometries = {
            r["layout"]: r["geometry"]
            for r in json.loads((acquisition / "second.json").read_bytes())["lessons"]
        }
    with MatchedRenderer() as camera:
        for rec in records:
            layout = rec["layout"]
            if not rec.get("stride4_verified") or (accepted is not None and layout not in accepted):
                continue
            path = folder / rec["file"]
            if hashlib.sha256(path.read_bytes()).hexdigest() != rec["sha256"]:
                raise ValueError("Training trajectory checksum mismatch")
            LAYOUTS[layout] = geometries[layout] if visit else rec["geometry"]
            sim = PickScene(layout, hz=30, width=640, height=480)
            try:
                if visit:
                    score = restore(sim, visit / "snapshots", layout)
                    if (
                        hashlib.sha256(sim.integration_state().astype("<f8").tobytes()).hexdigest()
                        != rec["query_state_sha256"]
                    ):
                        raise ValueError("Wrong learner state")
                else:
                    score = PickScore(float(sim.object_pos(GATE["target"])[2]))
                    state = sim.integration_state().astype("<f8")
                    if hashlib.sha256(state.tobytes()).hexdigest() != rec["initial_state_sha256"]:
                        with np.load(folder / "original-homes.npz") as frozen:
                            original = frozen[str(layout)]
                        if hashlib.sha256(original.tobytes()).hexdigest() != rec["initial_state_sha256"]:
                            raise ValueError("Wrong teacher reset")
                        np.testing.assert_array_max_ulp(original, state, maxulp=2)
                with np.load(path) as data:
                    actions = data["actions"]
                tick = 0
                while not score.reason and sim.ticks < 240:
                    obs = camera.observation(sim)
                    if visit and tick == 0:
                        image_ids = [hashlib.sha256(obs[k].tobytes()).hexdigest() for k in CAMERAS]
                        if image_ids != rec["query_cameras_sha256"]:
                            raise ValueError("Learner camera replay changed")
                    targets = actions[tick + 3 : tick + 160 : 4]
                    if len(targets) != 40:
                        raise ValueError("Missing trajectory padding")
                    yield (
                        (layout, sim.ticks, 8),
                        window(
                            to_model_units(obs["observation.state"]),
                            [obs[k] for k in CAMERAS],
                            GATE["instruction"],
                            targets,
                        ),
                    )
                    for cmd in commands(to_sim_units(targets[:8]), sim.env.data.ctrl.copy(), 4):
                        sim.step(cmd, score)
                        if score.reason or sim.ticks >= 240:
                            break
                    tick += 32
                if score.reason != "lifted_and_held":
                    raise ValueError(f"Eight-knot teacher replay failed for {layout}")
            finally:
                sim.env.close()


def run(checkpoint, data, curriculum, out):
    out.mkdir(exist_ok=True, parents=True)
    runtime = load_parent(checkpoint)
    previous = out / "original.features"
    if not previous.exists():
        bank = encode(
            runtime, itertools.chain(examples(data, "first"), examples(curriculum, "curriculum")), optics=True
        )
        torch.save(bank, previous)
    old = torch.load(previous, weights_only=True)
    held = {r[0] for r in old if r[0] >= 74000 and (r[0] - 74000) % 8 == 1}
    first = out / "round1.pt"
    if not first.with_suffix(".json").is_file():
        train(
            runtime,
            old,
            first,
            held,
            {r[0] for r in old if 62000 <= r[0] < 63000},
            "round1",
            deployment=DEPLOYMENT,
        )
    visit = out / "acquisition" / "round1"
    if not (visit / "actions.npz").exists():
        evaluate(
            checkpoint, out / "acquisition", "acquisition", 24, [first], data, snapshots=True, runtime=runtime
        )
    doc = json.loads((visit / "trials.json").read_bytes())
    if doc["checkpoint"] != hashlib.sha256(first.read_bytes()).hexdigest():
        raise ValueError("Acquisition checkpoint mismatch")
    misses = {r["layout"] for r in doc["trials"] if not r["success"]}
    fixes = out / "takeovers"
    if not (fixes / "verified.json").exists():
        collect(visit, data, fixes)
    file = out / "new.features"
    if not file.exists():
        new = encode(
            runtime,
            itertools.chain(
                examples(data, "second", misses), examples(fixes, "verified", misses, data, visit)
            ),
            optics=True,
        )
        torch.save(new, file)
    new = torch.load(file, weights_only=True)
    rng = np.random.default_rng(214)
    replay = []
    pool = [r for r in old if r[0] not in held]
    for r in new:
        matches = [s for s in pool if s[1] == r[1]]
        if not matches:
            nearest = min(abs(s[1] - r[1]) for s in pool)
            matches = [s for s in pool if abs(s[1] - r[1]) == nearest]
        replay.append(matches[rng.integers(len(matches))])
    start = torch.load(first.with_suffix(".latent"), weights_only=True)
    for name, extra in (("round2", new), ("replay", replay)):
        file = out / f"{name}.pt"
        if not file.with_suffix(".json").exists():
            train(
                runtime,
                old + 4 * extra,
                file,
                held,
                misses if name == "round2" else set(),
                name,
                start,
                deployment=DEPLOYMENT,
            )
    paths = [first, out / "round2.pt", out / "replay.pt"]
    for split in ("feedback_test", "feedback_repeat"):
        if not all((out / split / p.stem / "actions.npz").exists() for p in paths):
            evaluate(checkpoint, out / split, split, 32, paths, data, controls=True, runtime=runtime)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("checkpoint", "data", "curriculum", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
