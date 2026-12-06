"""Render two RGB observations per training layout for a frozen-VLM spatial readout."""

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from aux_scenes import _sample

from so101_recovery.volo.learned_client import CAMERAS, to_model_units
from so101_recovery.volo.pick_gate import LAYOUTS, PickScene


def scene_spec(split, i):
    start = {"train": 65000, "validation": 66000, "test": 67000, "acquisition": 68000}[split]
    domain = f"recoverarm-feature-readout-v1/{split}/{i}"
    for retry in range(100):
        key = domain if retry == 0 else f"{domain}/placement-{retry}"
        seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "big")
        try:
            return _sample(i, seed, start + i, split)
        except RuntimeError as err:
            if str(err) != "Could not place the object with frozen clearance":
                raise
    raise RuntimeError("Exhausted layout placement attempts")


def observations(sim, clearing, score=None, renderer=None):
    home = renderer.observation(sim) if renderer else sim.observation()
    for command in clearing:
        sim.step(command, score)
        if score is not None and score.reason:
            break
    clear = renderer.observation(sim) if renderer else sim.observation()
    return {
        name: np.stack([obs[key] for obs in (home, clear)]) for name, key in zip(("front", "wrist"), CAMERAS)
    } | {"state": to_model_units(np.stack([obs["observation.state"] for obs in (home, clear)]))}


def visible_label(rgb):
    r, g, b = rgb.astype(np.int16).transpose(2, 0, 1)
    mask = ((r > 75) & (r > 1.8 * g) & (r > 1.8 * b)).astype("uint8")
    n, _, stats, centers = cv2.connectedComponentsWithStats(mask)
    if n < 2:
        return [0.0, 0.0, 0.0]
    j = stats[1:, cv2.CC_STAT_AREA].argmax() + 1
    return [*centers[j], float(stats[j, cv2.CC_STAT_AREA])]


def motor_commands(start, motor, pixel):
    x, y = (pixel - motor["center"]) / motor["scale"]
    basis = np.array([1, x, y, x * x, x * y, y * y, x**3, x * x * y, x * y * y, y**3])
    predicted = (basis @ motor["coef"]).reshape(-1, 6)
    t = np.arange(1, 45)[:, None] / 44
    approach = start + t * t * (3 - 2 * t) * (predicted[0] - start)
    return np.concatenate((approach, predicted[1:], np.repeat(predicted[-1:], 240, axis=0)))


def render_one(args):
    clearing, output, split, i = args
    layout = scene_spec(split, i)
    path = output / f"{split}-{i:03d}.npz"
    if path.exists():
        with np.load(path) as data:
            if int(data["layout"]) != layout["id"] or data["front"].shape != (2, 480, 640, 3):
                raise ValueError("Existing example differs from the requested layout")
        return
    LAYOUTS[layout["id"]] = layout
    sim = PickScene(layout["id"], hz=30, width=640, height=480)
    try:
        views = observations(sim, clearing)
        labels = np.array([visible_label(im) for im in views["front"]])
        partial = path.with_suffix(".tmp")
        with partial.open("wb") as f:
            np.savez_compressed(f, **views, labels=labels, layout=layout["id"])
        partial.replace(path)
    finally:
        sim.env.close()
        del LAYOUTS[layout["id"]]


def collect(motor, output, count, split, workers):
    output.mkdir(parents=True, exist_ok=True)
    with np.load(motor) as model:
        clearing = model["clear"]
    args = ((clearing, output, split, i) for i in range(count))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for _ in pool.map(render_one, args):
            pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("motor", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("split", choices=["train", "validation", "acquisition"])
    parser.add_argument("count", type=int)
    parser.add_argument("--workers", type=int, default=3)
    collect(**vars(parser.parse_args()))
