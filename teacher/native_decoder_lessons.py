"""Collect verified full picks and matched native action labels on previously failed layouts."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from aspire_pick import TeachingSession
from aux_scenes import _sample

from so101_recovery.volo.learned_client import CAMERAS, to_model_units
from so101_recovery.volo.pick_gate import GATE, GATE_SHA, LAYOUTS, PickScene, PickScore

ANCHORS = (0, 32, 40, 64, 80, 96, 120, 128, 144, 160)
CLEAR = (0.135, -0.185, 0.105)


OFFSETS = {
    "pilot": 71000,
    "test": 72000,
    "repeat": 73000,
    "additional": 74000,
    "confirm": 75000,
    "confirm_repeat": 76000,
    "phase_test": 77000,
    "phase_repeat": 78000,
    "few_test": 79000,
    "few_repeat": 80000,
    "feedback_test": 81000,
    "feedback_repeat": 82000,
    "mlp_confirm": 83000,
    "mlp_confirm_repeat": 84000,
    "ground_test": 85000,
    "ground_repeat": 86000,
    "position_test": 87000,
    "position_repeat": 88000,
    "grid_test": 89000,
    "grid_repeat": 90000,
    "residual_test": 91000,
    "residual_repeat": 92000,
    "mass_test": 93000,
    "mass_repeat": 94000,
    "mass_confirm": 95000,
    "mass_confirm_repeat": 96000,
    "joint_test": 97000,
    "joint_repeat": 98000,
}


def scene(split, i):
    for attempt in range(100):
        domain = f"native-decoder-v1/{split}/{i}/{attempt}"
        seed = int.from_bytes(hashlib.sha256(domain.encode()).digest()[:4], "big")
        try:
            return _sample(i, seed, OFFSETS[split] + i, split)
        except RuntimeError as exc:
            if str(exc) != "Could not place the object with frozen clearance":
                raise
    raise RuntimeError("Could not sample scene")


def commands(knots, start, stride):
    if stride == 1:
        return knots
    previous = np.concatenate((start[None], knots[:-1]), axis=0)
    fraction = np.arange(1, stride + 1)[None, :, None] / stride
    return (previous[:, None] + fraction * (knots - previous)[:, None]).reshape(-1, 6)


class Lesson(TeachingSession):
    def __init__(self, sim, renderer=None):
        self.renderer = renderer
        self.sim = sim
        self.score = PickScore(float(sim.object_pos(GATE["target"])[2]))
        self.start = sim.ticks
        self.views = {}
        self.actions = []
        self.localizations = []

    def record_step(self, action):
        tick = self.sim.ticks - self.start
        if tick in ANCHORS:
            obs = self.renderer.observation(self.sim) if self.renderer else self.sim.observation()
            self.views[tick] = (to_model_units(obs["observation.state"]), *[obs[k].copy() for k in CAMERAS])
        self.sim.step(action, self.score)
        self.actions.append(self.sim.env.data.ctrl.copy())


def collect_one(args):
    row, folder = args
    layout = row["id"]
    LAYOUTS[layout] = row
    sim = PickScene(layout, hz=30, width=640, height=480)
    try:
        initial = hashlib.sha256(sim.integration_state().astype("<f8").tobytes()).hexdigest()
        lesson = Lesson(sim)
        lesson.move_to_pose(CLEAR, 0.52, 32 / 30)
        try:
            x, y, z = lesson.localize_object("red block")["top_center_m"]
        except ValueError as exc:
            return {"layout": layout, "rejected": str(exc)}
        radius = np.hypot(x, y)
        x, y = x - 0.0025 * x / radius, y - 0.0025 * y / radius
        for dz, grip, seconds in (
            (0.05, 0.52, 1.45),
            (-0.005, 0.52, 1.1),
            (-0.005, -0.13, 0.75),
            (0.06, -0.13, 1.5),
        ):
            lesson.move_to_pose((x, y, z + dz), grip, seconds)
        if lesson.score.reason != "lifted_and_held":
            return {"layout": layout, "rejected": lesson.score.reason or "timeout"}
        a = np.stack(lesson.actions)
        ticks = len(a)
        a = np.concatenate((a, np.repeat(a[-1:], 180, axis=0)))
        verdict = {
            "layout": layout,
            "geometry": row,
            "initial_state_sha256": initial,
            "ticks": ticks,
            "lift_m": lesson.score.max_lift_m,
            "hold_s": lesson.score.longest_hold_s,
        }
    finally:
        sim.env.close()
    # Check that temporal resampling itself preserves a pick from home.
    sim = PickScene(layout, hz=30, width=640, height=480)
    try:
        score = PickScore(float(sim.object_pos(GATE["target"])[2]))
        for tick, used in ((0, 8), (32, 40), (192, 12)):
            knots = a[tick + 3 : tick + 4 * used : 4]
            for action in commands(knots, sim.env.data.ctrl.copy(), 4):
                sim.step(action, score)
                if score.reason:
                    break
            if score.reason:
                break
        verdict["stride4_verified"] = score.reason == "lifted_and_held"
        verdict["stride4_lift_m"] = score.max_lift_m
        verdict["stride4_hold_s"] = score.longest_hold_s
    finally:
        sim.env.close()
    keys = sorted(lesson.views)
    dest = folder / f"{layout}.npz"
    np.savez_compressed(
        dest,
        ticks=keys,
        actions=to_model_units(a),
        **{
            name: np.stack([lesson.views[t][i] for t in keys])
            for i, name in enumerate(("state", "front", "wrist"))
        },
    )
    verdict["file"] = dest.name
    verdict["sha256"] = hashlib.sha256(dest.read_bytes()).hexdigest()
    return verdict


def collect(native, acquire, output, workers):
    parent = json.loads(native.read_bytes())
    acquisitions = json.loads(acquire.read_bytes())
    if (
        parent["gate"] != GATE_SHA
        or parent["identity"] != acquisitions["identity"]
        or acquisitions["gate"] != GATE_SHA
    ):
        raise ValueError("Mismatched native student receipts")
    misses = [
        r
        for r in parent["trials"]
        if r["cohort"] == "fresh" and not r["success"] and not r["teacher_actions"]
    ]
    first = [_sample(r["layout"] - 62000, r["layout_seed"], r["layout"], "fresh") for r in misses]
    second = [r["geometry"] for r in acquisitions["trials"] if not r["success"] and not r["teacher_actions"]]
    if len(first) != 32 or len(second) != 24:
        raise ValueError("Expected 32 and 24 recorded V3 misses")
    output.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for group, rows in (("first", first), ("second", second)):
            results = list(pool.map(collect_one, [(r, output) for r in rows]))
            (output / f"{group}.json").write_text(
                json.dumps(
                    {
                        "parent": parent["identity"],
                        "gate": GATE_SHA,
                        "source_sha256": hashlib.sha256(
                            (native if group == "first" else acquire).read_bytes()
                        ).hexdigest(),
                        "lessons": results,
                    },
                    indent=2,
                )
            )
            print(
                group,
                "verified",
                sum("file" in r for r in results),
                "of",
                len(rows),
                "stride 4",
                sum(bool(r.get("stride4_verified")) for r in results),
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("native", "acquire", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--workers", type=int, default=2)
    collect(**vars(p.parse_args()))
