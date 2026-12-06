"""Replay a paired native GR00T miss and lift from its recorded six-joint actions."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from native_decoder_lessons import OFFSETS, scene
from render_readout_pair import write_panels

from so101_recovery.volo.pick_gate import GATE, LAYOUTS, PickScene, PickScore


def sample(sim, score):
    rgb = sim.env.camera_observation(480, 320, camera="overview")["rgb"].copy()
    return rgb, max(0.0, score.max_lift_m * 1000)


def render(split, out, before_arm="round1", after_arm="round2"):
    labels = (before_arm, after_arm)
    arms = [json.loads((split / label / "trials.json").read_bytes()) for label in labels]
    before, after = next(
        (a, b)
        for a, b in zip(*(arm["trials"] for arm in arms), strict=True)
        if not a["success"] and b["success"]
    )
    for key in ("layout", "seed", "initial_state_sha256", "initial_cameras_sha256"):
        if before[key] != after[key]:
            raise ValueError("Unmatched pair")
    layout = before["layout"]
    cohort = arms[0]["split"]
    if cohort == "acquisition":
        homes = json.loads((split.parent / "homes" / "second.json").read_bytes())["lessons"]
        (spec,) = [row["geometry"] for row in homes if row["geometry"]["id"] == layout]
    else:
        spec = scene(cohort, layout - OFFSETS[cohort])
    LAYOUTS[layout] = spec
    panels = []
    for label, trial in zip(labels, (before, after), strict=True):
        sim = PickScene(layout, hz=30, width=640, height=480)
        try:
            score = PickScore(float(sim.object_pos(GATE["target"])[2]))
            with np.load(split / label / "actions.npz") as z:
                actions = z[str(layout)]
            if hashlib.sha256(actions.tobytes()).hexdigest() != trial["applied_actions_sha256"]:
                raise ValueError("Saved trajectory checksum differs")
            frames = []

            for cmd in actions:
                if sim.ticks % 2 == 0:
                    frames.append(sample(sim, score))
                if score.reason:
                    raise ValueError("Recorded controls continued beyond the replayed verdict")
                sim.step(cmd, score)
            frames.append(sample(sim, score))
            if sim.ticks != trial["ticks"] or (score.reason or "timeout") != trial["reason"]:
                raise ValueError("Replayed verdict or control count changed")
            np.testing.assert_allclose(
                [score.max_lift_m, score.longest_hold_s],
                [trial["max_lift_m"], trial["hold_s"]],
                rtol=0,
                atol=1e-6,
            )
            panels.append(frames)
        finally:
            sim.env.close()
    write_panels(panels, before, after, out)
    print(layout, before["max_lift_m"], after["max_lift_m"], after["hold_s"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("split", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--before-arm", default="round1")
    parser.add_argument("--after-arm", default="round2")
    render(**vars(parser.parse_args()))
