"""Produce an acquisition-only camera and contact diagnostic for revising the placement teacher."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from continual_tasks import BOWL, TaskScore, geometry, new_scene


def review(out, protocol):
    output = out / "revision"
    output.mkdir(exist_ok=True)
    records = []
    for i in range(4):
        for color in ("red", "blue"):
            key = f"acquisition-{i}-place-{color}"
            row = geometry(protocol["name"] + "/acquisition", i)
            student = json.loads((out / "scores" / (key + "-before.json")).read_bytes())
            if student["success"]:
                continue
            sim = new_scene(row)
            try:
                gate = TaskScore(sim, "place", color)
                with np.load(out / "scores" / (key + "-before.npz")) as z:
                    samples = []
                    for t, action in enumerate(z["actions"], 1):
                        sim.step(action, gate)
                        if t in (40, 100, 160, 200, 240, 280) or t == len(z["actions"]):
                            p = sim.object_pos(color + "_block")
                            samples.append(
                                {
                                    "tick": t,
                                    "block_xyz_m": p.tolist(),
                                    "bowl_gap_mm": round(
                                        float(np.linalg.norm(p[:2] - BOWL) * 1000), 2
                                    ),
                                    "bilateral_lift_seen": gate.bilateral_lift,
                                    "jaw_contacts": list(
                                        map(bool, sim.red_jaw_contacts())
                                    ),
                                    "target_gripper_radians": float(action[-1]),
                                }
                            )
                            if t == 40 or t == len(z["actions"]):
                                for k, v in sim.frames().items():
                                    cv2.imwrite(
                                        str(output / f"{key}-{t}-{k}.jpg"),
                                        v[:, :, ::-1],
                                    )
                records.append(
                    {"key": key, "verdict": gate.metrics(), "samples": samples}
                )
            finally:
                sim.env.close()
    (output / "diagnostic.json").write_text(json.dumps(records, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("protocol", type=Path)
    a = p.parse_args()
    review(a.out, json.loads(a.protocol.read_bytes()))
