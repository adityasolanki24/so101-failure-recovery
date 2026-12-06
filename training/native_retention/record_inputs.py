"""Record actual teaching-camera inputs and native motor weight changes for the tracker."""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from episodes import CFG, read
from run_tracker import publish
from safetensors import safe_open


def record(out, parent):
    frames = out / "frames"
    frames.mkdir(exist_ok=True)
    for bank in CFG["banks"]:
        for arm in ("misses", "fresh"):
            receipt = out / "models" / bank / f"{arm}.json"
            while not receipt.exists():
                time.sleep(3)
            fit = read(receipt)
            name = fit["lessons"][0]
            file = out / "teaching" / bank / arm / f"{name}.npz"
            with np.load(file) as example:
                names = {}
                for camera, source in (("overhead", "front"), ("wrist", "wrist")):
                    leaf = f"native-{bank}-{arm}-{camera}.jpg"
                    if not cv2.imwrite(
                        str(frames / leaf), example[source][1][:, :, ::-1]
                    ):
                        raise ValueError("Cannot save training image")
                    names[camera] = leaf
            publish(
                out,
                "teacher",
                "complete",
                f"Inspected first verified {arm} lesson in bank {bank}",
                round_id=1,
                layout=int(name),
                teaching_tick=32,
                **names,
            )
            params = torch.load(receipt.with_suffix(".pt"), weights_only=True)
            u = params["units"]
            with safe_open(parent / "model.safetensors", framework="pt") as f:
                prefix = "_groot_model.action_head.action_decoder."
                delta = {
                    "input_weight_change_l2": float(
                        (
                            params["first"] - f.get_slice(prefix + "layer1.W")[0][:, u]
                        ).norm()
                    ),
                    "input_bias_change_l2": float(
                        (params["bias"] - f.get_slice(prefix + "layer1.b")[0][u]).norm()
                    ),
                    "motor_output_change_l2": float(
                        (
                            params["last"] - f.get_slice(prefix + "layer2.W")[0][u, :6]
                        ).norm()
                    ),
                }
            publish(
                out,
                "train",
                "complete",
                f"Measured shared {arm} motor weights for bank {bank}",
                round_id=2,
                branch=arm,
                training_steps=400,
                checkpoint_sha256=fit["sha256"],
                **delta,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("parent", type=Path)
    a = p.parse_args()
    record(a.out, a.parent)
