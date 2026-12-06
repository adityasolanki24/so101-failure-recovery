"""Render the first gained pick, place and push with V3 and its sequential recovery head side by side."""

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
from continual_tasks import TASKS, TaskScore, geometry, new_scene


def render(folder, protocol, destination):
    rows = json.loads((folder / "sequential/results.json").read_bytes())["confirmation"]
    examples = []
    writer = subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            "960x390",
            "-r",
            "15",
            "-i",
            "pipe:0",
            "-an",
            "-c:v",
            "libx264",
            "-crf",
            "23",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(destination),
        ],
        stdin=subprocess.PIPE,
    )
    try:
        for task in TASKS:
            gained = []
            for r in rows:
                if (
                    r["arm"] != "sequential-misses"
                    or r["task"] != task
                    or not r["success"]
                ):
                    continue
                key = f"confirmation-{r['index']}-{task}-{r['color']}"
                base = json.loads((folder / "native" / (key + ".json")).read_bytes())
                if not base["success"]:
                    gained.append((key, r, base))
            if not gained:
                continue
            key, r, base = gained[0]
            examples.append(
                {
                    "case": key,
                    "selection": "first confirmation gain in registered layout/color order",
                }
            )
            images = []
            for path, outcome in (
                (folder / "native" / (key + ".npz"), base),
                (folder / "scores" / (key + "-sequential-misses.npz"), r),
            ):
                sim = new_scene(
                    geometry(protocol["name"] + "/confirmation", r["index"])
                )
                try:
                    judge = TaskScore(sim, task, r["color"])
                    shots = []
                    with np.load(path) as z:
                        for i, a in enumerate(z["actions"]):
                            sim.step(a, judge)
                            if i % 2 == 0 or judge.reason:
                                rgb = sim.env.camera_observation(
                                    480, 320, camera="overview"
                                )["rgb"]
                                shots.append((rgb[:, :, ::-1].copy(), judge.reason))
                    if any(judge.metrics()[k] != outcome[k] for k in judge.metrics()):
                        raise ValueError("Video replay score mismatch")
                    images.append(shots)
                finally:
                    sim.env.close()
            for i in range(max(map(len, images)) + 5):
                canvas = np.full((390, 960, 3), 246, np.uint8)
                for j, shots in enumerate(images):
                    bgr, status = shots[min(i, len(shots) - 1)]
                    x = 480 * j
                    canvas[37:357, x : x + 480] = bgr
                    cv2.putText(
                        canvas,
                        ("Native GR00T V3", "GR00T + learned recovery")[j],
                        (x + 10, 26),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (40, 42, 41),
                        1,
                        cv2.LINE_AA,
                    )
                    text = f"{task} {r['color']} | " + (
                        status
                        or (
                            "timeout"
                            if i >= len(shots) - 1
                            else f"{min(i, len(shots) - 1) / 15:.1f} s"
                        )
                    )
                    cv2.putText(
                        canvas,
                        text,
                        (x + 10, 380),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.58,
                        (40, 42, 41),
                        1,
                        cv2.LINE_AA,
                    )
                writer.stdin.write(canvas.tobytes())
    finally:
        writer.stdin.close()
        if writer.wait():
            raise RuntimeError("Video encoder failed")
    if not examples:
        raise ValueError("No gained trials")
    destination.with_suffix(".json").write_text(json.dumps(examples))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("protocol", type=Path)
    p.add_argument("destination", type=Path)
    a = p.parse_args()
    render(a.folder, json.loads(a.protocol.read_bytes()), a.destination)
