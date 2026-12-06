"""Replay the first prespecified confirmation seed from each task under the fitted head and SmolVLA."""

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
from transfer_metaworld import image, scene


def snapshots(task, seed, path, expected, ticks):
    env, _ = scene(task, seed)
    frames = {}
    last = None
    try:
        with np.load(path) as z:
            actions = z["actions"]
        for t in range(max(ticks) + 1):
            if t in ticks:
                if t <= len(actions) or last is None:
                    last = cv2.resize(image(env), (420, 420))[:, :, ::-1]
                frames[t] = last
            if t < len(actions):
                _, _, _, _, info = env.step(actions[t])
        if bool(info["success"]) != expected:
            raise ValueError("Video trace disagrees with stored success")
    finally:
        env.close()
    return frames


def render(root, protocol, destination):
    cfg = json.loads(protocol.read_bytes())["metaworld"]
    seed = cfg["correction_followup"]["confirmation_range"][0]
    out = subprocess.Popen(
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
            "840x490",
            "-r",
            "12",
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
        for task in cfg["tasks"]:
            part = root / "calibrated/matched" / task
            arms = ("before", "smolvla")
            scores = [
                next(
                    r
                    for r in json.loads((part / a / "scores.json").read_bytes())
                    if r["seed"] == seed
                )
                for a in arms
            ]
            n = max(r["ticks"] for r in scores)
            ticks = np.unique(np.rint(np.linspace(0, n, 55)).astype(int)).tolist()
            shots = [
                snapshots(
                    task, seed, part / a / f"{policy}-{seed}.npz", r["success"], ticks
                )
                for a, policy, r in zip(
                    arms, ("rgb-landmark", "smolvla"), scores, strict=True
                )
            ]
            for t in ticks + [n] * 6:
                canvas = np.full((490, 840, 3), 247, np.uint8)
                for j, (s, r) in enumerate(zip(shots, scores, strict=True)):
                    x = 420 * j
                    canvas[38:458, x : x + 420] = s[t]
                    title = ("Waypoint student", "Released SmolVLA")[j]
                    cv2.putText(
                        canvas,
                        title,
                        (x + 9, 26),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (37, 40, 39),
                        1,
                        cv2.LINE_AA,
                    )
                    mark = (
                        ("success" if r["success"] else "timeout")
                        if t >= r["ticks"]
                        else f"step {t}"
                    )
                    cv2.putText(
                        canvas,
                        task.removesuffix("-v3") + "  |  " + mark,
                        (x + 9, 481),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.54,
                        (37, 40, 39),
                        1,
                        cv2.LINE_AA,
                    )
                out.stdin.write(canvas.tobytes())
    finally:
        out.stdin.close()
        if out.wait():
            raise RuntimeError("FFmpeg failed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "protocol", "destination"):
        p.add_argument(k, type=Path)
    render(**vars(p.parse_args()))
