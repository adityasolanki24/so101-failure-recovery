"""Render the first scheduled test home from each bank at the same simulation time."""

import argparse
import subprocess
from pathlib import Path

import cv2
import numpy as np
from continual_tasks import new_scene
from episodes import read, write
from handoff import HANDOFF, place_gate

PANELS = {
    "parent": "Original native weights",
    "new_fit": "Retrained native weights",
    "mean": "Fixed mean trajectory",
    "teacher": "Calibrated teacher",
}


def frames(folder, arm, alternate=None):
    trial = read(folder / ("new_fit.json" if alternate else f"{arm}.json"))
    success = (
        read(alternate / "result.json")["arms"][arm] if alternate else trial["metrics"]
    )["success"]
    prefix = np.load(folder / "shared.npz")["prefix"]
    suffix = np.load((alternate or folder) / f"{arm}.npz")["actions"]
    tape = np.concatenate((prefix, suffix.reshape(-1, 6)))
    sim = new_scene(trial["layout"])
    result = []
    try:
        gate = place_gate(sim)
        for t in range(300):
            if t < len(tape):
                sim.step(tape[t], gate)
            if (t + 1) % 6 == 0:
                if result and t >= len(tape) + 5:
                    result.append(result[-1])
                else:
                    rgb = sim.env.camera_observation(320, 192, camera="overview")["rgb"]
                    result.append(rgb[:, :, ::-1].copy())
        if gate.metrics()["success"] != success:
            raise ValueError("Video outcome differs")
        return result, len(tape), success
    finally:
        sim.env.close()


def render(out, relative=False):
    titles = PANELS
    dest = out
    indices = {"a": 0, "b": 0}
    if relative:
        dest = out / "frame"
        titles = {
            "new_fit": "Retrained native weights",
            "fixed": "Fixed destination",
            "visual": "Camera-guided destination",
            "teacher": "Calibrated teacher",
        }
        rows = read(dest / "scorecard.json")["trials"]
        for bank in indices:
            indices[bank] = next(
                (
                    r["index"]
                    for r in rows
                    if r["bank"] == bank and r["arms"]["visual"]["success"]
                ),
                16,
            )
        write(
            dest / "video-layouts.json",
            {"first_visual_success_or_first_scheduled": indices},
        )
    panels = {}
    for bank, index in indices.items():
        folder = Path("test") / bank / str(index)
        for arm in titles:
            alternate = dest / folder if arm in ("fixed", "visual") else None
            panels[bank, arm] = frames(out / folder, arm, alternate)
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        "1280x490",
        "-r",
        "10",
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-crf",
        "21",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(dest / "comparison.mp4"),
    ]

    def label(image, text, x, y):
        cv2.putText(
            image,
            text,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.54,
            (42, 40, 35),
            1,
            cv2.LINE_AA,
        )

    with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
        for k in range(60):
            canvas = np.full((490, 1280, 3), 248, np.uint8)
            tick = min(300, 6 * (k + 1))
            for j, (arm, title) in enumerate(titles.items()):
                x = j * 320
                label(canvas, title, x + 8, 23)
                for r, bank in enumerate(("a", "b")):
                    y = 34 + r * 226
                    movie, end, success = panels[bank, arm]
                    canvas[y : y + 192, x : x + 320] = movie[min(k, 49)]
                    status = "Native pick" if tick <= HANDOFF else "Placement"
                    if tick >= end:
                        status = "Placed" if success else "Failed"
                    label(
                        canvas,
                        f"Bank {bank.upper()}  |  {tick}/300  |  {status}",
                        x + 8,
                        y + 214,
                    )
            proc.stdin.write(canvas.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Video encoder failed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--relative", action="store_true")
    args = p.parse_args()
    render(args.out, args.relative)
