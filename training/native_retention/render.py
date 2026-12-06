"""Replay the first scheduled held-out layout in each bank under both instructions."""

import argparse
import subprocess
from pathlib import Path

import cv2
import numpy as np
from continual_tasks import new_scene
from episodes import CFG, digest, judge, read


def panel(out, bank, arm, task):
    path = out / "test" / bank / "0" / f"{arm}-{task}.json"
    r = read(path)
    sim = new_scene(r["layout"])
    images = []
    try:
        gate = judge(sim, task)
        with np.load(path.with_suffix(".npz")) as z:
            actions = z["actions"]
        for t in range(1, 301):
            if t <= len(actions):
                sim.step(actions[t - 1], gate)
            if t % 6 == 0:
                if t - 6 >= len(actions):
                    images.append(images[-1])
                else:
                    v = sim.env.camera_observation(320, 208, camera="overview")["rgb"]
                    images.append(v[:, :, ::-1].copy())
        if digest(sim.integration_state()) != r["end"]:
            raise ValueError("Video replay diverged")
    finally:
        sim.env.close()
    return images, r


def render(out, video):
    size = (960, 526)
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        "960x526",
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
        str(video),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    arms = ("parent", "misses", "fresh")
    titles = (
        "Starting pick checkpoint",
        "After corrections",
        "After fresh demonstrations",
    )
    try:
        for bank in CFG["banks"]:
            clips = {
                (a, t): panel(out, bank, a, t) for a in arms for t in ("pick", "place")
            }
            for tick in range(64):
                canvas = np.full((size[1], size[0], 3), 247, np.uint8)
                for j, (arm, title) in enumerate(zip(arms, titles, strict=True)):
                    x = j * 320
                    cv2.putText(
                        canvas,
                        title,
                        (x + 5, 22),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.58,
                        (35, 40, 37),
                        1,
                        cv2.LINE_AA,
                    )
                    for k, task in enumerate(("pick", "place")):
                        imgs, r = clips[arm, task]
                        top = 30 + 248 * k
                        canvas[top : top + 208, x : x + 320] = imgs[
                            min(tick, len(imgs) - 1)
                        ]
                        label = f"Run {bank.upper()}  |  {task.capitalize()} red"
                        if (tick + 1) * 6 >= r["ticks"]:
                            label += "  |  " + (
                                "Passed" if r["metrics"]["success"] else "Failed"
                            )
                        cv2.putText(
                            canvas,
                            label,
                            (x + 5, top + 230),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.51,
                            (35, 40, 37),
                            1,
                            cv2.LINE_AA,
                        )
                proc.stdin.write(canvas.tobytes())
    finally:
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Video encoder failed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("video", type=Path)
    a = p.parse_args()
    render(a.out, a.video)
