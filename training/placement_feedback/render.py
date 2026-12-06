"""Render the first scheduled layout and first target in each bank, selected independently of results."""

import argparse
import subprocess
from pathlib import Path

import cv2
import numpy as np
from contexts import files, layout, read
from continual_tasks import new_scene
from controller import digest


def shots(cfg, out, bank, arm):
    color = cfg["colors"][0]
    dest = out / "test" / bank / f"0-{color}"
    record = read(dest / (arm + "-final.json"))
    with (
        np.load(files(out, bank, "test", 0, color)) as start,
        np.load(dest / (arm + ".npz")) as second,
        np.load(dest / (arm + "-pick.npz")) as last,
    ):
        actions = np.concatenate([start["push"], second["actions"], last["actions"]])
    sim = new_scene(layout(cfg, bank, "test", 0))
    frames = []
    try:
        for t, a in enumerate(actions, 1):
            sim.step(a)
            if t % 8 == 0 or t == len(actions):
                rgb = sim.env.camera_observation(360, 240, camera="overview")["rgb"]
                frames.append((rgb[:, :, ::-1].copy(), t))
        if digest(sim.integration_state()) != record["end_state"]:
            raise ValueError("Video replay diverged")
    finally:
        sim.env.close()
    return frames, record


def render(cfg, out, destination):
    arms = ("legacy", "corrections", "fresh")
    titles = ("Original hybrid", "Taught from misses", "Taught from fresh starts")
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        "1080x314",
        "-r",
        "12",
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-crf",
        "22",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(destination),
    ]
    writer = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        for bank in cfg["banks"]:
            clips = [shots(cfg, out, bank, a) for a in arms]
            n = len(clips[0][0])
            for i in range(n + 16):
                canvas = np.full((314, 1080, 3), 246, np.uint8)
                for j, (clip, r) in enumerate(clips):
                    frame, t = clip[min(i, n - 1)]
                    x = j * 360
                    canvas[36:276, x : x + 360] = frame
                    desc = ("push blue", "place red", "hold blue")[
                        min(2, (t - 1) // 300)
                    ]
                    if i >= n:
                        desc = (
                            "Full chain passed" if r["chain"] else "Full chain failed"
                        )
                    for y, label in (
                        (25, titles[j]),
                        (300, f"Bank {bank.upper()}  |  {desc}  |  {t / 30:.1f} s"),
                    ):
                        cv2.putText(
                            canvas,
                            label,
                            (x + 8, y),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.56,
                            (35, 40, 37),
                            1,
                            cv2.LINE_AA,
                        )
                writer.stdin.write(canvas.tobytes())
    finally:
        writer.stdin.close()
        if writer.wait():
            raise RuntimeError("Video encoder failed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("config", "out", "video"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    render(read(a.config), a.out, a.video)
