"""Render the first all-three-success scene from its recorded joint commands."""

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
from grounded_pick import COLORS, ColorScores, layout, new_sim

from so101_recovery.volo.teacher_off_eval import sha


def render(run, receipt, dest):
    scenes = json.loads(receipt.read_bytes())["trials"]
    chosen = next(s for s in scenes if all(s["arms"]["after-blue"][c]["success"] for c in COLORS))
    index = chosen["scene"] - 80000
    row = layout("blind", index)
    sims = []
    scores, actions = [], []
    w, h = 1056, 460
    writer = None
    try:
        for c in COLORS:
            folder = run / "blind" / "after-blue" / str(index) / c
            trace = folder / "trace.npz"
            if sha(trace) != chosen["arms"]["after-blue"][c]["trace_sha256"]:
                raise ValueError("Changed action recording")
            sims.append(new_sim(row))
            scores.append(ColorScores(sims[-1], c))
            with np.load(trace) as z:
                actions.append(z["requested"].copy())
        writer = subprocess.Popen(
            [
                "ffmpeg",
                "-v",
                "error",
                "-n",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s",
                f"{w}x{h}",
                "-r",
                "15",
                "-i",
                "pipe:0",
                "-an",
                "-c:v",
                "libx264",
                "-threads",
                "2",
                "-crf",
                "22",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(dest),
            ],
            stdin=subprocess.PIPE,
        )
        for k in range(0, max(map(len, actions)) + 45, 2):
            img = np.full((h, w, 3), (240, 244, 243), np.uint8)

            def text(s, x, y, size=0.57, bold=1, canvas=img):
                cv2.putText(
                    canvas, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, (31, 41, 34), bold, cv2.LINE_AA
                )

            text("Same scene. Three instructions.", 18, 31, 0.86, 2)
            text(f"Frozen student  /  unseen layout {chosen['scene']}  /  teacher off", 18, 54, 0.52)
            for j, (c, sim, score, moves) in enumerate(zip(COLORS, sims, scores, actions, strict=True)):
                x = 11 + j * 351
                text(f"Pick up the {c} block", x, 88, 0.63, 2)
                shot = sim.frames()
                for eye, y in [("overhead", 100), ("wrist", 262)]:
                    frame = cv2.resize(shot[eye][..., ::-1], (206, 154), interpolation=cv2.INTER_AREA)
                    img[y : y + 154, x + 12 : x + 218] = frame
                    text(eye, x + 224, y + 20, 0.42)
                text(
                    ("Pick verified" if score.reason == "lifted_and_held" else "In progress"), x, 445, 0.54, 2
                )
                for u in range(k, min(k + 2, len(moves))):
                    sim.step(moves[u], score)
            writer.stdin.write(img.tobytes())
        for c, s in zip(COLORS, scores, strict=True):
            if (
                not s.result()["success"]
                or abs(s.result()["peak_lift_mm"] - chosen["arms"]["after-blue"][c]["peak_lift_mm"]) > 1e-6
            ):
                raise ValueError("Replayed physics differs from the recorded verdict")
        writer.stdin.close()
        if writer.wait():
            raise RuntimeError("Video encoding failed")
    finally:
        if writer is not None and writer.poll() is None:
            writer.kill()
            writer.wait()
        for sim in sims:
            sim.env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("run", "receipt", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    render(args.run, args.receipt, args.output)
