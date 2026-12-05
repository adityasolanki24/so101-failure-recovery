"""Render the original and trained GR00T at one identical, registered cube position."""
import argparse
from contextlib import ExitStack, closing
from itertools import zip_longest
import json
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

from eval_auxiliary import registered
from eval_local_tolerance import config
from render_teacher_off import learned_frames
from so101_recovery.volo.teacher_off_eval import HZ, digest, read_result, sha


def label(canvas, text, x, y, scale=.65, color=(45, 49, 43), weight=1):
    cv2.putText(canvas, text, (x,y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, weight, cv2.LINE_AA)


def render(root, layout, output):
    settings = config()
    with registered(settings["layouts"]) as ids, ExitStack() as stack:
        if layout not in ids:
            raise ValueError("Choose a registered shifted scene")
        reports, streams = [], []
        for arm in ("original", "v3"):
            folder = root/arm
            run = json.loads((folder/"run.json").read_bytes())
            if run["policy"]["artifact_identity"] != settings["registration"]["arms"][arm]:
                raise ValueError("Checkpoint differs from the registered arm")
            report = read_result(folder, layout, digest(run))
            reports.append(report)
            streams.append(stack.enter_context(closing(learned_frames(folder/f"layout-{layout}", report))))
        if reports[0]["initial_state_sha256"] != reports[1]["initial_state_sha256"]:
            raise ValueError("Starting physics states differ")
        position = next(r for r in settings["layouts"] if r["id"] == layout)
        dx, dy = position["offset_mm"]
        if output.exists():
            raise FileExistsError(output)
        writer = imageio_ffmpeg.write_frames(str(output), (1120,736), fps=HZ, codec="libx264",
                                             pix_fmt_in="bgr24", output_params=["-movflags", "+faststart"])
        writer.send(None)
        try:
            last = [None, None]
            frame_count = 0
            for frames in zip_longest(*streams):
                canvas = np.full((736,1120,3), (240,246,248), np.uint8)
                label(canvas, "Could the arm pick after we moved the block?", 30, 43, 1.08, weight=2)
                label(canvas, f"Cube shift  X {dx:+d} mm, Y {dy:+d} mm    |    Same starting state    |    Teacher off", 32, 76, .65)
                for i, frame in enumerate(frames):
                    if frame is not None:
                        last[i] = frame
                    t, rgb, rise = last[i]
                    report = reports[i]
                    x = 30 + i*552
                    label(canvas, ("Original GR00T", "Fine-tuned GR00T V3")[i], x, 127, .86, weight=2)
                    for eye, start_y in (("overhead",151), ("wrist",396)):
                        img = cv2.resize(rgb[eye][:,:,::-1], (320,240), interpolation=cv2.INTER_AREA)
                        canvas[start_y:start_y+240, x+93:x+413] = img
                        label(canvas, "Overhead" if eye=="overhead" else "Wrist", x, start_y+19, .51)
                    terminal = frame is None or t >= report["duration_s"]-1e-9
                    result = ("Held 0.4 s" if report["success"] else report["reason"].replace("_", " ").capitalize()) if terminal else "Running"
                    label(canvas, f"{result}   |   {t:.2f} s   |   Peak {1000*rise:.1f} mm", x, 675, .72,
                          color=(67, 100, 0) if terminal and report["success"] else (45,49,43), weight=2)
                label(canvas, "A completed trial holds its final camera frame.", 31, 716, .53)
                writer.send(np.ascontiguousarray(canvas))
                frame_count += 1
            for _ in range(HZ):
                writer.send(canvas)
            return {"frames": frame_count + HZ, "fps": HZ, "sources": [r["mcap_sha256"] for r in reports]}
        finally:
            writer.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("layout",type=int)
    cli.add_argument("out",type=Path)
    args = cli.parse_args()
    receipt = render(args.root, args.layout, args.out)
    print(json.dumps({**receipt, "sha256": sha(args.out)}, indent=2))
