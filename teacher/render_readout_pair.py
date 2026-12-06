"""Replay the first newly successful test layout from its saved readout coordinates."""

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
from prepare_vlm_readout import motor_commands, scene_spec

from so101_recovery.volo.pick_gate import GATE, LAYOUTS, PickScene, PickScore


def render(run, motor_file, dest, refinement=False):
    if refinement:
        rows = json.loads((run / "trials.json").read_text())
        record = next(
            r
            for r in rows
            if not r["arms"]["refined_initial"]["success"] and r["arms"]["refined_updated"]["success"]
        )
        layout = record["layout"]
        before, after = (record["arms"][key] for key in ("refined_initial", "refined_updated"))
        coordinate = "pixel"
    else:
        arms = [json.loads((run / f"{s}-physics.json").read_text())["trials"] for s in ("initial", "updated")]
        before, after = next((x, y) for x, y in zip(*arms, strict=True) if not x["success"] and y["success"])
        if before["layout"] != after["layout"] or before["query_rgb_sha256"] != after["query_rgb_sha256"]:
            raise ValueError("Ineligible comparison")
        layout = before["layout"]
        coordinate = "predicted_pixel"
    row = scene_spec("test", layout - 67000)
    LAYOUTS[row["id"]] = row
    panels = []
    with np.load(motor_file) as motor:
        for trial in (before, after):
            sim = PickScene(row["id"], hz=30, width=640, height=480)
            score = PickScore(float(sim.object_pos(GATE["target"])[2]))
            frames = []
            try:
                seq = motor["clear"]
                for tick in range(240):
                    if tick == len(motor["clear"]):
                        seq = motor_commands(
                            sim.env.data.qpos[:6].copy(), motor, np.array(trial[coordinate], np.float32)
                        )
                    if tick % 2 == 0:
                        rgb = sim.env.camera_observation(480, 320, camera="overview")["rgb"]
                        frames.append((rgb.copy(), max(0.0, score.max_lift_m * 1000)))
                    sim.step(seq[tick if tick < len(motor["clear"]) else tick - len(motor["clear"])], score)
                    if score.reason:
                        break
                if (score.reason or "timeout") != trial["reason"] or sim.ticks != trial["ticks"]:
                    raise ValueError("Replayed verdict or control count differs from the trial")
                np.testing.assert_allclose(
                    [score.max_lift_m, score.longest_hold_s],
                    [trial["max_lift_m"], trial["longest_hold_s"]],
                    rtol=0,
                    atol=1e-6,
                )
                frames.append(
                    (
                        sim.env.camera_observation(480, 320, camera="overview")["rgb"].copy(),
                        score.max_lift_m * 1000,
                    )
                )
                panels.append(frames)
            finally:
                sim.env.close()
    write_panels(panels, before, after, dest)
    print("Verified replay of layout", row["id"], "with original verdicts and contact-gate measurements")


def write_panels(panels, before, after, dest):
    n = max(map(len, panels)) + 15
    args = [
        "ffmpeg",
        "-v",
        "error",
        "-n",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        "960x418",
        "-r",
        "15",
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(dest),
    ]
    with subprocess.Popen(args, stdin=subprocess.PIPE) as writer:
        for t in range(n):
            canvas = np.full((418, 960, 3), 248, np.uint8)
            for i, (label, images, trial) in enumerate(
                zip(("Before corrections", "After corrections"), panels, (before, after), strict=True)
            ):
                offset = i * 480
                rgb, lift = images[min(t, len(images) - 1)]
                canvas[43:363, offset : offset + 480] = rgb[:, :, ::-1]
                cv2.putText(
                    canvas,
                    label,
                    (offset + 14, 29),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.78,
                    (45, 45, 39),
                    2,
                    cv2.LINE_AA,
                )
                verdict = "held" if trial["success"] else "missed"
                state = f"Peak lift {lift:.1f} mm"
                if t >= len(images) - 1:
                    state += f"   |   {verdict}"
                cv2.putText(
                    canvas,
                    state,
                    (offset + 14, 397),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.68,
                    (63, 59, 51),
                    1,
                    cv2.LINE_AA,
                )
            writer.stdin.write(canvas.tobytes())
        writer.stdin.close()
        if writer.wait():
            raise RuntimeError("Video encoder failed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("run", "motor_file", "dest"):
        p.add_argument(k, type=Path)
    p.add_argument(
        "--refinement", action="store_true", help="Use the early-patch and contextual readouts together"
    )
    render(**vars(p.parse_args()))
