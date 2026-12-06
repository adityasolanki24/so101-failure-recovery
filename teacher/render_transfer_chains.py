"""Show the first matched two- and three-stage trials, with complete command replay."""

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
from continual_tasks import TaskScore, geometry, new_scene
from transfer_so101 import Monitor, final_goals


def frames(folder, row, layout):
    sim = new_scene(layout)
    shots = []
    origins = []
    last = 0
    try:
        path = folder / f"{row['arm']}-{row['index']}-{row['case']}.npz"
        with np.load(path) as saved:
            actions = saved["actions"]
        for (skill, color), end, score in zip(
            row["stages"], row["stage_ticks"], row["stage_scores"], strict=True
        ):
            origins.append({n: sim.object_pos(n).copy() for n in sim.objects})
            judge = TaskScore(sim, skill, color)
            observer = Monitor(judge, False)
            for t in range(last, end):
                sim.step(actions[t], observer)
                if (t + 1) % 5 == 0:
                    rgb = sim.env.camera_observation(480, 320, camera="overview")["rgb"]
                    shots.append(
                        (
                            rgb[:, :, ::-1].copy(),
                            f"{skill} {color}  |  {(t + 1) / 30:.1f} s",
                        )
                    )
            if judge.metrics() != score:
                raise ValueError(
                    "The rendered trajectory disagrees with the stage score"
                )
            last = end
        if final_goals(sim, row["stages"], origins) != row["retained"]:
            raise ValueError("The final physical goals changed in replay")
        return shots
    finally:
        sim.env.close()


def render(out, protocol, destination):
    plan = json.loads(protocol.read_bytes())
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
        "960x390",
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
    process = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        for suite, split, case in (
            ("so101", "test", 6),
            ("three-stage", "three-stage", 0),
        ):
            folder = out / suite
            layout = geometry(plan["study"] + "/" + split, 0)
            both, outcomes = [], []
            for arm in ("misses", "hybrid"):
                rows = json.loads((folder / (arm + ".json")).read_bytes())
                row = next(r for r in rows if r["index"] == 0 and r["case"] == case)
                both.append(frames(folder, row, layout))
                outcomes.append(
                    "Sequence complete" if row["success"] else "Sequence failed"
                )
            if len(both[0]) != len(both[1]):
                raise ValueError("Mismatched stage clocks")
            n = len(both[0])
            for i in range(n + 12):
                canvas = np.full((390, 960, 3), 245, np.uint8)
                for j, title in enumerate(
                    ("Retrained native GR00T", "V3 + learned recovery")
                ):
                    bgr, action = both[j][min(n - 1, i)]
                    x = 480 * j
                    canvas[36:356, x : x + 480] = bgr
                    for y, line in (
                        (26, title),
                        (381, action if i < n else outcomes[j]),
                    ):
                        cv2.putText(
                            canvas,
                            line,
                            (x + 12, y),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.66,
                            (42, 42, 42),
                            1,
                            cv2.LINE_AA,
                        )
                process.stdin.write(canvas.tobytes())
    finally:
        process.stdin.close()
        if process.wait():
            raise RuntimeError("Failed to encode SO-101 chains")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out", "protocol", "destination"):
        p.add_argument(k, type=Path)
    render(**vars(p.parse_args()))
