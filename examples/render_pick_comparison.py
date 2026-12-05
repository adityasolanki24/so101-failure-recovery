"""Render the base policy, accepted ASPIRE demonstration, and trained policy on one development layout."""
import argparse
import hashlib
import json
import math
import tempfile
from contextlib import ExitStack, closing
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

from render_teacher_off import learned_frames
from so101_recovery.volo.pick_gate import GATE, GATE_SHA, PickScene, PickScore
from so101_recovery.volo.teacher_off_eval import HEIGHT, HZ, WIDTH, digest, read_result, sha


def teacher_frames(directory, report):
    for name, expected in report["sha256"].items():
        if sha(directory / name) != expected:
            raise ValueError(f"Teacher recording differs from its manifest: {name}")
    sim = PickScene(report["layout_id"], hz=HZ, width=WIDTH, height=HEIGHT)
    score = PickScore(sim.object_pos(GATE["target"])[2])
    hashes = json.loads((directory / "rgb_sha256.json").read_text())
    try:
        with np.load(directory / "transitions.npz", allow_pickle=False) as rows:
            for i, t in enumerate(rows["observation_time_s"]):
                rgb = {}
                for eye in ("overhead", "wrist"):
                    name = f"{eye}/frame_{i:06d}.png"
                    frame = cv2.imread(str(directory / name), cv2.IMREAD_COLOR)[..., ::-1]
                    if hashlib.sha256(frame.tobytes()).hexdigest() != hashes[i][name]:
                        raise ValueError(f"Teacher camera image differs from its recording: {name}")
                    rgb[eye] = frame
                np.testing.assert_allclose(sim.env.data.qpos[:6].astype(np.float32), rows["observation.state"][i], rtol=0, atol=1e-7)
                np.testing.assert_allclose(sim.env.data.time, t, rtol=0, atol=1e-10)
                yield t, rgb, score.max_lift_m
                sim.step(rows["requested_action"][i], score)
                np.testing.assert_allclose(sim.env.data.ctrl, rows["action"][i], rtol=0, atol=1e-10)
            if score.reason != "lifted_and_held" or not np.isclose(score.max_lift_m, report["verdict"]["lift_m"]):
                raise ValueError("Replayed demonstration did not reproduce the approved pick")
            yield float(sim.env.data.time), sim.frames(), score.max_lift_m
    finally:
        sim.env.close()


def label(frame, text, x, y, font=.55, color=(234,239,242)):
    cv2.putText(frame, text, (x,y), cv2.FONT_HERSHEY_SIMPLEX, font, color, 1, cv2.LINE_AA)


def render(before, teacher, after, output):
    old_run, new_run = [json.loads((d.parent / "run.json").read_text()) for d in (before, after)]
    demonstration = json.loads((teacher / "manifest.json").read_text())
    layout = demonstration["layout_id"]
    old, new = [read_result(d.parent, layout, digest(r)) for d, r in zip((before, after), (old_run, new_run), strict=True)]
    if (before.name != f"layout-{layout}" or after.name != before.name or
            old_run["policy"]["artifact_identity"] == new_run["policy"]["artifact_identity"] or
            old_run["contract"] != new_run["contract"] or old_run["contract"].get("unit_profile_sha256") is None or
            old["split"] != "development" or not demonstration["approved"] or demonstration["gate_sha256"] != GATE_SHA or
            demonstration["baseline"]["mcap_sha256"] != old["mcap_sha256"] or
            len({old["initial_state_sha256"], new["initial_state_sha256"], demonstration["initial_state_sha256"]}) != 1):
        raise ValueError("Three-way replay requires two distinct checkpoint artifacts and an approved demonstration of the same native-profile layout")
    with np.load(teacher / "transitions.npz", allow_pickle=False) as teacher_rows:
        end_teacher = float(teacher_rows["action_end_time_s"][-1])
    ends = [old["duration_s"], end_teacher, new["duration_s"]]
    reasons = [old["reason"], demonstration["verdict"]["reason"], new["reason"]]
    messages = {"timeout": "Timed out", "reopened_before_hold": "Reopened before hold", "lifted_and_held": "Lifted and held"}
    titles = ["Before  /  GR00T base", "Demonstration  /  ASPIRE", "After  /  fine-tuned GR00T"]
    frame_count = math.ceil(max(ends) * HZ) + HZ  # One second to read the three terminal results.
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp, ExitStack() as stack:
        staging = Path(temp) / output.name
        streams = [stack.enter_context(closing(g)) for g in (learned_frames(before, old), teacher_frames(teacher, demonstration),
                                                              learned_frames(after, new))]
        current = [next(s) for s in streams]
        upcoming = [next(s, None) for s in streams]
        writer = imageio_ffmpeg.write_frames(str(staging), (1200, 768), fps=HZ, codec="libx264", pix_fmt_in="bgr24",
                                             output_params=["-movflags", "+faststart"])
        writer.send(None)
        try:
            for i in range(frame_count):
                t = min(max(ends), round(i / (HZ * .005)) * .005)
                canvas = np.full((768,1200,3), (30,25,22), np.uint8)
                label(canvas, f"Pick up the red block   /   Development layout {layout}", 14, 29, .77)
                label(canvas, f"Simulation time  {t:.2f} s", 901, 28)
                for col, title in enumerate(titles):
                    while upcoming[col] is not None and upcoming[col][0] <= t + 1e-9:
                        current[col] = upcoming[col]
                        upcoming[col] = next(streams[col], None)
                    now, rgb, rise = current[col]
                    x = col * 400
                    label(canvas, title, x+12, 66, .67)
                    for y, key in [(85,"overhead"), (391,"wrist")]:
                        image = cv2.resize(rgb[key][..., ::-1], (394,296), interpolation=cv2.INTER_AREA)
                        canvas[y:y+296,x+3:x+397] = image
                        cv2.rectangle(canvas, (x+3,y), (x+98,y+24), (30,25,22), -1)
                        label(canvas, key.capitalize(), x+9, y+17, .46)
                    ended = t >= ends[col] - 1e-9
                    label(canvas, f"{now:.2f} s    Max lift {1000*rise:.1f} mm", x+12, 716)
                    status = f"{messages[reasons[col]]}  /  final frame" if ended else "In progress"
                    color = (150,216,157) if ended and reasons[col] == "lifted_and_held" else (185,199,223)
                    label(canvas, status, x+12, 746, .57, color)
                writer.send(np.ascontiguousarray(canvas))
        finally:
            writer.close()
        staging.rename(output)
    return {"path": output.name, "layout": layout, "fps": HZ, "frames": frame_count, "sha256": sha(output),
            "source_sha256": [old["mcap_sha256"], sha(teacher / "manifest.json"), new["mcap_sha256"]],
            "outcomes": reasons, "terminal_times_s": ends, "initial_state_sha256": old["initial_state_sha256"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("before", "teacher", "after", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(render(args.before, args.teacher, args.after, args.output), indent=2))
