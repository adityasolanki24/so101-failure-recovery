"""Render a teacher-off MCAP by replaying its recorded actions and verifying both cameras at each policy query."""
import argparse
import base64
import json
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

from so101_recovery.volo.episode_log import read_mcap
from so101_recovery.volo.pick_gate import GATE, PickScene, PickScore
from so101_recovery.volo.teacher_off_eval import HEIGHT, HZ, WIDTH, audit_recording, sha


def learned_frames(episode, report, *, queries_only=False):
    """Replay every action, yielding camera frames at control or policy frequency."""
    path = episode / "episode.mcap"
    if sha(path) != report["mcap_sha256"]:
        raise ValueError("Source MCAP hash differs from episode metadata")
    audit_recording(path, report)
    images, controls, query_ticks = {}, [], {}
    for topic, stamp, row in read_mcap(path):
        if topic.startswith("/camera/"):
            data = np.frombuffer(base64.b64decode(row["data"]), np.uint8)
            images[stamp, topic.rsplit("/", 1)[1]] = cv2.imdecode(data, cv2.IMREAD_COLOR)[..., ::-1]
        elif topic == "/so101/learned_chunk":
            query_ticks[row["tick"]] = stamp
        elif topic == "/so101/control":
            controls.append(row)
    sim = PickScene(report["layout_id"], hz=HZ, width=WIDTH, height=HEIGHT)
    score = PickScore(sim.object_pos(GATE["target"])[2])
    try:
        for row in controls:
            queried = row["tick"] in query_ticks
            if queried or not queries_only:
                rgb = sim.frames()
                if queried:
                    for eye in rgb:
                        actual = images[query_ticks[row["tick"]], eye]
                        np.testing.assert_array_equal(rgb[eye], actual)
                yield row["start_s"], rgb, score.max_lift_m
            samples = sim.step(row["requested_action_rad"], score)
            np.testing.assert_array_equal(samples, row["physics_samples"])
            np.testing.assert_array_equal(sim.env.data.ctrl, row["applied_action_rad"])
            np.testing.assert_allclose(sim.env.data.qpos[:6], row["state_after_rad"], rtol=0, atol=1e-10)
            np.testing.assert_allclose(sim.object_pos(GATE["target"]), row["red_xyz_m"], rtol=0, atol=1e-10)
        if ((score.reason or "timeout") != report["reason"] or score.max_lift_m != report["max_lift_m"]
                or score.longest_hold_s != report["longest_hold_s"]):
            raise ValueError("Replayed physics did not reproduce the recorded pick verdict")
        yield float(sim.env.data.time), sim.frames(), score.max_lift_m
    finally:
        sim.env.close()


def render(episode, video, title):
    report = json.loads((episode / "metadata.json").read_text())
    video.parent.mkdir(parents=True, exist_ok=True)
    if video.exists():
        raise FileExistsError(video)
    writer = imageio_ffmpeg.write_frames(str(video), (960, 480), fps=HZ, codec="libx264", pix_fmt_in="bgr24",
                                         output_params=["-movflags", "+faststart"])
    writer.send(None)
    try:
        for t, rgb, lift in learned_frames(episode, report):
            if t == report["duration_s"]:
                continue
            canvas = np.full((480, 960, 3), 23, dtype=np.uint8)
            for x, eye in [(0, "overhead"), (480, "wrist")]:
                canvas[48:408, x:x+480] = cv2.resize(rgb[eye][..., ::-1], (480, 360), interpolation=cv2.INTER_AREA)
                cv2.putText(canvas, eye.capitalize(), (x+14, 32), cv2.FONT_HERSHEY_SIMPLEX, .7, (238,238,238), 2)
            line = f"{title}   |   Layout {report['layout_id']}   |   {t:.2f} s   |   Max lift {1000*lift:.1f} mm"
            cv2.putText(canvas, line, (14, 444), cv2.FONT_HERSHEY_SIMPLEX, .63, (242,242,242), 2)
            writer.send(np.ascontiguousarray(canvas))
    finally:
        writer.close()
    return {"frames": report["control_ticks"], "fps": HZ, "verified_camera_pairs": report["model_queries"],
            "verified_control_states": report["control_ticks"], "sha256": sha(video)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("video", type=Path)
    parser.add_argument("--title", required=True)
    args = parser.parse_args()
    print(json.dumps(render(args.episode, args.video, args.title), indent=2))
