"""Export synchronized camera playback from a proxy-pick MCAP at its recorded rate."""
import argparse
import base64
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

from so101_recovery.volo.episode_log import read_mcap


def render(path, dest):
    states, overhead, wrist = {}, {}, {}
    for topic, stamp, data in read_mcap(path, ["/so101/joint_states", "/camera/overhead", "/camera/wrist"]):
        if topic == "/so101/joint_states":
            states[stamp] = data
        else:
            frames = overhead if topic == "/camera/overhead" else wrist
            frames[stamp] = cv2.imdecode(np.frombuffer(base64.b64decode(data["data"]), np.uint8), cv2.IMREAD_COLOR)
    stamps = sorted(states)
    if len(stamps) < 2 or set(stamps) != set(overhead) or set(stamps) != set(wrist):
        raise ValueError("Expected one synchronized overhead and wrist frame per control tick")
    dt = np.diff(stamps) / 1e9
    if not np.allclose(dt, dt[0], rtol=0, atol=1e-6):
        raise ValueError("Nonuniform control stamps")
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        raise FileExistsError(dest)
    writer = imageio_ffmpeg.write_frames(str(dest), (960, 480), fps=1 / dt[0], codec="libx264", pix_fmt_in="bgr24",
                                         output_params=["-movflags", "+faststart"])
    writer.send(None)
    try:
        for stamp in stamps:
            sample = states[stamp]
            frame = np.full((480, 960, 3), 23, np.uint8)
            for x, label, view in [(0, "Overhead", overhead[stamp]), (480, "Wrist", wrist[stamp])]:
                frame[48:408, x:x+480] = cv2.resize(view, (480, 360))
                cv2.putText(frame, label, (x+14, 32), cv2.FONT_HERSHEY_SIMPLEX, .72, (238, 238, 238), 2)
            actor = "Scripted teacher" if sample["policy"] == "agent" else "Simulated student"
            skill = "pick" if sample["step"] == 0 else "place"
            line = f"{sample['t']:5.2f} s   |   {actor}   |   {skill}   |   red block height {1000*sample['red_xyz_m'][2]:.1f} mm"
            cv2.putText(frame, line, (15, 451), cv2.FONT_HERSHEY_SIMPLEX, .68, (242, 242, 242), 2)
            writer.send(np.ascontiguousarray(frame))
    finally:
        writer.close()
    print(f"{len(stamps)} synchronized frames at {1/dt[0]:.2f} Hz: {dest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mcap", type=Path)
    parser.add_argument("video", type=Path)
    args = parser.parse_args()
    render(args.mcap, args.video)
