"""Recover the real 30 Hz observation inside a constant hold when the pick gate fired mid-period."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from aspire_pick import write_json
from so101_recovery.volo.pick_gate import PickScene
from so101_recovery.volo.teacher_off_eval import sha


def capture(source, hold, output):
    if output.exists():
        return output
    m = json.loads((source / "manifest.json").read_bytes())
    sim = PickScene(m["layout_id"], hz=30, width=640, height=480)
    try:
        sim.restore_state(hold / "post_success_start.npz")
        boundary = round(sim.ticks / (sim.hz * sim.dt)) * sim.dt
        start = float(sim.env.data.time)
        if abs(start-boundary) < 1e-9:
            return None
        with np.load(source / "transitions.npz") as raw, np.load(hold / "transitions.npz") as continued:
            target = raw["action"][-1]
            np.testing.assert_array_equal(target, continued["action"][0])
            end = float(continued["action_end_time_s"][0])
            if not start < boundary < end or start != continued["observation_time_s"][0]:
                raise ValueError("The gate boundary is outside the constant-action continuation")
        with TemporaryDirectory(dir=output.parent) as temp:
            stage = Path(temp)/"boundary"
            stage.mkdir()
            pixels = {}

            class Observer:
                reason = None

                def observe(self, t, z, fixed, moving, aperture):
                    if abs(t-boundary) < 1e-9:
                        np.save(stage/"joints.npy", sim.env.data.qpos[:6].astype(np.float32))
                        for cam, rgb in sim.frames().items():
                            if not cv2.imwrite(str(stage/f"{cam}.png"), rgb[:, :, ::-1]):
                                raise IOError(cam)
                            pixels[cam] = hashlib.sha256(rgb.tobytes()).hexdigest()

            samples = sim.step(target, Observer())
            np.testing.assert_array_equal(samples, np.load(hold/"physics.npy")[:len(samples)])
            if set(pixels) != {"overhead", "wrist"} or sim.env.data.time != end:
                raise ValueError("Failed to reproduce the measured held action")
            data = {"time_s": samples[round((boundary-start)/sim.dt)-1][0], "raw_hold_start_s": start,
                    "raw_hold_end_s": end, "source_manifest_sha256": sha(source/"manifest.json"),
                    "hold_manifest_sha256": sha(hold/"manifest.json"), "rgb_sha256": pixels,
                    "file_sha256": {p.name: sha(p) for p in stage.iterdir()}}
            write_json(stage/"manifest.json", data)
            stage.rename(output)
        return output
    finally:
        sim.env.close()
