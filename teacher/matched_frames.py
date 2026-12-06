"""Render policy observations on deterministic OSMesa in a process separate from CUDA."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HEIGHT, WIDTH = 480, 640
CAMERAS = ("observation.images.overhead", "observation.images.wrist")


class MatchedRenderer:
    def __enter__(self):
        env = dict(os.environ, MUJOCO_GL="osmesa", PYOPENGL_PLATFORM="osmesa", LP_NUM_THREADS="1")
        self.worker = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve())],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            env=env,
        )
        return self

    def observation(self, sim):
        request = {"layout": sim.layout, "state": sim.integration_state().tolist()}
        self.worker.stdin.write((json.dumps(request) + "\n").encode())
        self.worker.stdin.flush()
        size = 2 * HEIGHT * WIDTH * 3
        payload = self.worker.stdout.read(size)
        if len(payload) != size:
            raise RuntimeError("OSMesa frame worker ended before returning both cameras")
        frames = np.frombuffer(payload, np.uint8).reshape(2, HEIGHT, WIDTH, 3)
        return {
            "observation.state": sim.env.data.qpos[:6].astype(np.float32),
            **dict(zip(CAMERAS, frames, strict=True)),
        }

    def __exit__(self, exc_type, exc, tb):
        self.worker.stdin.close()
        try:
            self.worker.wait(timeout=15)
        except subprocess.TimeoutExpired:
            self.worker.terminate()
            self.worker.wait()
        self.worker.stdout.close()
        if self.worker.returncode and exc_type is None:
            raise RuntimeError(f"OSMesa render worker exited with {self.worker.returncode}")


def serve():
    import mujoco

    from so101_recovery.volo.pick_gate import LAYOUTS, STATE_SPEC, PickScene

    scene = None
    try:
        for line in sys.stdin.buffer:
            row = json.loads(line)
            layout = row["layout"]
            if scene is None or scene.layout != layout:
                if scene is not None:
                    scene.env.close()
                LAYOUTS[layout["id"]] = layout
                scene = PickScene(layout["id"], hz=30, width=WIDTH, height=HEIGHT)
            mujoco.mj_setState(scene.env.model, scene.env.data, np.array(row["state"]), STATE_SPEC)
            mujoco.mj_forward(scene.env.model, scene.env.data)
            obs = scene.observation()
            for k in CAMERAS:
                sys.stdout.buffer.write(obs[k].tobytes())
            sys.stdout.buffer.flush()
    finally:
        if scene is not None:
            scene.env.close()


if __name__ == "__main__":
    serve()
