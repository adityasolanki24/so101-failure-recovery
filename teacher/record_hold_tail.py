"""Continue a verified simulated grasp at its final applied target for 40 real camera/control ticks."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from so101_recovery.volo.pick_gate import GATE, GATE_SHA, PickScene, PickScore
from so101_recovery.volo.teacher_off_eval import sha


class ContinuingJudge:
    # Record the terminal pick verdict and keep stepping the simulator through each full control period.
    reason = None

    def __init__(self, z):
        self.score = PickScore(z)

    def observe(self, *sample):
        self.score.observe(*sample)


def record(source, output, snapshot=None):
    manifest = json.loads((source / "manifest.json").read_text())
    if (manifest.get("approved") is not True or manifest.get("split") != "development"
            or manifest["verdict"]["reason"] != "lifted_and_held" or manifest["gate_sha256"] != GATE_SHA):
        raise ValueError("A verified development pick is required")
    for name in ("transitions.npz", "physics.npy"):
        if sha(source / name) != manifest["sha256"][name]:
            raise ValueError(f"Changed original recording: {name}")
    if snapshot is None and (source / "precontact_state.npz").exists():
        snapshot = source / "precontact_state.npz"
    if snapshot is not None and sha(snapshot) != manifest["sha256"].get(snapshot.name):
        raise ValueError("Starting snapshot is not part of the verified source")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    scene = PickScene(manifest["layout_id"], hz=30, width=640, height=480)
    try:
        initial_z = float(scene.object_pos(GATE["target"])[2])
        if snapshot is not None:
            scene.restore_state(snapshot)
        observer = ContinuingJudge(initial_z)
        recorded = np.load(source / "physics.npy", allow_pickle=False)
        seen = []
        with np.load(source / "transitions.npz", allow_pickle=False) as transitions:
            for q, target in zip(transitions["observation.state"], transitions["action"], strict=True):
                np.testing.assert_array_equal(scene.env.data.qpos[:6].astype(q.dtype), q)
                seen.extend(scene.step(target, observer))
            stationary = transitions["action"][-1].copy()
        np.testing.assert_array_equal(np.asarray(seen)[:len(recorded)], recorded)
        if observer.score.reason != "lifted_and_held":
            raise ValueError("Original pick verdict did not reproduce")
        with TemporaryDirectory(dir=output.parent) as tmp:
            stage = Path(tmp) / "tail"
            for eye in ("overhead", "wrist"):
                (stage / eye).mkdir(parents=True)
            start_tick = scene.ticks
            states, actions, stamps, ends, physics, pixels = [], [], [], [], [], []
            for _ in range(40):
                rgb_state = scene.observation()
                states.append(rgb_state["observation.state"])
                stamps.append(float(scene.env.data.time))
                frame = {}
                for eye in ("overhead", "wrist"):
                    image = rgb_state[f"observation.images.{eye}"]
                    name = f"{eye}/frame_{scene.ticks:06d}.png"
                    if not cv2.imwrite(str(stage / name), image[..., ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                        raise OSError(f"Could not record {name}")
                    frame[name] = hashlib.sha256(image.tobytes()).hexdigest()
                pixels.append(frame)
                samples = scene.step(stationary, observer)
                if not all(p[1] - initial_z >= GATE["lift_m"] and p[2] and p[3] for p in samples):
                    raise ValueError("Block dropped or lost bilateral support during the extension")
                physics.extend(samples)
                actions.append(scene.env.data.ctrl.copy())
                ends.append(float(scene.env.data.time))
            np.savez_compressed(stage / "transitions.npz", **{"observation.state": states, "action": actions,
                                "observation_time_s": stamps, "action_end_time_s": ends})
            np.save(stage / "physics.npy", np.array(physics))
            (stage / "rgb_sha256.json").write_text(json.dumps(pixels) + "\n")
            tail = {"schema": "so101.post_success_hold.v1", "source_manifest_sha256": sha(source / "manifest.json"),
                    "gate_sha256": GATE_SHA, "layout_id": manifest["layout_id"], "start_tick": start_tick,
                    "ticks": len(actions), "min_lift_m": min(p[1] for p in physics) - initial_z,
                    "bilateral_contact_every_sample": True,
                    "sha256": {f: sha(stage / f) for f in ("transitions.npz", "physics.npy", "rgb_sha256.json")}}
            (stage / "manifest.json").write_text(json.dumps(tail, indent=2) + "\n")
            stage.rename(output)
        return tail
    finally:
        scene.env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--snapshot", type=Path)
    args = parser.parse_args()
    print(json.dumps(record(args.source, args.output, args.snapshot)))
