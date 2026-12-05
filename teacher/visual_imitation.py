"""Single-task RGB imitation control for measuring what the ASPIRE demonstrations encode."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from aux_collect import training_scene
from eval_auxiliary import protocol, registered
from so101_recovery.volo.pick_gate import GATE, GATE_SHA, digest
from so101_recovery.volo.teacher_off_eval import contract, evaluate_layout_set, sha, write_json

CHUNK = 10
APPROACH_TICKS = 44
TARGET_TICKS = 165


def target_pixel(rgb):
    red, green, blue = rgb.astype(np.int16).transpose(2, 0, 1)
    mask = ((red > 75) & (red > 1.8 * green) & (red > 1.8 * blue)).astype(np.uint8)
    n, _, stats, centers = cv2.connectedComponentsWithStats(mask)
    if n < 2:
        return np.zeros(2), 0
    largest = 1 + stats[1:, cv2.CC_STAT_AREA].argmax()
    return centers[largest], int(stats[largest, cv2.CC_STAT_AREA])


def basis(pixels):
    x, y = np.asarray(pixels).T
    return np.stack([np.ones_like(x), x, y, x*x, x*y, y*y, x**3, x*x*y, x*y*y, y**3], axis=-1)


def fit(sources, out, *, shuffle_labels=False):
    centers, labels, clear, parents = [], [], [], []
    for folder in sorted((p for root in sources for p in root.glob("scene-*")), key=lambda p: p.name):
        manifest = json.loads((folder / "manifest.json").read_bytes())
        i = manifest["scene"]["index"]
        if (i != len(parents) or training_scene(i)["seed"] != manifest["scene"]["seed"]
                or not manifest["approved"] or manifest["split"] != "auxiliary_training"
                or manifest["gate_sha256"] != GATE_SHA):
            raise ValueError("Expected complete approved auxiliary training draws in order")
        for name in ("aspire_trace.json", "rgb_sha256.json", "transitions.npz"):
            if sha(folder / name) != manifest["sha256"][name]:
                raise ValueError(f"Changed training source {folder / name}")
        trace = json.loads((folder / "aspire_trace.json").read_bytes())
        tick = round(trace["localizations"][-1]["time_s"] * 30)
        rgb_path = f"overhead/frame_{tick:06d}.png"
        rgb = cv2.imread(str(folder / rgb_path))[:, :, ::-1]
        if hashlib.sha256(rgb.tobytes()).hexdigest() != json.loads((folder / "rgb_sha256.json").read_bytes())[tick][rgb_path]:
            raise ValueError("Source RGB differs from the approved observation")
        center, area = target_pixel(rgb)
        with np.load(folder / "transitions.npz") as data:
            actions = data["action"]
        if tick not in (0, 30) or len(actions)-tick < TARGET_TICKS or area == 0:
            raise ValueError("Unexpected expert trajectory or missing target")
        if tick:
            clear.append(actions[:tick])
        centers.append(center)
        labels.append(actions[tick+APPROACH_TICKS-1:tick+TARGET_TICKS])
        parents.append(sha(folder / "manifest.json"))
    if len(parents) != 96 or not clear:
        raise ValueError("Expected all 96 training episodes and a demonstrated camera-clearing motion")
    audit = {}
    if shuffle_labels:
        rng = np.random.default_rng(4100)
        order = rng.permutation(len(labels))
        while (order == np.arange(len(labels))).any():
            order = rng.permutation(len(labels))
        labels = np.asarray(labels)[order]
        audit["shuffled_action_episode_indices"] = order
    center, scale = np.mean(centers, axis=0), np.std(centers, axis=0)
    features = basis((centers-center)/scale)
    matrix = features.T @ features + 0.001*np.eye(features.shape[1])
    coef = np.linalg.solve(matrix, features.T @ np.reshape(labels, (len(labels), -1)))
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("xb") as stream:
        np.savez_compressed(stream, coef=coef, center=center, scale=scale, clear=np.median(clear, axis=0),
                            source_manifest_hashes=parents, **audit)
    print(f"Fitted six joint targets at each time offset from {len(parents)} expert picks. SHA-256 {sha(out)}.")


class VisualPolicy:
    def __init__(self, path):
        with np.load(path) as fit:
            self.coef, self.center, self.scale, self.clear = (fit[k] for k in ("coef", "center", "scale", "clear"))
            shuffled = "shuffled_action_episode_indices" in fit.files
        self.metadata = {"family": "single-task RGB cubic ridge imitation", "artifact_identity": "sha256:"+sha(path),
                         "action_hz": 30, "horizon": CHUNK, "unit_profile": "simulator-absolute-radians",
                         "unit_profile_sha256": digest({"ordered_targets": "SO101 six MuJoCo actuators, radians"})}
        if shuffled:
            self.metadata["pairing"] = "Each training RGB view paired with another episode's joint trajectory (PCG64 seed 4100)"

    def reset(self, seed=None):
        self.actions = []
        self.first_view = None

    def act(self, observation, instruction):
        if instruction != GATE["instruction"]:
            raise ValueError("This single-task policy supports only the red-block pick")
        if not len(self.actions):
            center, area = target_pixel(observation["observation.images.overhead"])
            if self.first_view is None and area < 350:
                self.first_view = (center, area)
                self.actions = self.clear
            else:
                if self.first_view and self.first_view[1] > area:
                    center = self.first_view[0]
                pred = (basis((center-self.center)/self.scale) @ self.coef).reshape(-1, 6)
                progress = np.arange(1, APPROACH_TICKS+1)[:, None]/APPROACH_TICKS
                progress = progress**2 * (3 - 2*progress)
                start = observation["observation.state"]
                approach = start + progress*(pred[0]-start)
                self.actions = np.concatenate([approach, pred[1:], np.repeat(pred[-1:], 250, axis=0)])
        chunk, self.actions = self.actions[:CHUNK], self.actions[CHUNK:]
        return chunk


def evaluate(model, out, benchmark):
    policy = VisualPolicy(model)
    settings = contract()
    for key in ("model_offsets", "model_signs", "gripper_ctrlrange_rad"):
        settings.pop(key)
    settings.update(seeding="deterministic scene and deterministic fitted student", native_horizon=CHUNK,
                    chunk_execution="execute ten six-joint targets at 30 Hz", unit_profile=policy.metadata["unit_profile"],
                    unit_profile_sha256=policy.metadata["unit_profile_sha256"])
    run = {"schema": "so101.visual_imitation_eval.v1", "gate": GATE, "contract": settings, "policy": policy.metadata}
    if benchmark == "development":
        return evaluate_layout_set(out, list(range(7)), policy, run, execute_steps=CHUNK)
    cohort = protocol()
    run["layout_set_sha256"] = cohort["layout_set_sha256"]
    with registered(cohort["layouts"]) as ids:
        return evaluate_layout_set(out, ids, policy, run, execute_steps=CHUNK)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    train = modes.add_parser("fit")
    train.add_argument("model", type=Path)
    train.add_argument("sources", type=Path, nargs="+")
    train.add_argument("--shuffle-labels", action="store_true", help="Negative control that breaks only the RGB/action correspondence")
    run = modes.add_parser("evaluate")
    run.add_argument("model", type=Path)
    run.add_argument("out", type=Path)
    run.add_argument("benchmark", choices=("development", "auxiliary32"))
    args = parser.parse_args()
    if args.mode == "fit":
        fit(args.sources, args.model, shuffle_labels=args.shuffle_labels)
    else:
        rows = evaluate(args.model, args.out, args.benchmark)
        report = {"model": sha(args.model), "successes": sum(r["success"] for r in rows), "trials": len(rows),
                  "teacher_actions": sum(r["teacher_actions"] for r in rows), "outcomes": rows}
        write_json(args.out / "summary.json", report)
        print(f"{report['successes']}/{report['trials']} teacher-off picks.")
