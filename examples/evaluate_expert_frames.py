"""Compare real GR00T action chunks with the teacher from identical, recorded development observations."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from so101_recovery.volo.learned_client import CAMERAS, JOINTS, STATE, LearnedPolicyClient, to_model_units
from so101_recovery.volo.pick_gate import GATE, GATE_SHA, LAYOUTS
from so101_recovery.volo.teacher_off_eval import sha


PHASES = {0: "start", 33: "after_camera_clear", 78: "above_target", 116: "before_close", 140: "before_lift"}


def evaluate(teacher, client, expected_artifact):
    if client.metadata.get("artifact_identity") != expected_artifact:
        raise ValueError("Serving artifact differs from the requested checkpoint")
    rows = []
    for layout, split in LAYOUTS.items():
        if split["split"] != "development":
            continue
        folder = teacher / f"layout-{layout}"
        meta = json.loads((folder / "manifest.json").read_text())
        if not meta["approved"] or meta["gate_sha256"] != GATE_SHA or meta["start"] != "baseline_initial_state":
            raise ValueError("Requires a verified from-home teaching trajectory")
        for file in ("transitions.npz", "rgb_sha256.json"):
            if sha(folder / file) != meta["sha256"][file]:
                raise ValueError(f"Source file changed: {folder / file}")
        pixels = json.loads((folder / "rgb_sha256.json").read_text())
        with np.load(folder / "transitions.npz", allow_pickle=False) as z:
            # At tick 33 all seven scenes have the same measured arm state. Repeated
            # queries distinguish variation across camera images from diffusion noise.
            queries = [(tick, phase, draw) for tick, phase in PHASES.items() for draw in range(3 if tick == 33 else 1)]
            for tick, phase, draw in queries:
                obs = {STATE: z[STATE][tick]}
                for camera, key in zip(("overhead", "wrist"), CAMERAS, strict=True):
                    name = f"{camera}/frame_{tick:06d}.png"
                    with Image.open(folder / name) as img:
                        rgb = np.asarray(img.convert("RGB"))
                    if hashlib.sha256(rgb.tobytes()).hexdigest() != pixels[tick][name]:
                        raise ValueError(f"Unmatched source pixels: {name}")
                    obs[key] = rgb
                client.reset(split["seed"])
                prediction = client.act(obs, GATE["instruction"])
                if np.shape(prediction) != (40, 6) or not np.isfinite(prediction).all():
                    raise ValueError("Expected a finite native 40-action chunk")
                target = z["action"][tick:tick + len(prediction)]
                predicted_native = to_model_units(prediction[:len(target)])
                target_native = to_model_units(target)
                error = np.abs(predicted_native - target_native)
                rows.append({"layout": layout, "phase": phase, "tick": tick, "draw": draw, "valid_future_actions": len(target),
                             "teacher_manifest_sha256": sha(folder / "manifest.json"),
                             "arm_mae_deg": float(error[:, :5].mean()), "gripper_mae_percentage_points": float(error[:, 5].mean()),
                             "observed_joints": to_model_units(obs[STATE]).tolist(),
                             "predicted_last_action": predicted_native[-1].tolist(),
                             "demonstrated_last_action": target_native[-1].tolist(),
                             "mae_by_joint": error.mean(axis=0).tolist()})
    grounding = [row for row in rows if row["tick"] == 33]
    layout_ids = sorted({row["layout"] for row in grounding})
    grouped = [[row for row in grounding if row["layout"] == i] for i in layout_ids]
    predicted = np.asarray([[r["predicted_last_action"] for r in group] for group in grouped])
    expected = np.asarray([group[0]["demonstrated_last_action"] for group in grouped])
    states = np.asarray([group[0]["observed_joints"] for group in grouped])
    if np.ptp(states, axis=0).max() > 0.001:
        raise ValueError("The visual comparison requires identical measured joints at the camera-clear pose")
    return {"scope": "Open-loop on 35 exact teacher observations; three draws at the shared camera-clear pose, one elsewhere.",
            "policy": client.metadata, "joint_order": JOINTS, "gate_sha256": GATE_SHA,
            "comparison": "Five arm channels in degrees, gripper in percentage points. Later windows use only measured future targets.",
            "camera_clear": {
                "description": "Same arm pose and instruction across seven different scenes. Compare predicted versus demonstrated terminal targets at action 40.",
                "expert_target_span": np.ptp(expected, axis=0).tolist(),
                "predicted_mean_span": np.ptp(predicted.mean(axis=1), axis=0).tolist(),
                "within_scene_prediction_rms_spread": np.sqrt(predicted.var(axis=1).mean(axis=0)).tolist(),
                "prediction_rmse_all_draws": np.sqrt(np.mean((predicted - expected[:, None]) ** 2, axis=(0, 1))).tolist(),
                "best_constant_target_rmse": np.std(expected, axis=0).tolist()},
            "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("teacher", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--expected-artifact", required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    policy = LearnedPolicyClient(expected_artifact=args.expected_artifact)
    try:
        report = evaluate(args.teacher, policy, args.expected_artifact)
    finally:
        policy.close()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(len(report["rows"]), "verified expert-state queries")
