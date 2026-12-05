"""Read the actual six-channel SmolVLA normalization and bind it to the served artifact."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from prepare_relative_groot import JOINTS, PROFILE
from safetensors.numpy import load_file


def contract(checkpoint):
    evidence = json.loads((checkpoint / "smolvla_adaptation.json").read_text())
    cfg = json.loads((checkpoint / "config.json").read_text())
    cameras = evidence["camera_order"]
    conditioning = evidence.get("spatial_conditioning")
    state_width = 9 if conditioning else 6
    if (
        cfg["type"] != "smolvla"
        or cfg["adapt_to_pi_aloha"]
        or cfg["use_delta_joint_actions_aloha"]
        or cfg["chunk_size"] != 50
        or cfg["n_action_steps"] != 50
        or cfg["output_features"]["action"]["shape"] != [6]
        or cfg["input_features"]["observation.state"]["shape"] != [state_width]
        or [k for k in cfg["input_features"] if k.startswith("observation.images.")] != cameras
    ):
        raise ValueError("Unexpected checkpoint feature, camera ordering or action representation")
    pairs = {}
    for name, registry, keys in [
        ("pre", "normalizer_processor", ["observation.state", "action"]),
        ("post", "unnormalizer_processor", ["action"]),
    ]:
        doc = json.loads((checkpoint / f"policy_{name}processor.json").read_text())
        (step,) = [s for s in doc["steps"] if s["registry_name"] == registry]
        modes = step["config"]["norm_map"]
        if modes["STATE"] != "MEAN_STD" or modes["ACTION"] != "MEAN_STD":
            raise ValueError("Expected native SmolVLA mean/std normalization and inverse")
        values = load_file(checkpoint / step["state_file"])
        for key in keys:
            for field in ("mean", "std"):
                label = key + "." + field
                actual = np.asarray(values[label], np.float32)
                if actual.shape != ((6 if key == "action" else state_width),):
                    raise ValueError(f"Unexpected processor width for {key}")
                expected = evidence[("action" if key == "action" else "state") + "_" + field]
                np.testing.assert_array_equal(actual, np.asarray(expected, np.float32))
                pairs[label] = actual.tolist()
    canonical = json.dumps(pairs, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    result = {
        "family": "smolvla",
        "base_checkpoint": evidence["model"],
        "base_revision": evidence["revision"],
        "horizon": 50,
        "action_hz": 30,
        "model_camera_map": dict(zip(["overhead", "wrist"], cameras, strict=True)),
        "pretrained_camera_slots": {"overhead": "camera1", "wrist": "camera2"},
        "model_joints": JOINTS,
        "unit_profile": "hqfang-molmoact2-so101-legacy-v1",
        "unit_profile_sha256": PROFILE,
        "normalization_sha256": hashlib.sha256(canonical).hexdigest(),
        "action_representation": "absolute calibrated degrees and gripper percent; native MEAN_STD",
    }
    if conditioning:
        result["spatial_conditioning"] = {k: conditioning[k] for k in ("names", "version", "transform_sha256")}
        result["model_state_names"] = [*JOINTS, *conditioning["names"]]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("artifact_identity")
    args = parser.parse_args()
    print(
        json.dumps(
            {"artifact_identity": args.artifact_identity, "model_contract": contract(args.checkpoint)},
            indent=2,
        )
    )
