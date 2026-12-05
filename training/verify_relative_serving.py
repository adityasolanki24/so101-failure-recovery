"""Check one genuine GR00T sample through the exact LeRobot 0.7 chunk server worker on CPU."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import draccus
import numpy as np
import torch
import yaml
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.inference import ObservationSnapshot
from lerobot.remote_inference.configs import ServerConfig
from lerobot.remote_inference.deployment import load_deployment
from prepare_relative_groot import verify_training_episodes


def verify(model, dataset, server_yaml, index):
    manifest = json.loads((dataset / "meta/teaching_sources.json").read_text())
    verify_training_episodes(dataset, manifest)
    raw = yaml.safe_load(server_yaml.read_text())
    raw["model"].update(repo_or_path=str(model.resolve()), device="cpu")
    raw["execution"]["warmup_calls"] = 1
    runner, identity = load_deployment(draccus.decode(ServerConfig, raw))
    ds = LeRobotDataset("local/so101-aspire-first-pick", root=dataset)
    row = ds[index]
    episode = int(row["episode_index"])
    item = next(item for item in manifest["sources"] if item["episode_index"] == episode)
    if item["layout_id"] not in range(7):
        raise ValueError("Select a development demonstration for this check")
    q = row["observation.state"].numpy()
    features = {"observation.state": q}
    for key in ("observation.images.camera_0", "observation.images.camera_1"):
        features[key] = row[key].permute(1, 2, 0).mul(255).round().byte().numpy()
    snapshot = ObservationSnapshot(features, 0.0, row["task"], observation_id="relative-verification")
    samples = []
    sample = runner.policy.predict_action_chunk

    def capture(*args, **kwargs):
        prediction = sample(*args, **kwargs)
        samples.append(prediction.detach().float().cpu().numpy().copy())
        return prediction

    torch.manual_seed(537)
    with patch.object(runner.policy, "predict_action_chunk", side_effect=capture):
        canonical = runner.predict(snapshot).canonical_actions.numpy()
    if len(samples) != 1 or samples[0].shape != (1, 40, 6) or canonical.shape != (40, 6):
        raise RuntimeError("Expected one complete GR00T action chunk")
    post = json.loads((model / "policy_postprocessor.json").read_text())
    (decoder,) = [s["config"] for s in post["steps"] if s["registry_name"] == "groot_n1_7_action_decode_v1"]
    stats = decoder["raw_stats"]
    arm = stats["relative_action"]["single_arm"]
    grip = stats["action"]["gripper"]
    lower = np.column_stack((arm["min"], np.repeat(grip["min"], 40))).astype(np.float32)
    upper = np.column_stack((arm["max"], np.repeat(grip["max"], 40))).astype(np.float32)
    normalized = np.clip(samples[0][0], -1, 1)
    expected = (normalized + 1) * (upper - lower) * 0.5 + lower
    expected[:, :5] += q[:5]
    np.testing.assert_allclose(canonical, expected, rtol=0, atol=1e-4)
    return {
        "artifact_identity": identity,
        "episode_index": episode,
        "frame_index": int(row["frame_index"]),
        "native_sampler_calls": len(samples),
        "action_shape": list(canonical.shape),
        "device": "cpu",
        "max_abs_native_units_serving_formula_error": float(np.abs(canonical - expected).max()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("server_yaml", type=Path)
    parser.add_argument("--index", type=int, default=50)
    args = parser.parse_args()
    print(json.dumps(verify(args.model, args.dataset, args.server_yaml, args.index), indent=2))
