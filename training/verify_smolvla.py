"""Sample the real SmolVLA serving worker and verify its native training and decoding scales."""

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
from torch.utils.data import default_collate


def verify(checkpoint, dataset, server_yaml, index=0):
    settings = yaml.safe_load(server_yaml.read_text())
    settings["deployment"] = "smolvla"
    settings["model"].update(repo_or_path=str(checkpoint.resolve()), device="cpu")
    settings["execution"]["warmup_calls"] = 1
    runner, identity = load_deployment(draccus.decode(ServerConfig, settings))
    ds = LeRobotDataset(
        "local/so101-aspire-first-pick",
        root=dataset,
        delta_timestamps={"action": [i / 30 for i in range(50)]},
    )
    row = ds[index]
    if row["action_is_pad"].any():
        raise ValueError("Select a complete 50-action training chunk")
    state = row["observation.state"].float()
    images = ["observation.images.camera_0", "observation.images.camera_1"]
    values = {
        "observation.state": state.numpy(),
        **{name: row[name].permute(1, 2, 0).mul(255).round().byte().numpy() for name in images},
    }
    snapshot = ObservationSnapshot(values, 0.0, row["task"], observation_id="smolvla-cpu-check")
    prepared = runner.preprocessor(default_collate([row]))
    statistics = ds.meta.stats
    for name in ("observation.state", "action"):
        mean = torch.as_tensor(statistics[name]["mean"], dtype=torch.float32)
        std = torch.as_tensor(statistics[name]["std"], dtype=torch.float32)
        expected = (row[name] - mean) / std
        torch.testing.assert_close(prepared[name].float()[0], expected.float(), atol=1e-5, rtol=1e-5)
    decoded = runner.postprocessor(prepared["action"])[0]
    error = float((decoded - row["action"]).abs().max())
    if error > 1e-4:
        raise ValueError(f"Training label roundtrip error {error}")
    predictions = []
    sampler = runner.policy.predict_action_chunk

    def capture(*args, **kwargs):
        output = sampler(*args, **kwargs)
        predictions.append(output.detach().cpu().float().numpy().copy())
        return output

    torch.manual_seed(731)
    with patch.object(runner.policy, "predict_action_chunk", side_effect=capture):
        actions = runner.predict(snapshot).canonical_actions.numpy()
    if len(predictions) != 1 or predictions[0].shape != (1, 50, 6) or actions.shape != (50, 6):
        raise ValueError("Expected one real 50×6 SmolVLA chunk")
    expected = predictions[0][0] * np.asarray(statistics["action"]["std"]) + statistics["action"]["mean"]
    np.testing.assert_allclose(expected, actions, rtol=1e-5, atol=1e-4)
    return {
        "artifact_identity": identity,
        "shape": list(actions.shape),
        "episode": int(row["episode_index"]),
        "frame": int(row["frame_index"]),
        "source": "native SmolVLA.predict_action_chunk via serving PolicyRunner",
        "processor_roundtrip_max_native_units": error,
        "sampled_decode_max_native_units": float(np.abs(expected - actions).max()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "dataset", "server_yaml"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--index", type=int, default=0)
    args = parser.parse_args()
    print(json.dumps(verify(args.checkpoint, args.dataset, args.server_yaml, args.index), indent=2))
