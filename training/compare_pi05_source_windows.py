"""Compare fixed-noise PI0.5 predictions on three measured windows of the first pilot teaching episode."""
import argparse
import json
import os
from pathlib import Path

import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies import make_pre_post_processors
from peft import PeftModel
from torch.utils.data import default_collate

from prepare_pi05 import PILOT, WEIGHTS, require, sha
from serve_pi05 import model_contract
from serve_smolvla import verified_optimizer_updates
from verify_pi05 import strict_base


def compare(pilot, checkpoint, output):
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and not torch.cuda.is_available(), "CPU comparison only")
    require(not output.exists() and sha(pilot / "data/meta/teaching_sources.json") == PILOT, "Wrong pilot or output")
    torch.set_num_threads(2)
    torch.manual_seed(4100)
    contract = model_contract(checkpoint, pilot)
    updates = verified_optimizer_updates(checkpoint)
    require(updates in (43, 128, 214, 299), "Expected a preregistered pilot milestone")
    cfg = PreTrainedConfig.from_pretrained(checkpoint)
    cfg.device = "cpu"
    cfg.validate_features()
    processor_args = {"preprocessor_overrides": {"device_processor": {"device": "cpu"}}}
    pre, post = make_pre_post_processors(cfg, pretrained_path=str(checkpoint), **processor_args)
    base = strict_base(cfg, pilot / "adapted")
    policy = PeftModel.from_pretrained(base, checkpoint).eval()
    ds = LeRobotDataset("local/pi05-pilot16", root=pilot / "data", delta_timestamps={"action": [i/30 for i in range(50)]})
    anchors = (("initial approach", 0), ("preclosure", 75), ("lift", 100))
    totals = []
    for stage, frame in anchors:
        row = ds[frame]
        require(int(row["episode_index"]) == 0 and int(row["frame_index"]) == frame and not row["action_is_pad"].any(),
                "Source anchor is displaced or padded")
        batch = pre(default_collate([row]))
        target = row["action"].float()
        torch.testing.assert_close(post(batch["action"])[0], target, atol=2e-5, rtol=2e-5)
        seed = 4100 + frame
        noise = torch.randn(1, 50, cfg.max_action_dim, generator=torch.Generator().manual_seed(seed))
        def predict():
            policy.reset()
            physical = post(policy.predict_action_chunk(batch, noise=noise.clone()))[0].detach().float()
            require(physical.shape == (50, 6) and torch.isfinite(physical).all(), "Invalid native chunk")
            return physical
        with torch.inference_mode():
            with policy.disable_adapter():
                before = predict()
            after = predict()
        def metrics(chunk):
            delta = (chunk - target).abs()
            return {"arm_mae_degrees": delta[:, :5].mean().item(), "gripper_mae_points": delta[:, 5].mean().item(),
                    "first_six": chunk[0].tolist(), "commands": chunk.tolist()}
        totals.append({"stage": stage, "frame": frame, "noise_seed": seed, "teacher_commands": target.tolist(),
                       "base": metrics(before), "tuned": metrics(after)})
        print(stage, [(k, round(v["arm_mae_degrees"], 3), round(v["gripper_mae_points"], 3))
                      for k, v in totals[-1].items() if k in ("base", "tuned")], flush=True)
    doc = {"schema": "so101.pi05_source_imitation.v1", "device": "cpu", "optimizer_updates": updates,
           "base_weights_sha256": WEIGHTS, "adapter_sha256": sha(checkpoint / "adapter_model.safetensors"),
           "model_contract": contract, "episode_index": 0, "parent_episode_index": 16,
           "data_role": "training-source imitation diagnostic", "windows": totals}
    output.write_text(json.dumps(doc, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("pilot", "checkpoint", "output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    compare(a.pilot.resolve(), a.checkpoint.resolve(), a.output.resolve())
