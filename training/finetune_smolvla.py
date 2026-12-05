"""Train the SmolVLA action expert from the pinned two-camera baseline on approved episodes."""

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch
from prepare_smolvla import WEIGHTS, digest
from safetensors import safe_open
from smolvla_contract import contract


def package_checkpoint(base, checkpoint):
    saved = checkpoint / "model.safetensors"
    with (
        safe_open(base / "model.safetensors", framework="pt") as original,
        safe_open(saved, framework="pt") as trained,
    ):
        action = "model.action_out_proj.weight"
        weight_names = original.keys()
        visual = next(k for k in weight_names if "vision_model" in k and k.endswith("weight"))
        change = float(
            (original.get_tensor(action).float() - trained.get_tensor(action).float()).abs().max()
        )
        if not (change > 0 and torch.isfinite(torch.tensor(change))):
            raise ValueError("No finite update in the saved action projection")
        torch.testing.assert_close(
            original.get_tensor(visual).float(), trained.get_tensor(visual).float(), rtol=0, atol=0
        )
    src = base / "smolvla_adaptation.json"
    dst = checkpoint / "smolvla_adaptation.json"
    if not dst.exists():
        shutil.copyfile(src, dst)
    if dst.read_bytes() != src.read_bytes() or contract(checkpoint) != contract(base):
        raise ValueError("Saved checkpoint changed the matched calibration or model contract")
    return {
        "action_tensor": action,
        "max_action_weight_change": change,
        "unchanged_visual_tensor": visual,
        "candidate_weights_sha256": digest(saved),
    }


def train(base, dataset, run, *, steps, batch_size, learning_rate, device, accumulation=1, save_every=0):
    if run.exists() or min(steps, batch_size, accumulation) < 1 or learning_rate <= 0 or save_every < 0:
        raise ValueError("Use a new run directory with positive training settings")
    source = json.loads((base / "smolvla_adaptation.json").read_text())
    if (
        source["weights_sha256"] != WEIGHTS
        or digest(base / "model.safetensors") != WEIGHTS
        or digest(dataset / "meta/teaching_sources.json") != source["source_manifest_sha256"]
        or digest(dataset / "meta/stats.json") != source["stats_sha256"]
    ):
        raise ValueError("Training data or weights differ from the calibrated baseline")
    reference = contract(base)
    warmup = min(100, max(0, steps // 10))
    args = [
        sys.executable,
        "-m",
        "lerobot.scripts.lerobot_train",
        f"--policy.path={base}",
        "--dataset.repo_id=local/so101-aspire-first-pick",
        f"--dataset.root={dataset}",
        "--policy.push_to_hub=false",
        f"--policy.device={device}",
        "--policy.train_expert_only=true",
        "--policy.train_state_proj=true",
        "--policy.freeze_vision_encoder=true",
        f"--policy.optimizer_lr={learning_rate}",
        f"--policy.scheduler_warmup_steps={warmup}",
        f"--policy.scheduler_decay_steps={steps}",
        f"--steps={steps * accumulation}",
        f"--batch_size={batch_size}",
        f"--accelerator.gradient_accumulation.steps={accumulation}",
        "--num_workers=2",
        "--seed=4100",
        "--log_freq=20",
        f"--save_freq={save_every * accumulation}",
        "--env_eval_freq=0",
        "--trackio.enable=false",
        "--job_name=so101-smolvla-aspire",
        f"--output_dir={run}",
    ]
    started = time.monotonic()
    subprocess.run(args, check=True)
    checkpoint = run / "checkpoints/last/pretrained_model"
    evidence = package_checkpoint(base, checkpoint)
    receipt = {
        "base_weights_sha256": WEIGHTS,
        **evidence,
        "model_contract": reference,
        "source_manifest_sha256": source["source_manifest_sha256"],
        "episodes": source["episodes"],
        "frames": source["frames"],
        "steps": steps,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "gradient_accumulation_steps": accumulation,
        "optimizer_updates": steps,
        "micro_batches": steps * accumulation,
        "sampled_frames": steps * accumulation * batch_size,
        "save_every_updates": save_every,
        "warmup_steps": warmup,
        "seed": 4100,
        "device": device,
        "elapsed_seconds": round(time.monotonic() - started, 2),
    }
    (run / "training_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "dataset", "run"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--steps", type=int, default=3000, help="Optimizer updates")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=0.0001)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--accumulation", type=int, default=1)
    parser.add_argument(
        "--save-every", type=int, default=500, help="Checkpoint interval in optimizer updates"
    )
    parser.add_argument(
        "--package-step",
        type=int,
        help="Validate an existing native checkpoint identified by its micro-batch number",
    )
    args = parser.parse_args()
    if args.package_step is None:
        result = train(
            args.base.resolve(),
            args.dataset.resolve(),
            args.run.resolve(),
            steps=args.steps,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            device=args.device,
            accumulation=args.accumulation,
            save_every=args.save_every,
        )
    else:
        last = (args.run / "checkpoints/last").resolve(strict=True)
        if not last.name.isdigit() or int(last.name) < args.package_step:
            raise ValueError("Waiting for a completely saved native checkpoint")
        checkpoint = (
            args.run / "checkpoints" / str(args.package_step).zfill(len(last.name)) / "pretrained_model"
        )
        result = package_checkpoint(args.base, checkpoint)
    print(json.dumps(result, indent=2))
