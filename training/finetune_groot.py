"""Fine-tune the deployed two-camera GR00T action head on verified demonstrations."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time

from prepare_groot_base import WEIGHTS_SHA256
from package_groot import package


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def train(model, dataset, output, steps, batch_size, learning_rate=0.0003, tune_diffusion=False, parent_run=None,
          train_layout=None, relative_warm_start=False):
    model, dataset, output = (p.resolve() for p in (model, dataset, output))
    if output.exists():
        raise FileExistsError(output)
    provenance = json.loads((dataset / "meta" / "teaching_sources.json").read_text())
    if (provenance.get("schema") != "so101.groot_training_sources.v2"
            or provenance.get("joint_semantics") != "so101-degrees-gripper-percent-v1"
            or provenance.get("unit_profile_sha256") != "333db79e605f72b7a5003a36970d5e8422c08315abae6ef5d51253fc96b9bee8"
            or provenance.get("baseline_artifact") != "sha256:04a1e21e24989cd7a80ba978dc6203462c37c0b8074dd815ec5d8a3e8f7bd3e2"
            or not provenance.get("sources")):
        raise ValueError("Expected teacher data paired to the calibrated, pinned original VLA")
    if steps < 1 or batch_size < 1 or not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Steps, batch size and learning rate must be positive")
    parent_sha = WEIGHTS_SHA256
    representation = {}
    if relative_warm_start:
        if parent_run is None:
            raise ValueError("Relative processor conversion requires its original --parent-run")
        from prepare_relative_groot import validate_warm_start
        representation = validate_warm_start(model, dataset, parent_run.resolve(), train_layout)
    if parent_run is not None:
        parent_run = parent_run.resolve()
        previous = json.loads((parent_run / "training_receipt.json").read_text())
        if ((not relative_warm_start and (parent_run / "checkpoints" / "last" / "pretrained_model").resolve() != model)
                or previous.get("original_weights_sha256", previous["parent_weights_sha256"]) != WEIGHTS_SHA256):
            raise ValueError("Parent training receipt does not descend from the original VLA")
        parent_sha = previous["candidate_weights_sha256"]
        if not relative_warm_start and "action_representation" in previous:
            representation = {"action_representation": previous["action_representation"]}
    if sha256(model / "model.safetensors") != parent_sha:
        raise ValueError("Initial GR00T weights differ from the specified checkpoint")
    args = [
        sys.executable, "-m", "lerobot.scripts.lerobot_train", f"--policy.path={model}",
        "--dataset.repo_id=local/so101-aspire-first-pick", f"--dataset.root={dataset}",
        "--policy.push_to_hub=false", "--policy.tune_llm=false", "--policy.tune_visual=false",
        "--policy.tune_projector=true", f"--policy.tune_diffusion_model={str(tune_diffusion).lower()}", "--policy.tune_vlln=false",
        f"--policy.optimizer_lr={learning_rate}", f"--policy.max_steps={steps}", "--policy.warmup_ratio=0.05",
        f"--steps={steps}", f"--batch_size={batch_size}", "--seed=4100", "--num_workers=2",
        "--log_freq=10", "--save_freq=0", "--env_eval_freq=0", "--trackio.enable=false",
        f"--output_dir={output}", "--job_name=so101-aspire-first-pick",
    ]
    selected = provenance["sources"]
    if train_layout is not None:
        selected = [episode for episode in selected if episode["layout_id"] == train_layout]
        if not selected or not any(episode.get("source_kind") == "first_attempt" for episode in selected):
            raise ValueError("The single-scene control requires a verified home-start demonstration for that layout")
        indices = [episode["episode_index"] for episode in selected]
        args.append(f"--dataset.episodes={json.dumps(indices, separators=(',', ':'))}")
    start = time.monotonic()
    subprocess.run(args, check=True)
    checkpoint = output / "checkpoints" / "last" / "pretrained_model"
    if not (checkpoint / "model.safetensors").is_file():
        raise RuntimeError(f"No learned candidate found at {checkpoint}")
    weights = sha256(checkpoint / "model.safetensors")
    if weights == parent_sha:
        raise RuntimeError("Saved weights are identical to the initial checkpoint")
    (output / "teaching_sources.json").write_text(json.dumps(provenance, indent=2) + "\n")
    receipt = {"steps": steps, "batch_size": batch_size, "seed": 4100,
               "wall_s": round(time.monotonic() - start, 1),
               "original_weights_sha256": WEIGHTS_SHA256, "parent_weights_sha256": parent_sha, "candidate_weights_sha256": weights,
               "source_manifest_sha256": sha256(dataset / "meta" / "teaching_sources.json"),
               "learning_rate": learning_rate, "tune_projector": True, "tune_diffusion_model": tune_diffusion,
               "route": "LeRobot GR00T supervised fine-tuning",
               "train_layout_filter": train_layout,
               **representation,
               "training_episode_indices": [episode["episode_index"] for episode in selected],
               "training_episode_frames": sum(episode["frames"] for episode in selected)}
    (output / "training_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    package(model, output)
    return checkpoint


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=0.0003)
    parser.add_argument("--tune-diffusion", action="store_true", help="Also train the GR00T action diffusion transformer")
    parser.add_argument("--parent-run", type=Path, help="Continue from this previously verified run’s saved weights")
    parser.add_argument("--train-layout", type=int, help="Restrict training to the named development layout for a reproduction control")
    parser.add_argument("--relative-warm-start", action="store_true",
                        help="Load a verified relative processor fitted to the selected data and --parent-run")
    args = parser.parse_args()
    print(train(args.model, args.dataset, args.output, args.steps, args.batch_size, args.learning_rate,
                args.tune_diffusion, args.parent_run, args.train_layout, args.relative_warm_start))
