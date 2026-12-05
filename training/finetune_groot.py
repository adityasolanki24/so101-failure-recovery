"""Fine-tune the action projections of the deployed two-camera GR00T checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

from prepare_groot_base import WEIGHTS_SHA256
from package_groot import package


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def train(model, dataset, output, steps, batch_size):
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
    if steps < 1 or batch_size < 1:
        raise ValueError("Steps and batch size must be positive")
    if sha256(model / "model.safetensors") != WEIGHTS_SHA256:
        raise ValueError("Initial weights differ from the original SO-101 checkpoint")
    args = [
        sys.executable, "-m", "lerobot.scripts.lerobot_train", f"--policy.path={model}",
        "--dataset.repo_id=local/so101-aspire-first-pick", f"--dataset.root={dataset}",
        "--policy.push_to_hub=false", "--policy.tune_llm=false", "--policy.tune_visual=false",
        "--policy.tune_projector=true", "--policy.tune_diffusion_model=false", "--policy.tune_vlln=false",
        "--policy.optimizer_lr=0.0003", f"--policy.max_steps={steps}", "--policy.warmup_ratio=0.05",
        f"--steps={steps}", f"--batch_size={batch_size}", "--seed=4100", "--num_workers=2",
        "--log_freq=10", "--save_freq=0", "--env_eval_freq=0", "--trackio.enable=false",
        f"--output_dir={output}", "--job_name=so101-aspire-first-pick",
    ]
    start = time.monotonic()
    subprocess.run(args, check=True)
    checkpoint = output / "checkpoints" / "last" / "pretrained_model"
    if not (checkpoint / "model.safetensors").is_file():
        raise RuntimeError(f"No learned candidate found at {checkpoint}")
    weights = sha256(checkpoint / "model.safetensors")
    if weights == WEIGHTS_SHA256:
        raise RuntimeError("Saved weights are identical to the baseline")
    (output / "teaching_sources.json").write_text(json.dumps(provenance, indent=2) + "\n")
    receipt = {"steps": steps, "batch_size": batch_size, "seed": 4100,
               "wall_s": round(time.monotonic() - start, 1),
               "parent_weights_sha256": WEIGHTS_SHA256, "candidate_weights_sha256": weights,
               "source_manifest_sha256": sha256(dataset / "meta" / "teaching_sources.json"),
               "route": "LeRobot GR00T supervised action-projection fine-tuning"}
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
    args = parser.parse_args()
    print(train(args.model, args.dataset, args.output, args.steps, args.batch_size))
