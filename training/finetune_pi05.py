"""Prepare or run native LeRobot PI0.5 LoRA training on complete 50-command windows."""
import argparse
import importlib
import json
import math
import time
from pathlib import Path

import torch
from lerobot.configs.default import DatasetConfig, PeftConfig
from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.train import TrainPipelineConfig
from lerobot.scripts.lerobot_train import train
from safetensors.torch import load_file

from prepare_pi05 import PILOT, TEACHING, WEIGHTS, require, sha

MILESTONES = (43, 128, 214, 299)


def configure(root, dataset, destination, microbatch, effective_batch, epochs):
    require(microbatch > 0 and effective_batch % microbatch == 0 and epochs > 0, "Invalid batch or epoch plan")
    source = dataset / "meta/teaching_sources.json"
    manifest_sha = sha(source)
    require(manifest_sha in (TEACHING, PILOT), "Different SO101 training split")
    pilot = manifest_sha == PILOT
    verified = json.loads(((root.parent if pilot else root) / "cpu-verification.json").read_bytes())
    require(verified["strict_weight_state_dict"] and verified["artifact_sha256"] == WEIGHTS
            and verified["prediction_max_difference_after_reload"] == 0., "Missing successful CPU checkpoint verification")
    adapted = root / "adapted"
    model = PreTrainedConfig.from_pretrained(adapted)
    model.pretrained_path = adapted
    model.device = "cuda"
    model.push_to_hub = False
    model.gradient_checkpointing = True
    # EpisodeAwareSampler in the native training loop recognizes this policy attribute.
    # Each anchor must have all 50 real target commands inside the source episode.
    model.drop_n_last_frames = model.chunk_size - 1
    sources = json.loads(source.read_bytes())["sources"]
    anchors = sum(max(0, s["frames"] - model.drop_n_last_frames) for s in sources)
    steps = math.ceil(epochs * anchors / effective_batch)
    model.scheduler_warmup_steps = min(100, max(1, steps // 10))
    model.scheduler_decay_steps = steps
    model.optimizer_lr = 5e-5 if pilot else 1e-4
    model.scheduler_decay_lr = model.optimizer_lr / 10
    accumulation = effective_batch // microbatch
    cfg = TrainPipelineConfig(dataset=DatasetConfig(repo_id="local/so101-aspire-first-pick", root=dataset),
                              policy=model, peft=PeftConfig(method_type="LORA", r=8), output_dir=destination,
                              batch_size=microbatch, steps=steps * accumulation, seed=4100, job_name="so101-pi05-aspire-lora",
                              num_workers=2, log_freq=10, save_freq=0, env_eval_freq=0)
    cfg.accelerator.gradient_accumulation.steps = accumulation
    cfg.accelerator.mixed_precision = "bf16"
    cfg.trackio.enable = False
    cfg.validate()
    plan = {"model": "lerobot/pi05_base", "base_weights_sha256": WEIGHTS, "source_manifest_sha256": manifest_sha,
            "complete_k50_anchors": anchors, "episodes": len(sources), "chunk_size": model.chunk_size,
            "effective_epochs": epochs, "optimizer_steps": steps, "native_training_microsteps": cfg.steps,
            "microbatch": microbatch, "effective_batch": effective_batch,
            "gradient_accumulation_steps": cfg.accelerator.gradient_accumulation.steps, "lora_rank": 8,
            "optimizer_lr": model.optimizer_lr, "warmup_steps": model.scheduler_warmup_steps, "dtype": str(model.dtype),
            "freeze_vision_encoder": model.freeze_vision_encoder, "checkpointing": model.gradient_checkpointing}
    if pilot:
        require(steps == 299, "The frozen pilot spans seven passes at effective batch 48")
        plan["reserved_optimizer_updates"] = list(MILESTONES)
    return cfg, plan


def validated_microbatch(root):
    files = sorted(root.glob("benchmark-b*/receipt.json"))
    probes = [json.loads(f.read_bytes()) for f in files]
    eligible = [r for r in probes if r["pilot_source_sha256"] == PILOT and r["optimizer_updates_scratch"] == 10
                and r["max_cuda_reserved_bytes"] <= 19 * (2**30) and r["initial_chunk_shape"] == [1, 50, 6]]
    require(eligible, "No validated CUDA microbatch")
    best = max(eligible, key=lambda r: r["microbatch"] / r["median_microstep_s_after_first"])
    return best["microbatch"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["plan", "run"])
    for key in ("root", "dataset", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--microbatch", type=int, default=2)
    parser.add_argument("--effective-batch", type=int, default=48)
    parser.add_argument("--epochs", type=int, default=7)
    parser.add_argument("--fastest-validated", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    microbatch = validated_microbatch(root) if args.fastest_validated else args.microbatch
    config, plan = configure(root, args.dataset.resolve(), args.output.resolve(),
                             microbatch, args.effective_batch, args.epochs)
    print(json.dumps(plan, indent=2), flush=True)
    if args.mode == "run":
        require(torch.cuda.is_available(), "GPU training requires an available CUDA device")
        cap = 19 * (2**30)
        torch.cuda.set_per_process_memory_fraction(cap / torch.cuda.get_device_properties(0).total_memory, 0)
        if plan["source_manifest_sha256"] == PILOT:
            from lerobot.policies.pi05.modeling_pi05 import PI05Policy
            from verify_pi05 import strict_base
            def load_checked(cls, pretrained_name_or_path, *, config, **kwargs):
                path = Path(pretrained_name_or_path).resolve()
                require(path == root / "adapted", "Unexpected underlying pretrained path")
                return strict_base(config, path)
            PI05Policy.from_pretrained = classmethod(load_checked)
            trainer = importlib.import_module("lerobot.scripts.lerobot_train")
            slots = {u * config.accelerator.gradient_accumulation.steps for u in MILESTONES}
            trainer.should_save_checkpoint = lambda step, frequency, total: step in slots
        (root / "active-training-plan.json").write_text(json.dumps(plan, indent=2) + "\n")
        started = time.monotonic()
        train(config)
        adapter = config.output_dir / "checkpoints/last/pretrained_model/adapter_model.safetensors"
        native_state = adapter.parent.parent / "training_state"
        progress = json.loads((native_state / "training_step.json").read_bytes())
        optim = load_file(native_state / "optimizer_state.safetensors")
        counts = [int(v.item()) for k, v in optim.items() if k.endswith("/step")]
        require(progress["step"] == config.steps and counts and max(counts) == plan["optimizer_steps"],
                "Saved native optimizer count differs from the planned update count")
        learned = load_file(adapter)
        changed = [name for name, value in learned.items() if ".lora_B." in name and torch.count_nonzero(value)]
        require(changed and all(torch.isfinite(value).all() for value in learned.values()), "No finite learned LoRA update")
        receipt = {**plan, "trained_adapter_sha256": sha(adapter), "nonzero_lora_b_matrices": changed,
                   "max_cuda_reserved_bytes": torch.cuda.max_memory_reserved(0), "allocator_cap_bytes": cap,
                   "elapsed_s": round(time.monotonic() - started, 2)}
        (config.output_dir / "pi05_training_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
