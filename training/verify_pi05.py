"""Check a real 50-action CPU inference, physical scales, and a LoRA save/load round trip using approved images."""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import sentencepiece
import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies import make_pre_post_processors
from lerobot.policies.pi05.modeling_pi05 import PI05Policy
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
from peft import PeftModel
from safetensors.torch import load_file
from torch.utils.data import default_collate

from prepare_pi05 import CAMERAS, TEACHING, TOKENIZER, WEIGHTS, require, sha


def strict_base(config, path):
    # The OpenPI compatibility loader in 0.7.0 can return initialized parameters after
    # a failed weight read. Strictly map every tensor using LeRobot's own key converter.
    model = PI05Policy(config)
    params = model._convert_openpi_state_dict(load_file(path / "model.safetensors", device="cpu"))
    model.load_state_dict(params, strict=True)
    for name in ("model.action_out_proj.weight", "model.action_in_proj.weight"):
        tensor = dict(model.named_parameters())[name].detach()
        torch.testing.assert_close(tensor.cpu(), params[name].to(tensor.dtype), rtol=0, atol=0)
    return model


def verify(root, dataset):
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and not torch.cuda.is_available(),
            "This staging verification runs on CPU only")
    start = time.monotonic()
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    adapted = root / "adapted"
    require(sha(dataset / "meta/teaching_sources.json") == TEACHING
            and os.path.samefile(adapted / "model.safetensors", root / "base/model.safetensors")
            and sha(adapted / "model.safetensors") == WEIGHTS, "Unexpected dataset or base weights")
    metadata = json.loads((adapted / "pi05_adaptation.json").read_bytes())
    config = PreTrainedConfig.from_pretrained(adapted)
    config.pretrained_path = adapted
    config.device = "cpu"
    config.validate_features()
    pre, post = make_pre_post_processors(config, pretrained_path=str(adapted))
    ds = LeRobotDataset("local/so101-aspire-first-pick", root=dataset,
                        delta_timestamps={"action": [i / 30 for i in range(50)]})
    row = ds[24]
    require(not row["action_is_pad"].any(), "CPU probe selected a padded training anchor")
    batch = pre(default_collate([row]))
    for k in ("observation.state", "action"):
        lo, hi = [torch.tensor(metadata["quantiles"][k][name]) for name in ("q01", "q99")]
        expected = (2 * (row[k] - lo) / (hi - lo)) - 1
        torch.testing.assert_close(batch[k][0], expected, rtol=2e-5, atol=2e-5)
    torch.testing.assert_close(post(batch["action"])[0], row["action"], rtol=2e-5, atol=2e-5)
    require(sha(root / "tokenizer/tokenizer.model") == TOKENIZER, "Unexpected tokenizer")
    sp = sentencepiece.SentencePieceProcessor(model_file=str(root / "tokenizer/tokenizer.model"))
    bins = np.digitize(batch["observation.state"][0].numpy(), np.linspace(-1, 1, 257)[:-1]) - 1
    clean = row["task"].strip().replace("_", " ").replace("\n", " ")
    prompt = f"Task: {clean}, State: {' '.join(map(str, bins))};\nAction: "
    expected_ids = sp.encode(prompt, add_bos=True)
    actual_ids = batch[OBS_LANGUAGE_TOKENS][batch[OBS_LANGUAGE_ATTENTION_MASK].bool()].tolist()
    require(expected_ids == actual_ids, "Native observation processor differs from the OpenPI token sequence")
    model = strict_base(config, adapted)
    model.eval()
    visuals, masks = model._preprocess_images(batch)
    require([list(im.shape) for im in visuals] == [[1, 3, 224, 224]] * 3
            and [bool(m.item()) for m in masks] == [True, True, False]
            and bool(torch.all(visuals[-1] == -1)) and not torch.equal(visuals[0], visuals[1]),
            "Unexpected overhead, wrist, or masked third camera")
    with torch.inference_mode():
        noise = torch.randn((1, 50, 32), generator=torch.Generator().manual_seed(4100))
        reference = model.predict_action_chunk(batch, noise=noise)
    require(reference.shape == (1, 50, 6) and torch.isfinite(post(reference)).all(), "Invalid CPU prediction")
    del visuals
    wrapped = model.wrap_with_peft(peft_cli_overrides={"method_type": "LORA", "r": 8})
    trainable = [(name, p.numel()) for name, p in wrapped.named_parameters() if p.requires_grad]
    require(trainable and all("lora_" in name.lower() for name, _ in trainable), "Unexpected PEFT parameters")
    out = root / "cpu-reference-adapter"
    require(not out.exists(), "Refusing to overwrite a prior adapter")
    wrapped.save_pretrained(out, save_embedding_layers=False)
    base = wrapped.unload()
    reloaded = PeftModel.from_pretrained(base, out, is_trainable=False)
    reloaded.eval()
    with torch.inference_mode():
        roundtrip = reloaded.predict_action_chunk(batch, noise=noise)
    torch.testing.assert_close(roundtrip, reference, rtol=0, atol=0)
    action = post(roundtrip)[0]
    receipt = {"schema": "so101.pi05_cpu_roundtrip.v1", "artifact_sha256": WEIGHTS, "source_manifest_sha256": TEACHING,
               "device": "cpu", "episode_index": int(row["episode_index"]), "frame_index": int(row["frame_index"]),
               "tokenizer_sha256": TOKENIZER, "task_token_ids": actual_ids, "active_camera_slots": [*CAMERAS, None],
               "absolute_action_shape": list(action.shape), "action_first": action[0].tolist(),
               "physical_quantiles_and_inverse_checked": True, "strict_weight_state_dict": True,
               "all_policy_parameters": sum(p.numel() for p in model.parameters()), "lora_rank": 8,
               "trainable_parameters": sum(n for _, n in trainable), "adapter_parameters": trainable,
               "fresh_adapter_sha256": sha(out / "adapter_model.safetensors"),
               "prediction_max_difference_after_reload": float((roundtrip - reference).abs().max()),
               "elapsed_seconds": round(time.monotonic() - start, 2)}
    (root / "cpu-verification.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return {k: v for k, v in receipt.items() if k not in ("adapter_parameters", "task_token_ids")}


def gradient_probe(root, dataset):
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and not torch.cuda.is_available(),
            "This gradient check runs on CPU only")
    prior = json.loads((root / "cpu-verification.json").read_bytes())
    require(sha(dataset / "meta/teaching_sources.json") == prior["source_manifest_sha256"] == TEACHING
            and sha(root / "cpu-reference-adapter/adapter_model.safetensors") == prior["fresh_adapter_sha256"],
            "Expected the exact CPU-verified training data and adapter")
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    adapted = root / "adapted"
    cfg = PreTrainedConfig.from_pretrained(adapted)
    cfg.device = "cpu"
    cfg.pretrained_path = adapted
    cfg.validate_features()
    ds = LeRobotDataset("local/so101-aspire-first-pick", root=dataset,
                        delta_timestamps={"action": [i / 30 for i in range(50)]})
    row = ds[24]
    require(not row["action_is_pad"].any(), "Gradient input contains padded controls")
    pre, _ = make_pre_post_processors(cfg, pretrained_path=adapted)
    policy = PeftModel.from_pretrained(strict_base(cfg, adapted), root / "cpu-reference-adapter", is_trainable=True)
    policy.train()
    torch.manual_seed(4100)
    loss, _ = policy(pre(default_collate([row])))
    require(torch.isfinite(loss) and loss.requires_grad, "Expected a finite differentiable native PI0.5 loss")
    loss.backward()
    active = {}
    for name, p in policy.named_parameters():
        if p.grad is not None:
            require("lora_" in name and torch.isfinite(p.grad).all(), f"Unexpected gradient on {name}")
            if torch.count_nonzero(p.grad):
                active[name] = float(p.grad.abs().max())
    require(any("gemma_expert" in k for k in active) and any("action_out_proj" in k for k in active),
            "Expected gradients on action expert attention and output projection")
    result = {"schema": "so101.pi05_cpu_gradient.v1", "source_manifest_sha256": TEACHING, "base_weights_sha256": WEIGHTS,
              "adapter_sha256": prior["fresh_adapter_sha256"], "frame_index": int(row["frame_index"]),
              "episode_index": int(row["episode_index"]), "device": "cpu", "optimizer_steps": 0,
              "native_flow_matching_loss": float(loss.detach()), "nonzero_gradient_tensors": active}
    (root / "cpu-gradient.json").write_text(json.dumps(result, indent=2) + "\n")
    return {"native_flow_matching_loss": result["native_flow_matching_loss"], "nonzero_lora_gradients": len(active),
            "optimizer_steps": 0, "device": "cpu"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--gradient", action="store_true", help="Check backpropagation with zero optimizer updates")
    args = parser.parse_args()
    check = gradient_probe if args.gradient else verify
    print(json.dumps(check(args.root.resolve(), args.dataset.resolve()), indent=2))
