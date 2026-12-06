"""Frozen GR00T features and rank-eight updates to image-context attention."""

import hashlib
import itertools
import json
from pathlib import Path

import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import get_policy_class, make_pre_post_processors
from torch import nn
from torch.utils.data import default_collate

PARENT_SHA = "9de2b282469d38d934a2ae8a9652a95fd8bf95dc2a7c9f3c22d414035cb81422"


def load_parent(checkpoint, *, backbone_only=False):
    return load_verified(checkpoint, PARENT_SHA, backbone_only=backbone_only)


def load_verified(checkpoint, expected_sha, *, backbone_only=False):
    with (checkpoint / "model.safetensors").open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected_sha:
            raise ValueError("Checkpoint weights differ from the expected SHA-256")
    cfg = PreTrainedConfig.from_pretrained(checkpoint)
    cfg.device = "cpu" if backbone_only else "cuda"
    policy = get_policy_class(cfg.type).from_pretrained(checkpoint, config=cfg).eval()
    if backbone_only:
        policy._groot_model.backbone.cuda()
        policy._groot_model.action_head.vlln.cuda()
        policy._groot_model.action_head.vl_self_attention.cuda()
        cfg.device = "cuda"
    else:
        policy.cuda()
    policy.requires_grad_(False)
    pre, post = make_pre_post_processors(
        cfg,
        pretrained_path=str(checkpoint),
        preprocessor_overrides={
            "device_processor": {"device": "cuda"},
            "groot_n1_7_vlm_encode_v1": {"device": "cuda"},
        },
    )
    return policy, pre, post


class AdaptedLinear(nn.Module):
    def __init__(self, base, rank=8):
        super().__init__()
        self.base = base
        self.down = nn.Linear(base.in_features, rank, bias=False, device=base.weight.device)
        self.up = nn.Linear(rank, base.out_features, bias=False, device=base.weight.device)
        nn.init.zeros_(self.up.weight)

    def forward(self, inputs):
        return self.base(inputs) + self.up(self.down(inputs))


def install_adapters(head):
    if not head.config.use_alternate_vl_dit:
        raise ValueError("Expected alternating image/text action transformer")
    names = []
    for i, block in enumerate(head.model.transformer_blocks):
        if i % 2 or i % (2 * head.model.attend_text_every_n_blocks) == 0:
            continue
        for k in ("to_k", "to_v"):
            proj = getattr(block.attn1, k)
            setattr(block.attn1, k, AdaptedLinear(proj))
            names.append(f"model.transformer_blocks.{i}.attn1.{k}")
    if not names:
        raise RuntimeError("No visual-context adapters installed")
    return names


@torch.no_grad()
def cached_features(policy, batch):
    core = policy._groot_model
    head = core.action_head
    backbone_inputs, ai = core.prepare_input(policy._filter_groot_inputs(batch, include_action=True))
    backbone = core.backbone(backbone_inputs)
    features = head._encode_features(backbone, ai)
    if not ai.action_mask[:, :, :6].all() or ai.action_mask[:, :, 6:].any():
        raise ValueError("Unexpected padded actions")
    return {
        "context": features.backbone_features,
        "state": features.state_features,
        "image": backbone.image_mask,
        "mask": backbone.backbone_attention_mask,
        "robot": ai.embodiment_id,
        "action": ai.action,
    }


def velocity(head, batch, x, bucket):
    robot = batch["robot"]
    features = head.action_encoder(x, bucket, robot)
    if head.config.add_pos_embed:
        features = features + head.position_embedding(torch.arange(features.shape[1], device=x.device))[None]
    tokens = torch.cat((batch["state"], features), dim=1)
    out = head.model(
        hidden_states=tokens,
        encoder_hidden_states=batch["context"],
        timestep=bucket,
        image_mask=batch["image"],
        backbone_attention_mask=batch["mask"],
        encoder_attention_mask=batch["mask"],
    )
    return head.action_decoder(out, robot)[:, -x.shape[1] :]


def batch_at(bank, keys):
    return {k: torch.stack([bank[i][k] for i in keys]).cuda() for k in bank[keys[0]]}


def restore_adapter(head, directory):
    receipt = json.loads((directory / "receipt.json").read_text())
    path = directory / "adapter.pt"
    with path.open("rb") as stream:
        identity = hashlib.file_digest(stream, "sha256").hexdigest()
    if receipt["adapter_sha256"] != identity or receipt["parent"] != PARENT_SHA:
        raise ValueError("Adapter identity mismatch")
    delta = torch.load(path, weights_only=True)
    params = {n: p for n, p in head.named_parameters() if p.requires_grad}
    if set(delta) != set(params):
        raise ValueError("Incomplete adapter")
    with torch.no_grad():
        for n, p in params.items():
            p.copy_(delta[n])
    return identity


def build_bank(checkpoint, dataset, pair_dir, output):
    from native_pair_data import training_windows

    policy, pre, _ = load_parent(checkpoint)
    bank = {}
    verified = False
    for group in itertools.batched(training_windows(dataset, pair_dir), 4):
        keys, rows = zip(*group)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            batch = pre(default_collate(rows))
            features = cached_features(policy, batch)
            if not verified:
                # Match the native decoder output as well as the masked loss.
                from unittest.mock import patch

                core = policy._groot_model
                head = core.action_head
                inputs, ai = core.prepare_input(policy._filter_groot_inputs(batch, include_action=True))
                noise = torch.randn_like(ai.action)
                zeros = torch.zeros(len(rows), device="cuda", dtype=ai.action.dtype)
                outputs = []
                hook = head.action_decoder.register_forward_hook(
                    lambda module, args, out, buffer=outputs: buffer.append(out)
                )
                try:
                    with (
                        patch.object(head, "sample_time", return_value=zeros),
                        patch(type(head).__module__ + ".sample_noise", return_value=noise),
                    ):
                        native = head(core.backbone(inputs), ai)
                finally:
                    hook.remove()
                manual = velocity(head, features, noise, zeros.long())
                torch.testing.assert_close(manual, outputs[0][:, -40:], atol=0, rtol=0)
                squared = (manual - (ai.action - noise)).square() * ai.action_mask
                torch.testing.assert_close(squared, native.action_loss, atol=2e-5, rtol=2e-4)
                verified = True
            for n, key in enumerate(keys):
                bank[key] = {k: v[n].detach().cpu().clone() for k, v in features.items()}
        if len(bank) % 80 == 0:
            print("encoded", len(bank), flush=True)
    if not verified:
        raise ValueError("No windows encoded")
    tmp = output.with_suffix(".tmp")
    torch.save(bank, tmp)
    tmp.replace(output)
    print("cached", len(bank), flush=True)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    for k in ("checkpoint", "dataset", "pair_dir", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--corrections-only", action="store_true")
    args = p.parse_args()
    build_bank(args.checkpoint, None if args.corrections_only else args.dataset, args.pair_dir, args.output)
