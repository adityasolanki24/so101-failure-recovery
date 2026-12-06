"""Native GR00T inference and lightweight instruction-conditioned flow updates."""

import hashlib
from pathlib import Path

import numpy as np
import torch
from native_decoder_fit import fixed_noise
from native_pair_data import window
from native_pair_model import (
    AdaptedLinear,
    batch_at,
    cached_features,
    load_parent,
    velocity,
)
from torch.utils.data import default_collate

from so101_recovery.volo.learned_client import CAMERAS, to_model_units, to_sim_units


class Student:
    def __init__(self, checkpoint):
        self.policy, self.pre, self.post = load_parent(checkpoint)
        self.head = self.policy._groot_model.action_head
        # Adapt the native cross-attention on both image and language blocks.
        torch.manual_seed(4100)
        for i, block in enumerate(self.head.model.transformer_blocks):
            if i % 2 == 0:
                for key in ("to_k", "to_v"):
                    base = getattr(block.attn1, key)
                    setattr(block.attn1, key, AdaptedLinear(base, rank=4))
        self.params = {n: p for n, p in self.head.named_parameters() if p.requires_grad}
        if not self.params:
            raise ValueError("No trainable cross-attention weights")
        self.initial = self.state()

    def state(self):
        return {n: p.detach().cpu().clone() for n, p in self.params.items()}

    def reset(self, seed):
        # This rollout uses the same fixed native noise tensor at every query.
        self.policy.reset()

    def restore(self, state):
        with torch.no_grad():
            for n, p in self.params.items():
                p.copy_(state[n])

    def inputs(self, obs, prompt, actions=None):
        row = window(
            to_model_units(obs["observation.state"]),
            [obs[k] for k in CAMERAS],
            prompt,
            to_model_units(actions) if actions is not None else None,
        )
        return self.pre(default_collate([row]))

    @torch.no_grad()
    def act(self, obs, prompt):
        batch = self.inputs(obs, prompt)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            output = self.policy.predict_action_chunk(batch, noise=fixed_noise(1))
        commands = to_sim_units(self.post(output.float()).cpu().numpy()[0])
        if commands.shape != (40, 6) or not np.isfinite(commands).all():
            raise ValueError("Malformed GR00T action chunk")
        return commands

    @torch.no_grad()
    def encode(self, lesson, prompt):
        result = []
        # Require real consecutive controls for every target; omit incomplete tails.
        for tick, obs in lesson.views.items():
            if tick + 40 > len(lesson.actions):
                continue
            batch = self.inputs(obs, prompt, np.asarray(lesson.actions[tick : tick + 40]))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                feat = cached_features(self.policy, batch)
            result.append({k: v[0].detach().cpu() for k, v in feat.items()})
        return result

    def fit(self, episodes, steps, seed, progress):
        if not episodes or any(not e for e in episodes):
            raise ValueError("Need verified episodes with complete action windows")
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        bank = {i: w for i, w in enumerate(w for ep in episodes for w in ep)}
        offsets = np.cumsum([0] + [len(ep) for ep in episodes])
        opt = torch.optim.AdamW(self.params.values(), lr=0.0002, weight_decay=0.01)
        start = {n: p.detach().clone() for n, p in self.params.items()}
        for step in range(1, steps + 1):
            draws = rng.integers(len(episodes), size=2)
            ids = [int(rng.integers(offsets[e], offsets[e + 1])) for e in draws]
            opt.zero_grad(set_to_none=True)
            # Preserve each prompt's native token sequence and masks. Accumulate both
            # examples into one optimizer update even when their context lengths differ.
            by_length = {}
            for index in ids:
                by_length.setdefault(len(bank[index]["context"]), []).append(index)
            loss = 0.0
            for group in by_length.values():
                batch = batch_at(bank, group)
                action = batch["action"]
                eps = torch.randn_like(action)
                t = self.head.sample_time(len(action), action.device, action.dtype)
                frac = t[:, None, None]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    pred = velocity(
                        self.head,
                        batch,
                        (1 - frac) * eps + frac * action,
                        (t * self.head.num_timestep_buckets).long(),
                    )
                    part = (pred[:, :, :6].float() - (action - eps)[:, :, :6]).square().mean() * (
                        len(group) / len(ids)
                    )
                part.backward()
                loss += float(part.detach())
            torch.nn.utils.clip_grad_norm_(self.params.values(), 1.0, error_if_nonfinite=True)
            opt.step()
            if step == 1 or step % 5 == 0 or step == steps:
                change = (
                    torch.stack(
                        [(p.detach() - start[n]).float().square().sum() for n, p in self.params.items()]
                    )
                    .sum()
                    .sqrt()
                )
                progress(step, loss, float(change))
        return self.state()


def state_sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()
