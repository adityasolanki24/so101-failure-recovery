"""Initialize existing GR00T weight subspaces to retain spatial and action-slot information."""

import math
from contextlib import contextmanager

import torch

BACKBONE = "_groot_model.backbone.model.model."
HEAD = "_groot_model.action_head."
ACTION_START = 1483
COORD_START = 1524


def program(get, names, spec, save=False):
    originals = []

    def set_(name, index, value):
        view = get(name)[index]
        if save:
            originals.append((view, view.detach().clone()))
        if isinstance(value, (float, int)):
            view.fill_(value)
        else:
            view.copy_(value.to(view))

    try:
        if spec.get("vision_amplitude"):
            amp = spec["vision_amplitude"]
            grid = torch.linspace(-1, 1, 48)
            y, x = torch.meshgrid(grid, grid, indexing="ij")
            x, y = x.flatten(), y.flatten()
            codes = torch.stack(
                (x, y, x * x, x * y, y * y, x**3, x * x * y, x * y * y, y**3, torch.ones_like(x)), 1
            )
            v = BACKBONE + "visual."
            vr = slice(1004, 1024)
            lr = slice(2028, 2048)
            set_(v + "patch_embed.proj.weight", vr, 0)
            set_(v + "patch_embed.proj.bias", vr, 0)
            set_(v + "pos_embed.weight", (slice(None), vr), amp * torch.cat((codes, -codes), 1))
            for n in names:
                if n.startswith(v + "blocks.") and n.endswith(
                    ("attn.proj.weight", "attn.proj.bias", "mlp.linear_fc2.weight", "mlp.linear_fc2.bias")
                ):
                    set_(n, vr, 0)
                elif (
                    n.startswith(v + "deepstack_merger_list.")
                    and n.endswith(("linear_fc2.weight", "linear_fc2.bias"))
                    or n.startswith(BACKBONE + "language_model.layers.")
                    and n.endswith(("self_attn.o_proj.weight", "mlp.down_proj.weight"))
                    or n.startswith(HEAD + "vl_self_attention.transformer_blocks.")
                    and n.endswith(
                        ("attn1.to_out.0.weight", "attn1.to_out.0.bias", "ff.net.2.weight", "ff.net.2.bias")
                    )
                ):
                    set_(n, lr, 0)
            set_(v + "merger.norm.weight", vr, 1)
            set_(v + "merger.norm.bias", vr, 0)
            # Four sequential normalized visual patches enter this stock merger.
            # GELU(z)-GELU(-z)=z, so paired hidden rows preserve a signed coordinate.
            w = torch.zeros(20, 4096)
            eye = torch.eye(10)
            for patch in range(4):
                j = patch * 1024 + 1004
                w[:10, j : j + 10] = eye / 8
                w[:10, j + 10 : j + 20] = -eye / 8
            w[10:] = -w[:10]
            set_(v + "merger.linear_fc1.weight", slice(-20, None), w)
            set_(v + "merger.linear_fc1.bias", slice(-20, None), 0)
            out = torch.zeros(20, 4096)
            out[:10, -20:-10] = eye
            out[:10, -10:] = -eye
            out[10:] = -out[:10]
            set_(v + "merger.linear_fc2.weight", lr, out)
            set_(v + "merger.linear_fc2.bias", lr, 0)
            set_(HEAD + "vlln.weight", lr, 1)
            set_(HEAD + "vlln.bias", lr, 0)
        if spec.get("action_channels"):
            robot = spec["robot"]
            j = ACTION_START
            tail = slice(j, None)
            for prefix in ("state_encoder.layer2", "action_encoder.W3"):
                set_(HEAD + prefix + ".W", (robot, slice(None), tail), 0)
                set_(HEAD + prefix + ".b", (robot, tail), 0)
            pos = torch.zeros_like(get(HEAD + "position_embedding.weight")[:, tail])
            pos[:40, 1:41] = torch.eye(40, device=pos.device)
            set_(HEAD + "position_embedding.weight", (slice(None), tail), pos)
            for n in names:
                if n.startswith(HEAD + "model.transformer_blocks.") and n.endswith(
                    ("attn1.to_out.0.weight", "attn1.to_out.0.bias", "ff.net.2.weight", "ff.net.2.bias")
                ):
                    set_(n, tail, 0)
            # The constant-scale variant inserts anchors immediately before the final
            # LayerNorm. Mass normalization carries its two anchors from visual attention.
            anchor = 8192.0
            set_(
                HEAD + "model.transformer_blocks.31.ff.net.2.bias",
                slice(-2, None),
                torch.zeros(2) if spec.get("mass_normalization") else torch.tensor([anchor, -anchor]),
            )
            scale = anchor * math.sqrt(2 / 1536)
            for suffix in ("weight", "bias"):
                set_(HEAD + "model.proj_out_1." + suffix, slice(None), 0)
            end = HEAD + "model.proj_out_2."
            w = get(end + "weight").detach().clone() * scale
            w[:, tail] = 0
            w[:50] = 0
            w[:50, j] = -scale
            w[:50, j + 1 : j + 51] = torch.eye(50, device=w.device) * scale
            set_(end + "weight", slice(None), w)
            set_(end + "bias", slice(0, 50), 0)
    except BaseException:
        for view, value in reversed(originals):
            view.copy_(value)
        raise
    return originals


@contextmanager
def installed(policy, spec):
    with torch.no_grad():
        names = dict(policy.named_parameters())
        originals = program(names.__getitem__, list(names), spec, save=True)
        try:
            yield
        finally:
            for view, value in reversed(originals):
                view.copy_(value)
