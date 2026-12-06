"""Fold camera-token attention into existing GR00T cross-attention weights."""

from contextlib import contextmanager

import torch

MODULE = "model.transformer_blocks.30.attn1"
POSITION = "_groot_model.backbone.model.model.visual.pos_embed.weight"


@contextmanager
def position_update(policy, delta):
    param = policy.get_parameter(POSITION)
    if delta.shape != param.shape:
        raise ValueError("Wrong native position table dimensions")
    original = param.detach().clone()
    with torch.no_grad():
        try:
            param.add_(delta.to(param))
            yield
        finally:
            param.copy_(original)


@contextmanager
def installed_model(policy, package):
    from contextlib import ExitStack

    with ExitStack() as stack:
        if "residual_channels" in package:
            from native_residual_channels import installed as residual_weights

            stack.enter_context(residual_weights(policy, package["residual_channels"]))
        if "position_delta" in package:
            stack.enter_context(position_update(policy, package["position_delta"]))
        stack.enter_context(installed(policy._groot_model.action_head, package["native_visual_heads"]))
        if package.get("grid_values"):
            from native_grid_attention import GridValues

            stack.enter_context(GridValues(policy, package))
        yield


def compile_projection(fit, strength=24.0):
    if "moments" in fit:
        moments = fit["moments"]
        d = len(moments["values"])
        rng = torch.Generator().manual_seed(21258)
        return {
            "keys": moments["key"][None],
            "key_bias": torch.zeros(1),
            "values": moments["values"][None],
            "value_bias": moments["value_bias"][None],
            "carrier": torch.linalg.qr(torch.randn(1536, d, generator=rng)).Q * strength,
            "head_dim": 48,
        }
    proj = fit["proj"].float()
    mean = fit["mean"].float()
    state = fit["state"]
    keys = state["keys.weight"].float() @ proj.T
    values = state["values.weight"].float() @ proj.T
    heads = len(keys)
    dim = values.shape[0] // heads
    # Identical directions per head sum their contributions within native to_out.
    # They are fixed independently of layouts and teacher commands.
    rng = torch.Generator().manual_seed(21258)
    carrier = torch.linalg.qr(torch.randn(1536, dim, generator=rng)).Q * strength
    return {
        "keys": keys,
        "values": values.reshape(heads, dim, -1),
        "value_bias": (state["values.bias"].float() - values @ mean).reshape(heads, dim),
        "carrier": carrier,
        "key_bias": -keys @ mean,
        "head_dim": 48,
    }


def replacements(fit):
    k, v, b, carrier = (fit[f].float() for f in ("keys", "values", "value_bias", "carrier"))
    n, d, width = v.shape
    dh = fit["head_dim"]
    out_dim = carrier.shape[0]
    if d > dh or width != 2048 or out_dim != 1536 or n not in (1, 4, 8) or dh != 48:
        raise ValueError("Projection does not fit the native GR00T attention heads")
    q = torch.zeros(n, dh, out_dim)
    qb = torch.zeros(n, dh)
    qb[:, 0] = dh**0.5
    key = torch.zeros(n, dh, width)
    key[:, 0] = k
    kb = torch.zeros(n, dh)
    kb[:, 0] = fit["key_bias"]
    value = torch.zeros_like(key)
    value[:, :d] = v
    vb = torch.zeros(n, dh)
    vb[:, :d] = b
    output = torch.zeros(out_dim, n, dh)
    output[:, :, :d] = carrier[:, None, :]
    return {
        MODULE + ".to_q.weight": (0, q.flatten(0, 1)),
        MODULE + ".to_q.bias": (0, qb.flatten()),
        MODULE + ".to_k.weight": (0, key.flatten(0, 1)),
        MODULE + ".to_k.bias": (0, kb.flatten()),
        MODULE + ".to_v.weight": (0, value.flatten(0, 1)),
        MODULE + ".to_v.bias": (0, vb.flatten()),
        MODULE + ".to_out.0.weight": (1, output.flatten(1, 2)),
    }


@contextmanager
def installed(head, recipe):
    originals = {}
    with torch.no_grad():
        try:
            for name, (axis, value) in replacements(recipe).items():
                tensor = head.get_parameter(name)
                view = tensor.narrow(axis, 0, value.shape[axis])
                if view.shape != value.shape:
                    raise ValueError(f"Unexpected projection dimensions at {name}")
                originals[name] = (view, view.clone())
                view.copy_(value)
            yield
        finally:
            for view, original in originals.values():
                view.copy_(original)
