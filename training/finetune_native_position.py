"""Backpropagate camera-token and grasp-location supervision into GR00T's original vision position table."""

import json

import torch
from native_attention_weights import POSITION
from native_decoder_fit import image_input, processor_edge
from native_grid_attention import grid_values
from prepare_vlm_readout import visible_label
from torch.utils.data import default_collate


@torch.no_grad()
def prepare(runtime, windows):
    policy, pre, _ = runtime
    rows = []
    for (layout, _, _), source in windows:
        w = dict(source)
        rgb = (w["observation.images.camera_0"].permute(1, 2, 0) * 255).round().byte().numpy()
        x, y, area = visible_label(rgb[136:280, 164:476])
        if area < 120:
            continue
        w["observation.images.camera_0"] = (
            torch.from_numpy(image_input(rgb, "workcell").copy()).permute(2, 0, 1).float() / 255
        )
        with processor_edge(pre, 384):
            b = pre(default_collate([w]))
        vl, _ = policy._groot_model.prepare_input(policy._filter_groot_inputs(b, include_action=True))
        rows.append(
            (
                layout,
                {k: v.detach().cpu() for k, v in vl.items() if isinstance(v, torch.Tensor)},
                torch.tensor([x / 312, y / 144], dtype=torch.float32),
            )
        )
    return rows


def train(runtime, windows, out):
    policy = runtime[0]
    core = policy._groot_model
    core.action_head.model.cpu()
    torch.cuda.empty_cache()
    inputs = prepare(runtime, windows)
    original = policy.get_parameter(POSITION)
    original_value = original.detach().clone()
    selected = torch.load(out / "selected.pt", weights_only=True)
    moments = selected["moments"]
    with torch.no_grad():
        original.add_(selected["position_delta"].to(original))
    original.requires_grad_(True)
    key = torch.nn.Parameter(moments["key"].cuda().float())
    weight = torch.nn.Parameter(moments["values"].cuda().float())
    bias = torch.nn.Parameter(moments["value_bias"].cuda().float())
    opt = torch.optim.AdamW(
        [{"params": [original], "lr": 0.002}, {"params": [key, weight, bias], "lr": 0.000015}], weight_decay=0
    )
    train_ids = [i for i, r in enumerate(inputs) if r[0] < 74000 or (r[0] - 74000) % 8 != 1]
    val = [r for r in inputs if r[0] >= 74000 and (r[0] - 74000) % 8 == 1]
    if len(val) != 24:
        raise ValueError("Expected all 24 reserved validation homes")
    grid = grid_values("cuda")[:192, :9]
    xy = (grid[:, :2] + 1) / 2
    units = xy.new_tensor([312.0, 144.0])

    def forward(row):
        _, b, goal = row
        goal = goal.cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            back = core.backbone({k: v.cuda() for k, v in b.items()})
            mask = back.image_mask & back.backbone_attention_mask
            context = core.action_head.process_backbone_output(back).backbone_features[mask]
        if context.shape != (384, 2048):
            raise ValueError("Unexpected camera tokens")
        x = context.float()
        logits = x @ key
        values = torch.nn.functional.linear(x, weight, bias)
        p = logits.softmax(0)
        native = p @ values
        target = ((xy - goal) * xy.new_tensor([16.0, 12.0])).square().sum(1)
        heat = (-target / 0.9).softmax(0)
        dense = (values[:192] - grid).square().mean()
        attention = -(heat * logits.log_softmax(0)[:192]).sum()
        localized = (native[:2] + 1) / 2
        endpoint = ((localized - goal) * (units / 96)).square().mean()
        return 0.20 * dense + 0.03 * attention + 3.0 * endpoint, ((localized - goal) * units).norm()

    trace = []
    best = float(moments["validation"]["native_values_px"])
    generator = torch.Generator().manual_seed(70312)
    try:
        for step in range(161):
            if step in (0, 1, 5, 10) or step % 20 == 0:
                with torch.no_grad():
                    distances = torch.stack([forward(v)[1] for v in val])
                    score = float(distances.mean())
                    trace.append([step, score, float(distances.median())])
                    if score < best:
                        best = score
                        torch.save(
                            {
                                "position_delta": (original.float() - original_value.float()).detach().cpu(),
                                "moments": {
                                    "key": key.detach().cpu(),
                                    "values": weight.detach().cpu(),
                                    "value_bias": bias.detach().cpu(),
                                    "validation": {"native_values_px": score},
                                },
                                "amplitude": selected["amplitude"],
                                "gradient_updates": step,
                            },
                            out / "selected.pt",
                        )
                    print(
                        "Native vision weight update",
                        step,
                        "mean pixel error",
                        score,
                        "best",
                        best,
                        flush=True,
                    )
            if step == 160:
                break
            opt.zero_grad(set_to_none=True)
            for i in torch.randint(len(train_ids), (2,), generator=generator).tolist():
                loss, _ = forward(inputs[train_ids[i]])
                (loss / 2).backward()
            if (
                original.grad is None
                or not torch.isfinite(original.grad).all()
                or original.grad.abs().max() == 0
            ):
                raise ValueError("The native vision position parameter received no usable gradient")
            torch.nn.utils.clip_grad_norm_([original, key, weight, bias], 2.0, error_if_nonfinite=True)
            opt.step()
    finally:
        with torch.no_grad():
            original.copy_(original_value)
        original.requires_grad_(False)
    (out / "gradient.json").write_text(
        json.dumps(
            {
                "validation": trace,
                "retained_mean_px": best,
                "training_layouts": [inputs[i][0] for i in train_ids],
                "validation_layouts": [r[0] for r in val],
            },
            indent=2,
        )
    )
