"""Positional values in one native GR00T visual-attention head, with a skip to the native decoder."""

from contextlib import ExitStack

import torch
from native_attention_weights import MODULE


def grid_values(device):
    gy, gx = torch.meshgrid(torch.arange(12, device=device), torch.arange(16, device=device), indexing="ij")
    # Native Qwen3-VL performs 2x2 spatial merging after a 95% centered crop.
    xy = 0.025 + 0.95 * torch.stack(((gx + 0.5) / 16, (gy + 0.5) / 12), -1).reshape(192, 2)
    x, y = (xy * 2 - 1).unbind(-1)
    front = torch.stack((x, y, x * x, x * y, y * y, x**3, x * x * y, x * y * y, y**3, torch.ones_like(x)), 1)
    return torch.cat((front, torch.zeros_like(front)))


def recipe(key):
    # The existing native head computes one spatial summary per action query.
    # Its default output mixing is zero. The trained decoder consumes this
    # head before mixing, leaving the other 31 heads on their usual path.
    return {
        "keys": key.reshape(1, -1).cpu(),
        "key_bias": torch.zeros(1),
        "values": torch.zeros(1, 10, 2048),
        "value_bias": torch.zeros(1, 10),
        "head_dim": 48,
        "carrier": torch.zeros(1536, 10),
    }


class GridValues:
    def __init__(self, policy, package=None):
        self.core = policy._groot_model
        self.attn = self.core.action_head.get_submodule(MODULE)
        self.package = package
        self.parts = ExitStack()
        self.grid = grid_values(self.attn.to_v.weight.device)
        self.mask = None
        self.context = None
        self.summary = None

    def __enter__(self):
        def add(hook):
            self.parts.callback(hook.remove)

        add(self.core.backbone.register_forward_hook(self.read_mask))
        add(self.attn.to_k.register_forward_pre_hook(self.read_context))
        if self.package is not None:
            self.weight = self.package["visual_weight"].to(self.grid.device)
            self.slot = self.package["slot_bias"].to(self.grid.device)
            add(self.attn.to_v.register_forward_hook(self.supply_grid))
            add(self.attn.to_out[0].register_forward_pre_hook(self.read_summary))
            first = self.core.action_head.action_decoder.layer1
            add(first.register_forward_hook(self.condition))
        return self

    def __exit__(self, *exc):
        return self.parts.__exit__(*exc)

    def read_mask(self, _, args, output):
        self.mask = output.image_mask & output.backbone_attention_mask
        if not torch.all(self.mask.sum(1) == 384):
            raise ValueError("Expected two native 12-by-16 camera-token grids")

    def read_context(self, _, args):
        x = args[0]
        self.context = x[self.mask].reshape(len(x), 384, -1)

    def supply_grid(self, _, args, out):
        z = out.clone()
        extra = z[..., :10].clone()
        extra[self.mask] = self.grid.to(z).repeat(len(z), 1)
        z[..., :10] = extra
        return z

    def read_summary(self, _, args):
        self.summary = args[0][..., :10].float()
        if not hasattr(self, "verified"):
            key = self.package["native_visual_heads"]["keys"][0].to(self.context)
            p = (self.context.float() @ key.float()).softmax(1)
            expected = (p @ self.grid).float()
            torch.testing.assert_close(
                self.summary[:, -40:], expected[:, None].expand(-1, 40, -1), atol=0.025, rtol=0.025
            )
            self.verified = True

    def condition(self, _, args, output):
        result = output.clone()
        result[:, -40:] += (self.summary[:, -40:] @ self.weight + self.slot).to(output)
        return result

    # These methods are called only by the training data encoder.
    def labels(self, windows):
        from prepare_vlm_readout import visible_label

        labels = []
        for w in windows:
            raw = (255 * w["observation.images.camera_0"].permute(1, 2, 0)).round().byte().numpy()
            x, y, area = visible_label(raw[136:280, 164:476])
            labels.append(torch.tensor([x / 312, y / 144, float(area >= 120)], dtype=torch.float32))
        self.targets = labels

    def sample(self, i):
        return self.context[i].detach().cpu().half(), self.targets[i]
