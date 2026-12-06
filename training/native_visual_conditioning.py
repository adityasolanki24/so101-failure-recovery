"""Condition the native decoder's hidden units on learned early GR00T patch moments."""

import hashlib

import torch
from torch.nn import functional as F
from vlm_patch_refinement import network, patch_projection

PERCEPTION_SHA = "01ed4fd8c79fa3b261412b7569eccb33350c62e74e93cb1aa363864f2f0037eb"


def load_visual(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != PERCEPTION_SHA:
        raise ValueError("Expected the released GR00T patch perception weights")
    return torch.load(path, map_location="cpu", weights_only=True)


class PatchCondition:
    def __init__(self, checkpoint, weights, workcell=False):
        self.workcell = workcell
        projection, bias = [v.cuda() for v in patch_projection(checkpoint)]
        axes = weights["axes"].cuda()
        # Fold the training-only projection into a single native-patch convolution.
        self.kernel = (axes.T @ projection.flatten(1)).reshape(-1, 3, 16, 16)
        self.bias = (bias - weights["center"].cuda()) @ axes
        self.net = network(axes.shape[1]).cuda().eval()
        self.net.load_state_dict(weights["state"])

    @torch.no_grad()
    def __call__(self, rgb):
        h = F.conv2d(rgb.cuda().float() * 2 - 1, self.kernel, self.bias, stride=16).flatten(2).transpose(1, 2)
        p = self.net(h).sigmoid()
        mass = p[..., 0] * p[..., 1] * (p[..., 0] > 0.5)
        gy, gx = torch.meshgrid(
            torch.arange(30, device=p.device), torch.arange(40, device=p.device), indexing="ij"
        )
        origins = torch.stack((gx, gy), -1).reshape(1, 1200, 2)
        xy = 16 * (origins + p[..., 2:])
        if self.workcell:
            x, y = xy.unbind(-1)
            mass = mass * ((x > 164) & (x < 476) & (y > 136) & (y < 280))
        # A fixed optical center expresses the moments in image coordinates.
        # The zero-mass image yields a neutral observation.
        xy = (xy - p.new_tensor([320.0, 240.0])) / 96.0
        total = mass.sum(1, keepdim=True)
        center = (xy * mass.unsqueeze(-1)).sum(1) / total.clamp_min(0.01)
        if self.workcell:
            x, y = center.unbind(-1)
            return torch.stack(
                (x, y, x * x, x * y, y * y, x**3, x * x * y, x * y * y, y**3, total[:, 0].clamp(max=2) / 2),
                -1,
            )
        return torch.cat((center, (total / 2).clamp(max=1)), dim=1)


class ConditionedInference:
    def __init__(self, policy, checkpoint, package):
        self.visual = PatchCondition(
            checkpoint, package["patch_model"], package.get("workcell_moments", False)
        )
        self.slots = package["slot_bias"].cuda() if "slot_bias" in package else None
        self.weight = package["visual_weight"].cuda()
        self.observation = None
        self.layer = policy._groot_model.action_head.action_decoder.layer1
        self.handle = self.layer.register_forward_hook(self.add_condition)

    def observe(self, rgb):
        self.observation = self.visual(rgb)

    def add_condition(self, layer, args, output):
        if self.observation is None:
            raise RuntimeError("Missing visual observation")
        result = output + (self.observation @ self.weight).unsqueeze(1).to(output)
        if self.slots is not None:
            result[:, -40:] = result[:, -40:] + self.slots.to(result)
        return result

    def close(self):
        self.handle.remove()
