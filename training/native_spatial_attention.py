"""Learn scene coordinates inside a native GR00T visual cross-attention operation."""

import argparse
import json
from pathlib import Path

import torch
from torch import nn


class SpatialAttention(nn.Module):
    """Constant native queries give a softmax over image-token keys for each head."""

    def __init__(self, dim, heads, outputs):
        super().__init__()
        self.keys = nn.Linear(dim, heads, bias=False)
        self.values = nn.Linear(dim, heads * outputs)
        self.outputs = outputs

    def forward(self, x):
        p = self.keys(x).softmax(dim=1)
        v = self.values(x).unflatten(-1, (-1, self.outputs))
        return (p[..., None] * v).sum(1).sum(1)


def train(cache, out):
    torch.manual_seed(32019)
    out.mkdir(parents=True, exist_ok=True)
    bank = torch.load(cache, weights_only=True, mmap=True)
    rows = [r for r in bank if r[1] == 40 and r[3][2] > 0]
    # Entire layouts assigned before preprocessing, feature selection or optimization.
    train_ids = [i for i, r in enumerate(rows) if r[0] < 74000 or (r[0] - 74000) % 8 != 1]
    val_ids = [i for i in range(len(rows)) if i not in train_ids]
    layout = torch.tensor([r[0] for r in rows])
    x = torch.stack([r[2]["context"][r[2]["image"] & r[2]["mask"]] for r in rows]).cuda().float()
    coords = torch.stack([r[3][:2] for r in rows]).cuda()
    actions = torch.stack([r[2]["action"][:, :6] for r in rows]).cuda().float().flatten(1)
    center = actions[train_ids].mean(0)
    _, _, basis = torch.linalg.svd(actions[train_ids] - center, full_matrices=False)
    axes = basis[:8].T.contiguous()
    coeff = (actions - center) @ axes
    scales = coeff[train_ids].std(0).clamp_min(0.01)
    y = torch.cat((coords, coeff / scales), 1)
    # Token PCA is fit on training images only. Fold this whitening transform
    # back into the native key and value projection weights after fitting.
    sample = x[train_ids].flatten(0, 1)[::3]
    mean = sample.mean(0)
    cov = torch.cov(sample.T)
    lam, vec = torch.linalg.eigh(cov)
    proj = vec[:, -256:] / lam[-256:].clamp_min(0.01).sqrt()
    z = ((x - mean) @ proj).contiguous()
    del x, sample
    model = SpatialAttention(z.shape[-1], 8, y.shape[1]).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.001)
    ids = torch.tensor(train_ids, device="cuda")
    best = float("inf")
    trace = []
    for step in range(1801):
        if step % 50 == 0:
            with torch.no_grad():
                p = model(z[val_ids])
                px = 96 * (p[:, :2] - coords[val_ids]).norm(dim=1)
                approx = (p[:, 2:] * scales) @ axes.T + center
                err = (approx - actions[val_ids]).square().mean()
                score = float(err)
                trace.append(
                    {
                        "step": step,
                        "mean_px": float(px.mean()),
                        "median_px": float(px.median()),
                        "action_mse": score,
                    }
                )
                if score < best:
                    best = score
                    torch.save(
                        {
                            "mean": mean.cpu(),
                            "proj": proj.cpu(),
                            "state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                            "axes": axes.cpu(),
                            "center": center.cpu(),
                            "scales": scales.cpu(),
                            "validation": trace[-1],
                        },
                        out / "attention.pt",
                    )
                if step % 300 == 0:
                    print(trace[-1], flush=True)
        if step == 1800:
            break
        batch = ids[torch.randint(len(ids), (32,), device="cuda")]
        pred = model(z[batch])
        residual = pred - y[batch]
        loss = (
            residual[:, :2].square().mean() + 0.3 * (residual[:, 2:].square() * scales / scales.mean()).mean()
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    (out / "validation.json").write_text(
        json.dumps(
            {"trace": trace, "train": layout[train_ids].tolist(), "validation": layout[val_ids].tolist()},
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("out", type=Path)
    train(**vars(parser.parse_args()))
