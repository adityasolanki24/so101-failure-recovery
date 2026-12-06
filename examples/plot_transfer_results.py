"""Render every task in the matched all-50 Meta-World scorecard."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot(data, output):
    scores = data["full"]["counts"]
    tasks = sorted(scores)
    methods = ["rgb-landmark", "smolvla", "expert", "absolute", "routed"]
    labels = ["Waypoint", "SmolVLA", "Expert", "Absolute", "Selected"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 9.7), layout="constrained")
    for panel, group in zip(axes, (tasks[:25], tasks[25:]), strict=True):
        values = np.asarray(
            [
                [
                    data["router"]["counts"][t] if k == "routed" else scores[t][k]
                    for k in methods
                ]
                for t in group
            ]
        )
        panel.imshow(
            values,
            vmin=0,
            vmax=10,
            cmap="Blues",
            aspect="auto",
            interpolation="nearest",
        )
        panel.set_xticks(range(len(methods)), labels)
        panel.xaxis.tick_top()
        panel.set_yticks(
            range(len(group)), [t.removesuffix("-v3").replace("-", " ") for t in group]
        )
        panel.tick_params(length=0, labelsize=9, pad=4)
        for (y, x), v in np.ndenumerate(values):
            panel.text(
                x,
                y,
                str(v),
                ha="center",
                va="center",
                fontsize=8.5,
                color="white" if v >= 6 else "#16232f",
            )
        for spine in panel.spines.values():
            spine.set_visible(False)
    fig.suptitle("Meta-World task success on ten unseen layouts per task", fontsize=16)
    fig.savefig(output, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scorecard", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    plot(json.loads(args.scorecard.read_bytes()), args.output)
