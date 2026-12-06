"""Draw the frozen teacher-off task comparisons directly from the public landmark scorecard."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot(report, destination):
    colors = ("#176856", "#b45820")
    fig, axes = plt.subplots(
        1, 2, figsize=(10, 4.3), layout="constrained", width_ratios=[1, 1]
    )
    arms = ("sequential-misses", "sequential-uniform")
    tasks = ("pick", "place", "push")
    first = [
        [
            sum(report["counts"][s][a][t] for s in ("confirmation", "replication"))
            for t in tasks
        ]
        for a in arms
    ]
    live = report["sequential_live"]
    last = [
        [sum(live[prefix + a].values()) for prefix in ("", "repeat-")]
        for a in ("misses", "uniform")
    ]
    for ax, data, labels, denom, title in zip(
        axes,
        (first, last),
        (("Pick", "Place", "Push"), ("First fit", "Independent fit")),
        (32, 48),
        ("A   Two held-out cohorts", "B   Eight additional live layouts"),
        strict=True,
    ):
        y = np.arange(len(labels))
        for i, (vals, color, name) in enumerate(
            zip(data, colors, ("Teach native misses", "Teach fresh homes"), strict=True)
        ):
            yy = y + (i - 0.5) * 0.34
            ax.barh(yy, np.array(vals) / denom, color=color, height=0.28, label=name)
            for yi, v in zip(yy, vals, strict=True):
                ax.text(
                    v / denom - 0.025 if v else 0.01,
                    yi,
                    f"{v}/{denom}",
                    va="center",
                    ha="right" if v else "left",
                    color="white" if v else color,
                    fontsize=9,
                    fontweight="bold",
                )
        ax.set_yticks(y, labels)
        ax.invert_yaxis()
        ax.set_xlim(0, 1.02)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "25", "50", "75", "100"])
        ax.set_xlabel("Teacher-off success (%)")
        ax.set_title(title, loc="left", fontsize=12, pad=12)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#dddddd", linewidth=0.7)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2, frameon=False)
    fig.suptitle(
        "Learning pick, place and push from verified demonstrations", fontsize=15
    )
    fig.savefig(destination, dpi=175, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scorecard", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    plot(json.loads(a.scorecard.read_bytes()), a.output)
