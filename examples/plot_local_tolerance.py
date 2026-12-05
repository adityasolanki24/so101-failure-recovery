"""Plot all paired original and tuned GR00T trials at their measured cube offsets."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def plot(receipt, output):
    study = json.loads(receipt.read_bytes())
    registration, rows = study["registration"], study["layouts"]
    anchors, offsets = registration["anchors"], registration["offsets_mm"]
    positions = {(a, tuple(p)) for a in anchors for p in offsets}
    if len(rows) != 16 or {(r["anchor"], tuple(r["offset_mm"])) for r in rows} != positions:
        raise ValueError("The chart requires every registered position")
    if any(r[arm]["teacher_actions"] for r in rows for arm in ("original", "v3")):
        raise ValueError("Only teacher-off trials belong in this chart")
    totals = study["totals"]
    if [sum(r[arm]["success"] for r in rows) for arm in ("original", "v3")] != [totals["before"], totals["after"]]:
        raise ValueError("Per-position outcomes differ from the matched totals")

    paper, ink, muted, line, green = "#f8f6f0", "#222722", "#586056", "#c5c8bd", "#00664e"
    fig = plt.figure(figsize=(14, 7.4), facecolor=paper)
    fig.text(.046, .89, "How far could we move the block?", fontsize=31, color=ink, weight="bold")
    fig.text(.048, .819, "We shifted the cube 3 or 6 mm around two previously successful scenes. Each mark is one independent pick attempt.",
             fontsize=13.2, color=muted)
    for index, anchor in enumerate(anchors):
        group = [r for r in rows if r["anchor"] == anchor]
        left = .048 + .47 * index
        fig.text(left, .69, f"Starting scene {anchor + 1}", color=ink, fontsize=15, weight="bold")
        fig.add_artist(Line2D([left, left + .432], [.67, .67], transform=fig.transFigure, color=line))
        for column, (arm, title) in enumerate((("original", "Original"), ("v3", "Fine-tuned V3"))):
            x = left + .22 * column
            ax = fig.add_axes([x+.012, .285, .178, .278], aspect="equal", facecolor=paper)
            for s in ax.spines.values():
                s.set_visible(False)
            ax.axhline(0, color=line, lw=1, zorder=0)
            ax.axvline(0, color=line, lw=1, zorder=0)
            ax.scatter([0], [0], marker="+", s=55, color=muted, linewidths=1.3)
            successes = 0
            for r in group:
                dx, dy = r["offset_mm"]
                hit = bool(r[arm]["success"])
                successes += hit
                ax.scatter(dx, dy, s=117 if hit else 80, marker="o" if hit else "x",
                           color=green if hit else muted, linewidths=1.6, zorder=3)
            ax.set(xlim=(-7.6, 7.6), ylim=(-7.6, 7.6), xticks=[-6, 0, 6], yticks=[-6, 0, 6])
            ax.tick_params(length=0, colors=muted, labelsize=9, pad=2)
            if column == 0:
                ax.set_ylabel("Y (mm)", color=muted, fontsize=9, labelpad=2)
            ax.set_xlabel("X (mm)", color=muted, fontsize=9, labelpad=2)
            fig.text(x+.104, .604, title, ha="center", color=ink, fontsize=14)
            fig.text(x+.104, .20, f"{successes} / {len(group)} held", ha="center", color=ink, fontsize=14, weight="bold")
    fig.add_artist(Line2D([.047, .952], [.143, .143], transform=fig.transFigure, color=line))
    fig.text(.048, .069, "●  Picked up and held", fontsize=12, color=green)
    fig.text(.246, .069, "×  Miss", fontsize=12, color=muted)
    fig.text(.347, .069, "A pick requires 30 mm of lift and contact with both jaws for 0.4 s.", fontsize=12, color=ink)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=145, facecolor=paper)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.receipt, args.output)
