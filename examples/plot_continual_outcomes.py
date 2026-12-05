"""Draw paired all-three-target outcomes directly from the released layout receipts."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1] / "docs"
STATES = {
    (True, True): ("#426e64", "white", "=", "Passed both"),
    (False, True): ("#d2e9dd", "#193c2e", "+", "New pass"),
    (True, False): ("#ebbaa9", "#552518", "−", "New miss"),
    (False, False): ("#e6e7e5", "#38423e", "·", "Missed both"),
}


def draw():
    fig, ax = plt.subplots(figsize=(9.2, 4.55))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.96, bottom=0.03)
    ax.set(xlim=(-0.1, 16), ylim=(8.7, -1.1))
    ax.axis("off")
    for title, filename, top in (
        ("Initial study", "grounded-calibration-fresh32.json", 0.4),
        ("Independent replication", "grounded-replication-64.json", 4.0),
    ):
        study = json.loads((ROOT / "evidence" / filename).read_bytes())
        scores = study["all_three"]
        ax.text(0, top - 0.27, title, weight="bold", fontsize=13, color="#1c241f", va="bottom")
        ax.text(
            15.9,
            top - 0.27,
            f"{scores['before']}/{scores['n']} → {scores['after']}/{scores['n']}",
            ha="right",
            va="bottom",
            fontsize=13,
            color="#1c241f",
        )
        for index, row in enumerate(study["trials"]):
            flags = tuple(all(v["success"] for v in row["arms"][a].values()) for a in ("before", "after"))
            fill, ink, mark, _ = STATES[flags]
            x, y = index % 16, top + index // 16
            ax.add_patch(Rectangle((x, y), 0.9, 0.8, color=fill))
            ax.text(x + 0.45, y + 0.39, mark, ha="center", va="center", fontsize=13, weight="bold", color=ink)
    for index, (fill, ink, mark, label) in enumerate(STATES.values()):
        x = index * 4
        ax.add_patch(Rectangle((x, 8.08), 0.65, 0.55, color=fill))
        ax.text(x + 0.325, 8.355, mark, ha="center", va="center", weight="bold", color=ink)
        ax.text(x + 0.82, 8.37, label, va="center", color="#1c241f", fontsize=10)
    fig.savefig(ROOT / "static/images/continual-layout-outcomes.png", dpi=170, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    draw()
