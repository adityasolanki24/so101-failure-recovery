"""Regenerate the judge deck's GR00T outcome and cube-height charts."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from so101_recovery.volo.episode_log import read_mcap
from so101_recovery.volo.teacher_off_eval import sha

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs/evidence"
OUT = ROOT / "docs/presentation"
PAPER, INK, MUTED, RULE, GREEN = "#f8f6ef", "#182b2a", "#596967", "#d6dcd4", "#106651"


def read(name):
    return json.loads((EVIDENCE/name).read_bytes())


def axes(size):
    fig, ax = plt.subplots(figsize=size, facecolor=PAPER)
    ax.set_facecolor(PAPER)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(RULE)
    ax.grid(axis="y", lw=.85, color=RULE)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", length=0, labelcolor=INK, labelsize=13, pad=7)
    return fig, ax


def outcomes():
    dev = read("groot-v3-evaluation.json")["comparison"]["development"]
    shifts = read("groot-local-tolerance.json")["totals"]
    blind = read("groot-blind32-comparison.json")["totals"]
    repeat = read("groot-repeatability.json")["trials"]
    rows = [
        ("Development\nlayouts", dev["before"], dev["after"], dev["layouts"]),
        ("Repeat attempts\non two known starts", sum(t["success"] for t in repeat if t["arm"]=="original"),
         sum(t["success"] for t in repeat if t["arm"]=="v3"), len(repeat)//2),
        ("3–6 mm shifts\nnear those starts", shifts["before"], shifts["after"], shifts["layouts"]),
        ("Wider blind\nlayouts", blind["original"]["successes"], blind["v3"]["successes"], blind["v3"]["trials"]),
    ]
    fig, ax = axes((12,4.25))
    fig.subplots_adjust(left=.085, right=.988, top=.83, bottom=.21)
    for arm, name, color, offset in [(1, "Original GR00T", MUTED, -.16), (2, "Fine-tuned V3", GREEN, .16)]:
        x = np.arange(len(rows)) + offset
        rates = [100*r[arm]/r[3] for r in rows]
        ax.bar(x, rates, .27, label=name, color=color, zorder=3)
        for xp, rate, row in zip(x, rates, rows, strict=True):
            if rate==0:
                ax.hlines(0, xp-.12, xp+.12, color=color, lw=2.8, zorder=4, clip_on=False)
            ax.text(xp, rate+1.35, f"{row[arm]}/{row[3]}", ha="center", color=color, fontsize=15, weight="bold")
    ax.set(xlim=(-.50,3.50),ylim=(0,50),yticks=[0,10,20,30,40,50],
           xticks=np.arange(len(rows)),xticklabels=[r[0] for r in rows])
    ax.set_ylabel("Successful picks (%)", fontsize=14, color=INK)
    ax.legend(loc="lower left", bbox_to_anchor=(0,1.025), ncol=2, frameon=False, fontsize=14)
    fig.savefig(OUT/"groot-success-by-cohort.png", dpi=160)
    plt.close(fig)


def height_trace():
    run = ROOT/"outputs/teacher-off/groot-local-tolerance"
    pair = next(r for r in read("groot-local-tolerance.json")["layouts"] if r["id"]==50000)
    fig, ax = axes((12,4.9))
    fig.subplots_adjust(left=.09, right=.979, top=.83, bottom=.16)
    for arm, color in (("original", MUTED), ("v3", GREEN)):
        folder=run/arm/"layout-50000"
        meta=json.loads((folder/"metadata.json").read_bytes())
        path=folder/"episode.mcap"
        if (sha(path)!=pair[arm]["mcap_sha256"] or meta["initial_state_sha256"]!=pair["initial_state_sha256"]
                or meta["teacher_actions"]!=0):
            raise ValueError("The trace must be the measured teacher-off pair from the same start")
        samples=np.array([s for _,_,row in read_mcap(path,["/so101/control"]) for s in row["physics_samples"]])
        t=samples[:,0]
        rise=1000*(samples[:,1]-meta["initial_red_xyz_m"][2])
        np.testing.assert_allclose(max(0.,max(rise)),1000*meta["max_lift_m"],atol=1e-9,rtol=0)
        title="Original GR00T" if arm=="original" else "Fine-tuned V3"
        ax.plot(np.r_[0,t], np.r_[0,rise], color=color, lw=3 if arm=="v3" else 2.1,
                ls="-" if arm=="v3" else "--", label=title, zorder=4)
        if arm=="v3":
            qualifies=(rise>=30) & samples[:,2].astype(bool) & samples[:,3].astype(bool)
            first=np.flatnonzero(~qualifies)[-1]+1
            duration=t[-1]-t[first]
            np.testing.assert_allclose(duration,meta["longest_hold_s"],atol=1e-10)
            ax.axvspan(t[first],t[-1],color="#a3d7bf",alpha=.50,zorder=0)
            i=int(np.argmax(rise))
            ax.scatter(t[i],rise[i],s=48,color=GREEN,zorder=5)
            ax.annotate(f"Peak {rise[i]:.1f} mm", (t[i],rise[i]), (t[i]-.15,50), ha="right", color=GREEN,
                        fontsize=14, weight="bold", arrowprops={"arrowstyle":"-","color":GREEN})
            ax.annotate(f"{duration:.1f} s held above 30 mm\nwith both jaws in contact",
                        ((t[first]+t[-1])/2,24),(6.08,18),color=INK,fontsize=12,va="center",
                        arrowprops={"arrowstyle":"-","color":INK})
    ax.axhline(30, ls=(0,(4,4)), lw=1.4,color="#9b683c")
    ax.text(.14,31.7,"30 mm lift threshold",color="#82522c",fontsize=12)
    ax.set(xlim=(0,8.05), ylim=(-3.3,55), xticks=range(9), yticks=[0,10,20,30,40,50])
    ax.set_xlabel("Simulation time (seconds)", fontsize=14, color=INK)
    ax.set_ylabel("Cube rise (mm)", fontsize=14,color=INK)
    ax.legend(loc="lower left", bbox_to_anchor=(0,1.02), ncol=2, frameon=False, fontsize=14)
    fig.savefig(OUT/"groot-shifted-lift-trace.png", dpi=160)
    plt.close(fig)


if __name__=="__main__":
    outcomes()
    height_trace()
