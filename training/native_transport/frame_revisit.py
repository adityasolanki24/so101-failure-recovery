"""Check sensor accuracy and replay the frozen frame profiles on the sixteen lessons."""

import argparse
from pathlib import Path

import numpy as np
from episodes import read, write
from frame_transport import BANKS, check, locate_bowl
from matched_frames import MatchedRenderer


def revisit(out):
    records = []
    with MatchedRenderer() as camera:
        for bank in BANKS:
            model = read(out / "frame" / f"{bank}.json")
            for path in sorted((out / "teaching" / bank).glob("*.json")):
                r = read(path)
                if not r["accepted"]:
                    continue
                with np.load(path.with_suffix(".npz")) as z:
                    prefix = z["prefix"]
                    goal = locate_bowl(z["front"])
                folder = out / "frame" / "revisit" / bank / path.stem
                scores = check(r["layout"], prefix, r["handoff"], model, camera, folder)
                error_mm = 1000 * np.linalg.norm(goal - r["layout"]["bowl_xy"])
                records.append(
                    {
                        "bank": bank,
                        "layout": r["layout"]["id"],
                        "bowl_error_mm": float(error_mm),
                        "arms": scores,
                    }
                )
    result = {
        "trials": records,
        "median_training_bowl_error_mm": float(
            np.median([r["bowl_error_mm"] for r in records])
        ),
        "successes": {
            arm: [
                sum(r["arms"][arm]["success"] for r in records if r["bank"] == b)
                for b in BANKS
            ]
            for arm in ("visual", "fixed")
        },
    }
    write(out / "frame" / "revisit.json", result)
    print(result["successes"], result["median_training_bowl_error_mm"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    revisit(p.parse_args().out)
