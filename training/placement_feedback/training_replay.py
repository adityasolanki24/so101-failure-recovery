"""Expose actual teaching handoffs and fitted waypoint values in the experiment tracker."""

import argparse
from pathlib import Path

import cv2
from contexts import read
from controller import begin, digest
from landmark_experiment import write
from run_tracker import publish


def record(cfg, out, journal):
    dest = journal / "frames"
    dest.mkdir(exist_ok=True)
    samples = {}
    for bank in cfg["banks"]:
        frozen = read(out / "models" / bank / "frozen.json")
        if not frozen["added"]["corrections"]:
            continue
        i, color = frozen["added"]["corrections"][0]
        source = read(out / "teaching" / bank / "misses" / f"{i}-{color}.json")
        sim, *_ = begin(cfg, out, bank, "misses", i, color, cfg["prefix_ticks"])
        try:
            if digest(sim.integration_state()) != source["handoff"]:
                raise ValueError("Training frame state differs")
            names = {}
            for camera, rgb in sim.frames().items():
                name = f"placement-{bank}-{camera}.jpg"
                if not cv2.imwrite(str(dest / name), rgb[:, :, ::-1]):
                    raise ValueError("Unable to save camera")
                endpoint = journal / name
                if not endpoint.exists():
                    endpoint.hardlink_to(dest / name)
                names[camera] = name
        finally:
            sim.env.close()
        publish(
            journal,
            "teacher",
            "complete",
            f"Replayed first verified training handoff in bank {bank}",
            round_id=2,
            **names,
            layout_index=i,
            target=color,
            handoff_sha256=source["handoff"],
        )
        phases = {}
        calibration = {}
        for arm in ("corrections", "fresh"):
            model = read(out / "models" / bank / (arm + ".json"))
            phases[arm] = {"place": model["tasks"]["place"]["post"]}
            calibration[arm] = model["sensor"]["coef"]
        publish(
            journal,
            "train",
            "complete",
            f"Inspected frozen sensor and waypoint weights for bank {bank}",
            round_id=2,
            fitted_waypoints=phases,
            sensor_coefficients=calibration,
            weight_digests=frozen["weights"],
        )
        samples[bank] = {
            "index": i,
            "color": color,
            "handoff": source["handoff"],
            "frames": names,
        }
    write(out / "frame-sources.json", samples)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("config", "out", "journal"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    record(read(a.config), a.out, a.journal)
