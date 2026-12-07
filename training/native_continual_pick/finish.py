"""Finalize the three paired studies after verifying the two workers' common trajectories."""

import argparse
import json
from pathlib import Path

from archive import pack
from continual_pick import read
from reward_confirmation import verify
from run_tracker import events, publish
from weight_report import report


def finish(root, lab):
    out = lab / "run"
    verify(out)
    report(root, out)
    main = read(out / "scorecard.json")
    spatial = read(out / "spatial-scorecard.json")
    confirmation = read(out / "reward-confirmation.json")
    total = (
        main["replayed_episodes"]
        + spatial["replayed_episodes"]
        + confirmation["replays"]
    )
    peer = out / "reward-confirmation/worker-events.jsonl"
    if peer.is_file():
        timeline = out / "events.jsonl"
        unique = set(
            timeline.read_bytes().splitlines() + peer.read_bytes().splitlines()
        )
        pending = timeline.with_suffix(".pending")
        pending.write_bytes(
            b"".join(
                line + b"\n"
                for line in sorted(unique, key=lambda s: json.loads(s)["time"])
            )
        )
        pending.replace(timeline)
    if not any(e["data"].get("run_finished") for e in events(out)):
        publish(
            out,
            "verify",
            "complete",
            "Replayed every trajectory and verified the native checkpoint exports",
            round_id=6,
            physics_replays=total,
            matching_worker_trajectories=confirmation[
                "cross_worker_identical_trajectories"
            ],
        )
        publish(
            out,
            "decision",
            "complete",
            "Compared frozen native GR00T checkpoints",
            round_id=6,
            round4_vs_round2=main["pairs"]["round2 to round4"],
            spatial_vs_round4=spatial["pairs"]["round4 to spatial"],
            reward_confirmation=confirmation["comparison"],
            run_finished=True,
        )
    pack(lab, root)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("lab", type=Path)
    a = p.parse_args()
    finish(a.root, a.lab)
