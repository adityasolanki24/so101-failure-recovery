"""Demonstrate full corrections from recorded native V3 states on acquisition layouts."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from native_target_pairs import demonstrate

from so101_recovery.volo.pick_gate import GATE, GATE_SHA


def collect(acquisition, output):
    receipt = json.loads((acquisition / "parent.json").read_text())
    parent = "9de2b282469d38d934a2ae8a9652a95fd8bf95dc2a7c9f3c22d414035cb81422"
    if receipt["identity"] != parent or receipt["gate"] != GATE_SHA or len(receipt["trials"]) != 24:
        raise ValueError("Incomplete frozen-parent acquisition")
    output.mkdir(parents=True, exist_ok=False)
    episodes, rejected = [], []
    for row in receipt["trials"]:
        layout = row["geometry"]
        if row["cohort"] != "acquire" or layout["id"] != row["layout"]:
            raise ValueError("Invalid acquisition layout")
        if row["success"] or row["takeover"] is None:
            rejected.append([row["layout"], "ineligible parent state"])
            continue
        path = acquisition / "snapshots" / row["takeover"]
        with np.load(path, allow_pickle=False) as saved:
            if int(saved["ticks"]) != 40 or str(saved["gate_sha256"]) != GATE_SHA:
                raise ValueError("Invalid takeover")
            state_sha = hashlib.sha256(saved["state"].astype("<f8").tobytes()).hexdigest()
        try:
            demonstration = demonstrate(layout, path)
        except ValueError as err:
            rejected.append([row["layout"], str(err)])
            continue
        if not demonstration:
            rejected.append([row["layout"], "teacher missed"])
            continue
        windows, verdict = demonstration
        entries = []
        for tick, (state, _, _, front, wrist, action) in windows.items():
            name = f"correction-{row['layout']}-{tick}.npz"
            np.savez_compressed(output / name, state=state, front=front, wrist=wrist, action=action)
            entries.append({"file": name, "tick": tick})
        if not entries or entries[0]["tick"] != 0:
            raise ValueError("Missing first takeover observation and command")
        episodes.append(
            {
                **verdict,
                "windows": entries,
                "takeover_state_sha256": state_sha,
                "parent_failure": row["reason"],
                "parent_trajectory_sha256": row["trajectory_sha256"],
            }
        )
    (output / "manifest.json").write_text(
        json.dumps(
            {
                "parent": parent,
                "episodes": episodes,
                "rejected": rejected,
                "instruction": GATE["instruction"],
            },
            indent=2,
        )
    )
    print(f"{len(episodes)} verified corrections from {len(receipt['trials'])} acquisitions")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("acquisition", type=Path)
    p.add_argument("output", type=Path)
    collect(**vars(p.parse_args()))
