"""Recover the six pre-contact checkpoints directly from the frozen native baseline MCAPs."""
import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

from aspire_pick import qualifying_miss, write_json
from extra_precontact import PREFIX_TICKS, replay_prefix
from so101_recovery.volo.pick_gate import GATE_SHA, PickScene
from so101_recovery.volo.teacher_off_eval import HEIGHT, HZ, WIDTH, sha


def prepare(baseline, output):
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "starts"
        stage.mkdir()
        branches = []
        for layout, count in PREFIX_TICKS.items():
            parent, _ = qualifying_miss(baseline, layout)
            sim = PickScene(layout, hz=HZ, width=WIDTH, height=HEIGHT)
            try:
                initial = hashlib.sha256(sim.integration_state().astype("<f8").tobytes()).hexdigest()
                if initial != parent["initial_state_sha256"]:
                    raise ValueError("Original initial state differs")
                replay_prefix(sim, baseline / f"layout-{layout}", count)
                path = stage / f"layout-{layout}-prefix-{count}.npz"
                sim.save_state(path)
                branches.append({"layout_id": layout, "completed_base_actions": count,
                                 "simulation_time_s": float(sim.env.data.time), "snapshot": path.name,
                                 "source_initial_state_sha256": initial, "source_mcap_sha256": parent["mcap_sha256"],
                                 "snapshot_sha256": sha(path)})
            finally:
                sim.env.close()
        write_json(stage / "manifest.json", {"schema": "so101.development_branch_option.v1",
                   "gate_sha256": GATE_SHA, "branches": branches})
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.baseline, args.output)
