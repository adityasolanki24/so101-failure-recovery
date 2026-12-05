"""Repeat the original SmolVLA only on the 23 restored-worker layouts for a secondary device check."""
import argparse
import json
from pathlib import Path

from eval_alternative import (
    BLIND, digest, evaluate_layout_set, initial_views, manifest, read_manifest,
    read_result, reference_shape, registered_ids, write_json,
)
from so101_recovery.volo.smolvla_client import SmolVLAPolicyClient


def source(original, tuned):
    base, selected = read_manifest(original), read_manifest(tuned)
    if base["cohort"] != BLIND or reference_shape(base) != reference_shape(selected):
        raise ValueError("Both sources must use the same registered blind settings")
    pins = {key: run["policy"]["artifact_identity"] for key, run in (("base", base), ("tuned", selected))}
    if pins != base["selection"]["artifacts"]:
        raise ValueError("Expected the selected comparison checkpoints")
    ids = sorted(int(p.name.removeprefix("layout-")) for p in tuned.glob("layout-*"))
    if ids != [r["id"] for r in selected["layouts"]][9:]:
        raise ValueError("Recheck exactly the 23 restored original scene IDs")
    return base, selected, ids


def run(original, tuned, out):
    base, selected, ids = source(original, tuned)
    client = SmolVLAPolicyClient(expected_artifact=base["policy"]["artifact_identity"])
    try:
        settings = manifest(client.metadata, BLIND, base["selection"])
        if (settings["policy"]["artifact_identity"] != base["policy"]["artifact_identity"]
                or reference_shape(settings) != reference_shape(base)):
            raise ValueError("Restored original worker or protocol differs")
        with registered_ids(selected):
            for i in ids:
                read_result(tuned, i, digest(selected))
            evaluate_layout_set(out, ids, client, settings, execute_steps=settings["contract"]["native_horizon"])
    finally:
        client.close()


def audit(original, tuned, recheck, accelerator):
    base, selected, ids = source(original, tuned)
    repeated = read_manifest(recheck)
    if reference_shape(repeated) != reference_shape(base) or repeated["policy"]["artifact_identity"] != base["policy"]["artifact_identity"]:
        raise ValueError("Restored original arm differs from the frozen base")
    hardware = json.loads(accelerator.read_text(encoding="utf8"))
    if hardware["after"]["service_instance"] != selected["policy"]["instance"]:
        raise ValueError("Accelerator restart receipt names a different tuned instance")
    rows = []
    with registered_ids(base):
        for i in ids:
            trials = {}
            views = []
            for name, directory, settings in (("original_primary", original, base), ("original_recheck", recheck, repeated), ("tuned", tuned, selected)):
                report = read_result(directory, i, digest(settings))
                views.append((report["initial_state_sha256"], initial_views(directory/f"layout-{i}"/"episode.mcap")))
                trials[name] = {k: report[k] for k in ("success", "max_lift_m", "longest_hold_s", "teacher_actions", "mcap_sha256")}
            if views[0] != views[1] or views[0] != views[2]:
                raise ValueError("Initial physics or first camera images differ")
            rows.append({"layout_id": i, **trials})
    return {
        "schema": "so101.smolvla_restored_device_sensitivity.v1",
        "scope": "Secondary check of the 23 registered IDs completed on the restored VM.",
        "trials": len(rows),
        "counts": {
            arm: sum(row[arm]["success"] for row in rows)
            for arm in ("original_primary", "original_recheck", "tuned")
        },
        "instances": {
            "original_primary": base["policy"]["instance"],
            "original_recheck": repeated["policy"]["instance"],
            "tuned": selected["policy"]["instance"],
        },
        "hardware": {
            "receipt": accelerator.name,
            "accelerator": hardware["accelerator"],
            "original_primary_gpu_sha256": hardware["before"]["physical_gpu_uuid_sha256"],
            "original_recheck_and_tuned_gpu_sha256": hardware["after"]["physical_gpu_uuid_sha256"],
        },
        "layouts": rows,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("operation", choices=("run", "audit"))
    cli.add_argument("--original", type=Path, required=True)
    cli.add_argument("--tuned-restored", type=Path, required=True)
    cli.add_argument("--recheck", type=Path, required=True)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--accelerator", type=Path, default=Path("docs/evidence/smolvla-accelerator-restart.json"))
    args = cli.parse_args()
    if args.operation == "run":
        run(args.original, args.tuned_restored, args.recheck)
    else:
        if args.out is None:
            cli.error("audit requires --out")
        receipt = audit(args.original, args.tuned_restored, args.recheck, args.accelerator)
        write_json(args.out, receipt)
        print(json.dumps(receipt["counts"]))

