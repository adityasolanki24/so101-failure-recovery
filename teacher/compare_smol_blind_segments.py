"""Audit interrupted native blind or spatial development runs and resume unpublished layouts."""
import argparse
import json
from pathlib import Path

from scipy.stats import binomtest

from eval_alternative import (
    BLIND, SPATIAL_DEV, digest, evaluate_layout_set, initial_views, manifest, read_manifest,
    read_result, reference_shape, registered_ids, write_json,
)
from so101_recovery.volo.smolvla_client import SmolVLAPolicyClient


def completed_prefix(ids, segments):
    placed = {}
    for directory, settings in segments:
        for episode in sorted(directory.glob("layout-*")):
            number = int(episode.name.removeprefix("layout-"))
            if number not in ids or number in placed:
                raise ValueError(f"Unexpected or duplicate committed layout {number} in {directory}")
            if not episode.is_dir():
                raise ValueError(f"Invalid committed episode {episode}")
            placed[number] = (directory, settings)
    if sorted(placed) != list(ids[:len(placed)]):
        raise ValueError("Finalized episodes must be the contiguous preregistered prefix")
    return placed


def check_segments(directories):
    if not directories:
        raise ValueError("At least one selected-policy segment is required")
    segments = [(directory, read_manifest(directory)) for directory in directories]
    first = segments[0][1]
    if first["cohort"] not in (BLIND, SPATIAL_DEV):
        raise ValueError("Expected native blind or spatial development evidence")
    if first["cohort"] == BLIND and first["policy"]["artifact_identity"] != first["selection"]["artifacts"]["tuned"]:
        raise ValueError("Expected the frozen tuned native SmolVLA blind arm")
    for _, run in segments:
        if (reference_shape(first) != reference_shape(run)
                or run["policy"]["artifact_identity"] != first["policy"]["artifact_identity"]
                or run["policy"]["execution_device"] != first["policy"]["execution_device"]):
            raise ValueError("Segments must share the checkpoint, contract, scenes and execution backend")
    return segments


def resume(directories, output):
    if output in directories:
        raise ValueError("A replacement worker must have its own output directory and truthful serving receipt")
    segments = check_segments(directories)
    reference = segments[0][1]
    pin = reference["policy"]["artifact_identity"]
    client = SmolVLAPolicyClient(expected_artifact=pin)
    try:
        current = manifest(client.metadata, reference["cohort"], reference["selection"])
        if (reference_shape(current) != reference_shape(reference) or client.metadata["artifact_identity"] != pin
                or client.metadata["execution_device"] != reference["policy"]["execution_device"]):
            raise ValueError("Replacement worker differs from the frozen evaluation")
        with registered_ids(current) as ids:
            prior = completed_prefix(ids, segments)
            for number, (directory, settings) in prior.items():
                read_result(directory, number, digest(settings))
            if output.exists():
                recorded = read_manifest(output)
                if recorded != current:
                    raise ValueError("Existing continuation belongs to another serving instance")
                completed_prefix(ids, [*segments, (output, recorded)])
            evaluate_layout_set(output, ids[len(prior):], client, current, execute_steps=current["contract"]["native_horizon"])
    finally:
        client.close()


def compare_segments(original, directories):
    segments = check_segments(directories)
    first = segments[0][1]
    base = read_manifest(original)
    pins = {"base": base["policy"]["artifact_identity"], "tuned": first["policy"]["artifact_identity"]}
    if (reference_shape(base) != reference_shape(first) or pins["base"] == pins["tuned"]
            or first["policy"]["execution_device"] != base["policy"]["execution_device"]
            or (first["cohort"] == BLIND and pins != first["selection"]["artifacts"])):
        raise ValueError("Base run must match the frozen comparison")
    selected_rows = []
    fields = ("success", "reason", "max_lift_m", "longest_hold_s", "model_queries", "control_ticks", "teacher_actions", "mcap_sha256")
    with registered_ids(base) as ids:
        placed = completed_prefix(ids, segments)
        base_rows = {number: read_result(original, number, digest(base)) for number in ids}
        for number in ids[:len(placed)]:
            directory, settings = placed[number]
            left, right = base_rows[number], read_result(directory, number, digest(settings))
            for check in ("initial_state_sha256", "seed", "native_horizon"):
                if left[check] != right[check]:
                    raise ValueError(f"Mismatched {check} on {number}")
            views = initial_views(original / f"layout-{number}" / "episode.mcap")
            if views != initial_views(directory / f"layout-{number}" / "episode.mcap"):
                raise ValueError(f"Different initial model camera images on {number}")
            selected_rows.append({"layout_id": number, "seed": left["seed"], "initial_state_sha256": left["initial_state_sha256"],
                                  "initial_rgb_sha256": views, "selected_run_sha256": digest(settings),
                                  "base": {key: left[key] for key in fields}, "tuned": {key: right[key] for key in fields}})
    result = {"schema": "so101.smolvla_segmented_comparison.v1", "cohort": first["cohort"], "complete": len(selected_rows) == len(ids),
            "planned_layouts": len(ids), "paired_completed": len(selected_rows), "pending": list(ids[len(selected_rows):]),
            "base_all": {"trials": len(ids), "successes": sum(r["success"] for r in base_rows.values())},
            "matched": {arm: sum(r[arm]["success"] for r in selected_rows) for arm in ("base", "tuned")},
            "selection_sha256": digest(base["selection"]) if base["selection"] else None, "artifacts": pins,
            "base_run_sha256": digest(base), "selected_segments": [
                {"run_sha256": digest(run), "instance": run["policy"].get("instance"), "execution_device": run["policy"]["execution_device"]}
                for _, run in segments], "layouts": selected_rows}
    if result["complete"]:
        result["gained"] = sum(row["tuned"]["success"] and not row["base"]["success"] for row in selected_rows)
        result["lost"] = sum(row["base"]["success"] and not row["tuned"]["success"] for row in selected_rows)
        intervals = {}
        for arm, count in result["matched"].items():
            ci = binomtest(count, len(selected_rows)).proportion_ci(confidence_level=.95, method="exact")
            intervals[arm] = [ci.low, ci.high]
        result["binomial_95pct"] = intervals
        result["interval_assumption"] = "Intervals assume independent starts with a common success probability. The paired counts apply to these fixed layouts."
    return result


def classify_interruptions(result, ledger):
    if (result["cohort"] != BLIND or ledger.get("schema") != "so101.smolvla_blind_interruptions.v1"
            or ledger["original_policy"] != result["artifacts"]["base"] or ledger["selected_policy"] != result["artifacts"]["tuned"]):
        raise ValueError("Interruption log must reference both exact native blind checkpoints")
    interrupted = {event["next_layout"] for event in ledger["events"]}
    rows = result["layouts"]
    if not interrupted <= {row["layout_id"] for row in rows} | set(result["pending"]):
        raise ValueError("Interruption log references an unregistered layout")
    result["interruption_log_sha256"] = digest(ledger)
    for label, subset in (("uninterrupted_first_attempts", [row for row in rows if row["layout_id"] not in interrupted]),
                          ("finalized_after_restart", [row for row in rows if row["layout_id"] in interrupted])):
        result[label] = {"layout_ids": [r["layout_id"] for r in subset], "trials": len(subset),
                         **{arm: sum(r[arm]["success"] for r in subset) for arm in ("base", "tuned")}}
    known = result["uninterrupted_first_attempts"]
    result["tuned_first_attempt_success_bounds"] = [known["tuned"], known["tuned"] + result["planned_layouts"] - known["trials"]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="operation", required=True)
    audit = commands.add_parser("audit")
    audit.add_argument("--original", type=Path, required=True)
    audit.add_argument("--interruptions", type=Path, help="Confirmed interrupted-trial ledger for the native blind cohort")
    continuation = commands.add_parser("resume")
    for cmd in (audit, continuation):
        cmd.add_argument("--selected", type=Path, nargs="+", required=True)
        cmd.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.operation == "resume":
        resume(args.selected, args.out)
    else:
        result = compare_segments(args.original, args.selected)
        if args.interruptions:
            classify_interruptions(result, json.loads(args.interruptions.read_text(encoding="utf8")))
        write_json(args.out, result)
        print(json.dumps({k: result[k] for k in ("complete", "planned_layouts", "paired_completed", "base_all", "matched")}))

