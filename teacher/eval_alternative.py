"""Run and reproduce pinned alternative VLA first attempts on the frozen SO-101 pick gate."""
import argparse
import base64
from contextlib import nullcontext
import hashlib
import inspect
import json
from pathlib import Path
import re

import cv2
import numpy as np
from scipy.stats import binomtest

from alternative_seeds import verified_manifest
from prefix10_transfer_seeds import verified_transfer
import aux_scenes
from aux_scenes import _sample
from eval_auxiliary import registered
from so101_recovery.volo.episode_log import read_mcap
from so101_recovery.volo.learned_client import SEMANTICS, SERVER_CAMERAS, unit_profile_metadata
from so101_recovery.volo.pick_gate import GATE, digest
from so101_recovery.volo.teacher_off_eval import contract, evaluate_layout_set, read_result, write_json


BASE_REPO = "lerobot/smolvla_base"
BASE_REV = "5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6"
RUN_SCHEMA = "so101.alternative_first_attempt.v1"
BLIND = "alternative_blind32"
SPATIAL_DEV = "spatial_development"
PI05_DEV = "pi05_development"
PREFIX10_DEV = "smolvla_prefix10_development"
PREFIX10_TRANSFER = "smolvla_prefix10_transfer16"
STEP500_PIN = "sha256:89ecaad9f557095c77a04f783140cec979c7b05a185e0e0a85a83c8ed7e81f14"
NATIVE_MODEL_CONTRACT_SHA = "f4f35abe3e8af7d827b97cf651eacb80b4449fe7e9c8c8adbecfe13dd1c42c2f"
PI05_SOURCE_SHA = "f7933e0dee20706b49b4ba52cb4d23cd195a2f8e6e24fbb706a5ab17c636ed81"
PI05_NORMALIZATION_SHA = "50e41f07d5517552d9428e79f7dcf44549ac050731fcef35af3521cc9b0087e7"
PI05_SOURCE_INDICES = [16, 17, 18, 19, 24, 25, 26, 27, 32, 33, 34, 35, 40, 41, 42, 43]
PROFILES = ("development", "original_ten", BLIND, SPATIAL_DEV, PI05_DEV, PREFIX10_DEV, PREFIX10_TRANSFER)
SAMPLER_SHA = "1b31f91383cb55091cfcc43fa88c9bebc3abf7978c66ec262552ebb6c764d245"
ANALYSIS = "Paired successes, gains and losses across all 32 fixed layouts; per-arm exact binomial 95% intervals."
SELECTION_PROTOCOL = Path(__file__).resolve().parents[1] / "training/smolvla_experiment.json"
SELECTION_PROTOCOL_SHA = "0962638c26afb1dc09b77ac74c26e841f5f0194ac2c249de95f5d537ecffc05f"
MILESTONES = (500, 1500, 3000)


def sampler_sha():
    source = inspect.getsource(aux_scenes._sample).encode("utf8")
    if hashlib.sha256(source).hexdigest() != SAMPLER_SHA:
        raise ValueError("The pre-registered layout generator has changed")
    return SAMPLER_SHA


def artifact_pin(value):
    if not isinstance(value, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", value):
        raise ValueError("An immutable serving artifact sha256 is required")
    return value


def model_settings(policy, *, spatial=False, pi05=False):
    m = policy["model_contract"]
    profile = unit_profile_metadata()
    expected = {"action_hz": 30, "horizon": 50, "model_joints": profile["joint_names"],
                "model_camera_map": dict(zip(("overhead", "wrist"), SERVER_CAMERAS, strict=True)),
                "unit_profile": profile["unit_profile"], "unit_profile_sha256": profile["unit_profile_sha256"]}
    if pi05:
        expected.update(family="pi05", base_checkpoint="lerobot/pi05_base",
                        base_revision="22c30e5b34f9e7ab738b1b34fc2fc5ecfe2d28f0",
                        normalization_sha256=PI05_NORMALIZATION_SHA,
                        camera_slots=["overhead", "wrist", "masked"],
                        action_representation="absolute calibrated degrees and gripper percent; native QUANTILES")
        if (m.get("source_episode_indices") != PI05_SOURCE_INDICES or m.get("source_manifest_sha256") != PI05_SOURCE_SHA):
            raise ValueError("Pi0.5 requires a frozen source episode manifest for its quantile normalization")
    else:
        expected.update(family="smolvla", base_checkpoint=BASE_REPO, base_revision=BASE_REV,
                        pretrained_camera_slots={"overhead": "camera1", "wrist": "camera2"},
                        action_representation="absolute calibrated degrees and gripper percent; native MEAN_STD")
    if (any(m.get(k) != v for k, v in expected.items())
            or not re.fullmatch(r"[0-9a-f]{64}", m.get("normalization_sha256", ""))
            or any(policy.get(k) != v for k, v in profile.items())
            or policy.get("semantics") != SEMANTICS or policy.get("model_cameras") != list(SERVER_CAMERAS)
            or policy.get("action_hz") != m["action_hz"] or policy.get("horizon") != m["horizon"]):
        raise ValueError("Served model differs from the expected camera, joint, normalization or horizon contract")
    artifact_pin(policy["artifact_identity"])
    settings = {**contract(), "seeding": "seeded simulator geometry; policy session reset for each first attempt",
                "native_horizon": m["horizon"], "chunk_execution": "apply all 50 returned actions before re-observing",
                "model_contract": m}
    if spatial:
        from so101_recovery.volo.spatial_observation import STATE_NAMES, conditioning
        expected = conditioning()
        if m.get("spatial_conditioning") != expected or m.get("model_state_names") != list(STATE_NAMES):
            raise ValueError("The spatial development cohort requires the verified nine-input model contract")
        settings["spatial_transform_sha256"] = expected["transform_sha256"]
    elif "spatial_conditioning" in m or "model_state_names" in m:
        raise ValueError("The six-state experiment requires a six-state checkpoint")
    return settings


def registered_ranking():
    raw = json.loads(SELECTION_PROTOCOL.read_text(encoding="utf8"))
    if digest(raw) != SELECTION_PROTOCOL_SHA or raw["development_candidate_updates"] != list(MILESTONES):
        raise ValueError("Native selection registration has changed")
    return raw


def prefix10_protocol():
    cfg = contract()
    return {"schema": "so101.smolvla_prefix10_development.v1",
            "artifacts": {"base": registered_ranking()["base_served_artifact"], "tuned": STEP500_PIN},
            "optimizer_updates": 500, "execution_device": "cuda", "model_contract_sha256": NATIVE_MODEL_CONTRACT_SHA,
            "gate_sha256": cfg["gate_sha256"], "scorer_sha256": cfg["scorer_sha256"], "control_hz": 30,
            "native_horizon": 50, "execute_steps": 10, "layouts": list(range(7)), "treatment": "Re-observe and replan "
            "after ten unmodified predictions. Store all 50. Use the same two RGB inputs, physical gate and first-reopen stop.",
            "analysis": "Paired first-attempt counts, gained and lost layouts, height, hold and per-layout recording hashes. "
                        "These seven familiar development layouts are independent of the native model-ranking protocol. "
                        "A transfer claim requires a separately frozen cohort and the same execution mode for both policies."}


def transfer_release(base, tuned):
    paired = compare(base, tuned)
    if paired["cohort"] != PREFIX10_DEV or paired["trials"] != 7 or paired["tuned"] <= paired["base"]:
        raise ValueError("The seven matched prefix-10 development layouts have not met the positive release condition")
    evidence = []
    for row in paired["layouts"]:
        evidence.append({"layout_id": row["layout_id"], "initial_state_sha256": row["base"]["initial_state_sha256"],
                         **{arm: {k: row[arm][k] for k in ("success", "mcap_sha256")} for arm in ("base", "tuned")}})
    return {"schema": "so101.prefix10_transfer_release.v1", "prefix10_protocol": prefix10_protocol(),
            "split_sha256": digest(verified_transfer()), "development_comparison_sha256": digest(paired),
            "development_evidence": evidence}


def transfer_geometry(chosen):
    reg = verified_transfer()
    if (not isinstance(chosen, dict) or chosen.get("schema") != "so101.prefix10_transfer_release.v1"
            or chosen.get("prefix10_protocol") != prefix10_protocol() or chosen.get("split_sha256") != digest(reg)
            or not re.fullmatch(r"[0-9a-f]{64}", chosen.get("development_comparison_sha256", ""))):
        raise ValueError("Transfer requires a frozen release with the complete measured development comparison")
    rows = chosen["development_evidence"]
    if ([r["layout_id"] for r in rows] != list(range(7))
            or any(type(r[a]["success"]) is not bool for r in rows for a in ("base", "tuned"))
            or any(not re.fullmatch(r"[0-9a-f]{64}", r["initial_state_sha256"]) for r in rows)
            or any(not re.fullmatch(r"[0-9a-f]{64}", r[a]["mcap_sha256"]) for r in rows for a in ("base", "tuned"))
            or len({r[a]["mcap_sha256"] for r in rows for a in ("base", "tuned")}) != 14
            or sum(r["tuned"]["success"] for r in rows) <= sum(r["base"]["success"] for r in rows)):
        raise ValueError("Both transfer arms stay sealed until a positive paired development result")
    if sampler_sha() != reg["source_sampler_sha256"]:
        raise ValueError("Transfer scene generator changed")
    return [_sample(a["sampler_index"], a["seed"], a["layout_id"], PREFIX10_TRANSFER) for a in reg["assignments"]]


def winner(scores):
    if ([r["optimizer_updates"] for r in scores] != list(MILESTONES)
            or len({artifact_pin(r["artifact_identity"]) for r in scores}) != len(MILESTONES)
            or any(r["trials"] != 7 or type(r["successes"]) is not int or not 0 <= r["successes"] <= 7 for r in scores)):
        raise ValueError("Selection requires all three distinct registered checkpoints and seven development scores per checkpoint")
    return min(scores, key=lambda r: (-r["successes"], r["optimizer_updates"]))


def selection(base_run, milestone_runs):
    registered = registered_ranking()
    if set(milestone_runs) != set(MILESTONES):
        raise ValueError("Native selection requires all registered milestones")
    directories = [base_run, *(milestone_runs[step] for step in MILESTONES)]
    if any(not d.is_dir() for d in directories):
        raise ValueError("Freeze requires each run directory with all seven recorded MCAPs")
    manifests = [read_manifest(d) for d in directories]
    base = manifests[0]
    base_pin = base["policy"]["artifact_identity"]
    if (base_pin != registered["base_served_artifact"]
            or base["contract"]["model_contract"]["normalization_sha256"] != registered["normalization_sha256"]):
        raise ValueError("The base checkpoint or normalizer differs from registration")
    for r in manifests:
        if (r["cohort"] != "development" or r["contract"] != base["contract"]
                or r["policy"]["execution_device"] != registered["development_device"]
                or [x["id"] for x in r["layouts"]] != registered["development_layouts"]):
            raise ValueError("Selection requires identical camera, calibration, normalization and seven CPU development layouts")
    cards = [audit(d) for d in directories]
    for card in cards:
        if [x["initial_state_sha256"] for x in card["layouts"]] != [x["initial_state_sha256"] for x in cards[0]["layouts"]]:
            raise ValueError("Development initial physics differs across candidates")
    scores = []
    for step, r, card in zip(MILESTONES, manifests[1:], cards[1:], strict=True):
        if r["policy"].get("optimizer_updates") != step or r["policy"]["artifact_identity"] == base_pin:
            raise ValueError(f"Expected the verified checkpoint from optimizer update {step}")
        scores.append({"optimizer_updates": step, "artifact_identity": r["policy"]["artifact_identity"],
                       "run_sha256": card["run_sha256"], "successes": card["successes"], "trials": card["trials"]})
    picked = winner(scores)
    pins = {"base": base_pin, "tuned": picked["artifact_identity"]}
    return {"schema": "so101.alternative_selection.v1", "artifacts": pins, "contract": base["contract"],
            "split_sha256": digest(verified_manifest()), "layout_generator_sha256": sampler_sha(),
            "gate_sha256": base["contract"]["gate_sha256"], "blind_execution_device": "cuda", "analysis": ANALYSIS,
            "selection_protocol_sha256": SELECTION_PROTOCOL_SHA, "development_scores": scores,
            "selected_optimizer_updates": picked["optimizer_updates"], "base_development_run_sha256": cards[0]["run_sha256"]}


def layouts_for(cohort, chosen, policy, settings):
    if cohort in (PREFIX10_DEV, PREFIX10_TRANSFER):
        frozen = chosen.get("prefix10_protocol") if cohort == PREFIX10_TRANSFER and isinstance(chosen, dict) else chosen
        if frozen != prefix10_protocol() or policy["artifact_identity"] not in frozen["artifacts"].values():
            raise ValueError("Prefix-10 requires the frozen base/500 pair")
        if (policy.get("execution_device") != frozen["execution_device"]
                or digest(settings["model_contract"]) != frozen["model_contract_sha256"]
                or (policy["artifact_identity"] == STEP500_PIN and policy.get("optimizer_updates") != 500)):
            raise ValueError("Prefix-10 requires matching CUDA deployment, native model contract and update provenance")
        if cohort == PREFIX10_TRANSFER:
            return transfer_geometry(chosen)
        return [row for row in GATE["layouts"] if row["id"] in chosen["layouts"]]
    if cohort == BLIND:
        seeds = verified_manifest()
        if (not isinstance(chosen, dict) or chosen.get("schema") != "so101.alternative_selection.v1"
                or chosen.get("contract") != settings or chosen.get("split_sha256") != digest(seeds)
                or chosen.get("layout_generator_sha256") != sampler_sha()
                or chosen.get("gate_sha256") != settings["gate_sha256"] or chosen.get("analysis") != ANALYSIS):
            raise ValueError("Freeze the matched artifacts, mappings and split before constructing blind scenes")
        pins = chosen["artifacts"]
        registered = registered_ranking()
        picked = winner(chosen["development_scores"])
        if (chosen.get("selection_protocol_sha256") != SELECTION_PROTOCOL_SHA or pins.get("base") != registered["base_served_artifact"]
                or pins.get("tuned") != picked["artifact_identity"] or chosen.get("selected_optimizer_updates") != picked["optimizer_updates"]):
            raise ValueError("Frozen pair differs from registered native development ranking")
        if (set(pins) != {"base", "tuned"} or len({artifact_pin(v) for v in pins.values()}) != 2
                or policy["artifact_identity"] not in pins.values()):
            raise ValueError("Served checkpoint is outside the selected pair")
        if chosen.get("blind_execution_device") != "cuda" or policy.get("execution_device") != "cuda":
            raise ValueError("Both blind arms require the matched CUDA execution backend")
        return [_sample(i, seed, seeds["first_layout_id"] + i, BLIND) for i, seed in enumerate(seeds["evaluation"])]
    if chosen is not None or cohort not in PROFILES:
        raise ValueError("Unrecognized cohort or misplaced blind selection")
    return [layout for layout in GATE["layouts"] if cohort == "original_ten" or layout["split"] == "development"]


def manifest(policy, cohort, chosen=None):
    settings = model_settings(policy, spatial=cohort == SPATIAL_DEV, pi05=cohort == PI05_DEV)
    if cohort in (PREFIX10_DEV, PREFIX10_TRANSFER):
        settings.update(execute_steps=10, chunk_execution="apply first 10 returned actions before re-observing")
    if policy.get("execution_device") not in {"cpu", "cuda"}:
        raise ValueError("Model receipt must declare the execution device")
    layouts = layouts_for(cohort, chosen, policy, settings)
    return {"schema": RUN_SCHEMA, "gate": GATE, "contract": settings, "cohort": cohort,
            "selection": chosen, "layout_set_sha256": digest(layouts), "layouts": layouts, "policy": policy}


def read_manifest(path):
    r = json.loads((path / "run.json" if path.is_dir() else path).read_text(encoding="utf8"))
    if r.get("schema") != RUN_SCHEMA or r != manifest(r["policy"], r["cohort"], r["selection"]):
        raise ValueError("Recorded run differs from the installed gate, simulator, mapping or frozen layouts")
    return r


def registered_ids(r):
    if r["cohort"] in (BLIND, PREFIX10_TRANSFER):
        return registered(r["layouts"])
    return nullcontext([l["id"] for l in r["layouts"]])


def reference_shape(r):
    return {k: v for k, v in r.items() if k != "policy"}


def initial_views(episode):
    views = {}
    for topic, _, row in read_mcap(episode, ["/camera/overhead", "/camera/wrist"]):
        data = np.frombuffer(base64.b64decode(row["data"], validate=True), np.uint8)
        frame = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if frame is None or frame.shape != (480, 640, 3):
            raise ValueError("Invalid initial camera image")
        views.setdefault(topic, hashlib.sha256(frame[..., ::-1].tobytes()).hexdigest())
        if len(views) == 2:
            return views
    raise ValueError("Missing first pair of camera observations")


def verify_reproduction(source_dir, output, reference):
    rerun = read_manifest(output)
    checked = []
    with registered_ids(rerun) as ids:
        for id_ in ids:
            src = source_dir / f"layout-{id_}"
            if not src.exists():
                continue  # A copied run.json alone specifies geometry, control and checkpoint.
            dst = output / src.name
            original, new = (read_result(d, id_, digest(r)) for d, r in (
                (source_dir, reference), (output, rerun)))
            a, b = (initial_views(folder / "episode.mcap") for folder in (src, dst))
            if original["initial_state_sha256"] != new["initial_state_sha256"] or a != b:
                raise ValueError(f"Initial physics or actual RGB inputs differ on layout {id_}")
            checked.append({"layout_id": id_, "initial_state_sha256": new["initial_state_sha256"], "first_rgb_sha256": b})
    return {"reference_run_sha256": digest(reference), "new_run_sha256": digest(rerun),
            "reference_layouts_available_and_checked": checked}


def run(output, policy, cohort, chosen=None, reference=None):
    r = manifest(policy.metadata, cohort, chosen)
    if reference is not None and (reference_shape(reference) != reference_shape(r)
                                  or any(reference["policy"][k] != policy.metadata[k] for k in ("artifact_identity", "execution_device"))):
        raise ValueError("Reproduction differs from the reference run")
    with registered_ids(r) as ids:
        rows = evaluate_layout_set(output, ids, policy, r, execute_steps=r["contract"].get("execute_steps", r["contract"]["native_horizon"]))
    return {"successes": sum(row["success"] for row in rows), "trials": len(rows)}


def compare(before, after):
    directories = (before, after)
    left, right = (read_manifest(d) for d in directories)
    pins = [r["policy"]["artifact_identity"] for r in (left, right)]
    if (pins[0] == pins[1] or reference_shape(left) != reference_shape(right)
            or left["policy"]["execution_device"] != right["policy"]["execution_device"]):
        raise ValueError("Comparison requires distinct artifacts on identical scenes and model contracts")
    if left["cohort"] in (BLIND, PREFIX10_DEV) and pins != [left["selection"]["artifacts"][k] for k in ("base", "tuned")]:
        raise ValueError("Expected selected base and tuned runs in that order")
    if left["cohort"] == PREFIX10_TRANSFER and pins != [prefix10_protocol()["artifacts"][k] for k in ("base", "tuned")]:
        raise ValueError("Expected preregistered prefix-10 base then tuned")
    trials = []
    with registered_ids(left) as ids:
        for id_ in ids:
            a, b = (read_result(d, id_, digest(r)) for d, r in zip(directories, (left, right), strict=True))
            if a["initial_state_sha256"] != b["initial_state_sha256"]:
                raise ValueError(f"Different initial physics on layout {id_}")
            trials.append({"layout_id": id_, "base": a, "tuned": b})
    counts = {name: sum(row[name]["success"] for row in trials) for name in ("base", "tuned")}
    intervals = {}
    for name, successes in counts.items():
        ci = binomtest(successes, len(trials)).proportion_ci(confidence_level=.95, method="exact")
        intervals[name] = [ci.low, ci.high]
    return {"cohort": left["cohort"], "contract_sha256": digest(left["contract"]), "artifacts": pins,
            "execution_device": left["policy"]["execution_device"],
            "trials": len(trials), **counts, "binomial_95pct": intervals,
            "interval_assumption": "Intervals assume independent draws with a common success probability. "
                                   "Empirical paired counts apply to the fixed layouts tested.",
            "gained": sum(row["tuned"]["success"] and not row["base"]["success"] for row in trials),
            "lost": sum(row["base"]["success"] and not row["tuned"]["success"] for row in trials), "layouts": trials}


def audit(directory):
    r = read_manifest(directory)
    with registered_ids(r) as ids:
        rows = [read_result(directory, id_, digest(r)) for id_ in ids]
    fields = ("layout_id", "seed", "initial_state_sha256", "success", "reason", "max_lift_m",
              "longest_hold_s", "model_queries", "control_ticks", "teacher_actions", "mcap_sha256")
    return {"schema": "so101.alternative_run_receipt.v1", "cohort": r["cohort"], "run_sha256": digest(r),
            "artifact_identity": r["policy"]["artifact_identity"], "model_contract": r["contract"]["model_contract"],
            **{k: r["policy"][k] for k in ("optimizer_updates",) if k in r["policy"]},
            "execution_device": r["policy"]["execution_device"],
            "gate_sha256": r["contract"]["gate_sha256"], "scorer_sha256": r["contract"]["scorer_sha256"],
            "layout_set_sha256": r["layout_set_sha256"], "selection": r["selection"],
            "successes": sum(row["success"] for row in rows), "trials": len(rows),
            "model_queries": sum(row["model_queries"] for row in rows), "control_ticks": sum(row["control_ticks"] for row in rows),
            "teacher_actions": sum(row["teacher_actions"] for row in rows),
            "layouts": [{k: row[k] for k in fields} for row in rows]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    ops = p.add_subparsers(dest="operation", required=True)
    run_p = ops.add_parser("run")
    run_p.add_argument("--artifact", required=True, type=artifact_pin)
    run_p.add_argument("--cohort", required=True, choices=PROFILES)
    run_p.add_argument("--selection", type=Path)
    freeze = ops.add_parser("freeze")
    freeze_prefix = ops.add_parser("freeze-prefix")
    release = ops.add_parser("release-prefix-transfer")
    release.add_argument("base", type=Path)
    release.add_argument("tuned", type=Path)
    freeze.add_argument("--base-run", required=True, type=Path)
    for step in MILESTONES:
        freeze.add_argument(f"--updates-{step}", required=True, type=Path)
    replay = ops.add_parser("reproduce")
    replay.add_argument("--from-run", required=True, type=Path)
    verify = ops.add_parser("audit")
    verify.add_argument("directory", type=Path)
    paired = ops.add_parser("compare")
    paired.add_argument("base", type=Path)
    paired.add_argument("tuned", type=Path)
    for op in (run_p, freeze, freeze_prefix, release, replay, paired, verify):
        op.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    if args.operation in ("freeze", "freeze-prefix", "release-prefix-transfer"):
        if args.operation == "release-prefix-transfer":
            chosen = transfer_release(args.base, args.tuned)
        elif args.operation == "freeze-prefix":
            chosen = prefix10_protocol()
        else:
            chosen = selection(args.base_run, {s: getattr(args, f"updates_{s}") for s in MILESTONES})
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf8", newline="\n") as stream:
            stream.write(json.dumps(chosen, indent=2) + "\n")
        return
    if args.operation in ("compare", "audit"):
        result = audit(args.directory) if args.operation == "audit" else compare(args.base, args.tuned)
        write_json(args.out, result)
        print(json.dumps({k: v for k, v in result.items() if k != "layouts"}, indent=2))
        return
    reference = None
    if args.operation == "reproduce":
        if args.out.exists():
            raise ValueError("Choose a fresh directory for the reproduction")
        reference = read_manifest(args.from_run)
        pin, cohort, chosen = reference["policy"]["artifact_identity"], reference["cohort"], reference["selection"]
    else:
        pin, cohort = args.artifact, args.cohort
        chosen = json.loads(args.selection.read_text(encoding="utf8")) if args.selection else None
    if cohort == PI05_DEV:
        from so101_recovery.volo.pi05_client import Pi05PolicyClient
        model = Pi05PolicyClient(expected_artifact=pin)
    else:
        from so101_recovery.volo.smolvla_client import SmolVLAPolicyClient
        model = SmolVLAPolicyClient(expected_artifact=pin)
    try:
        if model.metadata["artifact_identity"] != pin:
            raise ValueError("Unexpected serving artifact")
        result = run(args.out, model, cohort, chosen, reference)
    finally:
        model.close()
    if reference is not None:
        source_dir = args.from_run if args.from_run.is_dir() else args.from_run.parent
        write_json(args.out / "reproduction.json", verify_reproduction(source_dir, args.out, reference))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
