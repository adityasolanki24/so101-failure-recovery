"""Build an untrained, relative-action GR00T warm start; verify the actual LeRobot pack/decode pair on CPU."""

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HORIZON = 40
PROFILE = "333db79e605f72b7a5003a36970d5e8422c08315abae6ef5d51253fc96b9bee8"
RECEIPT = "relative_warm_start.json"
REPRESENTATION = "groot-n17-arm-relative-gripper-absolute-v1"
JOINTS = [
    "shoulder_pan.pos",
    "shoulder_lift.pos",
    "elbow_flex.pos",
    "wrist_flex.pos",
    "wrist_roll.pos",
    "gripper.pos",
]
PRIMARY_SPLIT = "19179da97aa1418ed4d6c7565657228458f07bfaaa2c6c80d25b66d97b58ddf2"
SPLITS = {
    PRIMARY_SPLIT: ("aux_split.json", ["train"]),
    "116720178dd45995d5df90bf1fadfce6ffa023e662be1dc88d5cfad93b851470": (
        "aux_expansion_split.json",
        ["second_draw", "third_draw"],
    ),
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def stats(values):
    return {
        "min": values.min(0),
        "max": values.max(0),
        "mean": values.mean(0),
        "std": values.std(0),
        "q01": np.quantile(values, 0.01, axis=0).astype(np.float32),
        "q99": np.quantile(values, 0.99, axis=0).astype(np.float32),
    }


def verify_training_episodes(root, manifest):
    auxiliary = {}
    cohorts = [*manifest.get("earlier_auxiliary_cohorts", []), manifest.get("auxiliary_experts", {})]
    declared = {cohort["split_sha256"] for cohort in cohorts if "split_sha256" in cohort}
    for item in manifest["sources"]:
        if item.get("source_kind") != "auxiliary_synthetic_expert_first_attempt":
            if item["layout_id"] not in range(7):
                raise ValueError("Found a main-gate scene outside development layouts")
            continue
        # The primary 48-episode release records its split hash at cohort level.
        # Appended expansion episodes also pin the split in each source row.
        sha = item.get("split_sha256", PRIMARY_SPLIT)
        if sha not in declared or sha not in SPLITS or item["split"] != "auxiliary_training":
            raise ValueError("Unknown auxiliary training cohort")
        if sha not in auxiliary:
            name, keys = SPLITS[sha]
            contents = (root / "meta" / name).read_text(encoding="utf8")
            if hashlib.sha256(contents.encode()).hexdigest() != sha:
                raise ValueError("Changed auxiliary seed split")
            spec = json.loads(contents)
            auxiliary[sha] = {seed for key in keys for seed in spec[key]}
        if item["seed"] not in auxiliary[sha]:
            raise ValueError("Auxiliary scene is outside the training split")


def load_windows(root, train_layout=None):
    import pyarrow.parquet as pq

    source_path = root / "meta/teaching_sources.json"
    source = json.loads(source_path.read_text())
    info = json.loads((root / "meta/info.json").read_text())
    if source["unit_profile_sha256"] != PROFILE or info["fps"] != 30:
        raise ValueError("Expected calibrated 30 Hz SO101 data")
    if source["schema"] != "so101.groot_training_sources.v2" or not source["sources"]:
        raise ValueError("Expected verified SO101 demonstration sources")
    if source["joint_names"] != JOINTS or any(
        info["features"][key]["names"] != JOINTS for key in ("action", "observation.state")
    ):
        raise ValueError("Training state/action channels differ from the calibrated joint order")
    verify_training_episodes(root, source)
    col = ["episode_index", "frame_index", "observation.state", "action"]
    table = pq.read_table(sorted((root / "data").rglob("*.parquet")), columns=col)
    episodes = table.column("episode_index").to_numpy()
    frames = table.column("frame_index").to_numpy()
    state = np.asarray(table.column("observation.state").to_pylist(), np.float32)
    actions = np.asarray(table.column("action").to_pylist(), np.float32)
    if (
        state.shape != actions.shape
        or state.shape != (len(frames), 6)
        or not np.isfinite(state).all()
        or not np.isfinite(actions).all()
    ):
        raise ValueError("Non-finite dataset")
    seeds = []
    chunks = []
    indices = []
    selected = []
    if set(np.unique(episodes)) != set(range(len(source["sources"]))):
        raise ValueError("Dataset episodes do not match manifest")
    for episode, item in enumerate(source["sources"]):
        if item["episode_index"] != episode:
            raise ValueError("Manifest episode index differs from LeRobot episode order")
        if train_layout is not None and item["layout_id"] != train_layout:
            continue
        ids = np.flatnonzero(episodes == episode)
        ids = ids[np.argsort(frames[ids])]
        if (
            len(ids) != item["frames"]
            or len(ids) < HORIZON
            or not np.array_equal(frames[ids], np.arange(len(ids)))
        ):
            raise ValueError(f"Incomplete or short episode {episode}")
        seeds.append(state[ids][: len(ids) - HORIZON + 1])
        chunks.append(
            np.lib.stride_tricks.sliding_window_view(actions[ids], HORIZON, axis=0).swapaxes(1, 2)
        )
        indices.append(ids)
        selected.append(episode)
    if not indices:
        raise ValueError("No approved training frames selected")
    ids = np.concatenate(indices)
    state, actions = state[ids], actions[ids]
    anchors = np.concatenate(seeds)
    absolute = np.concatenate(chunks)
    relative = absolute.copy()
    relative[:, :, :5] -= anchors[:, None, :5]
    metadata = SimpleNamespace(
        features=info["features"], stats={"action": stats(actions), "observation.state": stats(state)}
    )
    numeric = hashlib.sha256()
    for array in (
        episodes[ids].astype("<i8"),
        frames[ids].astype("<i8"),
        state.astype("<f4"),
        actions.astype("<f4"),
    ):
        numeric.update(array.tobytes(order="C"))
    provenance = {
        "source_manifest_sha256": digest(source_path),
        "numeric_training_data_sha256": numeric.hexdigest(),
        "episode_indices": selected,
        "frames": len(ids),
        "train_layout_filter": train_layout,
    }
    return metadata, anchors, absolute, relative, provenance


def processor_hashes(root):
    return {
        p.relative_to(root).as_posix(): digest(p)
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.name not in {RECEIPT, "model.safetensors"}
    }


def prepare(parent_run, root, destination, train_layout=None):
    from lerobot import __version__
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.groot.processor_groot import (
        _build_n1_7_relative_action_processor_assets,
    )
    from prepare_groot_base import WEIGHTS_SHA256

    if __version__ != "0.7.0" or destination.exists():
        raise ValueError("Requires LeRobot 0.7.0 and a new output directory")
    source = (parent_run / "checkpoints/last/pretrained_model").resolve()
    trained = json.loads((parent_run / "training_receipt.json").read_text())
    served = json.loads((parent_run / "serving_ready.json").read_text())
    if (
        trained.get("original_weights_sha256", trained["parent_weights_sha256"]) != WEIGHTS_SHA256
        or trained["candidate_weights_sha256"] != served["weights_sha256"]
        or digest(source / "model.safetensors") != served["weights_sha256"]
        or digest(source / "config.json") != served["config_sha256"]
        or digest(source / "policy_preprocessor.json") != served["processor_sha256"]
    ):
        raise ValueError("Parent artifacts do not match their training and serving receipts")
    meta, anchors, absolute, relative, provenance = load_windows(root, train_layout)
    cfg = PreTrainedConfig.from_pretrained(source)
    if cfg.type != "groot" or cfg.chunk_size != HORIZON or cfg.use_relative_actions:
        raise ValueError("Expected a 40-step absolute-action GR00T starting checkpoint")
    cfg.use_relative_actions = True
    cfg.relative_exclude_joints = ["gripper"]
    norms = stats(relative)
    assets = _build_n1_7_relative_action_processor_assets(
        cfg, {"action": norms, "observation.state": meta.stats["observation.state"]}, meta
    )
    if assets is None:
        raise RuntimeError("Native relative action asset construction failed")
    raw = assets.raw_stats
    if np.shape(raw["relative_action"]["single_arm"]["min"]) != (40, 5):
        raise ValueError("Expected 40 independent arm normalization rows")
    pre = json.loads((source / "policy_preprocessor.json").read_text())
    post = json.loads((source / "policy_postprocessor.json").read_text())
    pack = next(x for x in pre["steps"] if x["registry_name"] == "groot_n1_7_pack_inputs_v1")
    pack["config"].update(raw_stats=raw, modality_config=assets.modality_config, use_percentiles=False)
    if post["steps"][0]["registry_name"] != "groot_action_unpack_unnormalize_v2":
        raise ValueError("Unexpected parent decoder")
    post["steps"][0] = {
        "registry_name": "groot_n1_7_action_decode_v1",
        "config": {
            "env_action_dim": 6,
            "raw_stats": raw,
            "modality_config": assets.modality_config,
            "use_percentiles": False,
            "use_relative_action": True,
            "action_decode_transform": None,
        },
    }
    config = json.loads((source / "config.json").read_text())
    config.update(use_relative_actions=True, relative_exclude_joints=["gripper"])
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        out = Path(tmp) / "warm-start"
        out.mkdir()
        shutil.copyfile(source / "model.safetensors", out / "model.safetensors")
        if digest(out / "model.safetensors") != served["weights_sha256"]:
            raise OSError("Incomplete weight copy")
        shutil.copytree(source / "vlm_processor", out / "vlm_processor")
        for step in pre["steps"]:
            if "state_file" in step:
                shutil.copyfile(source / step["state_file"], out / step["state_file"])
        write_json(out / "config.json", config)
        write_json(out / "policy_preprocessor.json", pre)
        write_json(out / "policy_postprocessor.json", post)
        unit_check = verify(out, anchors, absolute, relative, norms, meta.stats["action"])
        absolute_check = verify_absolute(source, anchors, absolute)
        report = {
            "schema": "so101.relative_warm_start.v1",
            "lerobot": __version__,
            "action_representation": REPRESENTATION,
            **provenance,
            "complete_windows": len(anchors),
            "horizon": 40,
            "unit_profile_sha256": PROFILE,
            "state_representation": "original absolute state normalization",
            "arm": "current-state-relative, per-horizon training min/max",
            "gripper": "absolute, training min/max",
            "parent_training_receipt_sha256": digest(parent_run / "training_receipt.json"),
            "parent_serving_receipt_sha256": digest(parent_run / "serving_ready.json"),
            "parent_weights_sha256": served["weights_sha256"],
            "processor_assets_sha256": processor_hashes(out),
            "relative_weights_trained": False,
            **unit_check,
            **absolute_check,
        }
        write_json(out / RECEIPT, report)
        out.rename(destination)
    return report


def verify_absolute(source, anchors, absolute):
    """Run every absolute label through the parent checkpoint's loaded pipeline steps."""
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.lerobot_types import TransitionKey as T
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.groot.processor_groot import GrootN17PackInputsStep

    config = PreTrainedConfig.from_pretrained(source)
    pre, post = make_pre_post_processors(
        config, pretrained_path=str(source), preprocessor_overrides={"device_processor": {"device": "cpu"}}
    )
    (pack,) = [step for step in pre.steps if isinstance(step, GrootN17PackInputsStep)]
    max_error = 0.0
    with torch.no_grad():
        for index in range(0, len(anchors), 32):
            q = torch.from_numpy(anchors[index : index + 32].copy())
            a = torch.from_numpy(absolute[index : index + 32].copy())
            inputs = pack({T.OBSERVATION: {"observation.state": q}, T.ACTION: a, T.COMPLEMENTARY_DATA: {}})
            decoded = post(inputs[T.ACTION][:, :, :6])
            max_error = max(max_error, float((decoded - a).abs().max()))
    # The absolute parent may clip out-of-range labels in a different corpus. Report
    # that separately; the fitted relative pack and decoder must reconstruct every label.
    return {"max_abs_parent_absolute_roundtrip_native_units": max_error}


def validate_warm_start(model, dataset, parent, train_layout):
    report = json.loads((model / RECEIPT).read_text())
    _, _, _, _, selected = load_windows(dataset, train_layout)
    if (
        report["schema"] != "so101.relative_warm_start.v1"
        or report["action_representation"] != REPRESENTATION
        or report["unit_profile_sha256"] != PROFILE
        or report["relative_weights_trained"]
        or any(report[k] != v for k, v in selected.items())
        or report["parent_training_receipt_sha256"] != digest(parent / "training_receipt.json")
        or report["parent_serving_receipt_sha256"] != digest(parent / "serving_ready.json")
        or report["processor_assets_sha256"] != processor_hashes(model)
        or report["parent_weights_sha256"]
        != json.loads((parent / "training_receipt.json").read_text())["candidate_weights_sha256"]
    ):
        raise ValueError(
            "Relative processor evidence differs from the starting checkpoint or selected training frames"
        )
    return {
        "action_representation": REPRESENTATION,
        "relative_warm_start_receipt_sha256": digest(model / RECEIPT),
    }


def verify(out, anchors, absolute, relative, norms, abs_stats):
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.lerobot_types import TransitionKey as T
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.groot.processor_groot import (
        GrootN17ActionDecodeStep,
        GrootN17PackInputsStep,
    )

    config = PreTrainedConfig.from_pretrained(out)
    # lerobot_train applies these generic overrides when fine-tuning a serialized
    # policy. GR00T 0.7 discards the generic relative/normalizer keys and restores
    # its own serialized packer. A serving worker loads a separate processor pair.
    train_pre, _ = make_pre_post_processors(
        config,
        pretrained_path=str(out),
        dataset_stats={"action": abs_stats},
        preprocessor_overrides={
            "device_processor": {"device": "cpu"},
            "rename_observations_processor": {"rename_map": {}},
            "normalizer_processor": {"stats": {"action": abs_stats}},
            "relative_actions_processor": {"enabled": True, "exclude_joints": ["gripper"]},
        },
        postprocessor_overrides={
            "unnormalizer_processor": {"stats": {"action": abs_stats}},
            "absolute_actions_processor": {"enabled": True},
        },
    )
    pre, post = make_pre_post_processors(
        config,
        pretrained_path=str(out),
        preprocessor_overrides={
            "device_processor": {"device": "cpu"},
            "rename_observations_processor": {"rename_map": {}},
        },
    )
    train_pack = next(x for x in train_pre.steps if isinstance(x, GrootN17PackInputsStep))
    pack = next(x for x in pre.steps if isinstance(x, GrootN17PackInputsStep))
    decode = next(x for x in post.steps if isinstance(x, GrootN17ActionDecodeStep))
    if decode.pack_step is not pack:
        raise ValueError("Deserialized decoder missing its observation reference")
    lo = norms["min"].copy()
    hi = norms["max"].copy()
    lo[:, 5] = abs_stats["min"][5]
    hi[:, 5] = abs_stats["max"][5]
    delta = hi - lo
    expected = np.where(delta != 0, 2 * (relative - lo) / np.where(delta != 0, delta, 1) - 1, 0)
    max_raw = max_encoded = 0.0
    with torch.no_grad():
        for j in range(0, len(anchors), 32):
            a = torch.from_numpy(absolute[j : j + 32].copy())
            q = torch.from_numpy(anchors[j : j + 32].copy())
            train = train_pack(
                {T.OBSERVATION: {"observation.state": q}, T.ACTION: a, T.COMPLEMENTARY_DATA: {}}
            )
            mask = train[T.COMPLEMENTARY_DATA]["action_mask"].bool()
            if not mask[:, :, :6].all() or mask[:, :, 6:].any():
                raise ValueError("Invalid GR00T action mask")
            enc = train[T.ACTION][:, :, :6]
            max_encoded = max(max_encoded, float(np.max(np.abs(enc.numpy() - expected[j : j + len(q)]))))
            # Recreate serving: capture the raw observation without labels, then decode a
            # single whole chunk. The sampler never sees the training target or mask here.
            pack({T.OBSERVATION: {"observation.state": q}, T.COMPLEMENTARY_DATA: {}})
            dec = decode({T.ACTION: enc})[T.ACTION]
            max_raw = max(max_raw, float((dec - a).abs().max()))
    if max_raw > 1e-4 or max_encoded > 1e-5:
        raise ValueError(f"Unexpected round trip errors: {max_raw=}, {max_encoded=}")
    return {
        "max_abs_native_units_roundtrip": max_raw,
        "max_abs_normalized_formula_error": max_encoded,
        "arm_stats_shape": [40, 5],
        "gripper_stats_shape": [1],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("parent_run", "dataset", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--train-layout", type=int, choices=range(7))
    args = parser.parse_args()
    report = prepare(
        args.parent_run.resolve(), args.dataset.resolve(), args.output.resolve(), args.train_layout
    )
    print(json.dumps(report, indent=2))
