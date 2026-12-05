"""Prepare the pinned 450M SmolVLA base with the approved SO101 dataset's physical scales."""

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from lerobot import __version__
from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
from lerobot.policies.smolvla.processor_smolvla import make_smolvla_pre_post_processors
from prepare_relative_groot import JOINTS, PROFILE, verify_training_episodes

MODEL = "lerobot/smolvla_base"
REVISION = "5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6"
WEIGHTS = "7cd549ac2351fb069c0ddb3c34ad2d09cfc92b56a15dccdfc2e41467aaca01eb"
BACKBONE = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
BACKBONE_REV = "4cde9d208e19519c36917aa170fffc7e381aa0ad"
BACKBONE_WEIGHTS = "b9bfd456c9472c0acd5719d6e514c4b859891af205ee1a736552fd3497b8b0c3"
CAMERAS = ["observation.images.camera_0", "observation.images.camera_1"]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare(dataset, destination, *, spatial=False):
    if __version__ != "0.7.0" or destination.exists():
        raise ValueError("Requires a new output directory and LeRobot 0.7.0")
    source = Path(
        snapshot_download(MODEL, revision=REVISION, allow_patterns=["config.json", "model.safetensors"])
    )
    backbone = Path(snapshot_download(BACKBONE, revision=BACKBONE_REV, ignore_patterns=["*.mp4", "*.onnx"]))
    if (
        digest(source / "model.safetensors") != WEIGHTS
        or digest(backbone / "model.safetensors") != BACKBONE_WEIGHTS
    ):
        raise ValueError("Downloaded SmolVLA or SmolVLM weights differ from the published checksum")
    # Transformers resolves the backbone by this model ID inside SmolVLA. Bind its
    # cache ref to the pinned local snapshot for both training and offline serving.
    main = backbone.parent.parent / "refs/main"
    main.parent.mkdir(exist_ok=True, parents=True)
    try:
        with main.open("x", encoding="utf-8") as stream:
            stream.write(BACKBONE_REV)
    except FileExistsError:
        pass
    if main.read_text().strip() != BACKBONE_REV:
        raise ValueError("Set the isolated SmolVLM cache main ref to the pinned revision")
    manifest_file = dataset / "meta/teaching_sources.json"
    manifest = json.loads(manifest_file.read_text())
    verify_training_episodes(dataset, manifest)
    meta = LeRobotDatasetMetadata("local/so101-aspire-first-pick", root=dataset)
    state_names = list(JOINTS)
    conditioning = manifest.get("spatial_conditioning")
    if bool(conditioning) != spatial:
        raise ValueError("Use --spatial only with a verified object-conditioned dataset")
    if spatial:
        from so101_recovery.volo import spatial_target
        transform = hashlib.sha256(Path(spatial_target.__file__).read_text(encoding="utf8").encode()).hexdigest()
        if (conditioning["transform_sha256"] != transform or conditioning["version"] != spatial_target.VERSION
                or conditioning["names"] != list(spatial_target.NAMES)):
            raise ValueError("Dataset and serving RGB feature definitions differ")
        state_names.extend(spatial_target.NAMES)
    if (
        manifest["unit_profile_sha256"] != PROFILE
        or meta.fps != 30
        or meta.features["action"]["names"] != JOINTS or meta.features["observation.state"]["names"] != state_names
        or any(tuple(meta.features[key]["shape"]) != (480, 640, 3) for key in CAMERAS)
    ):
        raise ValueError("Unexpected demonstration camera or joint contract")
    stats = {
        key: {name: torch.as_tensor(value) for name, value in fields.items()}
        for key, fields in meta.stats.items()
    }
    for key in ("observation.state", "action"):
        if (
            stats[key]["mean"].shape != ((len(state_names) if key == "observation.state" else 6),)
            or not torch.isfinite(stats[key]["mean"]).all()
            or not torch.all(stats[key]["std"] > 0)
        ):
            raise ValueError(f"Invalid joint normalization: {key}")
    raw = json.loads((source / "config.json").read_text())
    if raw["chunk_size"] != 50 or raw["use_delta_joint_actions_aloha"] or raw["adapt_to_pi_aloha"]:
        raise ValueError("Unexpected upstream SmolVLA action representation")
    # SmolVLA enumerates present camera tensors in configured order. Names carry
    # no embeddings. These two names give its documented top, then wrist ordering.
    raw["input_features"] = {
        "observation.state": raw["input_features"]["observation.state"],
        **{key: {"type": "VISUAL", "shape": [3, 480, 640]} for key in CAMERAS},
    }
    if spatial:
        raw["input_features"]["observation.state"]["shape"] = [len(state_names)]
    raw["push_to_hub"] = False
    destination.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        root = Path(temp) / "smolvla"
        root.mkdir()
        (root / "config.json").write_text(json.dumps(raw, indent=2) + "\n")
        shutil.copyfile(source / "model.safetensors", root / "model.safetensors")
        cfg = PreTrainedConfig.from_pretrained(root)
        pre, post = make_smolvla_pre_post_processors(cfg, dataset_stats=stats)
        pre.save_pretrained(root)
        post.save_pretrained(root)
        receipt = {
            "model": MODEL,
            "revision": REVISION,
            "weights_sha256": WEIGHTS,
            "backbone": BACKBONE,
            "backbone_revision": BACKBONE_REV,
            "backbone_weights_sha256": BACKBONE_WEIGHTS,
            "source_manifest_sha256": digest(manifest_file),
            "stats_sha256": digest(dataset / "meta/stats.json"),
            "unit_profile_sha256": PROFILE,
            "episodes": len(manifest["sources"]),
            "frames": sum(item["frames"] for item in manifest["sources"]),
            "horizon": 50,
            "fps": 30,
            "camera_order": CAMERAS,
            "model_input_order": ["top", "wrist"],
            "state_action": "absolute calibrated dataset units, native MEAN_STD",
            "state_mean": stats["observation.state"]["mean"].tolist(),
            "state_std": stats["observation.state"]["std"].tolist(),
            "action_mean": stats["action"]["mean"].tolist(),
            "action_std": stats["action"]["std"].tolist(),
        }
        if spatial:
            receipt["spatial_conditioning"] = conditioning
        (root / "smolvla_adaptation.json").write_text(json.dumps(receipt, indent=2) + "\n")
        root.rename(destination)
    return receipt


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dataset", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--spatial", action="store_true")
    args = cli.parse_args()
    print(json.dumps(prepare(args.dataset.resolve(), args.output.resolve(), spatial=args.spatial), indent=2))
