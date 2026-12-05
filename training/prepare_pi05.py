"""Pin PI0.5 weights and the OpenPI tokenizer, then bind native processors to the SO101 training split."""
import argparse
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

import requests
import sentencepiece
import torch
from huggingface_hub import hf_hub_download
from lerobot import __version__
from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
from lerobot.policies.pi05.processor_pi05 import make_pi05_pre_post_processors
from transformers import AutoTokenizer

from prepare_relative_groot import JOINTS, PROFILE, verify_training_episodes

MODEL = "lerobot/pi05_base"
REVISION = "22c30e5b34f9e7ab738b1b34fc2fc5ecfe2d28f0"
WEIGHTS = "0eb11ca9587678c1d2ef8cf32807c29f8ce53a2bfdfc1aa4a4c96f16fca59b0f"
CONFIG = "367869712a2847c27e95c431ecb03f17bec4eee01a63995e2fb2d91940752b53"
TOKENIZER = "8986bb4f423f07f8c7f70d0dbe3526fb2316056c17bae71b1ea975e77a168fc6"
TOKENIZER_URL = "https://storage.googleapis.com/big_vision/paligemma_tokenizer.model?generation=1711547605575873"
TEACHING = "4e97aebe96e8ad2125a2cbf46d128a2109cf15860bbb8dff9861a55d18ebd724"
PILOT = "f7933e0dee20706b49b4ba52cb4d23cd195a2f8e6e24fbb706a5ab17c636ed81"
CAMERAS = ["observation.images.camera_0", "observation.images.camera_1"]


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def freeze_tokenizer(raw, destination):
    sp = sentencepiece.SentencePieceProcessor(model_file=str(raw))
    require(sp.vocab_size() == 257152 and [sp.pad_id(), sp.eos_id(), sp.bos_id()] == [0, 1, 2],
            "Unexpected official SentencePiece vocabulary")
    destination.mkdir()
    shutil.copyfile(raw, destination / "tokenizer.model")
    cfg = {"tokenizer_class": "GemmaTokenizer", "add_bos_token": True, "add_eos_token": False,
           "padding_side": "right", "model_max_length": 200}
    (destination / "tokenizer_config.json").write_text(json.dumps(cfg))
    tokenizer = AutoTokenizer.from_pretrained(destination, local_files_only=True)
    tokenizer.add_special_tokens({"additional_special_tokens": ["<image>"]})
    require(tokenizer.convert_tokens_to_ids("<image>") == 257152, "Unexpected PaliGemma image token")
    visual_tokens = [f"<loc{i:04}>" for i in range(1024)] + [f"<seg{i:03}>" for i in range(128)]
    for t in visual_tokens:
        require(tokenizer.convert_tokens_to_ids(t) == sp.piece_to_id(t), "Location/segmentation token mismatch")
    for prompt in ("Task: Pick up the red block, State: 0 127 128 255 -1 7;\nAction: ",
                   "Task: lower arm, State: 1 2 3 4 5 6;\nAction: "):
        ids = sp.encode(prompt, add_bos=True)
        require(tokenizer(prompt).input_ids == ids and tokenizer.decode(ids, skip_special_tokens=True) == sp.decode(ids),
                "Hugging Face wrapper changed OpenPI training prompt IDs or decoding")
    tokenizer.save_pretrained(destination)


def prepare(root, dataset):
    require(__version__ == "0.7.0", "This adaptation requires LeRobot 0.7.0")
    root.mkdir(parents=True, exist_ok=True)
    base = root / "base"
    sources = dataset / "meta/teaching_sources.json"
    manifest_sha = sha(sources)
    require(manifest_sha in (TEACHING, PILOT), "Unknown training split")
    pilot = manifest_sha == PILOT
    for name, expected in (("config.json", CONFIG), ("model.safetensors", WEIGHTS)):
        if not (base / name).is_file():
            hf_hub_download(MODEL, revision=REVISION, filename=name, local_dir=base)
        if pilot:
            require(os.path.samefile(base / name, root.parent / "base" / name)
                    and json.loads((root.parent / "cpu-verification.json").read_bytes())["artifact_sha256"] == WEIGHTS,
                    "Pilot requires the previously SHA-verified base on the same inode")
        else:
            require(sha(base / name) == expected, f"Unexpected PI0.5 asset {name}")
    raw = root / "tokenizer/tokenizer.model"
    if not raw.exists():
        response = requests.get(TOKENIZER_URL, timeout=60)
        response.raise_for_status()
        require(hashlib.sha256(response.content).hexdigest() == TOKENIZER, "Unexpected tokenizer download")
        raw.parent.mkdir(exist_ok=True)
        raw.write_bytes(response.content)
    require(sha(raw) == TOKENIZER, "Unexpected OpenPI SentencePiece bytes")
    source = json.loads(sources.read_bytes())
    require(source["unit_profile_sha256"] == PROFILE, "Wrong calibrated dataset")
    verify_training_episodes(dataset, source)
    meta = LeRobotDatasetMetadata("local/so101-aspire-first-pick", root=dataset)
    expected = (16, 2834) if pilot else (112, 19989)
    require((meta.total_episodes, meta.total_frames) == expected and meta.fps == 30
            and all(meta.features[k]["names"] == JOINTS for k in ("observation.state", "action"))
            and all(tuple(meta.features[k]["shape"]) == (480, 640, 3) for k in CAMERAS), "Wrong source camera/joint contract")
    stats = {k: {n: torch.as_tensor(v) for n, v in fields.items()} for k, fields in meta.stats.items()}
    scales = {}
    for k in ("observation.state", "action"):
        lo, hi = (stats[k][name].float() for name in ("q01", "q99"))
        require(lo.shape == hi.shape == (6,) and torch.isfinite(lo).all() and torch.isfinite(hi).all()
                and torch.all(hi > lo), "Invalid per-joint quantiles")
        scales[k] = {"q01": lo.tolist(), "q99": hi.tolist()}
    dest = root / "adapted"
    require(not dest.exists(), f"Adaptation already exists at {dest}")
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp) / "adapted"
        stage.mkdir()
        if pilot:
            shutil.copytree(root.parent / "adapted/tokenizer", stage / "tokenizer", copy_function=os.link)
        else:
            freeze_tokenizer(raw, stage / "tokenizer")
        raw_config = json.loads((base / "config.json").read_bytes())
        require(raw_config["chunk_size"] == raw_config["n_action_steps"] == 50, "Wrong pretrained chunk size")
        raw_config.update(input_features={**{k: {"type": "VISUAL", "shape": [3, 480, 640]} for k in CAMERAS},
                                          "observation.state": {"type": "STATE", "shape": [6]}},
                          output_features={"action": {"type": "ACTION", "shape": [6]}}, empty_cameras=1,
                          text_tokenizer_name=str(stage / "tokenizer"), pretrained_path=str(dest), device="cpu",
                          dtype="bfloat16", gradient_checkpointing=True, compile_model=False, use_relative_actions=False,
                          action_feature_names=JOINTS, push_to_hub=False, freeze_vision_encoder=True)
        (stage / "config.json").write_text(json.dumps(raw_config, indent=2))
        cfg = PreTrainedConfig.from_pretrained(stage)
        cfg.validate_features()
        require(len(cfg.image_features) == 3, "Expected two observed cameras and one masked camera")
        pre, post = make_pi05_pre_post_processors(cfg, dataset_stats=stats)
        pre.save_pretrained(stage)
        post.save_pretrained(stage)
        raw_config["text_tokenizer_name"] = str(dest / "tokenizer")
        (stage / "config.json").write_text(json.dumps(raw_config, indent=2))
        # Save independent local processors while the directory has its staging name.
        # LeRobot may serialize the tokenizer as a local asset or an absolute source.
        processor_path = stage / "policy_preprocessor.json"
        processor_path.write_text(processor_path.read_text().replace(str(stage), str(dest)))
        os.link(base / "model.safetensors", stage / "model.safetensors")
        provenance = {"schema": "so101.pi05_adaptation.v1", "repo": MODEL, "revision": REVISION,
                      "weights_sha256": WEIGHTS, "config_sha256": CONFIG, "tokenizer_sha256": TOKENIZER,
                      "tokenizer_source": TOKENIZER_URL, "dataset_manifest_sha256": manifest_sha,
                      "dataset_stats_sha256": sha(dataset / "meta/stats.json"), "native_unit_profile_sha256": PROFILE,
                      "source_rows": meta.total_frames, "episodes": meta.total_episodes,
                      "source_episode_indices": source.get("source_episode_indices", list(range(meta.total_episodes))),
                      "control_hz": 30, "chunk_horizon": 50,
                      "model_camera_slots": ["overhead", "wrist", "masked"], "joint_names": JOINTS,
                      "action_representation": "absolute calibrated degrees and gripper percent",
                      "normalization": "native LeRobot QUANTILES from dataset q01 and q99", "quantiles": scales}
        (stage / "pi05_adaptation.json").write_text(json.dumps(provenance, indent=2) + "\n")
        stage.rename(dest)
    return provenance


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dataset", type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(args.root.resolve(), args.dataset.resolve()), indent=2))
