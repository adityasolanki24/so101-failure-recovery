"""Carry the pinned visual token processor with the fine-tuned GR00T weights."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

from prepare_groot_base import UPSTREAM, UPSTREAM_REVISION


def digest_file(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def package(source, run):
    receipt = json.loads((run / "training_receipt.json").read_text())
    checkpoint = run / "checkpoints" / "last" / "pretrained_model"
    name = "policy_preprocessor.json"
    original = json.loads((source / name).read_text())
    processor = json.loads((checkpoint / name).read_text())
    stage = "groot_n1_7_vlm_encode_v1"
    original_step, = (s for s in original["steps"] if s.get("registry_name") == stage)
    candidate_step, = (s for s in processor["steps"] if s.get("registry_name") == stage)
    relative = original_step["config"]["model_name"]
    if relative != "vlm_processor" or original_step["artifacts"] != {"model_name": relative}:
        raise ValueError("Unexpected source visual processor layout")
    dest = checkpoint / relative
    dest.mkdir(exist_ok=True)
    assets = {}
    for path in sorted((source / relative).iterdir()):
        if path.is_file():
            target = dest / path.name
            expected = digest_file(path)
            if not target.exists():
                shutil.copyfile(path, target)
            if digest_file(target) != expected:
                raise ValueError(f"Saved tokenizer asset differs: {path.name}")
            assets[path.name] = expected
    if "tokenizer.json" not in assets:
        raise ValueError("Source tokenizer assets are incomplete")
    candidate_step["config"]["model_name"] = relative
    candidate_step["artifacts"] = original_step["artifacts"]
    save_json(checkpoint / name, processor)
    config_file = checkpoint / "config.json"
    config = json.loads(config_file.read_text())
    parent = json.loads((source / "config.json").read_text())
    if parent.get("use_relative_actions"):
        key = "groot_n1_7_pack_inputs_v1"
        source_pack, = [s["config"] for s in original["steps"] if s.get("registry_name") == key]
        saved_pack, = [s["config"] for s in processor["steps"] if s.get("registry_name") == key]
        decoder = "policy_postprocessor.json"
        post = json.loads((checkpoint / decoder).read_text())
        original_post = json.loads((source / decoder).read_text())
        if (not config.get("use_relative_actions") or config.get("relative_exclude_joints") != ["gripper"]
                or any(source_pack[k] != saved_pack[k] for k in ("raw_stats", "modality_config", "use_percentiles", "clip_outliers"))
                or post["steps"] != original_post["steps"]):
            raise ValueError("Saved GR00T action representation differs from its fitted processors")
    if config["base_model_path"] not in (parent["base_model_path"], UPSTREAM):
        raise ValueError("Unexpected native GR00T backbone")
    config["base_model_path"] = UPSTREAM
    save_json(config_file, config)
    ready = {"weights_sha256": receipt["candidate_weights_sha256"], "upstream": UPSTREAM,
             "upstream_revision": UPSTREAM_REVISION, "visual_processor_assets": assets,
             "processor_sha256": digest_file(checkpoint / name), "config_sha256": digest_file(config_file)}
    if "action_representation" in receipt:
        ready.update(action_representation=receipt["action_representation"],
                     postprocessor_sha256=digest_file(checkpoint / "policy_postprocessor.json"))
    save_json(run / "serving_ready.json", ready)
    return ready


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    print(json.dumps(package(args.source, args.run), indent=2))
