"""Prepare the two-camera GR00T model used by the team's inference deployment."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

from huggingface_hub import snapshot_download


CHECKPOINT = "hqfang/groot-so100_101"
REVISION = "f5e17af8948a647e4c23186a27927bf73d6d784e"
WEIGHTS_SHA256 = "9ef04e1949fa2a2283a10d1dfaf2981c6c981bb634ccc96f61bdbfa7b446c3b4"
UPSTREAM = "nvidia/GR00T-N1.7-3B"
UPSTREAM_REVISION = "373d34e2723d928870157d07dc216a19a624b5bb"


def prepare(root):
    root = root.resolve()
    source = Path(snapshot_download(CHECKPOINT, revision=REVISION, local_dir=root / "so101-source"))
    with (source / "model.safetensors").open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != WEIGHTS_SHA256:
            raise ValueError("Downloaded SO-101 weights differ from the baseline")
    upstream = Path(snapshot_download(UPSTREAM, revision=UPSTREAM_REVISION, local_dir=root / "nvidia-base",
                                      ignore_patterns=["*.mp4", "*.png", "*.gif", "*.onnx", "*.engine"]))
    config = json.loads((source / "config.json").read_text())
    config["base_model_path"] = str(upstream)
    for i in (2, 3):
        del config["input_features"][f"observation.images.camera_{i}"]
    for i in (0, 1):
        config["input_features"][f"observation.images.camera_{i}"]["shape"] = [3, 480, 640]
    dest = root / "groot-so101-2cam"
    if dest.exists():
        if json.loads((dest / "config.json").read_text()) != config:
            raise ValueError(f"Different model configuration already exists in {dest}")
        return dest
    with tempfile.TemporaryDirectory(dir=root) as temp:
        stage = Path(temp) / "model"
        stage.mkdir()
        for path in source.iterdir():
            if path.name != "config.json" and not path.name.startswith("."):
                (stage / path.name).symlink_to(path, target_is_directory=path.is_dir())
        (stage / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        stage.rename(dest)
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path)
    print(prepare(parser.parse_args().models))
