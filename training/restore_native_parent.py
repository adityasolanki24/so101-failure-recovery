"""Restore the exact V3 parent from the public SO-101 model and the released V3 differences."""

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from zipfile import ZipFile

import numpy as np

SOURCE = "9ef04e1949fa2a2283a10d1dfaf2981c6c981bb634ccc96f61bdbfa7b446c3b4"
TARGET = "9de2b282469d38d934a2ae8a9652a95fd8bf95dc2a7c9f3c22d414035cb81422"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def restore(base, release, destination):
    if destination.exists():
        raise FileExistsError(destination)
    manifest = json.loads((release / "v3-manifest.json").read_bytes())
    original = base / "model.safetensors"
    if manifest["base_sha256"] != SOURCE or manifest["v3_sha256"] != TARGET or digest(original) != SOURCE:
        raise ValueError("Expected the pinned hqfang SO-101 checkpoint")
    destination.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / "v3"
        stage.mkdir()
        model = stage / "model.safetensors"
        shutil.copyfile(original, model)
        changed = set()
        for asset in manifest["assets"]:
            name = asset["name"]
            if Path(name).name != name or digest(release / name) != asset["sha256"]:
                raise ValueError("Invalid V3 release asset")
            with ZipFile(release / name) as archive:
                if name == "v3-runtime.zip":
                    required = {
                        "config.json",
                        "policy_preprocessor.json",
                        "policy_postprocessor.json",
                        "vlm_processor/tokenizer.json",
                        "vlm_processor/processor_config.json",
                        "NOTICE.txt",
                        "NVIDIA-Open-Model-License.pdf",
                    }
                    if not required <= set(archive.namelist()):
                        raise ValueError("Missing saved LeRobot configuration or processors")
                    for entry in archive.namelist():
                        rel = Path(entry)
                        if (
                            rel.is_absolute()
                            or rel.drive
                            or ".." in rel.parts
                            or rel.name == "model.safetensors"
                        ):
                            raise ValueError("Unexpected runtime archive member")
                        archive.extract(entry, stage)
                    continue
                with model.open("r+b") as f:
                    for label in archive.namelist():
                        block = int(label)
                        offset = block * manifest["block_bytes"]
                        size = min(manifest["block_bytes"], model.stat().st_size - offset)
                        if (
                            block in changed
                            or offset < 0
                            or size <= 0
                            or size % 4
                            or archive.getinfo(label).file_size != size
                        ):
                            raise ValueError("Invalid difference block")
                        changed.add(block)
                        delta = np.frombuffer(archive.read(label), dtype=np.uint8).reshape(4, -1).T
                        f.seek(offset)
                        data = np.frombuffer(f.read(size), dtype=np.uint8).reshape(-1, 4)
                        f.seek(offset)
                        f.write(np.bitwise_xor(data, delta).tobytes())
        if digest(model) != TARGET:
            raise ValueError("Reconstructed weights differ from V3")
        config = json.loads((stage / "config.json").read_bytes())
        config["base_model_path"] = json.loads((base / "config.json").read_bytes())["base_model_path"]
        (stage / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        os.rename(stage, destination)
    print("Restored V3", TARGET, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "release", "destination"):
        parser.add_argument(key, type=Path)
    restore(**vars(parser.parse_args()))
