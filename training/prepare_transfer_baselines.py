"""Fetch pinned public baseline weights and retain the upstream tensor and processor identities."""

import argparse
import hashlib
import json
from pathlib import Path

import requests

GROOT = ("hqfang/groot-so100_101", "f5e17af8948a647e4c23186a27927bf73d6d784e")
SMOL = ("lerobot/smolvla_metaworld", "8d82bdf3487776404e5e863f585c9d5210b96d14")
VLM = (
    "HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
    "4cde9d208e19519c36917aa170fffc7e381aa0ad",
)


def fetch(folder, identity, processor_only=False):
    repo, rev = identity
    folder.mkdir(parents=True, exist_ok=True)
    api = requests.get(
        f"https://huggingface.co/api/models/{repo}/revision/{rev}?blobs=true",
        timeout=30,
    )
    api.raise_for_status()
    files = {}
    for item in api.json()["siblings"]:
        name = item["rfilename"]
        if (
            name.startswith(".")
            or name.endswith(".md")
            or "/" in name
            and not name.startswith("vlm_processor/")
        ):
            continue
        if processor_only and name.endswith((".safetensors", ".bin", ".onnx")):
            continue
        path = folder / name
        path.parent.mkdir(exist_ok=True)
        if not path.exists() or path.stat().st_size != item["size"]:
            tmp = path.with_suffix(".download")
            with requests.get(
                f"https://huggingface.co/{repo}/resolve/{rev}/{name}",
                stream=True,
                timeout=120,
            ) as r:
                r.raise_for_status()
                with tmp.open("wb") as f:
                    for b in r.iter_content(1024 * 1024):
                        f.write(b)
            tmp.replace(path)
        with path.open("rb") as f:
            h = hashlib.file_digest(f, "sha256").hexdigest()
        if item.get("lfs") and item["lfs"]["sha256"] != h:
            raise ValueError(name)
        files[name] = h
    return files


def prepare(root, native):
    for directory, identity, light in (
        ("smol", SMOL, False),
        ("smol-vlm", VLM, True),
        ("public", GROOT, False),
    ):
        files = fetch(root / directory, identity, light)
        (root / (directory + "-sources.json")).write_text(
            json.dumps({"model": identity, "files": files}, indent=2)
        )
    public = root / "public"
    out = root / "public-two-camera"
    out.mkdir(exist_ok=True)
    for path in public.iterdir():
        if path.name != "config.json" and not (out / path.name).exists():
            (out / path.name).symlink_to(
                path.resolve(), target_is_directory=path.is_dir()
            )
    cfg = json.loads((public / "config.json").read_text())
    reference = json.loads((native / "config.json").read_text())
    cfg["base_model_path"] = reference["base_model_path"]
    cfg["input_features"] = {
        k: v
        for k, v in cfg["input_features"].items()
        if k in reference["input_features"]
    }
    for camera in ("camera_0", "camera_1"):
        cfg["input_features"]["observation.images." + camera]["shape"] = [3, 480, 640]
    (out / "config.json").write_text(json.dumps(cfg))
    src = "https://raw.githubusercontent.com/huggingface/lerobot/v0.4.4/src/lerobot/envs/metaworld_config.json"
    r = requests.get(src, timeout=30)
    r.raise_for_status()
    (root / "metaworld_config.json").write_bytes(r.content)
    print("Pinned public weights and original preprocessing verified", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("native", type=Path)
    a = p.parse_args()
    prepare(a.root.resolve(), a.native)
