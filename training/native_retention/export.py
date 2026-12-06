"""Fold a study's learned native slices into a normal reloadable LeRobot checkpoint."""

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import torch
from episodes import CFG, write
from package_native_decoder import update_storage
from safetensors import safe_open


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def export(parent, delta, destination):
    if destination.exists():
        raise FileExistsError(destination)
    receipt = json.loads(delta.with_suffix(".json").read_bytes())
    model = parent / "model.safetensors"
    if sha(model) != CFG["parent_sha256"] or sha(delta) != receipt["sha256"]:
        raise ValueError("Unexpected parent or learned weights")
    d = torch.load(delta, weights_only=True, map_location="cpu")
    u = d["units"]
    if d["parent"] != CFG["parent_sha256"] or len(u.unique()) != 512:
        raise ValueError("Unexpected source of trained slices")
    with safe_open(model, framework="pt") as f:
        base = "_groot_model.action_head.action_decoder."
        first = f.get_slice(base + "layer1.W")[0].clone()
        bias = f.get_slice(base + "layer1.b")[0].clone()
        last = f.get_slice(base + "layer2.W")[0, :, :6].clone()
    first[:, u] = d["first"]
    bias[u] = d["bias"]
    change = torch.zeros_like(last)
    change[u] = d["last"] - last[u]
    update = {
        "robot": 0,
        "input_weight": first,
        "input_bias": bias,
        "weight": change,
        "bias": torch.zeros(6),
    }
    destination.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as staging:
        path = Path(staging) / "checkpoint"
        shutil.copytree(parent, path)
        update_storage(path / "model.safetensors", update)
        changed = sha(path / "model.safetensors")
        if changed == CFG["parent_sha256"]:
            raise ValueError("No change to exported weights")
        info = {
            "parent": CFG["parent_sha256"],
            "delta_sha256": receipt["sha256"],
            "weights_sha256": changed,
            "bank": receipt["bank"],
            "branch": receipt["branch"],
        }
        write(path / "native_retention.json", info)
        contract = json.loads((path / "decoder_training.json").read_bytes())
        contract.update(
            parent=CFG["parent_sha256"],
            delta_sha256=receipt["sha256"],
            weights_sha256=changed,
        )
        write(path / "decoder_training.json", contract)
        path.rename(destination)
    print(json.dumps(info), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("parent", "delta", "destination"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    export(a.parent, a.delta, a.destination)
