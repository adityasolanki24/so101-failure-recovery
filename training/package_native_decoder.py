"""Export decoder updates into a normal GR00T LeRobot checkpoint directory."""

import argparse
import hashlib
import json
import mmap
import shutil
import struct
import tempfile
from pathlib import Path

import torch
from safetensors import safe_open

PARENT = "9de2b282469d38d934a2ae8a9652a95fd8bf95dc2a7c9f3c22d414035cb81422"
DTYPES = {"F32": torch.float32, "BF16": torch.bfloat16, "F16": torch.float16}


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def update_storage(path, update):
    names = {
        f"_groot_model.action_head.action_decoder.layer2.{k}": update[field]
        for k, field in (("W", "weight"), ("b", "bias"))
    }
    if "input_weight" in update:
        names.update(
            {
                f"_groot_model.action_head.action_decoder.layer1.{k}": update[field]
                for k, field in (("W", "input_weight"), ("b", "input_bias"))
            }
        )
    for module, (down, up) in update.get("attention_factors", {}).items():
        names[f"_groot_model.action_head.{module}.weight"] = up.float() @ down.float()
    slices = {}
    if "native_visual_heads" in update:
        from native_attention_weights import replacements

        for module, (axis, value) in replacements(update["native_visual_heads"]).items():
            name = f"_groot_model.action_head.{module}"
            if name in names:
                raise ValueError(f"Overlapping projection updates at {name}")
            slices[name] = (axis, value.shape[axis])
            names[name] = value
    position_name = None
    if "position_delta" in update:
        from native_attention_weights import POSITION

        position_name = POSITION
        names[position_name] = update["position_delta"]
    expected = {}

    def active(tensor, name):
        if name in slices:
            axis, size = slices[name]
            return tensor.narrow(axis, 0, size)
        if ".attn1." in name or name == position_name:
            return tensor
        selected = tensor[update["robot"]]
        return selected if ".layer1." in name else selected[..., :6]

    with path.open("r+b") as f:
        length = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(length))
        with mmap.mmap(f.fileno(), 0) as mapped:

            def parameter(name):
                entry = header[name]
                begin, end = entry["data_offsets"]
                dtype = DTYPES[entry["dtype"]]
                return torch.frombuffer(
                    mapped, dtype=dtype, count=(end - begin) // dtype.itemsize, offset=8 + length + begin
                ).reshape(entry["shape"])

            if "residual_channels" in update:
                from native_residual_channels import program

                with torch.no_grad():
                    program(parameter, header.keys(), update["residual_channels"])

            for name, delta in names.items():
                full = parameter(name)
                dtype = full.dtype
                replace = ".layer1." in name or name in slices
                view = active(full, name)
                if delta.shape != view.shape:
                    raise ValueError("Unexpected native decoder dimensions")
                expected[name] = delta.to(dtype).clone() if replace else view.clone() + delta.to(dtype)
                view.copy_(expected[name])
                del view, full
            mapped.flush()
    with safe_open(path, framework="pt", device="cpu") as saved:
        for name, tensor in expected.items():
            torch.testing.assert_close(active(saved.get_tensor(name), name), tensor, atol=0, rtol=0)


def export(parent, delta, destination):
    if destination.exists():
        raise FileExistsError(destination)
    if file_hash(parent / "model.safetensors") != PARENT:
        raise ValueError("Mismatched parent weights")
    update = torch.load(delta, weights_only=True, map_location="cpu")
    if update["parent"] != PARENT:
        raise ValueError("Decoder delta has a different parent")
    if "patch_model" in update or update.get("grid_values"):
        raise ValueError("This checkpoint needs its visual conditioning module in eval_native_decoder.py")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as workspace:
        tmp = Path(workspace) / "checkpoint"
        shutil.copytree(parent, tmp)
        update_storage(tmp / "model.safetensors", update)
        cfg = json.loads((tmp / "config.json").read_bytes())
        cfg["num_inference_timesteps"] = update.get("inference_steps", 1)
        (tmp / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
        contract = {
            "parent": PARENT,
            "delta_sha256": file_hash(delta),
            "weights_sha256": file_hash(tmp / "model.safetensors"),
            "stride": update["stride"],
            "crop": update["crop"],
            "inference_steps": cfg["num_inference_timesteps"],
            "image_edge": update.get("image_edge"),
            "execution_knots": update.get("execution_knots"),
            "noise": "normal"
            if update.get("random_noise")
            else (
                "latent-seed-8049"
                if update.get("latent_noise")
                else ("zero" if update.get("noise_scale") == 0 else "fixed-seed-8049")
            ),
        }
        (tmp / "decoder_training.json").write_text(json.dumps(contract, indent=2) + "\n")
        tmp.rename(destination)
    print(json.dumps(contract))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("parent", "delta", "destination"):
        p.add_argument(name, type=Path)
    export(**vars(p.parse_args()))
