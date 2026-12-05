"""Validate and archive each preregistered PI0.5 LoRA milestone to the existing private team bucket."""
import argparse
import base64
import hashlib
import json
import shutil
import subprocess
import tarfile
import time
from pathlib import Path

SLOTS = (43, 128, 214, 299)
PREFIX = "gs://alloy-hack-so101-data/runs/so101-teach-20261205/calibrated/pi05-pilot16"


def private_put(path, suffix):
    uri = PREFIX + "/" + suffix
    with path.open("rb") as f:
        md5 = base64.b64encode(hashlib.file_digest(f, "md5").digest()).decode()
    args = [shutil.which("gcloud.cmd") or shutil.which("gcloud"), "storage"]
    attempt = subprocess.run(args + ["cp", "--if-generation-match=0", "--content-md5=" + md5,
                                     "--project=alloy-hack-so101", str(path), uri], check=False)
    records = json.loads(subprocess.check_output(args + ["ls", "--json", "--project=alloy-hack-so101", uri]))
    info = records[0]["metadata"]
    if info["md5Hash"] != md5 or int(info["size"]) != path.stat().st_size:
        raise ValueError(f"Private upload mismatch (copy status {attempt.returncode})")
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    return {"uri": records[0]["url"], "bytes": path.stat().st_size, "sha256": digest, "crc32c": info["crc32c"]}


def archive(pilot, step, accumulation):
    from safetensors import safe_open
    from prepare_pi05 import PILOT, WEIGHTS, require, sha
    from serve_pi05 import model_contract
    from serve_smolvla import verified_optimizer_updates
    folder = pilot / "train-v1/checkpoints"
    candidates = [p for p in folder.iterdir() if p.name.isdigit() and int(p.name) == step * accumulation]
    if len(candidates) != 1:
        raise FileNotFoundError(f"Waiting for native checkpoint at {step} actual updates")
    checkpoint = candidates[0].resolve()
    model = checkpoint / "pretrained_model"
    require(verified_optimizer_updates(model) == step, "AdamW state differs from reserved update")
    adapter = model / "adapter_model.safetensors"
    with safe_open(adapter, framework="np") as f:
        active = [k for k in f.keys() if ".lora_B." in k and f.get_tensor(k).any()]
    require(active, "Trained checkpoint contains no nonzero LoRA B")
    contract = model_contract(model, pilot)
    publication = pilot / "publication"
    publication.mkdir(exist_ok=True)
    name = f"update-{step:06}"
    bundle = publication / (name + ".tgz")
    if not bundle.exists():
        tmp = bundle.with_suffix(".tmp")
        with tarfile.open(tmp, "w:gz", compresslevel=1) as archive:
            archive.add(checkpoint, arcname=checkpoint.name)
            for path in (pilot / "active-training-plan.json", pilot / "data/meta/teaching_sources.json",
                         pilot / "data/meta/stats.json", pilot / "adapted/pi05_adaptation.json"):
                archive.add(path, arcname="source/" + path.name)
        with tarfile.open(tmp, "r:gz") as archive:
            saved = archive.extractfile(checkpoint.name + "/pretrained_model/adapter_model.safetensors")
            require(hashlib.file_digest(saved, "sha256").hexdigest() == sha(adapter), "Archive changed adapter bytes")
        tmp.rename(bundle)
    stored = private_put(bundle, name + "/checkpoint.tgz")
    receipt = {"schema": "so101.pi05_trained_milestone.v1", "optimizer_updates": step,
               "native_microsteps": step * accumulation, "source_manifest_sha256": PILOT, "base_weights_sha256": WEIGHTS,
               "adapter_sha256": sha(adapter), "model_contract": contract, "archive": stored}
    path = publication / (name + ".json")
    path.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(private_put(path, name + "/receipt.json")), flush=True)


def archive_setup(pilot):
    from prepare_pi05 import PILOT, WEIGHTS
    from serve_pi05 import model_contract
    out = pilot / "publication"
    out.mkdir(exist_ok=True)
    archive_path = out / "zero-update-setup.tgz"
    if not archive_path.exists():
        temp = archive_path.with_suffix(".tmp")
        with tarfile.open(temp, "w:gz", compresslevel=1) as bundle:
            for p in (pilot / "adapted").rglob("*"):
                if p.is_file() and p.name != "model.safetensors":
                    bundle.add(p, arcname="adapted/" + p.relative_to(pilot / "adapted").as_posix())
            for p in [pilot / "data/meta/teaching_sources.json", pilot / "data/meta/stats.json",
                      pilot / "active-training-plan.json", pilot.parent / "cpu-verification.json",
                      pilot.parent / "cpu-gradient.json", *sorted(pilot.glob("benchmark-b*/receipt.json"))]:
                bundle.add(p, arcname=p.relative_to(pilot.parent).as_posix())
            for name in ("pi05_pilot16", "prepare_pi05", "prepare_relative_groot", "verify_pi05", "finetune_pi05",
                         "profile_pi05_cuda", "serve_pi05", "publish_pi05"):
                bundle.add(pilot.parent / (name + ".py"), arcname="sources/" + name + ".py")
        temp.rename(archive_path)
    record = {"schema": "so101.pi05_zero_update_setup.v1", "base_weights_sha256": WEIGHTS,
              "source_manifest_sha256": PILOT, "model_contract": model_contract(pilot / "adapted", pilot),
              "native_optimizer_updates": 0, "archive": private_put(archive_path, "zero-update/setup.tgz")}
    receipt = out / "zero-update.json"
    receipt.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(private_put(receipt, "zero-update/receipt.json")), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("--from-update", choices=SLOTS, default=SLOTS[0], type=int)
    args = parser.parse_args()
    pilot = args.pilot.resolve()
    while not (pilot / "active-training-plan.json").is_file():
        time.sleep(5)
    if args.from_update == SLOTS[0]:
        archive_setup(pilot)
    for slot in SLOTS:
        if slot < args.from_update:
            continue
        while True:
            plan = pilot / "active-training-plan.json"
            if plan.is_file():
                n = json.loads(plan.read_bytes())["gradient_accumulation_steps"]
                last = pilot / "train-v1/checkpoints/last"
                if last.exists() and last.resolve().name.isdigit() and int(last.resolve().name) >= slot * n:
                    archive(pilot, slot, n)
                    break
            time.sleep(10)
