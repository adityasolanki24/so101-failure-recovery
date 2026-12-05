"""Package a verified LeRobot release and its separate synthetic expert lineage for private storage."""
import argparse
import hashlib
import json
import subprocess
import tarfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def local_archive(dataset, tar_path):
    with tarfile.open(tar_path.with_suffix(".partial"), "w:gz", compresslevel=0) as archive:
        archive.add(dataset, arcname=dataset.name)
    expected = {p.relative_to(dataset).as_posix(): sha(p) for p in dataset.rglob("*") if p.is_file()}
    with tarfile.open(tar_path.with_suffix(".partial"), "r|gz") as archive:
        for p in archive:
            if p.isfile():
                relative = Path(p.name).relative_to(dataset.name).as_posix()
                if hashlib.file_digest(archive.extractfile(p), "sha256").hexdigest() != expected.pop(relative):
                    raise ValueError(f"Tar verification failed for {relative}")
    if expected:
        raise ValueError("Incomplete dataset archive")
    tar_path.with_suffix(".partial").rename(tar_path)
    return {"sha256": sha(tar_path), "bytes": tar_path.stat().st_size}


def package(dataset, recordings, target, stream_to=None):
    target.mkdir(parents=True, exist_ok=True)
    meta = json.loads((dataset / "meta" / "teaching_sources.json").read_bytes())
    cohort = meta["auxiliary_experts"]
    accepted = sorted((recordings / "accepted").glob("*/manifest.json"))
    rejected = sorted((recordings / "rejected").glob("*/manifest.json"))
    seeds = {json.loads(m.read_bytes())["scene"]["seed"] for m in accepted}
    new = [s for s in meta["sources"] if s.get("split") == "auxiliary_training" and s["seed"] in seeds]
    if (len(new) != len(accepted) or {s["teacher_manifest_sha256"] for s in new} != {sha(p) for p in accepted}
            or len(accepted) + len(rejected) != cohort["attempts"]
            or {s["teacher_manifest_sha256"] for s in cohort["rejected"]} != {sha(p) for p in rejected}):
        raise ValueError("Dataset and original source lineage disagree")
    tar_path = target / (dataset.name + ".tgz")
    zip_path = target / "auxiliary-lineage.zip"
    receipt_path = target / "receipt.json"
    if any(p.exists() for p in [tar_path, zip_path, receipt_path]):
        raise FileExistsError(target)
    if stream_to:
        from aux_stream import stream_verified
        archive_result = stream_verified(dataset, stream_to)
    else:
        archive_result = local_archive(dataset, tar_path)
    here = Path(__file__).resolve().parent
    source_dir = recordings / "code" if (recordings / "code").exists() else here
    checksum = {source_dir / name: f"source/{name}" for name in ("aux_collect.py", "aux_pick.cap.py", "aspire_pick.py",
                                                "aux_scenes.py", "aux_split.json", "requirements.txt")}
    exporter = source_dir / "export_aux_picks.py"
    checksum[exporter if exporter.exists() else here.parent / "training" / exporter.name] = "source/training/" + exporter.name
    for name in ("aux_expansion_split.json", "aux_expansion_seeds.py"):
        if (source_dir / name).exists():
            checksum[source_dir / name] = "source/" + name
    for name in ("src/so101_recovery/volo/pick_gate.py", "src/so101_recovery/volo/learned_client.py",
                 "src/so101_recovery/volo/sim.py", "upstream/simulator/src/physical_ai/control.py",
                 "upstream/simulator/src/physical_ai/simulation.py", "upstream/simulator/src/physical_ai/so101.py"):
        checksum[here.parent / name] = "source/" + name
    for manifest_path in accepted + rejected:
        m = json.loads(manifest_path.read_bytes())
        for name, file_hash in m["sha256"].items():
            if sha(manifest_path.parent / name) != file_hash:
                raise ValueError(f"Changed original source {manifest_path.parent / name}")
        for name, key in (("aux_collect.py", "collector_sha256"), ("aux_scenes.py", "generator_sha256"),
                          ("aspire_pick.py", "station_sha256")):
            if sha(source_dir / name) != m["teacher"][key]:
                raise ValueError(f"Current code differs from recorded version of {name}")
        for p in manifest_path.parent.iterdir():
            if p.is_file():
                checksum[p] = p.relative_to(recordings).as_posix()
    with ZipFile(zip_path.with_suffix(".partial"), "x", compression=ZIP_DEFLATED, compresslevel=3) as archive:
        for source, key in checksum.items():
            archive.write(source, key)
    with ZipFile(zip_path.with_suffix(".partial")) as archive:
        for path, key in checksum.items():
            if hashlib.sha256(archive.read(key)).hexdigest() != sha(path):
                raise ValueError(f"Lineage ZIP verification failed for {path}")
    zip_path.with_suffix(".partial").rename(zip_path)
    upstream = subprocess.check_output(["git", "-C", str(here.parent / "upstream" / "simulator"), "rev-parse", "HEAD"], text=True).strip()
    example = json.loads(accepted[0].read_bytes())
    receipt = {"schema": "so101.auxiliary_training_package.v1", "dataset": dataset.name,
               "simulator_git_commit": upstream, "mujoco_version": example["mujoco_version"],
               "aspire_revision": example["teacher"]["revision"], "gate_sha256": example["gate_sha256"],
               "attempted": cohort["attempts"], "accepted": len(accepted), "rejected": len(rejected),
               "auxiliary_rows": cohort["source_rows"], "all_rows": sum(s["frames"] for s in meta["sources"]),
               "all_episodes": len(meta["sources"]), "reserved_evaluation_seeds": cohort["untouched_evaluation_seed_count"],
               "split_sha256": cohort["split_sha256"], "parent_archive_sha256": cohort["parent_archive_sha256"],
               "dataset_sha256": archive_result["sha256"], "dataset_bytes": archive_result["bytes"],
               "lineage_sha256": sha(zip_path), "lineage_bytes": zip_path.stat().st_size,
               "teaching_sources_sha256": sha(dataset / "meta" / "teaching_sources.json"),
               "pixel_evidence": "Accepted raw RGB pixels are losslessly embedded in the dataset. The lineage ZIP contains both per-frame RGB digests, the requested and applied joint commands, 5 ms physics, programs, scene snapshots and verdicts."}
    if stream_to:
        receipt["streamed_verification"] = archive_result
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("dataset", "recordings", "target"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--stream-to", help="Upload the independently verified TAR into the private training prefix")
    args = parser.parse_args()
    package(args.dataset, args.recordings, args.target, args.stream_to)
