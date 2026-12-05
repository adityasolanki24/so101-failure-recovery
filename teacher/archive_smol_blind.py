"""Archive finalized teacher-off native blind episodes to immutable, content-addressed GCS objects."""
import argparse
import base64
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile

from eval_alternative import BLIND, digest, read_manifest, read_result, registered_ids
from so101_recovery.volo.teacher_off_eval import write_json


PREFIX = "gs://alloy-hack-so101-data/runs/so101-teach-20261205/calibrated/smolvla-blind32"
GCLOUD = [shutil.which("gcloud.cmd") or shutil.which("gcloud"), "storage"]
PROJECT = "--project=alloy-hack-so101"


def hash_file(path, name="sha256"):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, name)


def upload_verified(archive, name):
    sha = hash_file(archive).hexdigest()
    md5 = base64.b64encode(hash_file(archive, "md5").digest()).decode()
    uri = f"{PREFIX}/{name}/{sha}.tar.gz"
    put = subprocess.run(GCLOUD + ["cp", PROJECT, "--if-generation-match=0", f"--content-md5={md5}", str(archive), uri])
    info = json.loads(subprocess.check_output(GCLOUD + ["ls", "--json", PROJECT, uri]))[0]["metadata"]
    if info["md5Hash"] != md5 or int(info["size"]) != archive.stat().st_size:
        raise ValueError(f"Private object differs from local archive after upload status {put.returncode}")
    version = str(info["generation"])
    with subprocess.Popen(GCLOUD + ["cat", PROJECT, f"{uri}#{version}"], stdout=subprocess.PIPE) as reader:
        readback = hashlib.file_digest(reader.stdout, "sha256").hexdigest()
        if reader.wait() != 0 or readback != sha:
            raise ValueError("The generation-pinned cloud readback differs from the archive")
    return {"gcs_uri": uri, "generation": version, "bytes": archive.stat().st_size, "sha256": sha,
            "readback_sha256": readback, "md5_base64": md5, "crc32c": info["crc32c"]}


def archive_run(directory, work):
    settings = read_manifest(directory)
    if settings["cohort"] != BLIND:
        raise ValueError("This archive holds the frozen native blind comparison")
    run_id = digest(settings)
    files, records = [directory / "run.json"], []
    with registered_ids(settings) as planned:
        for episode in sorted(directory.glob("layout-*")):
            layout = int(episode.name.removeprefix("layout-"))
            if layout not in planned:
                raise ValueError("Unexpected layout directory")
            result = read_result(directory, layout, run_id)
            records.append({"layout_id": layout, "mcap_sha256": result["mcap_sha256"],
                            "final_state_sha256": result["final_state_sha256"], "success": result["success"]})
            files.extend(episode / filename for filename in ("episode.mcap", "final_state.npz", "metadata.json"))
    if not records:
        raise ValueError("No finalized episodes to archive")
    archive = work / (directory.name + ".tar.gz")
    with archive.open("xb") as raw, gzip.GzipFile(fileobj=raw, filename="", mode="wb", mtime=0, compresslevel=4) as gz:
        with tarfile.open(fileobj=gz, mode="w|") as tar:
            for file in files:
                entry = tarfile.TarInfo(file.relative_to(directory).as_posix())
                entry.size = file.stat().st_size
                entry.mode = 0o644
                with file.open("rb") as content:
                    tar.addfile(entry, content)
    with tarfile.open(archive, "r:gz") as tar:
        if tar.getnames() != [file.relative_to(directory).as_posix() for file in files]:
            raise ValueError("Archived member list differs")
        for member, file in zip(tar.getmembers(), files, strict=True):
            with tar.extractfile(member) as stream:
                if hashlib.file_digest(stream, "sha256").digest() != hash_file(file).digest():
                    raise ValueError("An archive member differs from the audited source")
    return {"run_sha256": run_id, "artifact_identity": settings["policy"]["artifact_identity"],
            "members": len(files), "episodes": records, **upload_verified(archive, directory.name)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as work:
        archives = [archive_run(directory, Path(work)) for directory in args.runs]
    write_json(args.out, {"schema": "so101.smolvla_blind_gcs_evidence.v1", "archives": archives})
    print([(len(row["episodes"]), row["generation"]) for row in archives])

