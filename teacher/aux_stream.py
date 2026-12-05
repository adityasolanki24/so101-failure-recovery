"""Verify and upload a deterministic training TAR without a second local copy."""
import base64
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


class DigestWriter:
    def __init__(self, destination):
        self.destination = destination
        self.sha = hashlib.sha256()
        self.md5 = hashlib.md5()
        self.size = 0

    def write(self, data):
        written = self.destination.write(data)
        if written != len(data):
            raise OSError("Short archive write")
        self.sha.update(data)
        self.md5.update(data)
        self.size += written
        return written

    def result(self):
        return {"sha256": self.sha.hexdigest(), "md5": base64.b64encode(self.md5.digest()).decode(), "bytes": self.size}


def write_archive(root, files, destination):
    sink = DigestWriter(destination)
    with gzip.GzipFile(fileobj=sink, filename="", mode="wb", compresslevel=0, mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode="w|", format=tarfile.PAX_FORMAT) as archive:
            for name in files:
                path = root / name
                info = tarfile.TarInfo(root.name + "/" + name)
                info.size, info.mode, info.mtime = path.stat().st_size, 0o644, 0
                with path.open("rb") as f:
                    archive.addfile(info, f)
    return sink.result()


def verify_members(read_fd, dataset_name, files):
    remaining = dict(files)
    with os.fdopen(read_fd, "rb") as source, tarfile.open(fileobj=source, mode="r|gz") as archive:
        for member in archive:
            name = Path(member.name).relative_to(dataset_name).as_posix()
            if not member.isfile() or hashlib.file_digest(archive.extractfile(member), "sha256").hexdigest() != remaining.pop(name):
                raise ValueError(f"Streamed member differs from the verified dataset: {name}")
        # Drain tar/gzip padding before closing the pipe used by the writer.
        while source.read(1024 * 1024):
            pass
    if remaining:
        raise ValueError("Incomplete streamed training archive")


def stream_verified(dataset, uri):
    allowed = "gs://alloy-hack-so101-data/runs/so101-teach-20261205/calibrated/training/"
    if not uri.startswith(allowed) or "/" in uri[len(allowed):] or not uri.endswith(".tgz"):
        raise ValueError("Expected an archive in the private training prefix")
    cli = shutil.which("gcloud.cmd") or shutil.which("gcloud")
    commands = [cli, "storage"]
    project = "--project=alloy-hack-so101"
    files = {}
    for path in sorted(dataset.rglob("*")):
        if path.is_file():
            with path.open("rb") as f:
                files[path.relative_to(dataset).as_posix()] = hashlib.file_digest(f, "sha256").hexdigest()
    read_fd, write_fd = os.pipe()
    with ThreadPoolExecutor(max_workers=1) as executor:
        verdict = executor.submit(verify_members, read_fd, dataset.name, files)
        with os.fdopen(write_fd, "wb") as output:
            original = write_archive(dataset, files, output)
        verdict.result()
    print("Verified deterministic TAR", original, flush=True)
    # A streamed stdin upload is finalized only after the second pass reproduces the verified SHA.
    proc = subprocess.Popen(commands + ["cp", project, "--if-generation-match=0", "--content-md5=" + original["md5"],
                                        "--content-type=application/gzip", "-", uri], stdin=subprocess.PIPE)
    try:
        repeated = write_archive(dataset, files, proc.stdin)
        if repeated != original:
            raise ValueError("The upload stream differs from the independently inspected TAR")
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError("GCS did not finalize the archive")
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    stored = json.loads(subprocess.check_output(commands + ["ls", "--json", project, uri], text=True))[0]
    meta = stored["metadata"]
    if meta.get("md5Hash") != original["md5"] or int(meta["size"]) != original["bytes"]:
        raise ValueError("Stored archive differs from the byte stream verified before upload")
    return {**original, "uri": stored["url"], "crc32c": meta["crc32c"], "verified_archive_members": len(files)}
