"""Add three deterministic RGB measurements to the state in an approved two-camera LeRobot dataset."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from so101_recovery.volo import spatial_target

STATE = "observation.state"
IMAGE = "observation.images.camera_0"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf8")


def measurements(values):
    values = np.asarray(values, dtype=np.float64)
    result = {k: f(values, axis=0).tolist() for k, f in
              (("min", np.min), ("max", np.max), ("mean", np.mean), ("std", np.std))}
    for q in (1, 10, 50, 90, 99):
        result[f"q{q:02d}"] = np.quantile(values, q/100, axis=0).tolist()
    return result


def convert(source, out):
    if out.exists():
        raise FileExistsError(out)
    info = json.loads((source/"meta/info.json").read_bytes())
    proof = json.loads((source/"meta/teaching_sources.json").read_bytes())
    if (info["features"][STATE]["shape"] != [6] or info["features"]["action"]["shape"] != [6]
            or info["fps"] != 30 or proof["camera_order"] != ["overhead", "wrist"]):
        raise ValueError("Expected six calibrated joints/actions and overhead RGB in camera_0")
    by_episode = defaultdict(list)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        work = Path(temp)/"dataset"
        shutil.copytree(source/"meta", work/"meta")
        for shard in sorted((source/"data").rglob("*.parquet")):
            pf = pq.ParquetFile(shard)
            schema = pf.schema_arrow
            metadata = dict(schema.metadata)
            hf = json.loads(metadata[b"huggingface"])
            hf["info"]["features"][STATE]["length"] = 9
            metadata[b"huggingface"] = json.dumps(hf).encode()
            col = schema.get_field_index(STATE)
            new_schema = schema.set(col, pa.field(STATE, pa.list_(pa.float32(), 9))).with_metadata(metadata)
            new_file = work/shard.relative_to(source)
            new_file.parent.mkdir(parents=True, exist_ok=True)
            with pq.ParquetWriter(new_file, new_schema, compression="zstd") as writer:
                for batch in pf.iter_batches(batch_size=16):
                    features = []
                    for ep, frame in zip(batch["episode_index"].to_pylist(), batch[IMAGE].to_pylist(), strict=True):
                        rgb = cv2.imdecode(np.frombuffer(frame["bytes"], dtype=np.uint8), cv2.IMREAD_COLOR)
                        extra = spatial_target.target_features(rgb[:, :, ::-1])
                        features.append(extra)
                        by_episode[ep].append(extra)
                    joints = np.asarray(batch[STATE].to_pylist(), dtype=np.float32)
                    vectors = np.column_stack((joints, features)).ravel()
                    columns = list(batch.columns)
                    columns[col] = pa.FixedSizeListArray.from_arrays(pa.array(vectors), 9)
                    writer.write_batch(pa.RecordBatch.from_arrays(columns, schema=new_schema))
            # Verify every original action, both image byte streams, clocks, and the six existing state channels.
            new = pq.ParquetFile(new_file)
            for a, b in zip(pf.iter_batches(batch_size=16), new.iter_batches(batch_size=16), strict=True):
                for name in schema.names:
                    if name == STATE:
                        np.testing.assert_array_equal(a[name].to_pylist(), np.asarray(b[name].to_pylist())[:, :6])
                    elif not a[name].equals(b[name]):
                        raise ValueError(f"Changed original column {name} in {shard}")
            print(f"Verified {shard.name}", flush=True)
        episodes = info["total_episodes"]
        if sorted(by_episode) != list(range(episodes)) or sum(map(len, by_episode.values())) != info["total_frames"]:
            raise ValueError("Unexpected frame or episode coverage")
        per_episode = {ep: measurements(vals) for ep, vals in by_episode.items()}
        for episode_file in (work/"meta/episodes").rglob("*.parquet"):
            table = pq.read_table(episode_file)
            for k in next(iter(per_episode.values())):
                name = f"stats/{STATE}/{k}"
                idx = table.schema.get_field_index(name)
                if idx < 0:
                    raise ValueError(f"Missing {name}")
                extended = [row+per_episode[ep][k] for ep, row in
                            zip(table["episode_index"].to_pylist(), table[name].to_pylist(), strict=True)]
                table = table.set_column(idx, table.schema.field(idx), pa.array(extended, type=table.schema.field(idx).type))
            pq.write_table(table, episode_file)
        stats = json.loads((source/"meta/stats.json").read_bytes())
        for name, values in measurements(np.concatenate(list(by_episode.values()))).items():
            stats[STATE][name].extend(values)
        info["features"][STATE]["names"].extend(spatial_target.NAMES)
        info["features"][STATE]["shape"] = [9]
        write(work/"meta/stats.json", stats)
        write(work/"meta/info.json", info)
        proof["spatial_conditioning"] = {"version": spatial_target.VERSION, "names": spatial_target.NAMES,
            "input": "original full-resolution overhead camera_0 RGB", "source_manifest_sha256": sha(source/"meta/teaching_sources.json"),
            "transform_sha256": hashlib.sha256(Path(spatial_target.__file__).read_text(encoding="utf8").encode()).hexdigest(),
            "episodes": episodes, "frames": info["total_frames"]}
        write(work/"meta/teaching_sources.json", proof)
        work.rename(out)
        print(json.dumps(proof["spatial_conditioning"]), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("destination", type=Path)
    args = cli.parse_args()
    convert(args.source, args.destination)
