"""Prepare complete, phase-spaced windows for the native GR00T comparison."""

import json
from io import BytesIO

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image

CAMERAS = ["observation.images.camera_0", "observation.images.camera_1"]
PROFILE = "333db79e605f72b7a5003a36970d5e8422c08315abae6ef5d51253fc96b9bee8"


def window(state, images, instruction, action=None):
    row = {"observation.state": torch.tensor(state, dtype=torch.float32), "task": instruction}
    for name, rgb in zip(CAMERAS, images, strict=True):
        if rgb.shape != (480, 640, 3) or rgb.dtype != np.uint8:
            raise ValueError(f"Invalid {name} image")
        row[name] = torch.from_numpy(rgb.copy()).permute(2, 0, 1).float().div_(255)
    if action is not None:
        if np.shape(action) != (40, 6):
            raise ValueError("Expected 40 complete six-joint commands")
        row["action"] = torch.tensor(action, dtype=torch.float32)
    return row


def replay_windows(root, instruction):
    meta = json.loads((root / "meta/teaching_sources.json").read_text())
    if meta["unit_profile_sha256"] != PROFILE or len(meta["sources"]) != 112:
        raise ValueError("Expected expanded 112-episode native training dataset")
    tasks = pq.read_table(root / "meta/tasks.parquet").to_pandas()
    if list(tasks.index) != [instruction]:
        raise ValueError(f"Unexpected demonstration instruction {tasks.index}")
    files = sorted((root / "data").rglob("*.parquet"))
    columns = ["episode_index", "frame_index", "action", "observation.state"]
    catalog = {}
    for path in files:
        tab = pq.read_table(path, columns=columns)
        for i, row in enumerate(tab.to_pylist()):
            ep = row["episode_index"]
            catalog.setdefault(ep, []).append(
                (row["frame_index"], path, i, row["observation.state"], row["action"])
            )
    requests = {}
    for source in meta["sources"]:
        ep = source["episode_index"]
        rows = sorted(catalog[ep])
        if [a[0] for a in rows] != list(range(source["frames"])):
            raise ValueError("Missing or duplicate episode frames")
        side = "replay" if ep < 16 else "broad"
        for t in np.linspace(0, len(rows) - 40, 6 if ep < 16 else 4).round().astype(int):
            _, path, i, state, _ = rows[t]
            action = np.array([row[4] for row in rows[t : t + 40]])
            requests.setdefault(path, {})[i] = (side, ep, int(t), state, action)
    for path, indices in requests.items():
        offset = 0
        for batch in pq.ParquetFile(path).iter_batches(batch_size=32, columns=CAMERAS):
            for local in range(batch.num_rows):
                if offset + local not in indices:
                    continue
                side, ep, t, state, action = indices[offset + local]
                images = []
                for col in batch.columns:
                    value = col[local].as_py()
                    stream = BytesIO(value["bytes"]) if value["bytes"] is not None else root / value["path"]
                    with Image.open(stream) as image:
                        images.append(np.asarray(image.convert("RGB")))
                yield (side, ep, t), window(state, images, instruction, action)
            offset += batch.num_rows


def training_windows(dataset, pair_dir):
    manifest = json.loads((pair_dir / "manifest.json").read_text())
    prompt = manifest["instruction"]
    if dataset is not None:
        yield from replay_windows(dataset, prompt)
    for e in manifest["episodes"]:
        if e["gate"] != "lifted_and_held":
            raise ValueError("Unverified teacher example")
        for item in e["windows"]:
            with np.load(pair_dir / item["file"], allow_pickle=False) as z:
                group, episode = (
                    ("shift", 2 * e["pair"] + e["side"])
                    if dataset is not None
                    else ("correction", e["layout"]["id"])
                )
                yield (
                    (group, episode, item["tick"]),
                    window(z["state"], [z["front"], z["wrist"]], prompt, z["action"]),
                )
