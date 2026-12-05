"""Frozen, balanced training and evaluation seeds for separately generated synthetic scenes."""
import hashlib
import json
from pathlib import Path

import numpy as np

SPLIT = Path(__file__).with_name("aux_split.json")
SPLIT_SHA = "19179da97aa1418ed4d6c7565657228458f07bfaaa2c6c80d25b66d97b58ddf2"
CONFIG = {
    "schema": "so101.auxiliary_scene_split.v1",
    "distribution": "so101-table-stratified-pcg64-v1",
    "target_x_m": [.185, .277], "target_y_m": [-.13, .13],
    "target_grid_xy": [4, 8], "cube_yaw_rad": [-.7853981633974483, .7853981633974483],
    "other_cube_x_m": [.17, .285], "other_cube_y_m": [-.145, .145],
    "bowl_x_m": [.175, .265], "bowl_y_m": [-.145, .145],
    "cube_clearance_m": .047, "bowl_center_clearance_m": .075,
}


def freeze():
    result = dict(CONFIG)
    for split in ("train", "evaluation"):
        domain = f"alloy-so101-auxiliary-v4/{split}/"
        result[split] = [int.from_bytes(hashlib.sha256((domain + str(i)).encode()).digest()[:4], "big")
                         for i in range(32)]
    assert len(set(result["train"] + result["evaluation"])) == 64
    data = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if SPLIT.exists():
        if SPLIT.read_text(encoding="utf8") != data:
            raise ValueError("Seed manifest differs from the frozen protocol")
    else:
        with SPLIT.open("xb") as f:
            f.write(data.encode())
    return result


def _primary_seed(split, index):
    raw = SPLIT.read_text(encoding="utf8").encode()
    if hashlib.sha256(raw).hexdigest() != SPLIT_SHA:
        raise ValueError("Initial split differs from pre-registration")
    manifest = json.loads(raw)
    if not 0 <= index < len(manifest[split]):
        raise ValueError("Auxiliary seed index outside its frozen split")
    if any(manifest[k] != v for k, v in CONFIG.items()):
        raise ValueError("Unexpected scene sampling distribution")
    return manifest[split][index]


def training_scene(index):
    if index < 32:
        seed = _primary_seed("train", index)
    else:
        from aux_expansion_seeds import expansion_seed
        _, seed = expansion_seed(index)
    return _sample(index, seed, 10000 + index, "auxiliary_training")


def evaluation_scene(index):
    """Generate the frozen evaluation geometry when explicitly selected by a teacher-off evaluator."""
    return _sample(index, _primary_seed("evaluation", index), 20000 + index, "auxiliary_evaluation")


def _sample(index, seed, layout_id, split):
    rng = np.random.Generator(np.random.PCG64(seed))
    nx, ny = CONFIG["target_grid_xy"]
    ix = index % nx
    iy = (index // nx + 3 * ix) % ny
    bounds = np.array([CONFIG["target_x_m"], CONFIG["target_y_m"]])
    frac = ([ix, iy] + rng.uniform(size=2)) / np.array([nx, ny])
    xy = bounds[:, 0] + frac * (bounds[:, 1] - bounds[:, 0])
    blocks = {"red_block": [*xy, rng.uniform(*CONFIG["cube_yaw_rad"])]}

    def place(xs, ys, distance):
        for _ in range(500):
            point = np.array([rng.uniform(*xs), rng.uniform(*ys)])
            if all(np.linalg.norm(point - row[:2]) >= distance for row in blocks.values()):
                return point
        raise RuntimeError("Could not place the object with frozen clearance")

    for name in ("blue_block", "green_block"):
        pos = place(CONFIG["other_cube_x_m"], CONFIG["other_cube_y_m"], CONFIG["cube_clearance_m"])
        blocks[name] = [*pos, rng.uniform(*CONFIG["cube_yaw_rad"])]
    bowl = place(CONFIG["bowl_x_m"], CONFIG["bowl_y_m"], CONFIG["bowl_center_clearance_m"])
    return {"id": layout_id, "seed": seed, "split": split, "blocks_xy_yaw": blocks,
            "bowl_xy": bowl.tolist(), "grid_cell": [ix, iy], "index": index}


if __name__ == "__main__":
    freeze()
    print(hashlib.sha256(SPLIT.read_text(encoding="utf8").encode()).hexdigest(), SPLIT)
