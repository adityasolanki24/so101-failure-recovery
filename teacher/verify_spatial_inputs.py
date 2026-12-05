"""Check the optional RGB state augmentation on saved development inputs, with no live model calls."""
import argparse
import base64
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage

from so101_recovery.volo import spatial_target
from so101_recovery.volo.episode_log import read_mcap
from so101_recovery.volo.learned_client import unit_profile_metadata
from so101_recovery.volo.pick_gate import GATE, GATE_SHA, digest
from so101_recovery.volo.spatial_observation import STATE_NAMES, spatial_state
from so101_recovery.volo.teacher_off_eval import read_result, write_json


def oracle(rgb):
    """Independent component labeling, area and centroid from the full-resolution RGB channels."""
    rgb = rgb.astype(np.int32)
    red, green, blue = np.moveaxis(rgb, -1, 0)
    is_red = (red > 75) & (5 * red > 9 * green) & (5 * red > 9 * blue)
    labels, count = ndimage.label(is_red, structure=np.ones((3, 3), dtype=np.uint8))
    result = np.zeros(3, np.float32)
    if count:
        sizes = np.bincount(labels.ravel())[1:]
        component = 1 + np.argmax(sizes)
        pixels = sizes[component - 1]
        result[2] = min(1, pixels / 350)
        if pixels >= 50:
            y, x = np.nonzero(labels == component)
            result[:2] = [2*x.mean()/639-1, 2*y.mean()/479-1]
    return result


def verify(directory):
    settings = json.loads((directory / "run.json").read_text(encoding="utf8"))
    if (settings["gate"] != GATE or settings["contract"]["unit_profile_sha256"] != unit_profile_metadata()["unit_profile_sha256"]):
        raise ValueError("Unexpected gate or joint conversion")
    run_sha = digest(settings)
    rows = []
    for layout in GATE["layouts"]:
        if layout["split"] != "development":
            continue
        id_ = layout["id"]
        report = read_result(directory, id_, run_sha)
        p = directory / f"layout-{id_}" / "episode.mcap"
        overhead = {stamp: msg for _, stamp, msg in read_mcap(p, ["/camera/overhead"])}
        inputs = []
        for _, stamp, msg in read_mcap(p, ["/so101/learned_chunk"]):
            frame = overhead.pop(stamp)
            if frame["frame_id"] != "overhead" or frame["format"] != "png":
                raise ValueError("Expected the actual lossless overhead input")
            encoded = np.frombuffer(base64.b64decode(frame["data"], validate=True), np.uint8)
            rgb = np.ascontiguousarray(cv2.imdecode(encoded, cv2.IMREAD_COLOR)[..., ::-1])
            state = spatial_state(msg["state_rad"], rgb)
            if state.shape != (9,) or state.dtype != np.float32 or not np.isfinite(state).all():
                raise ValueError("Invalid model observation")
            np.testing.assert_array_equal(state[6:], oracle(rgb))
            cfg = settings["contract"]
            q = np.asarray(msg["state_rad"])
            calibrated = np.rad2deg(q[:5]) * cfg["model_signs"][:5] + cfg["model_offsets"][:5]
            lo, hi = cfg["gripper_ctrlrange_rad"]
            np.testing.assert_allclose(state[:6], [*calibrated, (q[5]-lo)*100/(hi-lo)], rtol=1e-6, atol=2e-5)
            inputs.append({"tick": msg["tick"], "overhead_rgb_sha256": hashlib.sha256(rgb.tobytes()).hexdigest(),
                           "state_float32le_sha256": hashlib.sha256(state.astype("<f4").tobytes()).hexdigest(),
                           "appended_state": state[6:].tolist()})
        if overhead or len(inputs) != report["model_queries"]:
            raise ValueError("Missing RGB or joint state at a recorded model query")
        rows.append({"layout_id": id_, "mcap_sha256": report["mcap_sha256"], "query_count": len(inputs),
                     "all_input_records_sha256": digest(inputs), "first_query": inputs[0]})
    return {"source_run_sha256": run_sha, "source_policy": settings["policy"]["artifact_identity"],
            "queries": sum(row["query_count"] for row in rows), "development_layouts": rows}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    reports = [verify(directory) for directory in args.runs]
    result = {"schema": "so101.spatial_observation_replay.v1", "gate_sha256": GATE_SHA,
              "extractor_version": spatial_target.VERSION, "model_state_names": list(STATE_NAMES),
              "extractor_source_sha256": hashlib.sha256(Path(spatial_target.__file__).read_text(encoding="utf8").encode()).hexdigest(),
              "input": "losslessly captured HWC uint8 RGB, overhead, 480 x 640, synchronized with six observed joints",
              "validation": "independent integer red thresholds, SciPy 8-connected labeling and pixel means; exact float32 RGB features",
              "queries_checked": sum(r["queries"] for r in reports), "live_policy_queries": 0, "runs": reports}
    write_json(args.out, result)
    print(f"Verified {result['queries_checked']} recorded development queries.")


if __name__ == "__main__":
    main()
