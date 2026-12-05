"""Optional nine-value SmolVLA observation built from six encoders and one overhead RGB view."""
import base64
import hashlib
from pathlib import Path

import cv2
import numpy as np

from .learned_client import JOINTS, to_model_units
from . import spatial_target
from .episode_log import read_mcap


STATE_NAMES = JOINTS + spatial_target.NAMES


def conditioning():
    source = Path(spatial_target.__file__).read_text(encoding="utf8").encode()
    return {"names": list(spatial_target.NAMES), "version": spatial_target.VERSION,
            "transform_sha256": hashlib.sha256(source).hexdigest()}


def spatial_state(joints_rad, overhead_rgb):
    """Apply calibration to the six encoders and append fresh features from this exposure."""
    joints = to_model_units(joints_rad)
    if joints.shape != (6,):
        raise ValueError("Expected a single six-joint observation")
    return np.concatenate((joints, spatial_target.target_features(overhead_rgb)))


def model_input_trace(joints, overhead_rgb, transmitted):
    expected = spatial_state(joints, overhead_rgb)
    actual = np.asarray(transmitted, dtype=np.float32)
    if actual.shape != (9,) or not np.array_equal(actual, expected):
        raise ValueError("Transmitted spatial state differs from the captured encoders and overhead RGB")
    return {"model_state_native": actual.tolist(), "overhead_rgb_sha256": hashlib.sha256(overhead_rgb.tobytes()).hexdigest()}


def audit_trace(path, transform_sha):
    if transform_sha != conditioning()["transform_sha256"]:
        raise ValueError("Spatial transform changed since the recorded trial")
    frames = {stamp: row for _, stamp, row in read_mcap(path, ["/camera/overhead"])}
    for _, stamp, row in read_mcap(path, ["/so101/learned_chunk"]):
        msg = frames.pop(stamp)
        if msg["frame_id"] != "overhead" or msg["format"] != "png":
            raise ValueError("Missing lossless overhead RGB in spatial trace")
        pixels = np.frombuffer(base64.b64decode(msg["data"], validate=True), dtype=np.uint8)
        bgr = cv2.imdecode(pixels, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("Corrupt spatial query image")
        trace = model_input_trace(row["state_rad"], bgr[..., ::-1], row["model_state_native"])
        if row["overhead_rgb_sha256"] != trace["overhead_rgb_sha256"]:
            raise ValueError("Model input was derived from a different overhead image")
    if frames:
        raise ValueError("Unpaired spatial input images")
