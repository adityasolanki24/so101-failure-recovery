"""Optional nine-value SmolVLA observation built from six encoders and one overhead RGB view."""
import numpy as np

from .learned_client import JOINTS, to_model_units
from .spatial_target import NAMES, target_features


STATE_NAMES = JOINTS + NAMES


def spatial_state(joints_rad, overhead_rgb):
    """Apply calibration to the six encoders and append fresh features from this exposure."""
    joints = to_model_units(joints_rad)
    if joints.shape != (6,):
        raise ValueError("Expected a single six-joint observation")
    return np.concatenate((joints, target_features(overhead_rgb)))
