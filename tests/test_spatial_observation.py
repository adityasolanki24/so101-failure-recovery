import numpy as np
import pytest

from so101_recovery.volo.learned_client import GRIPPER_MIN, GRIPPER_SPAN
from so101_recovery.volo.spatial_observation import STATE_NAMES, spatial_state
from so101_recovery.volo.spatial_target import target_features


def image():
    return np.zeros((480, 640, 3), dtype=np.uint8)


def test_spatial_observation_uses_current_overhead_and_nine_ordered_values():
    rgb = image()
    rgb[10:15, 20:25, 0] = 200
    rgb[15:20, 25:30, 0] = 200  # Eight-connected diagonal pair has exactly 50 pixels.
    rgb[100:106, 300:306, 0] = 200
    joint_radians = [0, 0, 0, 0, 0, GRIPPER_MIN + GRIPPER_SPAN/2]
    state = spatial_state(joint_radians, rgb)
    assert state.dtype == np.float32 and state.shape == (9,)
    assert STATE_NAMES[-3:] == ("red_centroid_x", "red_centroid_y", "red_visible_area")
    np.testing.assert_allclose(state[:6], [0, 90, 90, 0, 0, 50], atol=1e-5)
    np.testing.assert_array_equal(state[6:], np.asarray([2*24.5/639-1, 2*14.5/479-1, 50/350], np.float32))
    np.testing.assert_array_equal(spatial_state(joint_radians, image())[6:], [0, 0, 0])
    with pytest.raises(ValueError):
        spatial_state(state, rgb)


def test_spatial_visible_area_and_centroid_cutoffs():
    rgb = image()
    rgb[0:7, 0:7, 0] = 200
    rgb[8:40, 8:40] = [75, 0, 0]
    rgb[40:65, 10:30] = [144, 80, 0]
    rgb[65:90, 10:30] = [144, 0, 80]
    np.testing.assert_array_equal(target_features(rgb), np.asarray([0, 0, 49/350], np.float32))
    rgb[160:180, 200:220, 0] = 200
    np.testing.assert_array_equal(target_features(rgb), np.asarray([2*209.5/639-1, 2*169.5/479-1, 1], np.float32))
    with pytest.raises(ValueError):
        target_features(rgb[::2, ::2])
