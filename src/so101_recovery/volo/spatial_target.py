"""Three optional SmolVLA state features derived from this station's overhead RGB image."""
import cv2
import numpy as np

NAMES = ("red_centroid_x", "red_centroid_y", "red_visible_area")
VERSION = "so101-overhead-red-centroid-v1"


def target_features(rgb):
    if rgb.shape != (480, 640, 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected 640 by 480 overhead RGB with uint8 channels")
    red, green, blue = rgb.astype(np.int16).transpose(2, 0, 1)
    mask = ((red > 75) & (red > 1.8 * green) & (red > 1.8 * blue)).astype(np.uint8)
    count, _, stats, centers = cv2.connectedComponentsWithStats(mask, connectivity=8)
    result = np.zeros(3, dtype=np.float32)
    if count > 1:
        idx = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        area = stats[idx, cv2.CC_STAT_AREA]
        result[2] = min(area / 350.0, 1.0)
        if area >= 50:
            result[:2] = 2 * centers[idx] / [639, 479] - 1
    return result
