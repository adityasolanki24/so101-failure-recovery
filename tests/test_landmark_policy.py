from pathlib import Path

import numpy as np


def test_proportional_frame_fits_mixed_waypoints(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "teacher"))
    monkeypatch.syspath_prepend(str(root / "training"))
    from landmark_policy import align, target_point

    records = [
        {"target": [r, r, 0.02], "post": [[r + 0.01, (r + 0.3) / 2, 0.06, -0.1, 0.8]]}
        for r in (0.1, 0.15, 0.28)
    ]
    (step,) = align(records, "post", blend=True)
    np.testing.assert_allclose(step["frame"], [1, 0.5, 0])
    np.testing.assert_allclose(
        target_point(step, np.array([0.17, 0.17, 0.02]), False), [0.18, 0.235, 0.06]
    )
    # A single repeated reference cannot identify a spatial slope.
    (step,) = align([records[0], records[0]], "post", blend=True)
    np.testing.assert_array_equal(step["frame"], [0, 0, 0])
