"""Calibration against the modern Menagerie frame and the legacy MolmoAct2 corpus."""
import numpy as np
import pytest

from so101_recovery.volo.learned_client import (
    GRIPPER_MAX, GRIPPER_MIN, LEGACY_PROFILE, MODERN_PROFILE, modern_to_model_units,
    to_model_units, to_sim_units, unit_profile_metadata,
)


def test_hqfang_joint_frame_and_sim_reset():
    q = [0, -.9, .95, .8, 0, .75]
    # These values also follow LeRobot's published MolmoAct2 sign/offset recipe.
    legacy = [0, 141.56620, 144.43099, 45.83662, 0, 48.15612]
    modern = [0, -51.56620, 54.43099, 45.83662, 0, 48.15612]
    np.testing.assert_allclose(to_model_units(q), legacy, atol=2e-5)
    np.testing.assert_allclose(to_model_units(q, profile=MODERN_PROFILE), modern, atol=2e-5)
    np.testing.assert_allclose(modern_to_model_units(modern), legacy, atol=2e-5)
    np.testing.assert_allclose(to_sim_units(legacy), q, atol=2e-6)


@pytest.mark.parametrize("profile", [MODERN_PROFILE, LEGACY_PROFILE])
def test_batched_labels_and_physical_gripper_limits(profile):
    q = np.array([[.2, .3, -.7, .5, -1.2, GRIPPER_MIN], [-.2, -.3, .7, -.5, 1.2, GRIPPER_MAX]])
    model = to_model_units(q, profile=profile)
    np.testing.assert_allclose(model[:, 5], [0, 100], atol=1e-5)
    np.testing.assert_allclose(to_sim_units(model, profile=profile), q, atol=1e-6)
    model[:, 5] = [-8, 120]
    np.testing.assert_allclose(to_sim_units(model, profile=profile), q, atol=1e-6)


def test_profile_identity_binds_values():
    legacy = unit_profile_metadata()
    assert legacy["unit_profile"] == LEGACY_PROFILE
    assert legacy["model_signs"] == [1, -1, 1, 1, 1, 1]
    assert legacy["model_offsets"] == [0, 90, 90, 0, 0, 0]
    assert legacy["unit_profile_sha256"] != unit_profile_metadata(MODERN_PROFILE)["unit_profile_sha256"]
    with pytest.raises(ValueError, match="Unknown SO-101 unit profile"):
        to_model_units([0] * 6, profile="unknown")
