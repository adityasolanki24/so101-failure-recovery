"""Teacher-off SmolVLA source using the two-camera VoLo wire contract and dataset joint frame."""

import hashlib
import json
import os
from pathlib import Path

from .learned_client import CAMERAS, LEGACY_PROFILE, STATE, LearnedPolicyClient


class SmolVLAPolicyClient(LearnedPolicyClient):
    name = "smolvla_lerobot_remote"

    def __init__(self, endpoint=None, deployment=None, *, expected_artifact=None, contract_file=None,
                 coordinate_space="simulation"):
        pin = expected_artifact or os.environ["VOLO_VLA_EXPECTED_ARTIFACT"]
        receipt = json.loads(Path(contract_file or os.environ["VOLO_SMOLVLA_CONTRACT"]).read_text())
        if receipt["artifact_identity"] != pin or receipt["model_contract"]["family"] != "smolvla":
            raise ValueError("SmolVLA model contract does not describe the requested checkpoint")
        contract = receipt["model_contract"]
        self.spatial = "spatial_conditioning" in contract
        if self.spatial and coordinate_space == "hardware":
            raise ValueError("Spatial SmolVLA needs a separately validated physical camera transform")
        state_names = state_semantics = None
        if self.spatial:
            from . import spatial_target
            from .spatial_observation import STATE_NAMES

            conditioning = contract["spatial_conditioning"]
            transform = Path(spatial_target.__file__).read_text(encoding="utf8").encode()
            if (
                conditioning["version"] != spatial_target.VERSION
                or conditioning["names"] != list(spatial_target.NAMES)
                or conditioning["transform_sha256"] != hashlib.sha256(transform).hexdigest()
                or contract["model_state_names"] != list(STATE_NAMES)
            ):
                raise ValueError("Spatial checkpoint disagrees with the installed camera feature extractor")
            state_names, state_semantics = STATE_NAMES, spatial_target.VERSION
        super().__init__(
            endpoint,
            deployment or os.getenv("VOLO_VLA_DEPLOYMENT", "smolvla"),
            expected_artifact=pin,
            unit_profile=LEGACY_PROFILE,
            action_timeout_s=30.0,
            state_names=state_names,
            state_semantics=state_semantics,
            coordinate_space=coordinate_space,
        )
        try:
            contract = receipt["model_contract"]
            if (
                self.metadata["artifact_identity"] != pin
                or self.metadata["horizon"] != contract["horizon"]
                or self.metadata["action_hz"] != contract["action_hz"]
                or self.metadata["unit_profile_sha256"] != contract["unit_profile_sha256"]
            ):
                raise ValueError("Served SmolVLA descriptor differs from the frozen model contract")
            self.metadata["model_contract"] = contract
            self.metadata["execution_device"] = receipt["execution_device"]
            if "optimizer_updates" in receipt:
                self.metadata["optimizer_updates"] = receipt["optimizer_updates"]
        except BaseException:
            self.close()
            raise

    def act(self, obs, instruction):
        if not self.spatial:
            return super().act(obs, instruction)
        from .spatial_observation import spatial_state

        state = spatial_state(obs[STATE], obs[CAMERAS[0]])
        return super().act(obs, instruction, model_state=state)
