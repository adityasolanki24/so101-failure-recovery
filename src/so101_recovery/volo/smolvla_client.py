"""Teacher-off SmolVLA source using the two-camera VoLo wire contract and dataset joint frame."""

import json
import os
from pathlib import Path

from .learned_client import LEGACY_PROFILE, LearnedPolicyClient


class SmolVLAPolicyClient(LearnedPolicyClient):
    name = "smolvla_lerobot_remote"

    def __init__(self, endpoint=None, deployment=None, *, expected_artifact=None, contract_file=None):
        pin = expected_artifact or os.environ["VOLO_VLA_EXPECTED_ARTIFACT"]
        receipt = json.loads(Path(contract_file or os.environ["VOLO_SMOLVLA_CONTRACT"]).read_text())
        if receipt["artifact_identity"] != pin or receipt["model_contract"]["family"] != "smolvla":
            raise ValueError("SmolVLA model contract does not describe the requested checkpoint")
        super().__init__(
            endpoint,
            deployment or os.getenv("VOLO_VLA_DEPLOYMENT", "smolvla"),
            expected_artifact=pin,
            unit_profile=LEGACY_PROFILE,
            action_timeout_s=30.0,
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
        except BaseException:
            self.close()
            raise
