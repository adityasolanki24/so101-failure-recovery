"""Six-joint native PI0.5 endpoint with a checkpoint and dataset-bound calibration contract."""
import json
import os
from pathlib import Path

from .learned_client import LEGACY_PROFILE, LearnedPolicyClient


class Pi05PolicyClient(LearnedPolicyClient):
    name = "pi05_lerobot_remote"

    def __init__(self, endpoint=None, deployment=None, *, expected_artifact=None, contract_file=None,
                 coordinate_space="simulation"):
        pin = expected_artifact or os.environ["VOLO_VLA_EXPECTED_ARTIFACT"]
        receipt = json.loads(Path(contract_file or os.environ["VOLO_PI05_CONTRACT"]).read_bytes())
        contract = receipt["model_contract"]
        if (receipt["artifact_identity"] != pin or contract["family"] != "pi05"
                or contract["camera_slots"] != ["overhead", "wrist", "masked"] or contract["horizon"] != 50):
            raise ValueError("Expected the pinned native two-camera PI0.5 artifact")
        super().__init__(endpoint, deployment or os.getenv("VOLO_VLA_DEPLOYMENT", "pi05"),
                         expected_artifact=pin, unit_profile=LEGACY_PROFILE, action_timeout_s=180,
                         coordinate_space=coordinate_space)
        try:
            if (self.metadata["artifact_identity"] != pin or self.metadata["horizon"] != 50
                    or self.metadata["unit_profile_sha256"] != contract["unit_profile_sha256"]
                    or self.metadata["instance"] != receipt["server_instance"]):
                raise ValueError("Discovery differs from the PI0.5 receipt")
            self.metadata.update(model_contract=contract, execution_device=receipt["execution_device"],
                                 optimizer_updates=receipt["optimizer_updates"])
        except BaseException:
            self.close()
            raise
