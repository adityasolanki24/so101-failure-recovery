"""Interactive physical VLA session. Model loading and warmup precede arming."""

import json
import os
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from .hardware import HardwareMapping, SO101Arm, preflight, run_policy


def make_source(args, mapping):
    shared = dict(
        endpoint=args.endpoint,
        deployment=args.deployment,
        expected_artifact=mapping.values["artifact_identity"],
        coordinate_space="hardware",
    )
    if args.vla == "groot":
        from .learned_client import LearnedPolicyClient

        return LearnedPolicyClient(
            **shared, unit_profile=mapping.values["unit_profile"]
        )
    if args.vla == "smolvla":
        from .smolvla_client import SmolVLAPolicyClient

        return SmolVLAPolicyClient(**shared, contract_file=args.model_contract)
    from .pi05_client import Pi05PolicyClient

    return Pi05PolicyClient(**shared, contract_file=args.model_contract)


def cmd_run_arm(args):
    from so101_interface import InterfaceConfig

    config = InterfaceConfig.load(args.hardware_config)
    if args.check_only:
        arm = SO101Arm(config)
        try:
            arm.connect()
            report = arm.readiness()
            print(json.dumps(report, indent=2))
            return report
        finally:
            arm.close()
    if not args.instruction or not args.policy_map:
        raise ValueError(
            "run-arm requires --instruction and --policy-map (or use --check-only)"
        )
    if not sys.stdin.isatty():
        raise RuntimeError(
            "Physical VLA control requires an interactive terminal for movement confirmation"
        )
    mapping = HardwareMapping.load(args.policy_map)
    arm = SO101Arm(config, cameras=mapping.cameras)
    source, handed_to_controller = None, False
    folder = Path(args.out) / (args.run_id or ("arm-" + uuid.uuid4().hex))
    folder.mkdir(parents=True, exist_ok=False)
    metadata = {
        "schema": "so101.hardware-run.v1",
        "started_at": datetime.now(timezone.utc).isoformat(),
        "instruction": args.instruction,
        "mapping": mapping.values,
        "status": "preflight",
        "units": ["degrees"] * 5 + ["percent"],
        "task_success": None,
        "hardware_action_log": config.action_log,
    }
    try:
        with (folder / "policy.jsonl").open("x", encoding="utf-8") as trace:

            def emit(event):
                trace.write(
                    json.dumps(
                        {"monotonic": time.monotonic(), **event}, allow_nan=False
                    )
                    + "\n"
                )
                trace.flush()

            arm.connect()
            # Validate the arm before opening any cloud policy session.
            mapping.validate_robot(arm)
            if (
                not 0 < args.max_action_age <= config.command_timeout_s
                or not 0 < args.duration <= 300
            ):
                raise ValueError(
                    "Action age must fit the hardware timeout; duration must be in (0,300]"
                )
            source = make_source(args, mapping)
            metadata["policy"] = source.metadata
            metadata["preflight"] = preflight(
                arm, source, mapping, args.instruction, args.max_action_age
            )
            print(json.dumps(metadata["preflight"], indent=2))
            print(
                f"Policy loaded. Recording: {folder}\n"
                "Clear the workspace and keep motor-power cutoff accessible. Stop disables torque; the arm can fall.\n"
                "Ctrl+C stops; on Windows, Space / Q / Escape also stops.",
                flush=True,
            )
            confirmation = input(
                f"Type MOVE {config.robot_id} to enable this VLA session: "
            )
            # Recheck after the operator's potentially long pause.
            mapping.validate_robot(arm)
            arm.robot.arm(confirmation)
            metadata["status"] = "running"
            handed_to_controller = True

            def should_stop():
                if os.name != "nt":
                    return False
                from so101_interface.keyboard import STOP_KEYS, read_windows_keys

                return any(key in STOP_KEYS for key in read_windows_keys())

            metadata["result"] = run_policy(
                arm,
                source,
                mapping,
                args.instruction,
                duration_s=args.duration,
                max_age_s=args.max_action_age,
                emit=emit,
                should_stop=should_stop,
            )
            metadata["status"] = "completed"
    except KeyboardInterrupt:
        metadata["status"] = "interrupted"
        raise
    except BaseException as error:
        metadata.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        try:
            arm.close()  # Release owned torque before cloud cleanup or metadata writes.
        except BaseException as error:
            metadata.update(
                status="failed", cleanup_error=f"{type(error).__name__}: {error}"
            )
            raise
        finally:
            try:
                if source is not None and not handed_to_controller:
                    source.close()
            finally:
                metadata["stop_error"] = arm.robot.stop_error
                (folder / "metadata.json").write_text(
                    json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
                )
    print(
        json.dumps(
            {"folder": str(folder), "status": metadata["status"], **metadata["result"]},
            indent=2,
        )
    )
    return metadata
