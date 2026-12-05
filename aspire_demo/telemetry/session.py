"""One immutable diagnostic episode per invocation, including all recovery attempts."""

import hashlib
import json
import os
import subprocess
from pathlib import Path
from uuid import uuid4

# Preserve the demo's backend initialization order on direct session imports.
from env.world import REVISION

# isort: split
import mujoco
import numpy as np

from .capture import TelemetryCapture
from .common import ROOT, write_json
from .recorder import Clock, Producer, merge_recordings, validate_recording


class RecoverySession:
    def __init__(self, args, run_directory, *, runs_root=None):
        self.id = str(uuid4())
        self.run_directory = Path(run_directory)
        self.folder = (Path(runs_root) if runs_root else ROOT / "runs") / self.id
        self.folder.mkdir(parents=True, exist_ok=False)
        self.clock = Clock()
        self.parts = self.run_directory / "telemetry-parts"
        self.producer = Producer(self.parts, "aspire", self.clock)
        self.numeric_hz = getattr(args, "telemetry_hz", 30)
        self.camera_hz = getattr(args, "camera_hz", 5)
        # CLI always supplies this flag. Programmatic/test callers default local-only.
        self.disabled = getattr(args, "no_upload", True)
        self.model_id = (
            None
            if args.manual
            else getattr(args, "model", None) or os.getenv("LLM_MODEL")
        )
        self.stage = "startup"
        self.current_call = None
        self.tool_requests = 0
        self.capture = None
        self.capture_stage = None
        self.last_command_tick = None
        self.last_command = None
        self.segments = []
        self.issues = []
        self.capture_failed = False
        self.finished = False
        revision = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
        )
        digest = hashlib.sha256()
        for directory in ("telemetry", "harness", "env", "tools", "demo"):
            for path in sorted((ROOT / directory).rglob("*.py")):
                digest.update(str(path.relative_to(ROOT)).encode())
                digest.update(path.read_bytes())
        self.metadata = {
            "schema_version": "so101.aspire.alloy.v1",
            "episode_id": self.id,
            "robot_id": "so101-aspire-sim",
            "backend": "mujoco",
            "mujoco_version": mujoco.__version__,
            "asset_revision": REVISION,
            "controller": "manual" if args.manual else "llm_recovery",
            "model_id": self.model_id,
            "task": args.task,
            "failure_description": args.failure,
            "seed": getattr(args, "seed", 7),
            "start_unix_ns": self.clock.epoch_ns,
            "clock": self.clock.as_dict(),
            "git_revision": revision.stdout.strip()
            if revision.returncode == 0
            else None,
            "source_sha256": digest.hexdigest(),
            "requested_rates_hz": {
                "numeric": self.numeric_hz,
                "camera": self.camera_hz,
            },
            "clock_semantics": "monotonic mapped to Unix; sim_time may rewind on explicit snapshot events",
            "training_eligible": False,
            "training_note": "Diagnostic session mixes scenario, attempts and verification; use verified LeRobot exports for training",
            "mission_verified": False,
            "success": None,
        }
        self.event("run_start", self.metadata)

    def event(self, event, payload=None):
        self.producer.json(
            "/task/events",
            {"event": event, "payload": {"stage": self.stage, **(payload or {})}},
        )

    def phase(self, name, **payload):
        self.stage = str(name)
        self.event("phase", payload)

    def error(self, error):
        self.capture_failed = True
        detail = self.producer.sanitizer.text(f"{type(error).__name__}: {error}")
        self.issues.append({"stage": self.stage, "error": detail})
        self.producer.json(
            "/recording/status",
            {
                "event": "capture_error",
                "payload": {"error": detail, "stage": self.stage},
            },
        )

    def _close_capture(self):
        if self.capture is not None:
            if self.capture.cameras is not None:
                self.capture.cameras.close()
                if self.capture.cameras.dropped or self.capture.cameras.error:
                    self.issues.append(
                        {
                            "camera_drops": self.capture.cameras.dropped,
                            "camera_error": self.capture.cameras.error,
                            "stage": self.capture_stage,
                        }
                    )
            self.capture = None

    def model_changed(self, world, reason, **payload):
        try:
            self._close_capture()
            self.last_command = self.last_command_tick = None
            self.event(
                reason,
                {"seed": world.seed, "sim_time": float(world.data.time), **payload},
            )
            self.segments.append(
                {
                    "event": reason,
                    "stage": self.stage,
                    "seed": world.seed,
                    "timestamp_ns": self.clock.stamp(),
                    "sim_time": float(world.data.time),
                }
            )
        except Exception as error:
            self.error(error)

    def before_step(self, world):
        if self.capture_failed:
            return
        try:
            if self.capture is None:
                self.capture_stage = self.stage
                self.capture = TelemetryCapture(
                    world.model,
                    self.producer,
                    telemetry_hz=self.numeric_hz,
                    camera_hz=self.camera_hz,
                )
            command = world.data.ctrl[world.aids].copy()
            tick = int((float(world.data.time) + 1e-9) * 20)
            if (
                tick != self.last_command_tick
                or self.last_command is None
                or not np.array_equal(command, self.last_command)
            ):
                self.capture.command(world.data, sequence_id=self.current_call)
                self.last_command, self.last_command_tick = command, tick
            self.capture.sample(world.data)
        except Exception as error:
            self.error(error)

    def after_step(self, world):
        if self.capture is not None and not self.capture_failed:
            try:
                self.capture.sample(world.data)
            except Exception as error:
                self.error(error)

    def new_call_id(self):
        self.tool_requests += 1
        return f"{self.stage}:{self.tool_requests}"

    def tool(self, event, name, call_id, payload):
        if event == "tool_call":
            self.current_call = call_id
        self.producer.json(
            "/agent/tool_calls",
            {
                "event": event,
                "model_id": self.model_id,
                "call_id": call_id,
                "tool_name": name,
                "sequence_id": call_id,
                "payload": {"stage": self.stage, **payload},
            },
        )
        if event != "tool_call":
            self.current_call = None

    def model_request(self, model, context, images, contract):
        self.model_id = self.metadata["model_id"] = model
        self.producer.json(
            "/agent/observations",
            {
                "event": "model_request",
                "model_id": model,
                "payload": {
                    "stage": self.stage,
                    "context": context,
                    "tool_contract": contract,
                },
            },
        )
        for index, (label, path) in enumerate(images):
            content = Path(path).read_bytes()
            stamp = self.clock.stamp()
            topic = f"/agent/model_inputs/image_{index:02d}"
            self.producer.image(topic, content, stamp, str(label), format="png")
            self.producer.json(
                "/agent/observations",
                {
                    "event": "model_image",
                    "model_id": model,
                    "payload": {
                        "stage": self.stage,
                        "topic": topic,
                        "label": label,
                        "sha256": hashlib.sha256(content).hexdigest(),
                        "image_timestamp_ns": stamp,
                        "timestamp_semantics": "retrieved for this model request; original image may be from an earlier attempt",
                    },
                },
            )

    def model_output(self, candidate, usage=None):
        self.producer.json(
            "/agent/observations",
            {
                "event": "model_output",
                "model_id": self.model_id,
                "payload": {
                    "stage": self.stage,
                    "code": candidate["code"],
                    "diagnosis": candidate["diagnosis"],
                    "usage": usage,
                },
            },
        )

    def finish(self, summary):
        if self.finished:
            return self.metadata
        self.finished = True
        self._close_capture()
        attempts = summary.get("attempts", [])
        self.metadata.update(
            end_unix_ns=self.clock.stamp(),
            termination_reason=summary.get("status", "runtime_blocked"),
            success=any(attempt["success"] for attempt in attempts)
            if attempts
            else None,
            failure_reason=summary.get("error"),
            snapshot_fingerprint=summary.get("snapshot_fingerprint"),
            seed=summary.get("seed", self.metadata["seed"]),
            segments=self.segments,
            summary=summary,
        )
        self.metadata["duration_seconds"] = (
            self.metadata["end_unix_ns"] - self.clock.epoch_ns
        ) / 1e9
        self.event(
            "run_end",
            {
                "status": self.metadata["termination_reason"],
                "success": self.metadata["success"],
            },
        )
        self.producer.close()
        status = json.loads((self.parts / "aspire.status.json").read_text())
        if status["error"] or not status["closed"] or any(status["dropped"].values()):
            self.issues.append(status)
        destination = self.folder / "recording.mcap.partial"
        try:
            merge_recordings(
                [self.producer.path],
                destination,
                metadata=self.producer.sanitizer.clean(self.metadata),
            )
            report = validate_recording(destination)
            required = {
                "/task/events",
                "/robot/joint_states",
                "/robot/joint_commands",
                "/robot/end_effector",
                "/robot/gripper",
                "/sim/ground_truth",
            }
            if self.camera_hz:
                required.update(("/camera/overhead", "/camera/wrist"))
            missing = sorted(required - report["topics"].keys())
            if missing:
                self.issues.append({"missing_topics": missing})
            self.metadata.update(
                validation=report,
                recording_complete=not self.issues,
                recording_issues=self.issues,
            )
            destination.replace(self.folder / "recording.mcap")
        except Exception as error:
            self.error(error)
            self.metadata.update(recording_complete=False, recording_issues=self.issues)
        self.metadata = self.producer.sanitizer.clean(self.metadata)
        write_json(self.folder / "metadata.json", self.metadata)
        summary["alloy"] = {
            "episode_id": self.id,
            "folder": str(self.folder),
            "recording_complete": self.metadata["recording_complete"],
        }
        return self.metadata

    def upload(self, summary):
        from .upload import enqueue_and_upload

        if not (self.folder / "recording.mcap").exists():
            summary["alloy"]["state"] = "recording_failed"
            return
        try:
            manifest = enqueue_and_upload(self.folder, disabled=self.disabled)
            summary["alloy"].update(
                state=manifest["state"],
                path=manifest["path"],
                error=manifest.get("error"),
            )
        except Exception as error:
            summary["alloy"].update(
                state="retry_pending", error=self.producer.sanitizer.text(str(error))
            )
