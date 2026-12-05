"""Real MuJoCo capture checks and offline transport fixtures; no account uploads."""

import io
import json
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from foxglove_schemas_protobuf.CompressedImage_pb2 import CompressedImage
from mcap.reader import make_reader
from PIL import Image

from env import World
from harness.llm import LLM
from telemetry import upload
from telemetry.recorder import Clock, Producer, sha256, validate_recording
from telemetry.session import RecoverySession
from tools import RobotTools


def arguments(**changes):
    return SimpleNamespace(
        **{
            "task": "Put the red cube in the box",
            "failure": "missed grasp",
            "manual": True,
            "model": None,
            "seed": 7,
            "no_upload": True,
            "telemetry_hz": 30,
            "camera_hz": 0,
            **changes,
        }
    )


def messages(folder, topic):
    with (folder / "recording.mcap").open("rb") as stream:
        return [
            json.loads(message.data)
            for _, _, message in make_reader(stream).iter_messages(topics=[topic])
        ]


def test_capture_preserves_physics_and_records_actual_commands_and_failed_tools(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("ALLOY_API_KEY", "fixture-never-upload")
    world = World()
    session = RecoverySession(
        arguments(), tmp_path / "work", runs_root=tmp_path / "runs"
    )
    try:
        world.reset(7)
        world.save_snapshot(
            tmp_path / "snapshot",
            task="Put the red cube in the box",
            failure="missed",
            attempted_action="fixture",
            observed_failure="fixture",
        )
        world.data.ctrl[world.aids[0]] = 0.2
        world.advance(80)
        expected = world.integration_state().copy()
        world.restore_snapshot(tmp_path / "snapshot")
        world.telemetry = session
        session.phase("attempt_01")
        session.model_changed(world, "snapshot_restored")
        world.data.ctrl[world.aids[0]] = 0.2
        session.current_call = "attempt_01:1"
        world.advance(80)
        np.testing.assert_array_equal(world.integration_state(), expected)
        # The unknown and rejected requests are retained as failures, too.
        tools = RobotTools(world)
        with pytest.raises(ValueError, match="unavailable_tool"):
            tools.call("fixture-never-upload", [], {})
        with pytest.raises(RuntimeError, match="unreachable_target"):
            tools.call("move_to_pose", [[1, 1, 1]], {})
        # Restore really rewinds sim time; the MCAP timeline must remain monotonic.
        world.restore_snapshot(tmp_path / "snapshot")
        world.advance(20)
        summary = {"status": "manual_failed", "attempts": [{"success": False}]}
        result = session.finish(summary)
        world.telemetry = None
        assert result["recording_complete"], result["recording_issues"]
        assert result["success"] is False
        assert result["training_eligible"] is False
        states = messages(session.folder, "/robot/joint_states")
        assert states[0]["names"] == world.robot_state()["joint_names"]
        assert np.ptp([item["position"][0] for item in states]) > 0.01
        assert (
            result["validation"]["topics"]["/robot/joint_states"]["sim_time_resets"]
            == 1
        )
        commands = messages(session.folder, "/robot/joint_commands")
        assert commands[0]["targets"][0] == 0.2
        assert commands[0]["sequence_id"] == "attempt_01:1"
        assert all(len(item["targets"]) == 6 for item in commands)
        calls = messages(session.folder, "/agent/tool_calls")
        assert any(item["payload"].get("error") == "unavailable_tool" for item in calls)
        assert any(
            "error" in item["payload"]
            for item in calls
            if item["tool_name"] == "move_to_pose"
        )
        assert "fixture-never-upload" not in json.dumps(calls)
    finally:
        world.telemetry = None
        world.close()
        if not session.finished:
            session.finish({"status": "test_failed", "attempts": []})


def test_model_capture_keeps_exact_png_code_and_usage_without_private_fields(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-private-key")
    session = RecoverySession(
        arguments(manual=False, model="fixture-model"),
        tmp_path / "work",
        runs_root=tmp_path / "runs",
    )
    frame = tmp_path / "top.png"
    Image.new("RGB", (12, 8), "red").save(frame)

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self, limit):
            return json.dumps(
                {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "diagnosis": "fixture-private-key",
                                        "code": "observe()",
                                    }
                                ),
                                "reasoning_content": "private-fixture-reasoning",
                            }
                        }
                    ],
                    "usage": {"total_tokens": 12},
                }
            ).encode()

    class Opener:
        def open(self, request, timeout):
            return Response()

    monkeypatch.setattr("urllib.request.build_opener", lambda *args: Opener())
    client = LLM("fixture-model", "https://fixture.invalid/v1")
    client.telemetry = session
    client.generate(
        {"task": "fixture", "authorization": "fixture-private-key"},
        [("failed top", frame)],
        session.run_directory,
    )
    session.finish({"status": "fixture", "attempts": []})
    events = messages(session.folder, "/agent/observations")
    assert events[-1]["payload"]["code"] == "observe()"
    assert events[-1]["payload"]["usage"]["total_tokens"] == 12
    assert "fixture-private-key" not in json.dumps(events)
    assert "private-fixture-reasoning" not in json.dumps(events)
    with (session.folder / "recording.mcap").open("rb") as stream:
        images = list(
            make_reader(stream).iter_messages(topics=["/agent/model_inputs/image_00"])
        )
    assert CompressedImage.FromString(images[0][2].data).data == frame.read_bytes()


def test_real_camera_images_survive_snapshot_rebinding(tmp_path):
    world = World()
    session = RecoverySession(
        arguments(camera_hz=5), tmp_path / "work", runs_root=tmp_path / "runs"
    )
    try:
        world.telemetry = session
        world.reset(7)
        world.save_snapshot(
            tmp_path / "snapshot",
            task="Put the red cube in the box",
            failure="fixture",
            attempted_action="fixture",
            observed_failure="fixture",
        )
        world.restore_snapshot(tmp_path / "snapshot")
        world.advance(45)
        world.telemetry = None
        result = session.finish(
            {"status": "manual_failed", "attempts": [{"success": False}]}
        )
        assert "validation" in result, result
        with (session.folder / "recording.mcap").open("rb") as stream:
            for topic in ("/camera/overhead", "/camera/wrist"):
                images = list(make_reader(stream).iter_messages(topics=[topic]))
                assert len(images) >= 2
                for _, _, message in images:
                    frame = CompressedImage.FromString(message.data)
                    with Image.open(io.BytesIO(frame.data)) as decoded:
                        assert decoded.size == (320, 240)
                stream.seek(0)
        assert len(result["segments"]) == 2
    finally:
        world.telemetry = None
        world.close()
        if not session.finished:
            session.finish({"status": "test_failed", "attempts": []})


def test_interrupted_run_finalizes_without_network(tmp_path, monkeypatch):
    from harness import runner

    def interrupt(**kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(runner, "World", interrupt)
    monkeypatch.setattr("telemetry.session.ROOT", tmp_path)
    monkeypatch.setattr(upload, "ROOT", tmp_path)
    args = arguments(output=tmp_path / "logs")
    summary, code = runner.run(args)
    assert code == 130 and summary["status"] == "interrupted"
    assert summary["alloy"]["state"] == "local_only"
    metadata = json.loads(
        (Path(summary["alloy"]["folder"]) / "metadata.json").read_text()
    )
    assert metadata["recording_complete"] is False
    assert metadata["success"] is None
    assert metadata["termination_reason"] == "interrupted"


def test_runner_uploads_only_after_simulator_closes(tmp_path, monkeypatch):
    from harness import runner

    state = {"closed": False}
    store = FakeStorage()
    store.fail_once = False

    def world_factory(**kwargs):
        world = World(**kwargs)
        original_close = world.close

        def close():
            original_close()
            state["closed"] = True

        world.close = close
        return world

    def connect(**kwargs):
        assert state["closed"], "Upload began before simulation/rendering closed"
        return nullcontext(store)

    monkeypatch.setattr(runner, "World", world_factory)
    # Deliberate execution failure fixture; scenario construction uses real physics.
    monkeypatch.setattr(
        runner,
        "execute",
        lambda *args, **kwargs: {"completed": False, "error": "fixture abort"},
    )
    monkeypatch.setattr(
        upload, "configuration", lambda: ("https://fixture.invalid", "fixture-key")
    )
    monkeypatch.setattr("alloy.storage.connect", connect)
    monkeypatch.setattr(upload, "ROOT", tmp_path)
    monkeypatch.setattr("telemetry.session.ROOT", tmp_path)
    args = arguments(
        no_upload=False,
        output=tmp_path / "logs",
        snapshot=None,
        dataset_dir=None,
        timeout=90,
        max_calls=60,
        max_steps=18000,
        test_seeds=None,
    )
    summary, code = runner.run(args)
    assert code == 3 and summary["status"] == "manual_failed"
    assert summary["alloy"]["state"] == "uploaded"
    assert len(store.files) == 2
    metadata = json.loads(
        (Path(summary["alloy"]["folder"]) / "metadata.json").read_text()
    )
    assert metadata["recording_complete"] and metadata["success"] is False


class FakeStorage:
    def __init__(self):
        self.files = {}
        self.fail_once = True
        self.uploads = 0

    def list_files(self, *, path, **kwargs):
        prefix = f"uploads/sdk-uploads/{path}/"
        return SimpleNamespace(
            files=[
                SimpleNamespace(key=key, size=len(value))
                for key, value in self.files.items()
                if key.startswith(prefix)
            ],
            next_token=None,
        )

    def upload_folder(self, folder, *, path, overwrite):
        self.uploads += 1
        self.upload_file(Path(folder) / "metadata.json", path=path, overwrite=overwrite)
        if self.fail_once:
            self.fail_once = False
            raise ConnectionError("fixture network interruption")
        self.upload_file(
            Path(folder) / "recording.mcap", path=path, overwrite=overwrite
        )

    def upload_file(self, local, *, path, overwrite):
        key = f"uploads/sdk-uploads/{path}/{Path(local).name}"
        assert not overwrite and key not in self.files
        self.files[key] = Path(local).read_bytes()

    def download_file(self, key, destination):
        Path(destination).write_bytes(self.files[key])


def test_failed_transfer_resumes_and_conflicts_never_overwrite(tmp_path, monkeypatch):
    monkeypatch.setattr(
        upload, "configuration", lambda: ("https://fixture.invalid", "fixture-key")
    )
    session = RecoverySession(
        arguments(), tmp_path / "work", runs_root=tmp_path / "runs"
    )
    session.finish({"status": "interrupted", "attempts": []})
    digest = sha256(session.folder / "recording.mcap")
    store = FakeStorage()
    kwargs = {
        "manifests": tmp_path / "manifests",
        "attempts": 1,
        "connect": lambda **kwargs: nullcontext(store),
    }
    first = upload.enqueue_and_upload(session.folder, **kwargs)
    assert first["state"] == "retry_pending"
    assert sha256(session.folder / "recording.mcap") == digest
    second = upload.enqueue_and_upload(session.folder, **kwargs)
    assert second["state"] == "uploaded" and second["remote_sha256_verified"]
    assert store.uploads == 1 and len(store.files) == 2
    key = next(iter(store.files))
    store.files[key] = b"conflicting fixture data"
    third = upload.enqueue_and_upload(session.folder, **kwargs)
    assert third["state"] == "conflict"
    assert store.files[key] == b"conflicting fixture data"


def test_no_upload_has_no_network_calls(tmp_path, monkeypatch):
    session = RecoverySession(
        arguments(), tmp_path / "work", runs_root=tmp_path / "runs"
    )
    summary = {"status": "interrupted", "attempts": []}
    session.finish(summary)
    monkeypatch.setattr(upload, "ROOT", tmp_path)
    monkeypatch.setattr(
        "alloy.storage.connect", lambda **kwargs: pytest.fail("Network was attempted")
    )
    session.upload(summary)
    assert summary["alloy"]["state"] == "local_only"


def test_saved_policy_failure_uploads_after_close(tmp_path, monkeypatch):
    import importlib.util
    import sys

    from telemetry.common import ROOT

    spec = importlib.util.spec_from_file_location(
        "saved_policy_fixture", ROOT / "scripts/record_saved_policy.py"
    )
    replay = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(replay)
    source = tmp_path / "source/attempt_01"
    source.mkdir(parents=True)
    snapshot = source.parent / "failed_state"
    snapshot.mkdir()
    # Protocol fixture, never evidence of an actual LLM success.
    (source / "generated_policy.py").write_text("observe()", encoding="utf-8")
    (source / "llm_response.json").write_text(
        json.dumps(
            {
                "model": "fixture-model",
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {"code": "observe()", "diagnosis": "fixture"}
                            )
                        }
                    }
                ],
            }
        )
    )
    (source / "result.json").write_text(
        json.dumps(
            {
                "success": True,
                "execution": {"completed": True},
                "physical_result": {"success": True},
                "start_fingerprint": "fixture-fingerprint",
            }
        )
    )
    (source / "start.json").write_text("{}")
    (snapshot / "metadata.json").write_text(
        json.dumps(
            {
                "fingerprint": "fixture-fingerprint",
                "seed": 7,
                "task": "Put the red cube in the box",
                "failure": "fixture",
            }
        )
    )
    state = {"closed": False}
    store = FakeStorage()
    store.fail_once = False

    def close():
        state["closed"] = True

    def connect(**kwargs):
        assert state["closed"]
        return nullcontext(store)

    monkeypatch.setattr(
        replay, "World", lambda **kwargs: SimpleNamespace(telemetry=None, close=close)
    )
    monkeypatch.setattr(replay, "dataset_class", lambda: None)
    monkeypatch.setattr(
        replay,
        "run_attempt",
        lambda *args, **kwargs: (
            {
                "success": False,
                "execution": {"completed": False},
                "physical_result": {"success": False},
            },
            [],
        ),
    )
    monkeypatch.setattr(
        upload, "configuration", lambda: ("https://fixture.invalid", "fixture-key")
    )
    monkeypatch.setattr("alloy.storage.connect", connect)
    monkeypatch.setattr(upload, "ROOT", tmp_path)
    monkeypatch.setattr("telemetry.session.ROOT", tmp_path)
    output = tmp_path / "replays"
    monkeypatch.setattr(
        sys, "argv", ["record_saved_policy.py", str(source), "--output", str(output)]
    )
    with pytest.raises(SystemExit, match="Replay failed physical verification"):
        replay.main()
    summary = json.loads(next(output.glob("*/summary.json")).read_text())
    assert summary["alloy"]["state"] == "uploaded"
    assert len(store.files) == 2


def test_queue_overflow_and_truncation_are_explicit(tmp_path):
    producer = Producer(tmp_path / "parts", "fixture", Clock(), capacity=1)
    for i in range(2000):
        producer.json("/task/events", {"event": "fixture", "payload": {"i": i}})
    producer.close()
    assert producer.dropped["/task/events"] > 0
    validate_recording(producer.path)
    truncated = tmp_path / "truncated.mcap"
    truncated.write_bytes(producer.path.read_bytes()[:80])
    with pytest.raises(Exception):
        validate_recording(truncated)
