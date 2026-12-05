"""Bounded local MCAP writers; merge producer files only after control has stopped."""

import hashlib
import heapq
import io
import json
import queue
import threading
import time
from collections import Counter
from pathlib import Path

from foxglove_schemas_protobuf.CompressedImage_pb2 import CompressedImage
from jsonschema import Draft7Validator
from mcap.reader import make_reader
from mcap.writer import Writer
from mcap_protobuf.schema import register_schema
from PIL import Image

from .common import write_json
from .privacy import Sanitizer
from .telemetry_schema import SCHEMAS


class Clock:
    def __init__(self, epoch_ns=None, monotonic_ns=None):
        self.monotonic_ns = (
            time.monotonic_ns() if monotonic_ns is None else monotonic_ns
        )
        self.epoch_ns = time.time_ns() if epoch_ns is None else epoch_ns

    def stamp(self) -> int:
        return self.epoch_ns + time.monotonic_ns() - self.monotonic_ns

    def as_dict(self):
        return {"epoch_ns": self.epoch_ns, "monotonic_ns": self.monotonic_ns}


class Producer:
    def __init__(self, directory: Path, source: str, clock: Clock, capacity=4096):
        self.directory, self.source, self.clock = directory, source, clock
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / f"{source}.mcap"
        self.partial = self.path.with_suffix(".mcap.partial")
        self.queue = queue.Queue(maxsize=capacity)
        self.dropped = Counter()
        self.error = None
        self.closed = False
        self.sequence = 0
        self.lock = threading.Lock()
        self.sanitizer = Sanitizer()
        self.ready = threading.Event()
        self.thread = threading.Thread(
            target=self._write, daemon=True, name=f"mcap-{source}"
        )
        self.thread.start()
        if not self.ready.wait(15) or self.error:
            raise RuntimeError(f"MCAP writer could not start: {self.error}")

    def json(self, topic: str, fields: dict, *, sim_time=None, timestamp_ns=None):
        with self.lock:
            stamp = self.clock.stamp() if timestamp_ns is None else timestamp_ns
            self.sequence += 1
            payload = {
                "timestamp_ns": stamp,
                "elapsed_ns": stamp - self.clock.epoch_ns,
                "source": self.source,
                "source_sequence": self.sequence,
                "sim_time": sim_time,
                **self.sanitizer.clean(fields),
            }
            data = json.dumps(payload, allow_nan=False, default=str).encode()
            self._enqueue((topic, "json", stamp, self.sequence, data))

    def image(
        self, topic: str, jpeg: bytes, timestamp_ns: int, camera: str, format="jpeg"
    ):
        message = CompressedImage(frame_id=camera, data=jpeg, format=format)
        message.timestamp.FromNanoseconds(timestamp_ns)
        with self.lock:
            self.sequence += 1
            self._enqueue(
                (
                    topic,
                    "protobuf",
                    timestamp_ns,
                    self.sequence,
                    message.SerializeToString(),
                )
            )

    def _enqueue(self, item):
        if self.closed or self.error:
            self.dropped[item[0]] += 1
            return
        try:
            self.queue.put_nowait(item)
        except queue.Full:
            self.dropped[item[0]] += 1

    def _write(self):
        channels, validators, last_times = {}, {}, {}
        try:
            with self.partial.open("wb") as stream:
                writer = Writer(stream, enable_data_crcs=True)
                writer.start(profile="", library="so101-aspire/telemetry-v1")
                writer.add_metadata(
                    "clock", {k: str(v) for k, v in self.clock.as_dict().items()}
                )
                self.ready.set()
                while (item := self.queue.get()) is not None:
                    topic, encoding, stamp, sequence, data = item
                    if topic not in channels:
                        if encoding == "json":
                            definition = SCHEMAS[topic]
                            validators[topic] = Draft7Validator(definition)
                            schema_id = writer.register_schema(
                                definition["title"],
                                "jsonschema",
                                json.dumps(definition).encode(),
                            )
                        else:
                            schema_id = register_schema(writer, CompressedImage)
                        channels[topic] = writer.register_channel(
                            topic, encoding, schema_id
                        )
                    if encoding == "json":
                        validators[topic].validate(json.loads(data))
                    if stamp < last_times.get(topic, 0):
                        raise ValueError(f"Source clock went backwards on {topic}")
                    last_times[topic] = stamp
                    writer.add_message(channels[topic], stamp, data, stamp, sequence)
                writer.finish()
            self.partial.replace(self.path)
        except Exception as error:
            self.error = self.sanitizer.text(f"{type(error).__name__}: {error}")
            self.ready.set()

    def close(self):
        if self.closed:
            return
        self.closed = True
        # This may wait only after control stops; no disk/network waits in _enqueue.
        if self.thread.is_alive():
            try:
                self.queue.put(None, timeout=15)
            except queue.Full:
                self.error = "Writer queue failed to drain"
            self.thread.join(timeout=30)
        if self.thread.is_alive():
            self.error = "Writer did not stop before finalization timeout"
        write_json(
            self.directory / f"{self.source}.status.json",
            {
                "source": self.source,
                "closed": not self.thread.is_alive(),
                "error": self.error,
                "dropped": dict(self.dropped),
            },
        )


def merge_recordings(parts: list[Path], destination: Path, metadata=None):
    from contextlib import ExitStack

    with ExitStack() as stack:
        streams = [stack.enter_context(path.open("rb")) for path in parts]
        writer = Writer(
            stack.enter_context(destination.open("wb")), enable_data_crcs=True
        )
        writer.start(library="so101-aspire/episode-v1")
        if metadata is not None:
            writer.add_metadata(
                "episode",
                {
                    key: value if isinstance(value, str) else json.dumps(value)
                    for key, value in metadata.items()
                },
            )
        schemas, channels = {}, {}
        iterators = [
            make_reader(stream, validate_crcs=True).iter_messages()
            for stream in streams
        ]
        for definition, channel, message in heapq.merge(
            *iterators,
            key=lambda item: item[2].log_time,
        ):
            if definition is None:
                raise ValueError(f"Missing schema on {channel.topic}")
            schema_key = (definition.name, definition.encoding, definition.data)
            if schema_key not in schemas:
                schemas[schema_key] = writer.register_schema(*schema_key)
            channel_key = (channel.topic, channel.message_encoding, schema_key)
            if channel_key not in channels:
                channels[channel_key] = writer.register_channel(
                    channel.topic,
                    channel.message_encoding,
                    schemas[schema_key],
                    channel.metadata,
                )
            writer.add_message(
                channels[channel_key],
                message.log_time,
                message.data,
                message.publish_time,
                message.sequence,
            )
        writer.finish()


def validate_recording(path: Path) -> dict:
    """Read/decode every message, validate schemas and report actual sampling intervals."""
    topics, validators = {}, {}
    joint_names = None
    camera_sim_times = {}
    with path.open("rb") as stream:
        reader = make_reader(stream, validate_crcs=True)
        summary = reader.get_summary()
        if (
            summary is None
            or not summary.statistics
            or summary.statistics.message_count == 0
        ):
            raise ValueError("MCAP has no readable message summary")
        for definition, channel, message in reader.iter_messages(log_time_order=False):
            if definition is None or not definition.data:
                raise ValueError(f"Channel {channel.topic} has no schema")
            stats = topics.setdefault(
                channel.topic,
                {
                    "messages": 0,
                    "first_ns": message.log_time,
                    "last_ns": message.log_time,
                    "first_sim_time": None,
                    "last_sim_time": None,
                    "largest_gap_seconds": 0.0,
                    "encoding": channel.message_encoding,
                    "schema": definition.name,
                    "sim_time_resets": 0,
                },
            )
            if message.log_time < stats["last_ns"]:
                raise ValueError(f"Nonmonotonic MCAP log time on {channel.topic}")
            stats["largest_gap_seconds"] = max(
                stats["largest_gap_seconds"],
                (message.log_time - stats["last_ns"]) / 1e9,
            )
            stats["messages"] += 1
            stats["last_ns"] = message.log_time
            if channel.message_encoding == "json":
                if definition.id not in validators:
                    validators[definition.id] = Draft7Validator(
                        json.loads(definition.data)
                    )
                validator = validators[definition.id]
                payload = json.loads(message.data)
                validator.validate(payload)
                if (
                    channel.topic == "/recording/status"
                    and payload["event"] == "camera_capture"
                ):
                    camera_sim_times[payload["payload"]["capture_timestamp_ns"]] = (
                        payload["sim_time"]
                    )
                if payload.get("sim_time") is not None:
                    if stats["first_sim_time"] is None:
                        stats["first_sim_time"] = payload["sim_time"]
                    if (
                        stats["last_sim_time"] is not None
                        and payload["sim_time"] < stats["last_sim_time"]
                    ):
                        stats["sim_time_resets"] += 1
                    stats["last_sim_time"] = payload["sim_time"]
                if channel.topic in ("/robot/joint_states", "/robot/joint_commands"):
                    names = payload["names"]
                    if joint_names is not None and names != joint_names:
                        raise ValueError("Joint ordering changed during an episode")
                    joint_names = names
                    fields = (
                        ("position", "velocity", "effort")
                        if channel.topic.endswith("states")
                        else ("targets", "powered")
                    )
                    for field in fields:
                        if len(payload[field]) != len(names):
                            raise ValueError(
                                f"Joint dimensions mismatch: {channel.topic}/{field}"
                            )
            elif definition.name == "foxglove.CompressedImage":
                frame = CompressedImage.FromString(message.data)
                if (
                    frame.format not in ("jpeg", "png")
                    or frame.timestamp.ToNanoseconds() != message.publish_time
                ):
                    raise ValueError("Camera timestamp/encoding mismatch")
                with Image.open(io.BytesIO(frame.data)) as decoded:
                    decoded.verify()
    if not topics:
        raise ValueError("Empty MCAP")
    for stats in topics.values():
        if stats["schema"] == "foxglove.CompressedImage":
            stats["first_sim_time"] = camera_sim_times.get(stats["first_ns"])
            stats["last_sim_time"] = camera_sim_times.get(stats["last_ns"])
            stats["sim_time_resets"] = max(
                item["sim_time_resets"] for item in topics.values()
            )
        wall = (stats["last_ns"] - stats["first_ns"]) / 1e9
        stats["observed_hz_wall"] = (stats["messages"] - 1) / wall if wall > 0 else None
        sim = (
            None
            if stats["first_sim_time"] is None
            else stats["last_sim_time"] - stats["first_sim_time"]
        )
        stats["observed_hz_sim"] = (
            (stats["messages"] - 1) / sim
            if sim and sim > 0 and not stats["sim_time_resets"]
            else None
        )
    return {"readable": True, "topics": topics, "joint_names": joint_names}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
