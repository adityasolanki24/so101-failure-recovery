"""One MCAP file per episode (telemetry, steps, failures, camera frames) plus a metadata.json sidecar.

Alloy ingests MCAP and reads a JSON sidecar whose name contains "metadata" from the same folder, so this
folder can be uploaded as is. Topics (JSON encoding, JSON Schema; images use the Foxglove CompressedImage shape):
  /so101/joint_states   t, q, qd, cmd, load, aperture, cmd_aperture, policy ("vla"|"agent"), step
  /volo/step            step start/end: index, skill, object, target, instruction, policy, status, verdict
  /volo/step_summary    per step and policy: duration_s, path_rad, max_load, mean_abs_load, jerk, ok
  /volo/failure         the FailureRecord
  /camera/overhead, /camera/wrist  frames every few ticks; /volo/snapshot before/after frames of each step
"""
import base64
import json
import time
from pathlib import Path

import numpy as np

SCHEMAS = {
    "/so101/joint_states": "volo.JointState", "/volo/step": "volo.Step", "/volo/step_summary": "volo.StepSummary",
    "/volo/failure": "volo.Failure", "/camera/overhead": "foxglove.CompressedImage",
    "/camera/wrist": "foxglove.CompressedImage", "/volo/snapshot": "foxglove.CompressedImage",
}
IMAGE_SCHEMA = {"type": "object", "properties": {
    "timestamp": {"type": "object", "properties": {"sec": {"type": "integer"}, "nsec": {"type": "integer"}}},
    "frame_id": {"type": "string"}, "format": {"type": "string"},
    "data": {"type": "string", "contentEncoding": "base64"}}}


def jpeg(rgb, quality=80):
    import cv2
    ok, buf = cv2.imencode(".jpg", np.ascontiguousarray(rgb[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes()


def _plain(o):
    if isinstance(o, np.ndarray):
        return [round(float(x), 5) for x in o.ravel()]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    if hasattr(o, "value"):
        return o.value
    return str(o)


class EpisodeLog:
    def __init__(self, folder, episode_id, t0_ns=None):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=False)
        (self.folder / "local").mkdir()
        self.episode_id = episode_id
        self.t0 = t0_ns or time.time_ns()
        self.rows = []        # (topic, t_seconds, payload dict)
        self.snapshots = []

    def ns(self, t):
        return self.t0 + int(t * 1e9)

    def telemetry(self, s, policy, step):
        self.rows.append(("/so101/joint_states", s["t"], {**s, "policy": policy, "step": step}))

    def event(self, topic, t, payload):
        self.rows.append((topic, t, payload))

    def frame(self, camera, t, rgb, topic=None, label=""):
        data = jpeg(rgb)
        ns = self.ns(t)
        self.rows.append((topic or f"/camera/{camera}", t, {
            "timestamp": {"sec": ns // 10**9, "nsec": ns % 10**9}, "frame_id": f"{camera}{label}", "format": "jpeg",
            "data": base64.b64encode(data).decode()}))
        return data

    def snapshot(self, name, t, frames):
        """Before/after frames of a step: into the MCAP and as local jpgs (Alloy uploads only MCAP + JSON)."""
        out = {}
        for cam, rgb in frames.items():
            data = self.frame(cam, t, rgb, topic="/volo/snapshot", label=f":{name}")
            path = self.folder / "local" / f"{name}_{cam}.jpg"
            path.write_bytes(data)
            out[cam] = str(path)
        return {"topic": "/volo/snapshot", "log_time_ns": self.ns(t), "files": out}

    def close(self, metadata):
        from mcap.writer import Writer

        self.rows.sort(key=lambda r: r[1])
        with open(self.folder / "episode.mcap", "wb") as f:
            w = Writer(f)
            w.start(profile="", library="volo-so101")
            channels = {}
            for topic, name in SCHEMAS.items():
                schema = IMAGE_SCHEMA if name.startswith("foxglove") else {"type": "object"}
                sid = w.register_schema(name=name, encoding="jsonschema", data=json.dumps(schema).encode())
                channels[topic] = w.register_channel(topic=topic, message_encoding="json", schema_id=sid)
            for seq, (topic, t, payload) in enumerate(self.rows):
                ns = self.ns(t)
                w.add_message(channel_id=channels[topic], log_time=ns, publish_time=ns, sequence=seq,
                              data=json.dumps(payload, default=_plain).encode())
            w.finish()
        metadata = {**metadata, "episode_id": self.episode_id, "start_time_ns": self.t0,
                    "topics": sorted({r[0] for r in self.rows}), "schema": "volo.so101.v1"}
        (self.folder / "metadata.json").write_text(json.dumps(metadata, indent=2, default=_plain) + "\n")
        return metadata


def read_mcap(path, topics=None):
    """Yield (topic, log_time_ns, dict) from an episode MCAP."""
    from mcap.reader import make_reader

    with open(path, "rb") as f:
        for _, channel, message in make_reader(f).iter_messages(topics=topics):
            yield channel.topic, message.log_time, json.loads(message.data)
