"""Package ASPIRE demonstrations and model-authored recovery trials for Alloy review."""
import argparse
import base64
import hashlib
from io import BytesIO
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

import numpy as np
from mcap.writer import Writer
from PIL import Image
from so101_recovery.volo.episode_log import IMAGE_SCHEMA
from so101_recovery.volo.teacher_off_eval import sha


def build(source, output):
    manifest = json.loads((source / "manifest.json").read_text())
    branch = manifest["schema"] == "so101.grasp_branch_demo.v1"
    live = branch or manifest["schema"] == "so101.live_model_aspire_recovery.v1"
    if manifest["split"] != "development" or not (live or (manifest["schema"] == "so101.aspire_pick.v1" and manifest["approved"])):
        raise ValueError("Expected an ASPIRE development demonstration or a recorded model-authored recovery")
    ticks = manifest["teacher_ticks"] if live else manifest["ticks"]
    base_sha = manifest["source"]["source_mcap_sha256"] if live else manifest["baseline"]["mcap_sha256"]
    if ticks < 1:
        raise ValueError("No recorded actions")
    for name, checksum in manifest["sha256"].items():
        if sha(source / name) != checksum:
            raise ValueError(f"Source hash mismatch for {name}")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / source.name
        stage.mkdir()
        shutil.copyfile(source / "manifest.json", stage / "manifest.json")
        with zipfile.ZipFile(stage / "source.zip", "x", zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
            if live:
                public = ("manifest.json", "authorship.json", "failure.json", "failure_overhead.png", "failure_wrist.png",
                          "response.json", "prompt.txt", "program.py", "aspire_trace.json", "rgb_sha256.json",
                          "physics.npy", "transitions.npz", "v3_final_state.npz")
                if branch:
                    public = ("manifest.json", "authorship.json", "failure.json", "response.json", "program.py",
                              "aspire_trace.json", "rgb_sha256.json", "physics.npy", "transitions.npz", "takeover.npz")
                paths = [source / name for name in public]
            else:
                paths = sorted(f for f in source.rglob("*") if f.is_file())
            for path in paths:
                archive.write(path, path.relative_to(source))
        numeric = {"type": "array", "items": {"type": "number"}}
        scalar = {"type": "number"}
        reference = {"type": "string"}
        outcome_schema = {"layout_id": {"type": "integer"}, "source_manifest_sha256": reference, "base_mcap_sha256": reference,
                          "ticks": {"type": "integer"}, "first_pick": {"type": "boolean"}, "lift_m": scalar, "hold_s": scalar}
        outcome = {"layout_id": manifest["layout_id"], "first_pick": not live,
                   "source_manifest_sha256": sha(source / "manifest.json"), "base_mcap_sha256": base_sha,
                   "lift_m": manifest["verdict"]["lift_m"], "hold_s": manifest["verdict"]["hold_s"], "ticks": ticks}
        if live:
            outcome_schema.update(success={"type": "boolean"}, model=reference, reason=reference, program_sha256=reference)
            outcome.update(success=manifest["verdict"]["success"], model=manifest["model"], reason=manifest["verdict"]["reason"],
                           program_sha256=manifest["sha256"]["program.py"])
            pixels = json.loads((source / "rgb_sha256.json").read_bytes())
        action_schema = {"tick": {"type": "integer"}, "state_rad": numeric, "applied_action_rad": numeric,
                         "requested_action_rad": numeric, "observation_time_s": scalar, "action_end_time_s": scalar}
        with (stage / "review.mcap").open("xb") as stream, np.load(source / "transitions.npz", allow_pickle=False) as data:
            writer = Writer(stream, enable_crcs=True)
            writer.start(library="so101-aspire-review")
            channels = {}
            for topic, name, schema in (
                ("/camera/overhead", "foxglove.CompressedImage", IMAGE_SCHEMA),
                ("/camera/wrist", "foxglove.CompressedImage", IMAGE_SCHEMA),
                ("/so101/review/teacher_action", "so101.AspireAction", {"type": "object", "properties": action_schema}),
                ("/so101/review/outcome", "so101.AspireOutcome", {"type": "object", "properties": outcome_schema}),
            ):
                sid = writer.register_schema(name, "jsonschema", json.dumps(schema).encode())
                channels[topic] = writer.register_channel(topic, "json", sid)

            def record(topic, ns, tick, payload):
                writer.add_message(channels[topic], ns, json.dumps(payload, allow_nan=False).encode(), ns, sequence=tick)

            for i in range(ticks):
                start, end = float(data["observation_time_s"][i]), float(data["action_end_time_s"][i])
                start_ns, end_ns = round(start * 1e9), round(end * 1e9)
                for camera in ("overhead", "wrist"):
                    frame = f"{camera}/frame_{i:06d}.png"
                    encoded = (source / frame).read_bytes()
                    if live:
                        with Image.open(BytesIO(encoded)) as img:
                            if img.mode != "RGB" or hashlib.sha256(img.tobytes()).hexdigest() != pixels[i][frame]:
                                raise ValueError(f"Recorded camera pixels differ for {frame}")
                    record(f"/camera/{camera}", start_ns, i, {"frame_id": camera, "format": "png",
                           "timestamp": {"sec": start_ns // 10**9, "nsec": start_ns % 10**9},
                           "data": base64.b64encode(encoded).decode("ascii")})
                record("/so101/review/teacher_action", end_ns, i, {"tick": i, "observation_time_s": start, "action_end_time_s": end,
                       "requested_action_rad": data["requested_action"][i].tolist(), "applied_action_rad": data["action"][i].tolist(),
                       "state_rad": data["observation.state"][i].tolist()})
            record("/so101/review/outcome", end_ns, 0, outcome)
            writer.finish()
        files = {f.name: {"sha256": sha(f), "bytes": f.stat().st_size} for f in sorted(stage.iterdir())}
        (stage / "checksums.json").write_text(json.dumps(files, indent=2) + "\n", encoding="utf8")
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.source, args.output)
