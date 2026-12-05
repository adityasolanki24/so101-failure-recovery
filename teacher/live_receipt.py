"""Verify model authorship, camera observations and source lineage of live ASPIRE trials."""
import argparse
import hashlib
import json
import re
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

import cv2
import numpy as np
from so101_recovery.volo.teacher_off_eval import sha


def package(trials, target, aspire):
    target.mkdir(parents=True, exist_ok=False)
    checked = []
    objects = {}
    for manifest_path in trials.glob("attempt-*/manifest.json"):
        folder = manifest_path.parent
        row = json.loads(manifest_path.read_bytes())
        for name, checksum in row["sha256"].items():
            if sha(folder / name) != checksum:
                raise ValueError(f"Changed recording file {folder / name}")
        auth = json.loads((folder / "authorship.json").read_bytes())
        source = json.loads((folder / "v3_metadata.json").read_bytes())
        events = [json.loads(line) for line in (folder / "codex_events.jsonl").read_bytes().splitlines()]
        messages = [e["item"]["text"] for e in events if e["type"] == "item.completed" and e["item"]["type"] == "agent_message"]
        if (auth["returncode"] != 0 or auth["sandbox"] != "read-only" or events[-1]["type"] != "turn.completed"
                or len(messages) != 1 or json.loads(messages[0]) != json.loads((folder / "response.json").read_bytes())
                or json.loads(messages[0])["program"] != (folder / "program.py").read_text(encoding="utf8")
                or auth["prompt_sha256"] != sha(folder / "prompt.txt") or auth["events_sha256"] != sha(folder / "codex_events.jsonl")
                or source["mcap_sha256"] != sha(folder / "v3_episode.mcap") or source["final_state_sha256"] != sha(folder / "v3_final_state.npz")
                or source["layout_id"] != 2 or source["success"] or source["teacher_actions"] or row["included_in_training"]):
            raise ValueError("Live CLI, original response, source miss or execution program differ")
        for filename, h in auth["image_sha256"].items():
            p = folder / (filename if filename.endswith(".png") else f"failure_{filename}.png")
            if sha(p) != h:
                raise ValueError(f"Changed model input image: {p}")
        physics = np.load(folder / "physics.npy", allow_pickle=False)
        frames = json.loads((folder / "rgb_sha256.json").read_bytes())
        if len(frames) != row["teacher_ticks"] or len(physics) != row["independent_physics_samples"]:
            raise ValueError("Missing recorded sensor or physics samples")
        recorded_names = set(row["sha256"]) | {"manifest.json"}
        for frame in frames:
            for name, h in frame.items():
                rgb = cv2.imread(str(folder / name))[:, :, ::-1]
                if hashlib.sha256(rgb.tobytes()).hexdigest() != h:
                    raise ValueError(f"Recorded RGB differs: {folder / name}")
                recorded_names.add(name)
        for name in sorted(recorded_names):
            objects[folder / name] = folder.name + "/" + name
        checked.append({"trial": folder.name, "verdict": row["verdict"], "model_requested": auth["model_requested"],
                        "cli_version": auth["cli_version"], "cli_usage": events[-1]["usage"], "teacher_ticks": row["teacher_ticks"],
                        "physics_samples": row["independent_physics_samples"], "prompt_sha256": auth["prompt_sha256"],
                        "program_sha256": sha(folder / "program.py"), "manifest_sha256": sha(manifest_path),
                        "source_mcap_sha256": source["mcap_sha256"], "source_snapshot_sha256": source["final_state_sha256"]})
    if not checked:
        raise ValueError("No completed live trials")
    for name in ("LICENSE", "NOTICE"):
        objects[aspire / name] = "ASPIRE/" + name
    for name in ("live_candidate.py", "live_receipt.py"):
        p = Path(__file__).with_name(name)
        objects[p] = "adapter/" + name
    archive = target / "source.zip"
    with ZipFile(archive, "x", compression=ZIP_STORED) as z:
        for p, name in objects.items():
            if p.name in ("codex_events.jsonl", "codex_stderr.txt") and re.search(
                    rb"(?:Bearer\s+[A-Za-z0-9_.-]{20,}|sk-[A-Za-z0-9_-]{20,})", p.read_bytes(), re.I):
                raise ValueError("Private credential-like value in CLI trace")
            z.write(p, name)
    with ZipFile(archive) as z:
        for p, name in objects.items():
            if hashlib.sha256(z.read(name)).hexdigest() != sha(p):
                raise ValueError("Archive readback failed")
    receipt = {"schema": "so101.live_aspire_evidence.v1", "development_layout": 2, "included_in_training": False,
               "trials": sorted(checked, key=lambda t: t["trial"]), "archive_members": len(objects),
               "source_bytes": archive.stat().st_size, "source_sha256": sha(archive)}
    (target / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf8")
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("trials", "target", "aspire"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    package(args.trials, args.target, args.aspire)
