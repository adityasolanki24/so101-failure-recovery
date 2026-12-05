"""Publish exact-takeover, teacher-off trials and check their indexed verdicts in hosted Alloy."""
import argparse
import json
from pathlib import Path
from urllib.parse import quote

from alloy import storage
from alloy_storage import credentials
from publish_pick_evaluation import file_digest, put, verify_index


def publish(root, prefix):
    run = json.loads((root / "run.json").read_bytes())
    summary = json.loads((root / "summary.json").read_bytes())
    protocol = run["protocol"]
    if (protocol["schema"] not in {"so101.live_lesson_teacher_off.v1", "so101.live_lesson_teacher_off_prefix8.v1"}
            or protocol["teacher_actions"] != 0
            or summary["artifact_identity"] != run["artifact_identity"] or summary["arm"] != run["arm"]
            or len(summary["trials"]) != len(protocol["slots"])):
        raise ValueError("Expected an audited teacher-off arm and all declared trials")
    config = credentials()
    trials = []
    with storage.connect(**config) as store:
        for name in ("run.json", "summary.json"):
            put(store, root / name, prefix)
        for slot, scored in zip(protocol["slots"], summary["trials"], strict=True):
            folder = root / f"trial-{slot}"
            metadata = json.loads((folder / "metadata.json").read_bytes())
            start = json.loads((folder / "started.json").read_bytes())
            if (scored != metadata["result"] or scored["teacher_actions"] or start["slot"] != slot
                    or start["policy"]["artifact_identity"] != run["artifact_identity"]
                    or start["protocol_sha256"] != summary["protocol_sha256"]):
                raise ValueError(f"Trial {slot} differs from its audited arm")
            remote = f"{prefix}/{folder.name}"
            for name in ("started.json", "reset.json", "final_state.npz", "episode.mcap"):
                if metadata["sha256"][name] != file_digest(folder / name):
                    raise ValueError(f"Changed local {folder / name}")
            for name in ("started.json", "reset.json"):
                put(store, folder / name, remote)
            key = put(store, folder / "episode.mcap", remote)
            put(store, folder / "metadata.json", remote)
            indexed = verify_index(config, key, scored)
            encoded = quote(quote(key.removeprefix("uploads/"), safe=""), safe="")
            size = (folder / "episode.mcap").stat().st_size
            trials.append({"slot": slot, **indexed, "mcap_sha256": metadata["sha256"]["episode.mcap"],
                           "inspect": f"https://aus.usealloy.ai/storage/data?modal=inspect&files={encoded}&size={size}"})
    return {"arm": run["arm"], "policy": run["artifact_identity"], "protocol_sha256": summary["protocol_sha256"],
            "successes": summary["successes"], "trials": trials}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("receipt", type=Path)
    p.add_argument("--prefix", required=True)
    args = p.parse_args()
    result = publish(args.run, args.prefix.rstrip("/"))
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.receipt.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    tmp.replace(args.receipt)
    print(result["trials"][0]["inspect"])
