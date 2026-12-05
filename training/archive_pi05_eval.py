"""Archive a reaudited native PI0.5 seven-layout run and serving descriptor."""
import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path

from publish_pi05 import SLOTS, private_put

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "teacher"))
from eval_alternative import audit


def archive_eval(run, contract, output):
    result = audit(run)
    receipt = json.loads(contract.read_bytes())
    updates = result["optimizer_updates"]
    if (updates not in (0, *SLOTS) or result["execution_device"] != "cuda" or result["trials"] != 7 or
        result["teacher_actions"] != 0 or result["cohort"] != "pi05_development" or
        result["artifact_identity"] != receipt["artifact_identity"] or result["model_contract"] != receipt["model_contract"] or
        receipt["optimizer_updates"] != updates or [x["layout_id"] for x in result["layouts"]] != list(range(7))):
        raise ValueError("Run is outside the matched PI0.5 physical study")
    output.mkdir(parents=True, exist_ok=True)
    audit_bytes = (json.dumps(result, indent=2) + "\n").encode()
    files = {"audit.json": audit_bytes, "serving-contract.json": contract.read_bytes(), "run/run.json": (run / "run.json").read_bytes()}
    for row in result["layouts"]:
        key = "layout-" + str(row["layout_id"])
        for name in ("metadata.json", "final_state.npz", "episode.mcap"):
            data = (run / key / name).read_bytes()
            if name == "episode.mcap" and hashlib.sha256(data).hexdigest() != row["mcap_sha256"]:
                raise ValueError("MCAP differs from the reaudited trial")
            files[f"run/{key}/{name}"] = data
    folder = "zero-update" if not updates else f"update-{updates:06d}"
    bundle = output / f"{folder}-teacher-off.zip"
    if not bundle.exists():
        with zipfile.ZipFile(bundle, "x") as z:
            for name, data in sorted(files.items()):
                z.writestr(zipfile.ZipInfo(name), data)
    with zipfile.ZipFile(bundle) as z:
        if set(z.namelist()) != set(files) or any(z.read(n) != d for n, d in files.items()):
            raise ValueError("Archive member changed")
    prefix = folder + "/evaluation/"
    doc = {"artifact_identity": receipt["artifact_identity"], "optimizer_updates": updates,
           "successes": result["successes"], "trials": result["trials"],
           "audit_sha256": hashlib.sha256(audit_bytes).hexdigest(), "archive": private_put(bundle, prefix + "teacher-off.zip")}
    path = output / f"{folder}-teacher-off-receipt.json"
    path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(private_put(path, prefix + "receipt.json")), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "contract", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    archive_eval(args.run, args.contract, args.output)
