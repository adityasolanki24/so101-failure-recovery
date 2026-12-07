"""Send native trial counts from the second evaluation worker to the shared tracker."""

import argparse
import json
import os
import time
from pathlib import Path

from run_tracker import events, publish


def observe(lab):
    out = lab / "run"
    stream = lab / "shipment"
    stream.mkdir(exist_ok=True)
    timeline = stream / "events.jsonl"
    timeline.touch(exist_ok=True)
    confirmation = out / "reward-confirmation"
    confirmation.mkdir(exist_ok=True)
    evidence = confirmation / "worker-events.jsonl"
    if not evidence.exists():
        os.link(timeline, evidence)
    seen = {(e["data"].get("path"), e["data"].get("done")) for e in events(stream)}
    while not (confirmation / "result.json").exists():
        files = list(out.glob("confirm_*/reward*/trials.json"))
        files += list(out.glob("confirm_*/public-*/trials.json"))
        files += list(confirmation.glob("*/*/trials.json"))
        for path in sorted(files):
            rows = json.loads(path.read_bytes())["trials"]
            count = len(rows) // 8 * 8
            loc = path.parent.relative_to(out).as_posix()
            if not count or (loc, count) in seen:
                continue
            t = rows[count - 1]
            publish(
                stream,
                "evaluate",
                "running",
                f"{path.parent.name} attempted {count} layouts on {path.parent.parent.name}",
                round_id=5,
                path=loc,
                done=count,
                total=32,
                unit="layouts",
                worker="independent L4",
                latest_layout=t["layout"],
                teacher_actions=t["teacher_actions"],
                recorded_queries=len(t["queries"]),
                native_action_sha256=t["queries"][-1]["native_action_sha256"],
            )
            seen.add((loc, count))
        time.sleep(5)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("lab", type=Path)
    observe(p.parse_args().lab)
