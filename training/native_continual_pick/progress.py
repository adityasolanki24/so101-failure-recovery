"""Publish trial counts and a verified camera pair from each native correction round."""

import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
from run_tracker import events, publish

out = Path(sys.argv[1])
seen = {(e["data"].get("path"), e["data"].get("done")) for e in events(out)}
while not all(
    (out / name).exists()
    for name in ("scorecard.json", "spatial-scorecard.json", "reward-confirmation.json")
):
    for rd in (3, 4):
        stage = out / f"round{rd}"
        info = stage / "takeovers/verified.json"
        if info.exists() and (str(rd), 1) not in seen:
            doc = json.loads(info.read_bytes())
            row = next((r for r in doc["lessons"] if r.get("stride4_verified")), None)
            if row:
                names = {}
                with np.load(info.parent / row["file"]) as rec:
                    for key, label in (("front", "overhead"), ("wrist", "wrist")):
                        name = f"r{rd}-takeover-{row['layout']}.{label}.jpg"
                        Image.fromarray(rec[key][0]).save(out / name, quality=85)
                        names[label] = name
                publish(
                    out,
                    "teacher",
                    "complete",
                    f"Verified corrections for round {rd}",
                    round_id=rd,
                    path=str(rd),
                    done=1,
                    total=1,
                    unit="camera pair shown",
                    layout=row["layout"],
                    takeover_tick=row["takeover_tick"],
                    verified=sum(
                        bool(r.get("stride4_verified")) for r in doc["lessons"]
                    ),
                    **names,
                )
                seen.add((str(rd), 1))
    for p in sorted(out.glob("**/trials.json")):
        rel = p.parent.relative_to(out)
        acq = "acquisition" in rel.parts
        revisit = "revisit" in rel.parts
        if rel.parts[0] == "reward-confirmation" or rel.name.startswith(
            ("public-", "reward")
        ):
            continue
        target = 48 if acq or revisit else 32
        trials = json.loads(p.read_bytes())["trials"]
        n = len(trials)
        if n < 4:
            continue
        count = target if n == target else (n // 4) * 4
        key = (str(rel), count)
        if key in seen:
            continue
        # Observer can attach late. Preserve chronology in the live round selector.
        if acq and (out / rel.parts[0] / "receipt.json").exists():
            seen.add(key)
            continue
        rd = int(rel.parts[0][-1]) if acq else 5
        item = trials[count - 1]
        publish(
            out,
            "rollout" if acq else "evaluate",
            "complete" if acq and count == target else "running",
            f"{rel.name} revisited {count} training layouts in {rel.parts[0]}"
            if revisit
            else f"{rel.name} attempted {count} layouts on {rel.parts[0]}",
            round_id=rd,
            path=str(rel),
            done=count,
            total=target,
            unit="layouts",
            recorded_queries=len(item["queries"]),
            native_action_sha256=item["queries"][-1]["native_action_sha256"],
            latest_layout=item["layout"],
            teacher_actions=item["teacher_actions"],
        )
        seen.add(key)
    time.sleep(5)
