"""Recheck a previously uploaded ASPIRE recovery using read-only hosted Alloy SQL."""
import argparse
import json
import math
from pathlib import Path

from alloy import sql

from alloy_storage import credentials


def verify(receipt):
    expected = json.loads(receipt.read_bytes())
    with sql.connect(**credentials()) as db:
        params = {"id": sql.param.utf8(expected["file_id"])}
        row, = db.fetch(
            "SELECT data['success'] AS success, data['lift_m'] AS lift_m, data['hold_s'] AS hold_s, "
            "data['program_sha256'] AS program_sha256 FROM alloy.mesh.messages "
            "WHERE file_id=$id AND topic='/so101/review/outcome'", params=params)
        topics = ("/camera/overhead", "/camera/wrist", "/so101/review/teacher_action")
        counts = {topic: db.fetchval(
            f"SELECT count(*) FROM alloy.mesh.messages WHERE file_id=$id AND topic='{topic}'", params=params)
            for topic in topics}
    verdict = expected["outcome"]
    if (counts != expected["topic_counts"] or row["success"] != verdict["success"]
            or row["program_sha256"] != verdict["program_sha256"]
            or any(not math.isclose(row[k], verdict[k], abs_tol=1e-10, rel_tol=0) for k in ("lift_m", "hold_s"))):
        raise ValueError("The live query differs from the approved recording")
    return {"file_id": expected["file_id"], "counts": counts, **row}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    print(json.dumps(verify(parser.parse_args().receipt)))
