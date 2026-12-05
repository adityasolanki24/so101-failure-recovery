"""Reserve 16 transfer seeds for the matched prefix-10 gate without constructing scenes."""
import hashlib
import json
from pathlib import Path

from alternative_seeds import verified_manifest
from aux_expansion_seeds import expansion_seed
from aux_scenes import CONFIG, SPLIT
from so101_recovery.volo.pick_gate import GATE, GATE_SHA, digest


FILE = Path(__file__).with_name("prefix10_transfer_split.json")
DOMAIN = "alloy-so101-smolvla-prefix10-transfer-v1/"


def registration():
    aux = json.loads(SPLIT.read_text(encoding="utf8"))
    occupied = set(aux["train"] + aux["evaluation"] + verified_manifest()["evaluation"])
    occupied.update(expansion_seed(i)[1] for i in range(32, 96))
    occupied.update(r["seed"] for r in GATE["layouts"])
    assignments = []
    for i in range(32):
        x, y = i % 4, (i//4 + 3*(i % 4)) % 8
        if (x + y) % 2:
            continue
        ordinal = len(assignments)
        seed = int.from_bytes(hashlib.sha256(f"{DOMAIN}{ordinal}".encode()).digest()[:4], "big")
        if seed in occupied:
            raise ValueError("Prefix-transfer seed collision")
        occupied.add(seed)
        assignments.append({"ordinal": ordinal, "sampler_index": i, "layout_id": 40000+ordinal, "seed": seed, "grid_cell": [x,y]})
    return {"schema": "so101.prefix10_transfer_seed_registration.v1", "seed_domain": DOMAIN, "scene_generator": CONFIG,
            "source_sampler_sha256": "1b31f91383cb55091cfcc43fa88c9bebc3abf7978c66ec262552ebb6c764d245",
            "gate_sha256": GATE_SHA,
            "artifacts": {"base": "sha256:953a8fb7f144bd574fd74a178720cc6d7ed8707b5e02836e179ecd7a96af2828",
                          "tuned": "sha256:89ecaad9f557095c77a04f783140cec979c7b05a185e0e0a85a83c8ed7e81f14"},
            "control_hz": 30, "native_horizon": 50, "execute_steps": 10, "execution_device": "cuda",
            "release": "Open both arms only if the tuned 500-update policy scores more qualifying picks than the calibrated "
                       "base across all seven matched prefix-10 development layouts after auditing all 14 recordings.",
            "analysis": "One new teacher-off home attempt per checkpoint per reserved layout. Report all 16 paired "
                        "outcomes, counts, gains, losses and per-policy exact binomial intervals with the fixed-grid caveat.",
            "assignments": assignments}


def verified_transfer():
    saved = json.loads(FILE.read_text(encoding="utf8"))
    if saved != registration():
        raise ValueError("Transfer seed and release registration changed")
    return saved


if __name__ == "__main__":
    if not FILE.exists():
        with FILE.open("x", encoding="utf8", newline="\n") as stream:
            stream.write(json.dumps(registration(), indent=2) + "\n")
    print(digest(verified_transfer()))
