"""Freeze seed assignments without constructing or rendering blind evaluation scenes."""
import hashlib
import json
from pathlib import Path

from aux_expansion_seeds import expansion_seed
from aux_scenes import CONFIG, SPLIT, SPLIT_SHA
from so101_recovery.volo.pick_gate import GATE, GATE_SHA, digest

FILE = Path(__file__).with_name("alternative_split.json")
DOMAIN = "alloy-so101-alternative-vla-blind-v1/"


def seed_manifest():
    original = SPLIT.read_text(encoding="utf8").encode()
    if hashlib.sha256(original).hexdigest() != SPLIT_SHA:
        raise ValueError("Prior training or evaluation split changed")
    other = json.loads(original)
    used = set(other["train"] + other["evaluation"])
    used.update(expansion_seed(i)[1] for i in range(32, 96))
    used.update(layout["seed"] for layout in GATE["layouts"])
    seeds = [int.from_bytes(hashlib.sha256(f"{DOMAIN}{i}".encode()).digest()[:4], "big")
             for i in range(32)]
    if len(set(seeds)) != 32 or used.intersection(seeds):
        raise ValueError("Seed collision with a pre-existing training or evaluation cohort")
    return {"schema": "so101.alternative_blind_seeds.v1", "generator": CONFIG, "seed_domain": DOMAIN,
            "evaluation": seeds, "first_layout_id": 30000, "gate_sha256": GATE_SHA,
            "protocol": "One first-attempt trial per layout and frozen policy. Evaluation has no teacher. "
                        "Freeze both model artifacts, client mapping and control contract before generating blind scenes."}


def verified_manifest():
    saved = json.loads(FILE.read_text(encoding="utf8"))
    if saved != seed_manifest():
        raise ValueError("Alternative seed manifest differs from its deterministic registration")
    return saved


if __name__ == "__main__":
    if not FILE.exists():
        with FILE.open("x", encoding="utf8", newline="\n") as stream:
            stream.write(json.dumps(seed_manifest(), indent=2) + "\n")
    print(digest(verified_manifest()))
