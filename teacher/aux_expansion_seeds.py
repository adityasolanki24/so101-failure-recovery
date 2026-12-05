"""Pre-register two additional auxiliary training draws without adding evaluation seeds."""
import hashlib
import json
from pathlib import Path

from aux_scenes import CONFIG, SPLIT

FILE = Path(__file__).with_name("aux_expansion_split.json")
SHA256 = "116720178dd45995d5df90bf1fadfce6ffa023e662be1dc88d5cfad93b851470"


def expansion_seed(index):
    if not 32 <= index < 96:
        raise ValueError("Expected a pre-registered additional training index")
    raw = FILE.read_text(encoding="utf8").encode()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("Expansion manifest differs from pre-registration")
    cohort = "second_draw" if index < 64 else "third_draw"
    return cohort, json.loads(raw)[cohort][index % 32]


def freeze():
    primary = SPLIT.read_text(encoding="utf8").encode()
    original = json.loads(primary)
    result = {**CONFIG, "schema": "so101.auxiliary_training_expansion.v1",
              "original_split_sha256": hashlib.sha256(primary).hexdigest()}
    used = set(original["train"] + original["evaluation"])
    for cohort in ("second_draw", "third_draw"):
        domain = f"alloy-so101-auxiliary-v4-expansion/{cohort}/"
        seeds = [int.from_bytes(hashlib.sha256((domain + str(i)).encode()).digest()[:4], "big") for i in range(32)]
        if len(set(seeds)) != 32 or used.intersection(seeds):
            raise ValueError("Expansion seed overlaps another cohort")
        used.update(seeds)
        result[cohort] = seeds
    data = (json.dumps(result, indent=2, sort_keys=True) + "\n").encode()
    if FILE.exists():
        if FILE.read_text(encoding="utf8").encode() != data:
            raise ValueError("Expansion seeds differ from the frozen manifest")
    else:
        with FILE.open("xb") as f:
            f.write(data)
    return hashlib.sha256(data).hexdigest()


if __name__ == "__main__":
    print(freeze(), FILE)
