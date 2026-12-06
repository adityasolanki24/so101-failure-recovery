"""Build an independent set of station demonstrations for native action-head pretraining."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from native_decoder_lessons import collect_one, scene

from so101_recovery.volo.pick_gate import GATE_SHA


def run(output, count, workers):
    output.mkdir(exist_ok=True, parents=True)
    rows = [scene("additional", i) for i in range(count)]
    trials = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for trial in pool.map(collect_one, [(r, output) for r in rows]):
            trials.append(trial)
            if len(trials) % 32 == 0:
                print(len(trials), sum(r.get("stride4_verified", False) for r in trials), flush=True)
    (output / "curriculum.json").write_text(json.dumps({"gate": GATE_SHA, "lessons": trials}, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--count", type=int, default=192)
    p.add_argument("--workers", type=int, default=4)
    run(**vars(p.parse_args()))
