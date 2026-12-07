"""Run the frozen reward updates and a pinned public SO-101 GR00T checkpoint from home."""

import argparse
import gc
from pathlib import Path

import numpy as np
import torch
from continual_pick import BANKS, read, write
from eval_native_decoder import attempt
from eval_native_decoder import run as evaluate
from matched_frames import MatchedRenderer
from native_decoder_lessons import OFFSETS, scene
from native_pair_model import load_parent, load_verified
from package_native_decoder import export
from run_tracker import publish
from verify_native_export import verify

from so101_recovery.volo.pick_gate import GATE_SHA

PUBLIC_SHA = "9ef04e1949fa2a2283a10d1dfaf2981c6c981bb634ccc96f61bdbfa7b446c3b4"
PUBLIC_REV = "f5e17af8948a647e4c23186a27927bf73d6d784e"


def score_public(checkpoint, out):
    if all(
        (out / bank / name / "actions.npz").exists()
        for bank in BANKS
        for name in ("public-default", "public-matched")
    ):
        return
    policy, pre, post = load_verified(checkpoint, PUBLIC_SHA)
    head = policy._groot_model.action_head
    default_steps = head.num_inference_timesteps
    with MatchedRenderer() as renderer:
        for name, matched in (("public-default", False), ("public-matched", True)):
            head.num_inference_timesteps = 1 if matched else default_steps
            for bank in BANKS:
                dest = out / bank / name
                if (dest / "actions.npz").exists():
                    continue
                dest.mkdir(parents=True, exist_ok=True)
                split = "native-continual-pick-v1/" + bank
                doc = {
                    "checkpoint": PUBLIC_SHA,
                    "revision": PUBLIC_REV,
                    "gate": GATE_SHA,
                    "split": split,
                    "stride": 4 if matched else 1,
                    "crop": "workcell" if matched else False,
                    "inference_steps": head.num_inference_timesteps,
                    "image_edge": 384 if matched else None,
                    "noise": "fixed latent Gaussian 8049"
                    if matched
                    else "per-layout Gaussian",
                    "trials": [],
                }
                traces = {}
                for idx in range(32):
                    trial, actions = attempt(
                        policy,
                        pre,
                        post,
                        renderer,
                        scene(split, idx),
                        doc["stride"],
                        doc["crop"],
                        not matched,
                        None,
                        edge=doc["image_edge"],
                        latent=matched,
                    )
                    doc["trials"].append(trial)
                    traces[str(trial["layout"])] = actions
                    write(dest / "trials.json", doc)
                np.savez_compressed(dest / "actions.npz", **traces)
                publish(
                    out,
                    "evaluate",
                    "running",
                    f"Scored {name} on {bank}",
                    round_id=5,
                    successes=sum(t["success"] for t in doc["trials"]),
                    total=32,
                )


def main(root, out, public):
    for bank, offset in BANKS.items():
        OFFSETS["native-continual-pick-v1/" + bank] = offset
    model = root / "checkpoint"
    runtime = None
    for name in ("reward3", "reward4"):
        for bank in BANKS:
            if not (out / bank / name / "actions.npz").exists():
                if runtime is None:
                    runtime = load_parent(model)
                evaluate(
                    model,
                    out / bank,
                    "native-continual-pick-v1/" + bank,
                    32,
                    [out / "weights" / (name + ".pt")],
                    None,
                    runtime=runtime,
                )
                publish(
                    out,
                    "evaluate",
                    "running",
                    f"Scored {name} on {bank}",
                    round_id=5,
                    successes=sum(
                        t["success"]
                        for t in read(out / bank / name / "trials.json")["trials"]
                    ),
                    total=32,
                )
    del runtime
    gc.collect()
    torch.cuda.empty_cache()
    for name in ("round4", "reward4"):
        dest = out.parent / ("exported-" + name)
        if not dest.exists():
            export(model, out / "weights" / (name + ".pt"), dest)
        arm = out / "confirm_a" / name
        before = out / "confirm_a/round2"
        misses = {
            t["layout"]
            for t in read(before / "trials.json")["trials"]
            if not t["success"]
        }
        gained = any(
            t["success"] and t["layout"] in misses
            for t in read(arm / "trials.json")["trials"]
        )
        receipt = verify(dest, arm, before if gained else None)
        write(
            out / ("export-" + name + ".json"),
            {**receipt, "previously_missed_by_round2": gained},
        )
        gc.collect()
        torch.cuda.empty_cache()
    score_public(public, out)
    write(
        out / "secondary-evaluated.json",
        {"public_revision": PUBLIC_REV, "banks": list(BANKS)},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "out", "public"):
        p.add_argument(arg, type=Path)
    a = p.parse_args()
    main(**vars(a))
