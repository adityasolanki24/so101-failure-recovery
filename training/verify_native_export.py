"""Load an exported LeRobot checkpoint and replay a previously scored native trajectory."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from eval_native_decoder import attempt
from matched_frames import MatchedRenderer
from native_decoder_lessons import OFFSETS, scene
from native_pair_model import load_verified


def verify(model, arm, before=None):
    contract = json.loads((model / "decoder_training.json").read_bytes())
    doc = json.loads((arm / "trials.json").read_bytes())
    if contract["delta_sha256"] != doc["checkpoint"]:
        raise ValueError("Different trained snapshot")
    candidates = doc["trials"]
    if before is not None:
        initial = json.loads((before / "trials.json").read_bytes())
        if initial["split"] != doc["split"]:
            raise ValueError("The original learner used a different cohort")
        failed = {r["layout"]: r for r in initial["trials"] if not r["success"]}
        candidates = [
            r
            for r in candidates
            if r["success"]
            and r["layout"] in failed
            and r["initial_state_sha256"] == failed[r["layout"]]["initial_state_sha256"]
            and r["initial_cameras_sha256"] == failed[r["layout"]]["initial_cameras_sha256"]
        ]
        if not candidates:
            raise ValueError("No matched gained pick to verify")
    truth = next((r for r in candidates if r["success"]), candidates[0])
    split = doc["split"]
    geom = scene(split, truth["layout"] - OFFSETS[split])
    policy, pre, post = load_verified(model, contract["weights_sha256"])
    if policy._groot_model.action_head.num_inference_timesteps != contract["inference_steps"]:
        raise ValueError("Saved LeRobot config restored the wrong solver")
    with MatchedRenderer() as renderer, torch.inference_mode():
        trial, actions = attempt(
            policy,
            pre,
            post,
            renderer,
            geom,
            contract["stride"],
            contract["crop"],
            contract["noise"] == "normal",
            None,
            0.0 if contract["noise"] == "zero" else 1.0,
            edge=contract.get("image_edge"),
            latent=contract["noise"] == "latent-seed-8049",
            execution_knots=contract.get("execution_knots"),
        )
    for key in (
        "initial_state_sha256",
        "initial_cameras_sha256",
        "queries",
        "applied_actions_sha256",
        "reason",
        "ticks",
        "hold_s",
        "max_lift_m",
    ):
        if trial[key] != truth[key]:
            raise ValueError(f"Exported model differs at {key}")
    with np.load(arm / "actions.npz") as recorded:
        np.testing.assert_array_equal(actions, recorded[str(truth["layout"])])
    receipt = {
        "weights_sha256": contract["weights_sha256"],
        "delta_sha256": doc["checkpoint"],
        "layout": truth["layout"],
        "ticks": trial["ticks"],
        "reason": trial["reason"],
        "max_lift_m": trial["max_lift_m"],
        "hold_s": trial["hold_s"],
        "applied_actions_sha256": trial["applied_actions_sha256"],
        "matching_native_queries": len(trial["queries"]),
    }
    print(json.dumps(receipt))
    return receipt


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "arm", "receipt"):
        p.add_argument(key, type=Path)
    p.add_argument("--before", type=Path, help="Verify the first layout newly picked relative to this arm")
    args = p.parse_args()
    result = verify(args.checkpoint, args.arm, args.before)
    args.receipt.write_text(json.dumps(result, indent=2) + "\n")
