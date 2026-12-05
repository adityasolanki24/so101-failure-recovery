"""Measure each checkpoint from the three exact states in the verified regrasp dataset."""
import argparse
import base64
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from live_teacher_off import PROTOCOL, integration_sha, scene, transition
import live_teacher_off
from so101_recovery.volo.episode_log import read_mcap
from so101_recovery.volo.learned_client import LearnedPolicyClient
from so101_recovery.volo.pick_gate import GATE, PickScore, digest
from so101_recovery.volo.teacher_off_eval import Evidence, sha, validate_admission, write_json

ROOT = Path(__file__).resolve().parents[1]
RECIPE = json.loads((ROOT/"training/groot_onpolicy_experiment.json").read_bytes())
DATA = json.loads((ROOT/"docs/evidence/groot-v5-onpolicy-dataset.json").read_bytes())
BRANCHES = json.loads((ROOT/"docs/evidence/groot-v5-grasp-diagnostic.json").read_bytes())["trials"]


class RecoveryScore(PickScore):
    def __init__(self, start):
        super().__init__(PROTOCOL["original_red_z_m"])
        self.deadline = start + GATE["horizon_s"]

    def observe(self, t, z, fixed, moving, cmd):
        super().observe(t, z, fixed, moving, cmd)
        if self.reason is None and t >= self.deadline - 1e-10:
            self.reason = "timeout"


def trial(sim, client, log):
    first = float(sim.env.data.time)
    start = sim.ticks
    score = RecoveryScore(first)
    queries = 0
    while not score.reason:
        tick = sim.ticks
        obs = sim.observation()
        now = float(sim.env.data.time)
        actions = np.asarray(client.act(obs, GATE["instruction"]))
        if actions.shape != (40,6) or not np.isfinite(actions).all():
            raise ValueError("Expected all 40 native six-joint commands")
        queries += 1
        log.images(now,tick,obs)
        log.message("/so101/learned_chunk", now, tick, {"tick": tick,"state_rad": obs["observation.state"].tolist(),
                    "instruction": GATE["instruction"],"actions_rad": actions.tolist()})
        for i, command in enumerate(actions):
            row = transition(sim,score,command,tick,i)
            log.message("/so101/control",row["end_s"],row["tick"],row)
            if score.reason:
                break
    result={"success": score.reason=="lifted_and_held","reason": score.reason,"max_lift_m":score.max_lift_m,
            "longest_hold_s":score.longest_hold_s,"teacher_actions":0,"model_queries":queries,"control_ticks":sim.ticks-start,
            "start_s": first,"end_absolute_s":float(sim.env.data.time),"final_integration_sha256":integration_sha(sim)}
    log.message("/so101/pick_outcome",sim.env.data.time,sim.ticks,result)
    return result


def replay(folder,snapshot,source):
    mcap = folder/"episode.mcap"
    rows = {name: [item for _, _, item in read_mcap(mcap,[name])] for name in
            ("/so101/learned_chunk","/so101/control","/so101/pick_outcome","/camera/overhead","/camera/wrist")}
    with scene(restore=False) as sim:
        sim.restore_state(snapshot)
        if integration_sha(sim) != source["integration_sha256"]:
            raise ValueError("Source takeover state changed")
        first = sim.env.data.time
        score = RecoveryScore(first)
        used = 0
        for j,chunk in enumerate(rows["/so101/learned_chunk"]):
            tick = sim.ticks
            if chunk["tick"] != tick or chunk["instruction"] != GATE["instruction"] or score.reason:
                raise ValueError("Unexpected model prediction time")
            obs = sim.observation()
            np.testing.assert_array_equal(chunk["state_rad"],obs["observation.state"])
            for camera in ("overhead","wrist"):
                view = rows["/camera/"+camera][j]
                image=cv2.imdecode(np.frombuffer(base64.b64decode(view["data"],validate=True),dtype=np.uint8),cv2.IMREAD_COLOR)
                np.testing.assert_array_equal(image[:,:,::-1],obs["observation.images."+camera])
            chunk_actions=np.asarray(chunk["actions_rad"])
            if chunk_actions.shape != (40,6) or not np.isfinite(chunk_actions).all():
                raise ValueError("Malformed recorded chunk")
            for i,command in enumerate(chunk_actions):
                actual=transition(sim,score,command,tick,i)
                if actual != rows["/so101/control"][used]:
                    raise ValueError("Replayed control or physical outcome changed")
                used += 1
                if score.reason:
                    break
        result,=rows["/so101/pick_outcome"]
        if (result["reason"]!=score.reason or result["max_lift_m"]!=score.max_lift_m or result["longest_hold_s"]!=score.longest_hold_s
            or result["success"]!=(score.reason=="lifted_and_held") or result["teacher_actions"]!=0
            or result["model_queries"]!=len(rows["/so101/learned_chunk"]) or used!=result["control_ticks"] or used!=len(rows["/so101/control"])
            or result["start_s"]!=first or result["end_absolute_s"]!=sim.env.data.time or integration_sha(sim)!=result["final_integration_sha256"]):
            raise ValueError("Final independent physical verdict differs")
        return result


def evaluate(arm,pin,out):
    if (not re.fullmatch(r"sha256:[0-9a-f]{64}",pin) or ((arm=="v5") != (pin==RECIPE["parent"])) or
            DATA["source_manifest_sha256"] != RECIPE["teaching_sources_sha256"]):
        raise ValueError("Incorrect checkpoint arm or training data")
    client=LearnedPolicyClient(expected_artifact=pin)
    try:
        validate_admission(client.metadata)
        if client.metadata["artifact_identity"] != pin:
            raise ValueError("Wrong admitted checkpoint")
        settings={"arm":arm,"artifact_identity":pin,"recipe_sha256":digest(RECIPE),"registration":RECIPE,"policy":client.metadata}
        out.mkdir(parents=True,exist_ok=True)
        if (out/"run.json").exists() and json.loads((out/"run.json").read_bytes())!=settings:
            raise ValueError("Cannot mix differently configured runs")
        write_json(out/"run.json",settings)
        results=[]
        for branch,item in zip(BRANCHES,DATA["sources"],strict=True):
            slot,origin=branch["slot"],branch["origin"]
            if origin["integration_sha256"]!=item["takeover_state_sha256"] or origin["source_mcap_sha256"]!=item["source_mcap_sha256"]:
                raise ValueError("Approved lesson and evaluation source differ")
            snapshot=ROOT/f"outputs/v5-grasp-branch-v1/trial-{slot}/takeover.npz"
            folder=out/f"trial-{slot}"
            if not folder.exists():
                with TemporaryDirectory(dir=out) as tmp:
                    stage=Path(tmp)/"trial"
                    stage.mkdir()
                    with scene(restore=False) as sim, (stage/"episode.mcap").open("xb") as f:
                        sim.restore_state(snapshot)
                        if integration_sha(sim)!=origin["integration_sha256"]:
                            raise ValueError("Wrong physical starting state")
                        client.reset()
                        log=Evidence(f)
                        result=trial(sim,client,log)
                        log.writer.finish()
                    if replay(stage,snapshot,origin)!=result:
                        raise ValueError("Replay failed")
                    write_json(stage/"receipt.json",dict(slot=slot,source=origin,policy=pin,mcap_sha256=sha(stage/"episode.mcap"),**result))
                    stage.rename(folder)
            row=json.loads((folder/"receipt.json").read_bytes())
            verified=replay(folder,snapshot,origin)
            if row!=dict(slot=slot,source=origin,policy=pin,mcap_sha256=sha(folder/"episode.mcap"),**verified):
                raise ValueError("Stale or altered receipt")
            print(f"{arm} trial {slot}: {row['reason']}, {1000*row['max_lift_m']:.2f} mm",flush=True)
            results.append(row)
        summary={"arm":arm,"pin":pin,"successes":sum(r["success"] for r in results),"trials":results,"recipe_sha256":digest(RECIPE)}
        write_json(out/"summary.json",summary)
    finally:
        client.close()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm",choices=("v5","v6"))
    parser.add_argument("pin")
    parser.add_argument("output",type=Path)
    parser.add_argument("--original-takeover",action="store_true",
                        help="Run three V6 trials from the previously measured V3 3.570 s miss")
    parser.add_argument("--execute-steps", type=int, choices=(8, 40), default=40,
                        help="Number of commands to execute before reobserving at the original takeover")
    args=parser.parse_args()
    if args.execute_steps != 40 and not args.original_takeover:
        parser.error("--execute-steps 8 requires --original-takeover")
    if args.original_takeover:
        if args.arm != "v6" or args.pin in (RECIPE["parent"],live_teacher_off.V3):
            raise ValueError("The original takeover has published V3 and V5 baselines")
        live_teacher_off.OUTPUT=args.output
        live_teacher_off.PROTOCOL={**PROTOCOL,"schema":"so101.v6_original_takeover.v1",
                                   "arms":["v6"],"recipe_sha256":digest(RECIPE),"checkpoint_pins":{"v6":args.pin}}
        if args.execute_steps == 8:
            followup = json.loads((ROOT / "training/groot_v6_reobserve_protocol.json").read_bytes())
            live_teacher_off.PROTOCOL.update(schema=followup["schema"], execute_steps=8,
                                            discarded_per_complete_query=32, followup_sha256=digest(followup))
        live_teacher_off.run("v6",args.pin)
    else:
        evaluate(args.arm,args.pin,args.output)
