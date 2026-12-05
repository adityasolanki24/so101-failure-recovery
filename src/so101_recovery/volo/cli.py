"""python -m so101_recovery.volo <command>

  run-sim    one VoLo episode in MuJoCo with the fake VLA (optionally failing on purpose)
  eval       every fault x N seeds + clean episodes -> confusion table; pushes to the (local) Alloy store
  run-arm    VoLo on the real SO-101 (cloud VLA or scripted policy, robot MCP rescue)   [untested on hardware]
  push       upload episode folders to Alloy (real if ALLOY_API_KEY is set, else the local stand-in)
  failures   list failure records from the store
  approve / reject   record a training decision for an episode
  approved   list approved episode refs (what the trainer reads)
  compare    agent vs VLA telemetry per step
"""
import argparse
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

INSTRUCTION = "put the red block and the blue block in the bowl"
OUT = Path(os.environ.get("VOLO_OUT", "outputs/volo"))


def _store(args):
    from .alloy import open_store
    return open_store(getattr(args, "local", None))


def _sim_episode(fault, seed, out_root, run_id, instruction=INSTRUCTION, frame_every=5):
    from .backend import SO101PolicyBackend
    from .judge import SimStateJudge
    from .planner import plan
    from .runner import VoLoRunner
    from .sim import BlocksSim, FakeVLA, SimSkills

    sim = BlocksSim(seed)
    vla_fault = None if fault in (None, "none", "wrong_plan") else fault
    backend = SO101PolicyBackend(FakeVLA(sim, vla_fault, seed))
    planner = plan
    if fault == "wrong_plan":                       # planner fault: forgets the second object
        planner = lambda instr, objs: plan(instr, objs)[:2]   # noqa: E731
    runner = VoLoRunner(sim, backend, SimSkills(sim), SimStateJudge(sim), planner, out_root, run_id,
                        frame_every=frame_every)
    return runner.run_episode(instruction, sim.objects, f"{fault or 'none'}-s{seed}",
                              extra_meta={"injected_fault": fault or "none", "seed": seed, "sim": True})


def cmd_run_sim(args):
    run_id = args.run_id or time.strftime("sim-%Y%m%d-%H%M%S")
    meta = _sim_episode(args.fault, args.seed, args.out, run_id, args.instruction)
    print(json.dumps({k: meta[k] for k in ("episode_id", "outcome", "first_failure", "failure_classes",
                                           "goal_reason", "rescued_steps")}, indent=1))
    print("episode folder:", Path(args.out) / run_id / meta["episode_id"])
    if args.push:
        print("pushed:", _store(args).push_episode(Path(args.out) / run_id / meta["episode_id"]))


def confusion_markdown(rows, labels):
    pred_labels = labels + sorted({r["pred"] for r in rows} - set(labels))
    m = defaultdict(Counter)
    for r in rows:
        m[r["true"]][r["pred"]] += 1
    lines = ["| injected \\ first failure | " + " | ".join(pred_labels) + " | correct |",
             "|---|" + "---|" * (len(pred_labels) + 1)]
    for t in labels:
        n = sum(m[t].values())
        if not n:
            continue
        cells = [str(m[t][p]) if m[t][p] else "." for p in pred_labels]
        lines.append(f"| {t} | " + " | ".join(cells) + f" | {m[t][t]}/{n} |")
    total = len(rows)
    correct = sum(r["true"] == r["pred"] for r in rows)
    lines.append(f"\nOverall {correct}/{total} ({100 * correct / max(1, total):.0f} %).")
    return "\n".join(lines)


def cmd_eval(args):
    from .sim import FAULTS

    run_id = args.run_id or time.strftime("eval-%Y%m%d-%H%M%S")
    faults = FAULTS if args.faults == "all" else tuple(args.faults.split(","))
    labels = ["none", *faults]
    rows = []
    store = _store(args) if args.push else None
    seeds = range(args.seed0, args.seed0 + args.seeds)
    for fault in labels:
        for seed in seeds:
            t0 = time.perf_counter()
            try:
                meta = _sim_episode(fault, seed, args.out, run_id, frame_every=args.frame_every)
                pred = meta["first_failure"] or "none"
                row = {"true": fault, "pred": pred, "seed": seed, "episode_id": meta["episode_id"],
                       "classes": meta["failure_classes"], "outcome": meta["outcome"],
                       "rescued": meta["rescued_steps"], "aborted": meta["aborted"],
                       "reason": meta["failures"][0]["reason"] if meta["failures"] else meta["goal_reason"]}
                if store:
                    store.push_episode(Path(args.out) / run_id / meta["episode_id"])
            except Exception as exc:   # an eval row, not a crash of the whole table
                row = {"true": fault, "pred": "error", "seed": seed, "reason": repr(exc)[:300]}
            row["wall_s"] = round(time.perf_counter() - t0, 1)
            rows.append(row)
            print(json.dumps(row), flush=True)
    out = Path(args.out) / run_id
    out.mkdir(parents=True, exist_ok=True)
    md = confusion_markdown(rows, labels)
    (out / "confusion.md").write_text(md + "\n")
    (out / "eval_rows.json").write_text(json.dumps(rows, indent=1))
    print(md)
    if store:
        print(json.dumps(store.compare(run_id), indent=1))


def cmd_run_arm(args):
    from .backend import LeRobotRemoteVLA, MCPSkills, SO101Arm, SO101PolicyBackend
    from .judge import VLMJudge
    from .planner import plan
    from .runner import VoLoRunner

    arm = SO101Arm(args.port)
    source = LeRobotRemoteVLA() if args.vla == "remote" else None
    rescuer = MCPSkills(args.mcp_cmd, args.mcp_arg or [])
    if source is None:
        raise SystemExit("--vla remote is the only policy source on the arm so far (scripted runs via the MCP)")
    objects = args.objects.split(",")
    judge = VLMJudge(arm.frames, objects)
    runner = VoLoRunner(arm, SO101PolicyBackend(source), rescuer, judge,
                        lambda i, o: plan(i, o, use_llm=args.llm_plan), args.out,
                        args.run_id or time.strftime("arm-%Y%m%d-%H%M%S"))
    meta = runner.run_episode(args.instruction, objects, args.episode or time.strftime("ep-%H%M%S"))
    print(json.dumps({k: meta[k] for k in ("episode_id", "outcome", "failure_classes", "goal_reason")}, indent=1))
    arm.close()


def cmd_push(args):
    store = _store(args)
    for folder in args.folders:
        for meta in sorted(Path(folder).rglob("metadata.json")) if not (Path(folder) / "metadata.json").exists() \
                else [Path(folder) / "metadata.json"]:
            print(store.push_episode(meta.parent))


def cmd_failures(args):
    rows = _store(args).failures(failure_class=args.cls, run_id=args.run)
    if args.json:
        print(json.dumps(rows, indent=1))
        return
    for f in rows:
        print(f"{f['episode_ref']}  step {f['step']['index']} {f['step']['skill']:5s} {f['failure_class']:13s} "
              f"{f['policy']:7s} t={f['t']:6.2f}s  {f['route']:8s} {f['reason']}")
    print(f"{len(rows)} failure records;", dict(Counter(f["failure_class"] for f in rows)))


def cmd_decide(args, decision):
    rec = _store(args).decide(args.episode_id, decision, reviewer=args.reviewer, reason=args.reason)
    print(json.dumps(rec, indent=1))


def cmd_approved(args):
    print("\n".join(_store(args).approved_episodes()))


def cmd_compare(args):
    print(json.dumps(_store(args).compare(args.run), indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m so101_recovery.volo", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--local", help="use the local Alloy stand-in at this folder even if ALLOY_API_KEY is set")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("run-sim")
    p.add_argument("--fault", default="none")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--instruction", default=INSTRUCTION)
    p.add_argument("--out", default=str(OUT / "episodes"))
    p.add_argument("--run-id")
    p.add_argument("--push", action="store_true")
    p.set_defaults(func=cmd_run_sim)

    p = sub.add_parser("eval")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--seed0", type=int, default=0)
    p.add_argument("--faults", default="all")
    p.add_argument("--out", default=str(OUT / "episodes"))
    p.add_argument("--run-id")
    p.add_argument("--frame-every", type=int, default=5)
    p.add_argument("--push", action="store_true")
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("run-arm")
    p.add_argument("--instruction", required=True)
    p.add_argument("--objects", required=True, help="comma list, e.g. red_block,blue_block,green_block")
    p.add_argument("--port")
    p.add_argument("--vla", default="remote", choices=["remote"])
    p.add_argument("--mcp-cmd", required=True, help="command that starts the robot MCP server (stdio)")
    p.add_argument("--mcp-arg", action="append")
    p.add_argument("--llm-plan", action="store_true")
    p.add_argument("--out", default=str(OUT / "episodes"))
    p.add_argument("--run-id")
    p.add_argument("--episode")
    p.set_defaults(func=cmd_run_arm)

    p = sub.add_parser("push")
    p.add_argument("folders", nargs="+")
    p.set_defaults(func=cmd_push)

    p = sub.add_parser("failures")
    p.add_argument("--class", dest="cls")
    p.add_argument("--run")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_failures)

    for name in ("approve", "reject"):
        p = sub.add_parser(name)
        p.add_argument("episode_id")
        p.add_argument("--reviewer", required=True)
        p.add_argument("--reason", default="")
        p.set_defaults(func=lambda a, d=name + ("d" if name == "approve" else "ed"): cmd_decide(a, d))

    p = sub.add_parser("approved")
    p.set_defaults(func=cmd_approved)

    p = sub.add_parser("compare")
    p.add_argument("--run")
    p.set_defaults(func=cmd_compare)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    sys.exit(main())
