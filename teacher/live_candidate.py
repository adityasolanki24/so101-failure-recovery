"""Have an authenticated, isolated Codex CLI author a bounded ASPIRE recovery for a real V3 miss."""
import argparse
import ast
import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from cap_harness import registry, runtime
from mcap.reader import make_reader

from aspire_pick import ASPIRE, TeachingSession, module_hash, write_json
from so101_recovery.volo.pick_gate import GATE, GATE_SHA, PickScene, PickScore, digest
from so101_recovery.volo.teacher_off_eval import read_result, sha

V3 = "sha256:539008dd5a7d2a9fe2a2277c62557e58d3288af1aaa6847b789777213b6fb2b2"
TOOLS = {"get_robot_state", "localize_object", "move_to_pose"}


class Recovery:
    def __init__(self, sim):
        self.sim = sim
        self.start_tick = sim.ticks

    @property
    def ticks(self):
        return self.sim.ticks - self.start_tick

    def __getattr__(self, name):
        return getattr(self.sim, name)


def check_program(code):
    nodes = list(ast.walk(ast.parse(code)))
    allowed = (ast.Module, ast.Expr, ast.Assign, ast.Name, ast.Store, ast.Load, ast.Constant, ast.Tuple, ast.List,
               ast.Subscript, ast.Call, ast.keyword, ast.BinOp, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow,
               ast.UnaryOp, ast.USub, ast.UAdd, ast.If, ast.Compare, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq,
               ast.BoolOp, ast.And, ast.Or, ast.Try, ast.ExceptHandler, ast.Raise)
    if len(nodes) > 640 or sum(isinstance(n, ast.Call) for n in nodes) > 24 or any(not isinstance(n, allowed) for n in nodes):
        raise ValueError("Generated source exceeds the read-only simulator tool program dialect")
    for n in nodes:
        if isinstance(n, ast.Call) and (not isinstance(n.func, ast.Name) or n.func.id not in TOOLS | {"ValueError"}):
            raise ValueError("Unexpected generated call")
        if isinstance(n, ast.Name) and (n.id.startswith("_") or (isinstance(n.ctx, ast.Store) and n.id in TOOLS)):
            raise ValueError("Unsafe or rebound name")
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Pow) and (not isinstance(n.right, ast.Constant) or n.right.value not in (.5, 2)):
            raise ValueError("Invalid numeric exponent")
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and abs(n.value) > 1000:
            raise ValueError("Numeric constant exceeds station bounds")
    return code


def execute_program(session, code):
    tools = registry.ToolRegistry(public_extension_allowlist=[])
    for action in (session.localize_object, session.move_to_pose):
        tools.register(action, layer="embodiment", capability="so101_sim", public=True)
    tools.register(lambda: {"tool_position_m": session.sim.tool_pos().tolist()}, name="get_robot_state",
                   layer="embodiment", capability="so101_kinematics", public=True)
    return runtime.ProgramExecutor(tools).execute_program(check_program(code))


def run(source, out, skill_checkout, model, previous=None, resume=False):
    if resume:
        proof = json.loads((out / "authorship.json").read_bytes())
        if (proof["model_requested"] != model or proof["events_sha256"] != sha(out / "codex_events.jsonl")
                or proof["prompt_sha256"] != sha(out / "prompt.txt") or (out / "transitions.npz").exists()):
            raise ValueError("Cannot resume this authoring receipt")
        for camera in ("overhead", "wrist"):
            (out / camera).rmdir()  # Succeeds only when the first physical command has never run.
    else:
        out.mkdir(parents=True, exist_ok=False)
    run_manifest = json.loads((source / "run.json").read_bytes())
    if run_manifest["policy"]["artifact_identity"] != V3 or run_manifest["gate"] != GATE:
        raise ValueError("Expected the calibrated GR00T V3 pick evaluation")
    parent = read_result(source, 2, digest(run_manifest))
    if parent["split"] != "development" or parent["success"] or parent["teacher_actions"]:
        raise ValueError("Source is not the genuine development layout-2 failure")
    origin = source / "layout-2"
    for name in ("episode.mcap", "metadata.json", "final_state.npz"):
        shutil.copyfile(origin / name, out / ("v3_" + name))
    skill_path = skill_checkout / ".claude/skills/iterative-debugging/skills/grasp.md"
    frozen = subprocess.check_output(["git", "-C", str(skill_checkout), "show", ASPIRE + ":.claude/skills/iterative-debugging/skills/grasp.md"])
    skill = skill_path.read_text(encoding="utf8")
    if skill != frozen.decode().replace("\r\n", "\n"):
        raise ValueError("Upstream grasp skill differs from its pinned Git blob")
    (out / "aspire_grasp.md").write_bytes(frozen)
    sim = PickScene(2, hz=30, width=640, height=480)
    try:
        baseline_judge = PickScore(parent["initial_red_xyz_m"][2])
        with (out / "v3_episode.mcap").open("rb") as f:
            for _, _, message in make_reader(f).iter_messages(topics=["/so101/control"]):
                row = json.loads(message.data)
                np.testing.assert_array_equal(sim.step(row["applied_action_rad"], baseline_judge), row["physics_samples"])
        state_hash = hashlib.sha256(sim.integration_state().astype("<f8").tobytes()).hexdigest()
        sim.restore_state(out / "v3_final_state.npz")
        restored = hashlib.sha256(sim.integration_state().astype("<f8").tobytes()).hexdigest()
        if state_hash != restored or baseline_judge.reason != parent["reason"]:
            raise ValueError("Independent candidate replay did not reproduce the terminal state")
        for camera, rgb in sim.frames().items():
            if not cv2.imwrite(str(out / f"failure_{camera}.png"), rgb[..., ::-1]):
                raise IOError(camera)
        step = Recovery(sim)
        session = TeachingSession(step, out)
        session.score = PickScore(parent["initial_red_xyz_m"][2])
        observation = {"policy": V3, "source_mcap_sha256": parent["mcap_sha256"], "reason": parent["reason"],
                       "policy_duration_s": parent["duration_s"], "policy_control_ticks": parent["control_ticks"],
                       "max_lift_m": parent["max_lift_m"], "longest_hold_s": parent["longest_hold_s"],
                       "terminal_fixed_moving_contacts": list(map(bool, sim.red_jaw_contacts())),
                       "terminal_tool_xyz_m": sim.tool_pos().tolist(), "terminal_joints_rad": sim.env.data.qpos[:6].tolist(),
                       "terminal_integration_state_sha256": state_hash}
        write_json(out / "failure.json", observation)
        prompt = """You are the code-as-policy author for an SO-101 MuJoCo station running NVIDIA ASPIRE. The recorded learned policy has already failed. The attached images are the overhead and wrist views at the exact terminal state. Generate a new camera-guided recovery program to lift and hold the red cube. An independent 5 ms physics judge requires a 30 mm lift and simultaneous positive contact on both jaws for 0.4 s. Your recovery gets at most 8 simulated seconds. Table plane z=0. Cube width and height are 20 mm. Take account of the current arm and camera occlusion. Do not use the terminal block's simulator coordinates. Use no external tools, shell, files or network. Output the defined JSON object only.

These are the entire public ASPIRE tools. Their Python signatures and rules override unavailable tools in the upstream skill. get_robot_state() returns {'tool_position_m':[x,y,z]}. localize_object('red block') returns {'top_center_m':[x,y,z], 'pixels':int, 'visible_extent_xy_m':[dx,dy]} from actual overhead RGB-D; raises ValueError for an occluded face. A small visible patch may bias its center. move_to_pose((x,y,z), gripper_rad=..., seconds=...) drives the calibrated top-down jaw midpoint in metres by smooth IK and returns final robot telemetry. x within .100–.330, y within -.20–.20, z within .005–.200, each call .03–2.5 seconds. Command .52 rad gives working opening and -.13 closed. The asymmetric fixed jaw needs clearance near rotated cube corners. At the grasp height the midpoint should lie a few millimeters below the sensed top face. Keep the jaw closed during lift. To clear an obstructed view, move the open jaw away from the visible target before re-observing. Build a full approach, grasp and lift from the sensor estimate. The executor stops on verified success or a reopened failed grasp. Allowed syntax: assignments, tuple unpacking, indexed dictionaries/lists, arithmetic, if, try/except ValueError and calls to the three tools. No imports, functions, attributes, loops, or other builtins. Return plain Python as a JSON string and briefly explain your own recovery decision.

Actual failed observation:\n""" + json.dumps(observation) + "\n\nPinned upstream ASPIRE grasp skill:\n" + skill
        attached = [out / "failure_overhead.png", out / "failure_wrist.png"]
        if previous is not None:
            prompt += "\nThe previous model-authored attempt from this same failure produced the following measured result. Revise the recovery using it.\n"
            for file in ("response.json", "aspire_trace.json", "manifest.json"):
                prompt += "\n" + (previous / file).read_text(encoding="utf8")[:16000]
            measured = np.load(previous / "physics.npy", allow_pickle=False)
            with np.load(previous / "transitions.npz", allow_pickle=False) as row:
                close = int(np.argmax(row["action"][:, 5] < .1))
                peak = int(np.argmin(abs(row["observation_time_s"] - measured[np.argmax(measured[:, 1]), 0])))
            phases = [{"times_s": [float(g[0, 0]), float(g[-1, 0])],
                       "peak_lift_mm": float((g[:, 1].max() - parent["initial_red_xyz_m"][2]) * 1000),
                       "fixed_samples": int(g[:, 2].sum()), "moving_samples": int(g[:, 3].sum()),
                       "bilateral_samples": int((g[:, 2] * g[:, 3]).sum())} for g in np.array_split(measured, 10)]
            prompt += "\nTime-binned measured physics: " + json.dumps(phases)
            prompt += ("\nThe next four camera attachments show the prior attempt's actual observations at closure and peak lift. "
                       "A fixed-only contact on descent followed by negative rise means the fixed pad was pressing a cube corner into the table. "
                       "The fixed pad is on the base-facing side in this top-down configuration. The SO-101 has an asymmetric jaw; "
                       "use this geometry, optical extent and the measured slip to decide a new grasp center, height and lift timing.")
            for label, tick in (("closure", close), ("lift", peak)):
                for cam in ("overhead", "wrist"):
                    dest = out / f"previous_{label}_{cam}.png"
                    shutil.copyfile(previous / cam / f"frame_{tick:06d}.png", dest)
                    attached.append(dest)
        if resume and (out / "prompt.txt").read_text(encoding="utf8") != prompt:
            raise ValueError("Reconstructed live prompt differs from the model's input")
        if not resume:
            (out / "prompt.txt").write_text(prompt, encoding="utf8")
        schema = {"type": "object", "properties": {"decision": {"type": "string"}, "program": {"type": "string"}},
                  "additionalProperties": False, "required": ["decision", "program"]}
        write_json(out / "response_schema.json", schema)
        cli = shutil.which("codex.exe") or shutil.which("codex")
        if not cli and not resume:
            raise RuntimeError("Authenticated native Codex CLI is unavailable")
        version = proof["cli_version"] if resume else subprocess.check_output([cli, "--version"], text=True).strip()
        with TemporaryDirectory() as cwd:
            argv = [cli, "exec", "--ignore-user-config", "--ephemeral", "--skip-git-repo-check", "--sandbox", "read-only",
                    "--disable", "apps", "-c", 'approval_policy="never"', "--model", model, "-C", cwd, "--json",
                    "--output-schema", str((out / "response_schema.json").resolve())]
            for image in attached:
                argv.extend(["-i", str(image.resolve())])
            argv.append("-")
            if resume:
                if proof["image_sha256"] != {p.name: sha(p) for p in attached}:
                    raise ValueError("Model input images changed")
                call = subprocess.CompletedProcess(argv, proof["returncode"], stdout=(out / "codex_events.jsonl").read_bytes())
                version = proof["cli_version"]
            else:
                call = subprocess.run(argv, input=prompt.encode("utf8"), capture_output=True, timeout=240)
                (out / "codex_events.jsonl").write_bytes(call.stdout)
                (out / "codex_stderr.txt").write_bytes(call.stderr)
                write_json(out / "authorship.json", {"backend": "OpenAI Codex CLI", "model_requested": model, "cli_version": version,
                           "sandbox": "read-only", "ephemeral": True, "user_configuration": "ignored", "returncode": call.returncode,
                           "prompt_sha256": sha(out / "prompt.txt"), "events_sha256": sha(out / "codex_events.jsonl"),
                           "image_sha256": {p.name: sha(p) for p in attached},
                           "skill_commit": ASPIRE, "skill_sha256": sha(out / "aspire_grasp.md")})
        if call.returncode:
            raise RuntimeError(f"Codex CLI failed with exit {call.returncode}; inspect local CLI evidence")
        events = [json.loads(line) for line in call.stdout.splitlines() if line.strip()]
        items = [event["item"] for event in events if event["type"] == "item.completed"]
        if any(i["type"] in ("command_execution", "mcp_tool_call", "file_change", "web_search") for i in items):
            raise ValueError("CLI used a tool outside the isolated authoring contract")
        answer = json.loads([i["text"] for i in items if i["type"] == "agent_message"][-1])
        write_json(out / "response.json", answer)
        code = check_program(answer["program"])
        (out / "program.py").write_text(code, encoding="utf8")
        result = execute_program(session, code)
        session.finish()
        write_json(out / "aspire_trace.json", {"calls": [{"tool": c.tool, "ok": c.ok, "inputs": dict(c.inputs_summary),
                   "error": c.error_message} for c in result.calls], "localizations": session.localizations,
                   "error": str(result.error) if result.error else None})
        verify = PickScene(2, hz=30, width=640, height=480)
        try:
            verify.restore_state(out / "v3_final_state.npz")
            score = PickScore(parent["initial_red_xyz_m"][2])
            replay = []
            with np.load(out / "transitions.npz", allow_pickle=False) as actions:
                for q, requested, applied in zip(actions["observation.state"], actions["requested_action"], actions["action"], strict=True):
                    np.testing.assert_array_equal(q, verify.env.data.qpos[:6].astype(np.float32))
                    replay.extend(verify.step(requested, score))
                    np.testing.assert_array_equal(verify.env.data.ctrl, applied)
            np.testing.assert_array_equal(np.array(replay), np.load(out / "physics.npy", allow_pickle=False))
            if score.reason != session.score.reason:
                raise ValueError("Recovery gate did not replay")
        finally:
            verify.env.close()
        report = {"schema": "so101.live_model_aspire_recovery.v1", "split": "development", "layout_id": 2,
                  "source": observation, "gate_sha256": GATE_SHA, "recovery_horizon_s": 8, "included_in_training": False,
                  "model": model, "cli_version": version, "framework_revision": ASPIRE, "runtime_sha256": module_hash(runtime),
                  "teacher_ticks": step.ticks, "original_end_clock_s": float(sim.env.data.time),
                  "independent_physics_samples": len(replay), "verdict": {"success": result.ok and score.reason == "lifted_and_held",
                  "reason": score.reason or "program_finished_without_hold", "lift_m": score.max_lift_m, "hold_s": score.longest_hold_s},
                  "sha256": {p.name: sha(p) for p in out.iterdir() if p.is_file()}}
        write_json(out / "manifest.json", report)
        print(json.dumps(report["verdict"]), flush=True)
    finally:
        sim.env.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "output", "skill_checkout"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--model", default="gpt-6.2-astra")
    cli.add_argument("--previous", type=Path)
    cli.add_argument("--resume-authored", action="store_true", help="Execute an already recorded untouched model response with empty physics history")
    args = cli.parse_args()
    run(args.source, args.output, args.skill_checkout, args.model, args.previous, args.resume_authored)
