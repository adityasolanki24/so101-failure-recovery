"""Every policy begins at failed_state, including candidate one and every revision."""

import difflib
import time
from datetime import datetime, timezone
from pathlib import Path

# Configure the rendering backend before MuJoCo chooses its GLContext.
from env import World

# isort: split
import mujoco
from PIL import Image

from env.scenarios import missed_grasp
from env.world import write_json
from tools import RobotTools

from .executor import execute
from .library import promote, retrieve
from .llm import LLM
from .recording import TrajectoryRecorder

DEFAULT_TASK = "Put the red cube in the box"


def validate_task(task):
    normalized = " ".join(task.lower().strip(" .!?").split())
    if normalized not in [
        "put the red cube in the box",
        "put the red cube in the green box",
    ]:
        raise ValueError("This demo verifies only: Put the red cube in the [green] box")


def run_attempt(
    world,
    snapshot,
    code,
    directory,
    *,
    timeout=90,
    max_calls=60,
    max_steps=18000,
    policy_filename="generated_policy.py",
    recording_provenance=None,
    dataset_split="train",
):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    telemetry = getattr(world, "telemetry", None)
    if telemetry is not None:
        telemetry.phase(
            str(directory.relative_to(telemetry.run_directory)),
            policy_filename=policy_filename,
        )
        telemetry.event(
            "policy",
            {
                "code": code,
                "provenance": recording_provenance
                or (
                    "manual"
                    if telemetry.metadata["controller"] == "manual"
                    else "llm_generated"
                ),
                "dataset_split": dataset_split,
            },
        )
    print(f"Restoring failed-state snapshot: {directory.name}", flush=True)
    if world.live is not None:
        world.live.emit(
            "phase", text=f"Restoring failed-state snapshot · {directory.name}"
        )
    world.deadline = float("inf")
    meta = world.restore_snapshot(snapshot)
    fingerprint = world.fingerprint()
    write_json(
        directory / "start.json",
        {
            "snapshot": str(Path(snapshot).resolve()),
            "expected_fingerprint": meta["fingerprint"],
            "actual_fingerprint": fingerprint,
            "exact_match": fingerprint == meta["fingerprint"],
            "reset_called": False,
            "robot": world.robot_state(),
        },
    )
    world.images(directory, "start_")
    (directory / policy_filename).write_text(code, encoding="utf-8", newline="\n")
    frames = []

    def capture(w):
        if len(frames) < 300:
            frames.append(Image.fromarray(w.render("front")).resize((320, 240)))

    world.frame_callback = capture
    tools = RobotTools(world, directory, max_calls)
    recorder = (
        TrajectoryRecorder(
            world,
            directory / "trajectory",
            snapshot,
            code,
            recording_provenance,
            dataset_split,
        )
        if recording_provenance
        else None
    )
    if recorder is not None:
        recorder.metadata["policy_filename"] = policy_filename
    try:
        if world.live is not None:
            world.live.emit("phase", text=f"Executing program · {directory.name}")
        world.transition_recorder = recorder
        try:
            execution = execute(code, tools, timeout=timeout, max_steps=max_steps)
        finally:
            # Judge-only stability steps are never recorded as policy demonstrations.
            world.transition_recorder = None
        try:
            if telemetry is not None:
                telemetry.event("verification_start")
            if world.live is not None:
                world.live.emit(
                    "phase", text="Checking the red cube, release and stability…"
                )
            physical = world.verify_task_success()
        except Exception as e:
            physical = {"success": False, "error": f"{type(e).__name__}: {e}"}
        images = world.images(directory, "final_")
        result = {
            "execution": execution,
            "physical_result": physical,
            "success": bool(execution["completed"] and physical["success"]),
            "start_fingerprint": fingerprint,
            "events": world.events.copy(),
            "final_images": images,
        }
        if recorder is not None:
            result["trajectory"] = str(recorder.directory.resolve())
        write_json(directory / "result.json", result)
        if telemetry is not None:
            telemetry.event("attempt_result", result)
        if recorder is not None:
            recorder.save(directory / "result.json")
        if world.live is not None:
            world.live.update(world, force=True)
            world.live.emit("result", success=result["success"], label=directory.name)
        print(
            f"Physical verification ({directory.name}): "
            + ("SUCCESS" if result["success"] else "FAILURE")
            + f"; calls: {tools.calls}",
            flush=True,
        )
        if frames:
            frames[0].save(
                directory / "attempt.gif",
                save_all=True,
                append_images=frames[1:],
                duration=200,
                loop=0,
            )
        return result, tools.trace
    finally:
        world.frame_callback = None
        world.transition_recorder = None


def prepare_failure(world, args, run_dir):
    target = run_dir / "failed_state"
    if args.snapshot:
        import shutil

        original = Path(args.snapshot).resolve()
        meta = world.restore_snapshot(original)
        shutil.copytree(original, target)
        write_json(
            run_dir / "snapshot_origin.json",
            {
                "loaded_from": str(original),
                "fingerprint": meta["fingerprint"],
                "reset_called": False,
            },
        )
    else:
        if world.live is not None:
            world.live.emit(
                "phase",
                text=f"Creating physical missed_grasp failure · seed {args.seed}",
            )
        print(
            f"Creating physical missed_grasp failure, seed {args.seed}...", flush=True
        )
        report = missed_grasp(world, args.seed, run_dir / "scenario_trace")
        write_json(run_dir / "scenario.json", report)
        meta = world.save_snapshot(
            target,
            task=args.task,
            failure=args.failure,
            attempted_action=report["attempted_action"],
            observed_failure=report,
        )
    return target, meta


def held_out(world, code, seeds, args, parent):
    results = []
    for seed in seeds:
        if world.live is not None:
            world.live.emit("phase", text=f"New failed state · seed {seed}")
        print(
            f"Testing the program on a new failed state, seed {seed}...",
            flush=True,
        )
        path = parent / f"seed_{seed}"
        path.mkdir(parents=True, exist_ok=True)
        try:
            world.deadline = float("inf")
            world.frame_callback = None
            if world.telemetry is not None:
                world.telemetry.phase(
                    f"{path.relative_to(world.telemetry.run_directory)}/scenario"
                )
            report = missed_grasp(world, seed, path / "scenario_trace")
            snapshot = path / "failed_state"
            world.save_snapshot(
                snapshot,
                task=args.task,
                failure=args.failure,
                attempted_action=report["attempted_action"],
                observed_failure=report,
            )
            result, _ = run_attempt(
                world,
                snapshot,
                code,
                path / "replay",
                timeout=args.timeout,
                max_calls=args.max_calls,
                max_steps=args.max_steps,
                recording_provenance=("manual" if args.manual else "llm_generated")
                if getattr(args, "dataset_dir", None)
                else None,
                dataset_split="manual" if args.manual else "validation",
            )
            results.append(
                {
                    "seed": seed,
                    "snapshot": str(snapshot.resolve()),
                    "success": result["success"],
                    "physical_result": result["physical_result"],
                    "execution": result["execution"],
                    "trajectory": result.get("trajectory"),
                }
            )
        except Exception as e:
            results.append(
                {"seed": seed, "success": False, "error": f"{type(e).__name__}: {e}"}
            )
        write_json(parent / "results.json", results)
    return results


def export_datasets(args, summary, groups):
    if not getattr(args, "dataset_dir", None):
        return True
    from .dataset import export_recordings

    summary["datasets"] = []
    try:
        for split, results in groups.items():
            recordings = [
                r["trajectory"] for r in results if r["success"] and r.get("trajectory")
            ]
            if not recordings:
                continue
            output = Path(args.dataset_dir) / Path(summary["run_dir"]).name / split
            print(
                f"Exporting verified {split} demonstrations to LeRobot v3: {output}",
                flush=True,
            )
            summary["datasets"].append(
                export_recordings(recordings, output, split=split)
            )
        summary["dataset_status"] = (
            "exported" if summary["datasets"] else "no_verified_demonstrations"
        )
        return True
    except Exception as exc:
        summary["dataset_status"] = "failed"
        summary["dataset_export_error"] = f"{type(exc).__name__}: {exc}"
        summary["error"] = (
            "Physical results were preserved, but LeRobot export failed: " + str(exc)
        )
        return False


def run(args, live=None):
    validate_task(args.task)
    tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = Path(args.output).resolve() / tag
    run_dir.mkdir(parents=True)
    summary = {
        "task": args.task,
        "failure": args.failure,
        "mode": "manual" if args.manual else "llm",
        "aspire_success": False,
        "attempts": [],
        "run_dir": str(run_dir),
        "live_view": live is not None,
        "limitations": [
            "Simulation only",
            "No VLA, VoLo or fine-tuning in this demo; LeRobot is used only for dataset export",
            "Local adaptation inspired by ASPIRE; not upstream ASPIRE benchmark harness",
        ],
    }
    write_json(run_dir / "summary.json", summary)
    world = None
    telemetry = None
    try:
        from telemetry.session import RecoverySession

        telemetry = RecoverySession(args, run_dir)
        if getattr(args, "dataset_dir", None):
            from .dataset import dataset_class

            dataset_class()  # Fail before a paid API call if export dependencies are missing.
        started = time.monotonic()
        print(f"Starting simulation. Evidence: {run_dir}", flush=True)

        def progress(message):
            print(message, flush=True)
            if live is not None:
                live.emit("phase", text=message)

        world = World(progress=progress)
        world.telemetry = telemetry
        telemetry.phase("scenario_creation")
        if live is not None:
            world.live = live
            live.bind(world)
        print(f"Simulation ready in {time.monotonic() - started:.2f} s.", flush=True)
        snapshot, meta = prepare_failure(world, args, run_dir)
        summary.update(
            snapshot=str(snapshot),
            seed=meta["seed"],
            snapshot_fingerprint=meta["fingerprint"],
        )
        print(f"Failed-state evidence: {snapshot}", flush=True)
        if args.manual:
            code = (
                Path(__file__).resolve().parents[1] / "examples/manual_recovery.py"
            ).read_text()
            if live is not None:
                live.emit(
                    "policy",
                    code=code,
                    label="MANUAL test · human-authored program",
                    diagnosis="Primitive test using a human-authored program.",
                )
            result, _ = run_attempt(
                world,
                snapshot,
                code,
                run_dir / "manual_attempt",
                timeout=args.timeout,
                max_calls=args.max_calls,
                max_steps=args.max_steps,
                policy_filename="manual_policy.py",
                recording_provenance="manual"
                if getattr(args, "dataset_dir", None)
                else None,
                dataset_split="manual",
            )
            summary["attempts"].append(result)
            summary["status"] = (
                "manual_verified" if result["success"] else "manual_failed"
            )
            if args.test_seeds:
                seeds = [s for s in args.test_seeds if s != meta["seed"]]
                summary["new_states_manual_primitive_tests"] = held_out(
                    world, code, seeds, args, run_dir / "manual_new_states"
                )
            summary["skill"] = None
            summary["note"] = (
                "Human-authored primitive test. No LLM generation, diagnosis, revision, or successful ASPIRE skill is claimed."
            )
            exported = export_datasets(
                args,
                summary,
                {
                    "manual": [
                        result,
                        *summary.get("new_states_manual_primitive_tests", []),
                    ]
                },
            )
            return summary, (0 if result["success"] else 3) if exported else 4
        try:
            llm = LLM(args.model, args.base_url, args.api_key_env)
            llm.telemetry = telemetry
        except Exception as e:
            summary.update(status="llm_configuration_blocked", error=str(e), skill=None)
            return summary, 2
        skills = retrieve(args.skills_dir, args.task, args.failure)
        if live is not None:
            live.emit(
                "phase",
                text=f"Retrieved skills: {len(skills)} · preparing LLM request",
            )
        summary["retrieved_skills"] = [s["skill"] for s in skills]
        context = {
            "task": args.task,
            "execution_limits": {
                "wall_clock_seconds": args.timeout,
                "max_tool_calls": args.max_calls,
                "max_simulation_steps": args.max_steps,
            },
            "failure_description": args.failure,
            "attempted_action": meta["attempted_action"],
            "observed_failure": meta["observed_failure"],
            "failed_robot_state": meta["robot"],
            "seed": meta["seed"],
            "failed_snapshot_fingerprint": meta["fingerprint"],
            "relevant_skills": skills,
        }
        images = [
            ("Failed state " + c, snapshot / f"{c}.png") for c in ["top", "wrist"]
        ]
        previous = ""
        for attempt in range(1, args.max_attempts + 1):
            directory = run_dir / f"attempt_{attempt:02d}"
            directory.mkdir()
            telemetry.phase(f"attempt_{attempt:02d}/generation", attempt=attempt)
            try:
                if live is not None:
                    live.emit("generation", attempt=attempt, model=llm.model)
                    candidate = llm.generate(
                        context,
                        images,
                        directory,
                        on_chunk=lambda text: live.emit("stream", text=text),
                    )
                else:
                    candidate = llm.generate(context, images, directory)
            except Exception as e:
                telemetry.event("generation_error", {"error": str(e)})
                write_json(directory / "generation_error.json", {"error": str(e)})
                summary.update(
                    status="llm_generation_blocked", error=str(e), skill=None
                )
                return summary, 2
            code = candidate["code"]
            if live is not None:
                live.emit(
                    "policy",
                    code=code,
                    diagnosis=candidate["diagnosis"],
                    label=f"LLM program · attempt {attempt}",
                )
            (directory / "diagnosis.txt").write_text(candidate["diagnosis"] + "\n")
            (directory / "changes.diff").write_text(
                "".join(
                    difflib.unified_diff(
                        previous.splitlines(True),
                        code.splitlines(True),
                        fromfile=f"attempt_{attempt - 1}",
                        tofile=f"attempt_{attempt}",
                    )
                )
            )
            print(
                f"Executing LLM attempt {attempt} from failed snapshot {meta['fingerprint'][:12]}",
                flush=True,
            )
            result, trace = run_attempt(
                world,
                snapshot,
                code,
                directory,
                timeout=args.timeout,
                max_calls=args.max_calls,
                max_steps=args.max_steps,
                recording_provenance="llm_generated"
                if getattr(args, "dataset_dir", None)
                else None,
            )
            summary["attempts"].append(result)
            write_json(run_dir / "summary.json", summary)
            if result["success"]:
                validation = {
                    "provenance": "llm_generated",
                    "task": args.task,
                    "failure": args.failure,
                    "snapshot": str(snapshot),
                    "snapshot_fingerprint": meta["fingerprint"],
                    "seed": meta["seed"],
                    "attempts": attempt,
                    "physical_result": result["physical_result"],
                    "mujoco_version": mujoco.__version__,
                    "provider_model": llm.model,
                    "policy_sha256": __import__("hashlib")
                    .sha256(code.encode())
                    .hexdigest(),
                    "limits": "Verified only on recorded snapshot. Held-out results are separate; no claim of generalization or real-world safety.",
                }
                try:
                    skill = promote(
                        args.skills_dir, code, validation, candidate["diagnosis"]
                    )
                except ValueError as e:
                    summary.update(
                        status="physical_success_skill_rejected",
                        skill=None,
                        error=str(e),
                        aspire_success=True,
                    )
                    return summary, 0
                summary.update(
                    status="llm_verified",
                    skill=str(skill.resolve()),
                    aspire_success=True,
                )
                seeds = args.test_seeds or [
                    meta["seed"] + 1,
                    meta["seed"] + 2,
                    meta["seed"] + 3,
                ]
                seeds = list(dict.fromkeys(s for s in seeds if s != meta["seed"]))
                next_seed = meta["seed"] + 1
                while len(seeds) < 3:
                    if next_seed not in seeds:
                        seeds.append(next_seed)
                    next_seed += 1
                replays = held_out(
                    world, code, seeds, args, run_dir / "skill_new_states"
                )
                validation["new_failed_state_replays"] = replays
                validation["new_state_successes"] = sum(r["success"] for r in replays)
                validation["new_state_trials"] = len(replays)
                write_json(skill / "validation.json", validation)
                summary["skill_new_states"] = replays
                exported = export_datasets(
                    args, summary, {"train": [result], "validation": replays}
                )
                return summary, 0 if exported else 4
            # Full call trace contains only proprioception and RGB-D estimates. Verifier truth is kept out of LLM context.
            feedback = {
                "execution": result["execution"],
                "physical_result": {
                    k: v
                    for k, v in result["physical_result"].items()
                    if k != "red_xyz_world_m"
                },
                "events": result["events"],
            }
            context["previous_attempt"] = {
                "code": code,
                "diagnosis": candidate["diagnosis"],
                "trace": trace,
                "result": feedback,
                "instruction": "Diagnose the concrete failure, then produce a corrected complete program. It will start from the original FAILED snapshot.",
            }
            images = [
                ("Original failed " + c, snapshot / f"{c}.png")
                for c in ["top", "wrist"]
            ]
            images += [
                ("Previous final " + c, directory / f"final_{c}.png")
                for c in ["top", "wrist"]
            ]
            # Include before/after frames of failed call or last movement, while keeping multimodal requests bounded.
            for item in trace[-2:]:
                for when in ["before", "after"]:
                    for c, p in item.get("images_" + when, {}).items():
                        images.append(
                            (f"Call {item['index']} {item['tool']} {when} {c}", p)
                        )
            previous = code
        summary.update(status="attempt_limit_reached", skill=None)
        return summary, 3
    except KeyboardInterrupt:
        summary.update(
            status="interrupted", error="Interrupted with Ctrl+C", skill=None
        )
        return summary, 130
    except Exception as e:
        summary.update(
            status="runtime_blocked", error=f"{type(e).__name__}: {e}", skill=None
        )
        return summary, 3
    finally:
        try:
            if world is not None:
                world.telemetry = None
            if telemetry is not None:
                try:
                    telemetry.finish(summary)
                except Exception as error:
                    summary["alloy"] = {
                        "state": "recording_failed",
                        "error": telemetry.producer.sanitizer.text(str(error)),
                        "folder": str(telemetry.folder),
                    }
        finally:
            try:
                if world is not None:
                    world.close()
            finally:
                # Network access begins only after all simulation/rendering has stopped.
                if (
                    telemetry is not None
                    and summary.get("alloy", {}).get("state") != "recording_failed"
                ):
                    telemetry.upload(summary)
                write_json(run_dir / "summary.json", summary)
