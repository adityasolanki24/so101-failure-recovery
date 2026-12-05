import argparse
import json

from harness.runner import DEFAULT_TASK, run

from .config import load_local_env


def main():
    p = argparse.ArgumentParser(
        description="SO-101 physical failed-state recovery inspired by ASPIRE"
    )
    p.add_argument("--task", default=DEFAULT_TASK)
    p.add_argument(
        "--failure", default="The gripper closed above the cube and missed it"
    )
    source = p.add_mutually_exclusive_group()
    source.add_argument("--scenario", choices=["missed_grasp"], default="missed_grasp")
    source.add_argument(
        "--snapshot",
        help="Directory containing model.mjb, state.npz, metadata.json and images",
    )
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--max-attempts", type=int, default=3)
    p.add_argument(
        "--manual",
        action="store_true",
        help="Separate human-authored primitive test; never saves an LLM skill",
    )
    p.add_argument(
        "--test-seeds",
        nargs="+",
        type=int,
        help="New failed-state replay seeds; LLM success defaults to seed+1,+2,+3",
    )
    p.add_argument(
        "--model", help="Vision-capable provider model; alternatively LLM_MODEL"
    )
    p.add_argument(
        "--base-url",
        help="OpenAI-compatible API base URL; alternatively OPENAI_BASE_URL",
    )
    p.add_argument("--api-key-env", default="OPENAI_API_KEY")
    p.add_argument("--output", default="logs")
    p.add_argument("--skills-dir", default="skills_library")
    p.add_argument(
        "--dataset-dir",
        default="datasets",
        help="Export successful LeRobot v3 trajectories here after Alloy confirms the episode",
    )
    p.add_argument("--timeout", type=float, default=90)
    p.add_argument("--max-calls", type=int, default=60)
    p.add_argument("--max-steps", type=int, default=18000)
    p.add_argument(
        "--no-upload",
        action="store_true",
        help="Record locally without Alloy; leave any dataset export pending",
    )
    p.add_argument("--telemetry-hz", type=float, default=30)
    p.add_argument("--camera-hz", type=float, default=5)
    p.add_argument(
        "--live",
        action="store_true",
        help="Open MuJoCo 3D and a panel with live code, cameras and tool calls",
    )
    p.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="Playback speed with --live, from 0.25 to 2 (default: 1)",
    )
    a = p.parse_args()
    import math

    if not math.isfinite(a.telemetry_hz) or not 0 < a.telemetry_hz <= 60:
        p.error("--telemetry-hz must be finite and in (0,60]")
    if not math.isfinite(a.camera_hz) or not 0 <= a.camera_hz <= 30:
        p.error("--camera-hz must be finite and in [0,30]")
    if not 1 <= a.max_attempts <= 10:
        p.error("--max-attempts must be in [1,10]")
    if (
        not 0 < a.timeout <= 300
        or not 1 <= a.max_calls <= 100
        or not 200 <= a.max_steps <= 60000
    ):
        p.error("Limits: 0<timeout<=300, 1<=max-calls<=100, 200<=max-steps<=60000")
    if a.test_seeds and len(set(a.test_seeds)) > 20:
        p.error("At most 20 replay seeds")
    if not 0.25 <= a.speed <= 2:
        p.error("--speed must be in [0.25, 2]")
    load_local_env()
    try:
        if a.live:
            from .live import run_live

            summary, code = run_live(a, run)
        else:
            summary, code = run(a)
    except ValueError as e:
        p.error(str(e))
    print(
        json.dumps(
            {
                "status": summary["status"],
                "aspire_success": summary["aspire_success"],
                "skill": summary.get("skill"),
                "error": summary.get("error"),
                "evidence": summary["run_dir"],
                "dataset_status": summary.get("dataset_status"),
                "datasets": summary.get("datasets", []),
                "alloy": summary.get("alloy"),
            },
            indent=2,
        )
    )
    raise SystemExit(code)


if __name__ == "__main__":
    main()
