"""Open real desktop windows, run the demo, capture its panel, then close.

Default is a MANUAL primitive test. --llm makes real billable API calls.
"""

import argparse
import json
from pathlib import Path
import sys
import threading
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from demo.config import load_local_env
from demo.live import LiveSession, Dashboard
from harness.runner import run
from PIL import ImageGrab


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--llm", action="store_true")
    p.add_argument("--speed", type=float, default=2)
    options = p.parse_args()
    load_local_env()
    path = Path("logs/live_smoke_llm" if options.llm else "logs/live_smoke_manual")
    path.mkdir(parents=True, exist_ok=True)
    args = SimpleNamespace(
        task="Put the red cube in the box",
        failure="The gripper closed above the cube and missed it",
        scenario="missed_grasp",
        snapshot=None,
        seed=7,
        max_attempts=3,
        manual=not options.llm,
        test_seeds=None,
        model=None,
        base_url=None,
        api_key_env="OPENAI_API_KEY",
        output=str(path),
        skills_dir="skills_library",
        timeout=90,
        max_calls=60,
        max_steps=18000,
    )
    session = LiveSession(speed=options.speed)
    panel = Dashboard(session, args.task)

    def worker():
        try:
            session.result = run(args, live=session)
            session.emit("complete", summary=session.result[0])
        finally:
            session.done.set()

    thread = threading.Thread(target=worker, daemon=True)
    panel.root.after(150, thread.start)
    captured = False
    finished_at = None

    def capture():
        nonlocal captured, finished_at
        import time

        if session.done.is_set() and finished_at is None:
            finished_at = time.monotonic()
        if (
            session.done.is_set()
            and not captured
            and time.monotonic() - finished_at > 0.6
        ):
            captured = True
            panel.root.lift()
            panel.root.update_idletasks()
            x, y = panel.root.winfo_rootx(), panel.root.winfo_rooty()
            ImageGrab.grab(
                bbox=(x, y, x + panel.root.winfo_width(), y + panel.root.winfo_height())
            ).save(path / "panel.png")
            record = {
                "native_viewer_running": bool(
                    session.viewer and session.viewer.is_running()
                ),
                "camera_packet_received": session.frames is not None,
                "status": session.result[0]["status"]
                if session.result
                else "worker_failed",
                "summary": session.result[0]["run_dir"] if session.result else None,
            }
            (path / "report.json").write_text(json.dumps(record, indent=2))
            print(json.dumps(record), flush=True)
            panel.root.after(1000, panel.request_close)
        else:
            panel.root.after(100, capture)

    panel.root.after(100, capture)
    panel.root.after(150000, panel.request_close)
    try:
        panel.root.mainloop()
    finally:
        session.close()
        thread.join(timeout=2)
    raise SystemExit(session.result[1] if session.result else 3)


if __name__ == "__main__":
    main()
