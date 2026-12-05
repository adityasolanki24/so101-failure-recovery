import json
import selectors
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from .sandbox_worker import Interpreter


def execute(code, tools, timeout=90, max_steps=18000):
    if sys.platform == "win32":
        return {
            "completed": False,
            "error": "Recovery executor requires Linux/WSL resource limits and POSIX pipes",
        }
    # Validate the whole tree before the first tool call (no partial side effects on syntax rejection).
    try:
        Interpreter(code, None)
    except Exception as e:
        return {"completed": False, "error": f"{type(e).__name__}: {e}"}
    worker = Path(__file__).with_name("sandbox_worker.py")
    tools.world.max_steps = tools.world.steps + max_steps
    tools.world.deadline = time.monotonic() + timeout
    with tempfile.TemporaryDirectory(prefix="so101-policy-") as directory:
        process = subprocess.Popen(
            [sys.executable, "-I", str(worker)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
            cwd=directory,
            env={"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8"},
            start_new_session=True,
        )
        try:
            process.stdin.write(json.dumps({"code": code}) + "\n")
            process.stdin.flush()
            selector = selectors.DefaultSelector()
            selector.register(process.stdout, selectors.EVENT_READ)
            while True:
                remaining = tools.world.deadline - time.monotonic()
                if remaining <= 0 or not selector.select(max(0, remaining)):
                    raise TimeoutError("policy_timeout")
                line = process.stdout.readline(200000)
                if not line:
                    raise RuntimeError("policy_worker_exited")
                message = json.loads(line)
                if "done" in message:
                    return {
                        "completed": message["done"],
                        "error": message.get("error"),
                        "tool_calls": tools.calls,
                        "simulation_steps": tools.world.steps,
                    }
                try:
                    live = getattr(tools.world, "live", None)
                    telemetry = getattr(tools.world, "telemetry", None)
                    if telemetry is not None:
                        telemetry.event(
                            "executing",
                            {
                                "line": message.get("line"),
                                "tool": message["tool"],
                                "args": message["args"],
                                "kwargs": message["kwargs"],
                            },
                        )
                    if live is not None:
                        live.emit(
                            "executing",
                            line=message.get("line"),
                            tool=message["tool"],
                            args=message["args"],
                            kwargs=message["kwargs"],
                        )
                    result = tools.call(
                        message["tool"], message["args"], message["kwargs"]
                    )
                    answer = {"result": result}
                except Exception as e:
                    answer = {"error": f"{type(e).__name__}: {e}"}
                process.stdin.write(json.dumps(answer, allow_nan=False) + "\n")
                process.stdin.flush()
        except Exception as e:
            return {"completed": False, "error": f"{type(e).__name__}: {e}"}
        finally:
            if "selector" in locals():
                selector.close()
            process.kill()
            process.wait()
            process.stdin.close()
            process.stdout.close()
            tools.world.deadline = float("inf")
            tools.world.max_steps = max(tools.world.max_steps, tools.world.steps + 300)
