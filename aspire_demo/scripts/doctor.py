"""Read-only local checks; never shows secret values or accesses robot hardware."""

import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    from env import World
    from demo.config import load_local_env

    load_local_env()

    report = {
        "python": sys.version,
        "platform": platform.platform(),
        "render_backend": os.getenv("MUJOCO_GL", "egl"),
        "dependencies": {
            p: importlib.metadata.version(p) for p in ["mujoco", "numpy", "Pillow"]
        },
        "credentials": {
            p: bool(os.getenv(p)) for p in ["OPENAI_API_KEY", "LLM_API_KEY"]
        },
        "model_configured": bool(os.getenv("LLM_MODEL")),
    }
    for command in [
        ["free", "-h"],
        ["df", "-h", "."],
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
    ]:
        if shutil.which(command[0]):
            result = subprocess.run(command, capture_output=True, text=True, timeout=10)
            report[command[0]] = result.stdout.strip()
    world = World()
    try:
        world.reset(7)
        report["cameras"] = {
            name: list(world.render(name).shape) for name in ["top", "wrist"]
        }
        report["physics_ready"] = True
    finally:
        world.close()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
