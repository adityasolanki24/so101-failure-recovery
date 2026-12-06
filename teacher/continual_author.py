"""Author each round's ASPIRE program from a real rollout request on a forwarded worker."""

import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

from live_candidate import check_program


def read_url(base, name):
    if Path(name).name != name:
        raise ValueError("Invalid worker filename")
    with urlopen(base.rstrip("/") + "/" + name, timeout=12) as response:
        return response.read()


def author(folder, request, images, skill, model):
    folder.mkdir(exist_ok=True, parents=True)
    schema = {
        "type": "object",
        "properties": {"program": {"type": "string"}, "decision": {"type": "string"}},
        "required": ["program", "decision"],
        "additionalProperties": False,
    }
    (folder / "schema.json").write_text(json.dumps(schema))
    for name, raw in images.items():
        (folder / name).write_bytes(raw)
    prompt = (
        """Write a fresh NVIDIA ASPIRE Python program for an SO-101 simulation. The pictures show a real student takeover. We will also run your same program from home on both red and blue targets. The named target in each trial is bound to localize_object('target'). Produce a complete successful demonstration of the requested task. No external tools, files, shell or network.
Public tools: get_robot_state() returns {'tool_position_m':[x,y,z]}; localize_object('target') returns {'top_center_m':[x,y,z],'pixels':int,'visible_extent_xy_m':[dx,dy]} from overhead RGB-D, may raise ValueError on occlusion. localize_object('bowl')['top_center_m'] gives the calibrated center of the white bowl. move_to_pose((x,y,z), gripper_rad=..., seconds=...) drives top-down jaw midpoint in meters. Limits x [.1,.33], y [-.2,.2], z [.005,.2], jaw [-.174,1.74], seconds [.03,2.5]. 30 Hz, total 10 seconds. Cube is 20mm wide/high. Always clear the overhead view before localizing the target, using (.135,-.185,.105) with opening .52. Contact height for the grasp is top-.005; jaw close -.13, open .52. A lift must exceed 30 mm and sustain both jaws for .4s. For placement the cube must first be lifted with both jaws and then released in the bowl for .4 s. Push goal: move the named cube at least .030m in MINUS WORLD Y, x deviation <.022, never lift by .012; keep other cubes under .025m displacement. For a push, approach on +y side above the block, descend with closed jaw just beside it, sweep through on the table in -y, and pause. Use sufficient grasp/settle/hold time. You can use multiple waypoints. Simulator clips unsafe Cartesian targets by rejecting calls. Avoid moving other objects.
Allowed Python: assignments, indexing, unpacking, arithmetic, if comparisons, try/except ValueError, and calls only to those three tools. No imports, for/while, attributes, builtins like min or max, function definitions, strings with embedded software commands, or return statement. At most 24 calls in the source. Return the program and rationale via the schema.
"""
        + "\nActual request: "
        + json.dumps(request)
        + "\nReference grasp skill:\n"
        + skill
    )
    (folder / "prompt.txt").write_text(prompt, encoding="utf8")
    cli = shutil.which("codex.exe") or shutil.which("codex")
    with tempfile.TemporaryDirectory() as td:
        cmd = [
            cli,
            "exec",
            "--ignore-user-config",
            "--ephemeral",
            "--skip-git-repo-check",
            "--sandbox",
            "read-only",
            "--disable",
            "apps",
            "-c",
            'approval_policy="never"',
            "--model",
            model,
            "-C",
            td,
            "--json",
            "--output-schema",
            str((folder / "schema.json").resolve()),
        ]
        for name in images:
            cmd += ["-i", str((folder / name).resolve())]
        result = subprocess.run(
            cmd + ["-"], input=prompt.encode(), capture_output=True, timeout=300, check=False
        )
    (folder / "events.jsonl").write_bytes(result.stdout)
    (folder / "stderr.txt").write_bytes(result.stderr)
    result.check_returncode()
    items = [json.loads(l) for l in result.stdout.splitlines() if l]
    completed = [e["item"] for e in items if e["type"] == "item.completed"]
    if any(
        e["type"] in {"command_execution", "mcp_tool_call", "web_search", "file_change"}
        for e in completed
    ):
        raise RuntimeError("Unexpected tool call")
    answer = json.loads([i["text"] for i in completed if i["type"] == "agent_message"][-1])
    code = check_program(answer["program"])
    path = folder / "program.py"
    path.write_bytes(code.encode("utf8"))
    proof = {
        "model": model,
        "images": {name: hashlib.sha256(raw).hexdigest() for name, raw in images.items()},
        "program_sha256": hashlib.sha256(code.encode()).hexdigest(),
        "decision": answer["decision"],
    }
    (folder / "receipt.json").write_text(json.dumps(proof, indent=2))
    return path


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("skill", type=Path)
    p.add_argument("--base", required=True)
    p.add_argument("--instance", required=True)
    p.add_argument("--zone", required=True)
    p.add_argument("--project", required=True)
    p.add_argument("--remote-dir", required=True)
    p.add_argument("--model", default="gpt-6.2-astra")
    args = p.parse_args()
    gcloud = shutil.which("gcloud.cmd") or shutil.which("gcloud")
    flags = ["--tunnel-through-iap", "--zone=" + args.zone, "--project=" + args.project, "--quiet"]
    for rnd in range(1, 4):
        folder = args.output / f"author-{rnd}"
        while True:
            try:
                req = json.loads(read_url(args.base, f"round-{rnd}-request.json"))
                break
            except (HTTPError, URLError, TimeoutError):
                time.sleep(2)
        if req.get("status") == "skipped":
            continue
        images = {req[k]: read_url(args.base, req[k]) for k in ("overhead", "wrist")}
        program = folder / "program.py"
        if not program.exists():
            program = author(folder, req, images, args.skill.read_text(encoding="utf8"), args.model)
        target = f"{args.remote_dir}/round-{rnd}-program.py"
        subprocess.run(
            [gcloud, "compute", "scp", str(program), args.instance + ":" + target + ".incoming", *flags],
            check=True,
        )
        subprocess.run(
            [
                gcloud,
                "compute",
                "ssh",
                args.instance,
                *flags,
                "--command",
                f"mv {target}.incoming {target}",
            ],
            check=True,
        )
        print("Delivered round", rnd, flush=True)
