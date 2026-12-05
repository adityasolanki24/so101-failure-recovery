import ast
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

from env.world import write_json


def retrieve(root, task, failure, limit=3):
    terms = set(re.findall(r"[a-z]+", (task + " " + failure).lower()))
    candidates = []
    for path in sorted(Path(root).glob("*/skill.md")):
        validation = path.with_name("validation.json")
        if not validation.exists():
            continue
        value = json.loads(validation.read_text())
        if (
            not value.get("physical_result", {}).get("success")
            or value.get("provenance") != "llm_generated"
        ):
            continue
        text = path.read_text()[:10000]
        score = len(terms & set(re.findall(r"[a-z]+", text.lower())))
        if score:
            candidates.append(
                (
                    score,
                    {
                        "skill": path.parent.name,
                        "skill_md": text,
                        "policy": path.with_name("policy.py").read_text()[:24000],
                        "scope": value["limits"],
                    },
                )
            )
    return [
        entry
        for _, entry in sorted(candidates, key=lambda x: x[0], reverse=True)[:limit]
    ]


def grounded_motion_sources(code):
    """Require cube and box observations to flow into movement arguments.

    Conservative static dataflow for the restricted language. This rejects
    policies that call perception but then replay only literal coordinates.
    """
    bindings = {}
    moved = set()

    def sources(node):
        if isinstance(node, ast.Name):
            return bindings.get(node.id, set())
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id == "localize_object":
                prompt = (
                    node.args[0]
                    if node.args
                    else next(
                        (k.value for k in node.keywords if k.arg == "prompt"), None
                    )
                )
                if isinstance(prompt, ast.Constant) and isinstance(prompt.value, str):
                    text = prompt.value.lower()
                    if "red" in text and "cube" in text:
                        return {"red_cube"}
                    if "box" in text:
                        return {"box"}
        result = set()
        for child in ast.iter_child_nodes(node):
            result |= sources(child)
        return result

    def visit(statements):
        for node in statements:
            if isinstance(node, ast.Assign):
                value = sources(node.value)
                for target in node.targets:
                    for name in ast.walk(target):
                        if isinstance(name, ast.Name):
                            bindings[name.id] = value.copy()
            for call in ast.walk(node):
                if (
                    isinstance(call, ast.Call)
                    and isinstance(call.func, ast.Name)
                    and call.func.id == "move_to_pose"
                ):
                    argument = (
                        call.args[0]
                        if call.args
                        else next(
                            (k.value for k in call.keywords if k.arg == "xyz"), None
                        )
                    )
                    if argument is not None:
                        moved.update(sources(argument))
            if isinstance(node, (ast.If, ast.For)):
                visit(node.body)
                visit(node.orelse)

    visit(ast.parse(code).body)
    return moved


def promote(root, code, validation, diagnosis):
    if (
        validation.get("provenance") != "llm_generated"
        or not validation["physical_result"]["success"]
    ):
        raise ValueError("Only physically successful LLM policies can become skills")
    if not {"red_cube", "box"} <= grounded_motion_sources(code):
        raise ValueError(
            "Skill must re-localize cube and box, not replay joint coordinates"
        )
    slug = (
        "red_cube_missed_grasp_"
        + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
        + "_"
        + hashlib.sha256(code.encode()).hexdigest()[:8]
    )
    directory = Path(root) / slug
    directory.mkdir(parents=True)
    (directory / "policy.py").write_text(code)
    write_json(directory / "validation.json", validation)
    (directory / "skill.md").write_text(f"""# Recover a missed red-cube grasp

Use when the red cube remains on the table and the gripper closed above it.
Preconditions: the pinned SO-101 tabletop model; visible red cube and green box;
3 cm cube; near-upright objects in the tested workspace; top RGB-D camera available.

Strategy: re-observe and re-localize the cube and box; open the gripper, approach
from above, descend, close, lift clear of obstacles, carry to the box and release.
The exact validated program is policy.py; coordinates must be grounded on every run.

Physical verification: all eight red cube corners inside the box; gripper open,
no grasp contact, low velocity throughout the stability window. Read validation.json.

Previous failure: {validation["failure"]}
LLM diagnosis and correction: {diagnosis}

Validity: succeeded on the recorded failure snapshot. This does not establish
scene generalization; held-out replay results, including failures, are in validation.json.
No hardware validation.
""")
    return directory
