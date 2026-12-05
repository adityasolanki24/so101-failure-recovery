"""Instruction -> pick/place steps. A rule-based planner that needs no network, and an optional LLM planner.

"put both blocks in the bowl" with scene objects [red_block, blue_block, green_block]... is ambiguous about the
green block, so the rule planner only expands "both/all <noun>s" over objects the caller lists as task
candidates, or over colours the instruction names. Pass `objects` from perception (or the sim scene).
"""
import json
import os
import re

from .failures import Step

COLOURS = ("red", "blue", "green", "yellow", "orange", "purple", "black", "white", "pink")


def _pretty(name):
    return name.replace("_", " ")


def make_steps(pairs):
    steps = []
    for obj, target in pairs:
        steps.append(Step(len(steps), "pick", obj, None, f"pick up the {_pretty(obj)}"))
        steps.append(Step(len(steps), "place", obj, target, f"place the {_pretty(obj)} in the {_pretty(target)}"))
    return steps


def rule_plan(instruction, objects, targets=("bowl",)):
    """Return steps for 'put X (and Y) in/into/on the T'. Raises ValueError when it cannot parse."""
    text = instruction.lower()
    target = next((t for t in targets if re.search(rf"\b(in|into|on|onto|to)\s+(the\s+)?{_pretty(t)}\b", text)), None)
    if target is None:
        raise ValueError(f"no target among {targets} in {instruction!r}")
    head = text.split(_pretty(target))[0]
    named = [o for o in objects if any(c in head and c in o for c in COLOURS)]
    if not named:
        match = re.search(r"\b(both|all)\s+(?:the\s+)?(\w+?)s?\b", head)
        if match:
            noun = match.group(2)
            named = [o for o in objects if noun in o]
            if match.group(1) == "both" and len(named) != 2:
                raise ValueError(f"'both {noun}s' but candidates are {named}")
    if not named:
        raise ValueError(f"no objects from {objects} named in {instruction!r}")
    named.sort(key=lambda o: head.find(o.split("_")[0]) if o.split("_")[0] in head else 99)
    return make_steps([(o, target) for o in named])


def llm_plan(instruction, objects, targets=("bowl",), model=None):
    """Plan with an OpenAI model (env OPENAI_API_KEY, VOLO_PLANNER_MODEL). Output is validated against the scene."""
    from openai import OpenAI

    model = model or os.environ.get("VOLO_PLANNER_MODEL", "gpt-4.1-mini")
    prompt = (f"Robot arm task: {instruction!r}. Objects: {list(objects)}. Targets: {list(targets)}. "
              "Return JSON {\"pairs\": [[object, target], ...]} in execution order, using only listed names.")
    reply = OpenAI().chat.completions.create(model=model, response_format={"type": "json_object"},
                                             messages=[{"role": "user", "content": prompt}])
    pairs = json.loads(reply.choices[0].message.content)["pairs"]
    bad = [p for p in pairs if p[0] not in objects or p[1] not in targets]
    if bad:
        raise ValueError(f"planner named unknown objects/targets: {bad}")
    return make_steps(pairs)


def plan(instruction, objects, targets=("bowl",), use_llm=False):
    if use_llm:
        return llm_plan(instruction, objects, targets)
    return rule_plan(instruction, objects, targets)
