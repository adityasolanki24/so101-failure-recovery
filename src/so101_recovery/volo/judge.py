"""The camera check after each step. Two judges answer the same questions:

  VLMJudge       a vision-language model looks at the overhead + wrist frames before and after the step.
  SimStateJudge  MuJoCo ground truth, standing in for the VLM in simulation tests. It measures the monitor's
                 rules and decision logic, not the VLM's accuracy (report that separately).

check(step, before, after) -> {"holding": name|None, "in_target": bool|None, "moved": [names], "reason": str}
goal(instruction, final)   -> (ok, reason)   judged from the instruction, not the plan (so plan errors show)
"""
import base64
import json
import os

import numpy as np


class SimStateJudge:
    def __init__(self, sim, move_tol=.015, target_margin=.005):
        self.sim, self.move_tol, self.margin = sim, move_tol, target_margin

    def snapshot(self):
        return {"objects": {n: self.sim.object_pos(n) for n in self.sim.objects}, "frames": self.sim.frames()}

    def _holding(self):
        tool = self.sim.tool_pos()
        for name in self.sim.objects:
            p = self.sim.object_pos(name)
            if p[2] > .028 and np.linalg.norm(p - tool) < .035:
                return name
        return None

    def _in_target(self, name, target, objects):
        centre, radius = self.sim.target_region(target)
        p = objects[name]
        return bool(np.linalg.norm(p[:2] - centre[:2]) < radius - self.margin and p[2] < .03)

    def check(self, step, before, after):
        a, b = after["objects"], before["objects"]
        moved = [n for n in a if np.linalg.norm(a[n][:2] - b[n][:2]) > self.move_tol]
        holding = self._holding()
        out = {"holding": holding, "moved": moved, "in_target": None}
        if step.skill == "pick":
            moved = [n for n in moved if n != holding]
            out["moved"] = moved
            out["reason"] = f"holding {holding}" if holding else "gripper empty"
        else:
            out["in_target"] = self._in_target(step.object, step.target, a)
            out["reason"] = f"{step.object} {'in' if out['in_target'] else 'not in'} {step.target}"
        return out

    def goal(self, instruction, final):
        from .planner import rule_plan
        pairs = [(s.object, s.target) for s in rule_plan(instruction, self.sim.objects) if s.skill == "place"]
        missing = [o for o, t in pairs if not self._in_target(o, t, final["objects"])]
        return (not missing, "all objects in place" if not missing else f"not in place: {missing}")


def _jpeg_b64(rgb):
    import cv2
    ok, buf = cv2.imencode(".jpg", np.ascontiguousarray(rgb[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return base64.b64encode(buf.tobytes()).decode()


class VLMJudge:
    """OpenAI vision model (env OPENAI_API_KEY; model from VOLO_VLM_MODEL). `frames()` must return
    {"overhead": rgb, "wrist": rgb}. Object names are the planner's names (e.g. red_block)."""

    def __init__(self, frames, objects, model=None):
        from openai import OpenAI

        self.client, self.frames, self.objects = OpenAI(), frames, list(objects)
        self.model = model or os.environ.get("VOLO_VLM_MODEL", "gpt-4.1-mini")

    def snapshot(self):
        return {"frames": self.frames()}

    def _ask(self, question, images):
        content = [{"type": "text", "text": question}]
        for label, rgb in images:
            content += [{"type": "text", "text": label},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{_jpeg_b64(rgb)}"}}]
        reply = self.client.chat.completions.create(model=self.model, response_format={"type": "json_object"},
                                                    messages=[{"role": "user", "content": content}])
        return json.loads(reply.choices[0].message.content)

    def check(self, step, before, after):
        q = (f"An SO-101 robot arm just ran the step: {step.instruction!r}. Objects: {self.objects}. "
             "Compare BEFORE and AFTER. Answer JSON with keys: holding (object name in the gripper, or null), "
             "in_target (true/false if the step placed something, else null), moved (names of objects OTHER than "
             f"{step.object!r} that moved), reason (one short sentence).")
        images = [("BEFORE overhead", before["frames"]["overhead"]), ("AFTER overhead", after["frames"]["overhead"]),
                  ("AFTER wrist", after["frames"]["wrist"])]
        out = self._ask(q, images)
        holding = out.get("holding")
        return {"holding": holding if holding in self.objects else None, "in_target": out.get("in_target"),
                "moved": [m for m in out.get("moved", []) if m in self.objects], "reason": out.get("reason", "")}

    def goal(self, instruction, final):
        q = (f"The robot was told: {instruction!r}. Is that done in this overhead image? "
             "Answer JSON {ok: bool, reason: one sentence}.")
        out = self._ask(q, [("overhead", final["frames"]["overhead"])])
        return bool(out.get("ok")), out.get("reason", "")
