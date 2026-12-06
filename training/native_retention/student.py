"""Run the two instructions through one native GR00T checkpoint and action clock."""

import numpy as np
import torch
from continual_tasks import instruction, new_scene
from episodes import CFG, TICKS, USED, digest, judge
from native_decoder_fit import image_input, latent_noise, processor_edge
from native_decoder_lessons import commands
from native_pair_data import window
from native_pair_model import load_verified
from torch.utils.data import default_collate

from so101_recovery.volo.learned_client import CAMERAS, to_model_units, to_sim_units
from so101_recovery.volo.pick_gate import GATE


class Student:
    def __init__(self, checkpoint, *, exported_sha256=None):
        self.policy, self.pre, self.post = load_verified(
            checkpoint, exported_sha256 or CFG["parent_sha256"]
        )
        head = self.policy._groot_model.action_head
        if head.num_inference_timesteps != 1:
            raise ValueError("Wrong solver in exported parent")
        self.first, self.last = head.action_decoder.layer1, head.action_decoder.layer2
        if exported_sha256 is not None:
            return
        # These channels make exactly zero contribution to all six deployed outputs.
        unused = torch.where((self.last.W[0, :, :6] == 0).all(1))[0]
        if len(unused) < 512:
            raise ValueError("Expected 512 unused native hidden units")
        self.units = unused[:512]
        self.original = self.weights()

    def weights(self):
        u = self.units
        return {
            k: v.detach().cpu().clone()
            for k, v in (
                ("first", self.first.W[0][:, u]),
                ("bias", self.first.b[0, u]),
                ("last", self.last.W[0, u, :6]),
            )
        }

    @torch.no_grad()
    def install(self, weights):
        u = self.units
        self.first.W[0][:, u] = weights["first"].to(self.first.W)
        self.first.b[0, u] = weights["bias"].to(self.first.b)
        self.last.W[0, u, :6] = weights["last"].to(self.last.W)

    @torch.inference_mode()
    def query(self, obs, task, labels=None, capture=False):
        prompt = GATE["instruction"] if task == "pick" else instruction("place", "red")
        row = window(
            to_model_units(obs["observation.state"]),
            [image_input(obs[CAMERAS[0]], "workcell"), obs[CAMERAS[1]]],
            prompt,
            to_model_units(labels) if labels is not None else None,
        )
        with processor_edge(self.pre, 384):
            batch = self.pre(default_collate([row]))
        y = None
        if labels is not None:
            core = self.policy._groot_model
            _, ai = core.prepare_input(
                self.policy._filter_groot_inputs(batch, include_action=True)
            )
            y = ai.action[0, :, :6].detach().cpu().float()
        tokens = []
        hook = None
        if capture:

            def capture_input(module, args):
                tokens.append(args[0][0, -40:].detach().cpu().float().clone())

            hook = self.first.register_forward_pre_hook(capture_input)
        try:
            pred = self.policy.predict_action_chunk(batch, noise=latent_noise(1))
        finally:
            if hook is not None:
                hook.remove()
        knots = to_sim_units(self.post(pred.float()).cpu().numpy()[0])
        if knots.shape != (40, 6) or not np.isfinite(knots).all():
            raise ValueError("Invalid native motor commands")
        return knots, (tokens[0] if capture else None), pred[0].float().cpu(), y


def rollout(
    student, camera, layout, task, features=False, *, views=None, predictions=None
):
    sim = new_scene(layout)
    try:
        score = judge(sim, task)
        start = digest(sim.integration_state())
        history, queries, anchors = [], [], []
        for tick, n in zip(TICKS, USED, strict=True):
            state = digest(sim.integration_state())
            if views is None:
                obs = camera.observation(sim)
            else:
                if state not in views:
                    views[state] = camera.observation(sim)
                obs = views[state]
            prompt_task = "pick" if task == "place_on_pick" else task
            key = (state, prompt_task)
            if predictions is not None and key in predictions:
                knots, x, pred, _ = predictions[key]
            else:
                result = student.query(obs, prompt_task, capture=features)
                knots, x, pred, _ = result
                if predictions is not None:
                    predictions[key] = result
            use = min(n, (240 - tick) // 4) if task == "pick" else n
            if features:
                anchors.append(x[:use].clone())
            queries.append(
                {
                    "tick": tick,
                    "command": digest(pred.numpy()),
                    "state": state,
                    "images": [digest(obs[c]) for c in CAMERAS],
                }
            )
            for command in commands(knots[:use], sim.env.data.ctrl.copy(), 4):
                sim.step(command, score)
                history.append(sim.env.data.ctrl.copy())
                if score.reason:
                    break
            if score.reason:
                break
        actions = np.stack(history)
        metrics = (
            {
                "success": score.reason == "lifted_and_held",
                "reason": score.reason or "timeout",
                "lift_m": score.max_lift_m,
                "hold_s": score.longest_hold_s,
            }
            if task == "pick"
            else score.metrics()
        )
        return (
            {
                "layout": layout,
                "task": task,
                "start": start,
                "end": digest(sim.integration_state()),
                "metrics": metrics,
                "queries": queries,
                "ticks": len(actions),
                "actions_sha256": digest(actions),
            },
            actions,
            anchors,
        )
    finally:
        sim.env.close()
