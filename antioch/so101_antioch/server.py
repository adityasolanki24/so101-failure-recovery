"""Single-client TCP server for the Isaac SO-101 (runs inside the Antioch session, on the main sim thread)."""
from __future__ import annotations

import select
import socket
import time

import numpy as np

from . import protocol


class ArmServer:
    """Serves protocol.py requests against an IsaacSO101.

    gate=True is a scored run: `truth` and `reset` are refused (a policy must not see ground truth), and
    the caller's `on_step` decides when the episode is over. gate=False is the free sim-arm used by VoLo and
    the robot agent.
    """

    def __init__(self, sim, port: int = protocol.PORT, *, gate: bool, on_step=None, logger=None):
        self.sim, self.gate, self.on_step, self.logger = sim, gate, on_step, logger
        self.listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.listener.bind(("0.0.0.0", port))
        self.listener.listen(1)
        self.listener.setblocking(False)
        self.client = None
        self.episode_over = False
        self.connections = 0
        self.requests = 0
        self.actions = []
        self.skill_queue = []      # joint targets of the running rescue skill, executed between requests
        self.skill_name = None

    def _log(self, msg):
        if self.logger:
            self.logger.info(msg)

    def _advance_skill(self) -> None:
        if self.skill_queue:
            a = self.skill_queue.pop(0)
            self.sim.step(a)
            self.actions.append(a)
            if not self.skill_queue:
                self.skill_name = None

    def poll(self, timeout: float = 0.05) -> bool:
        """Accept or serve one request (and advance a running skill by one step). False when the gate client left."""
        if self.skill_queue:
            self._advance_skill()
            timeout = 0.0
        if self.client is None:
            ready, _, _ = select.select([self.listener], [], [], timeout)
            if ready:
                self.client, addr = self.listener.accept()
                self.client.setblocking(True)
                self.client.settimeout(300)
                self.client.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                self.connections += 1
                self._log(f"client connected from {addr}")
            return True
        ready, _, _ = select.select([self.client], [], [], timeout)
        if not ready:
            return True
        try:
            header, _ = protocol.recv(self.client)
        except (ConnectionError, OSError, ValueError) as exc:
            self._log(f"client gone: {exc}")
            self.client.close()
            self.client = None
            return True
        self.requests += 1
        keep = True
        try:
            reply, arrays = self.handle(header)
            if header.get("cmd") == "bye":
                keep = not self.gate
        except Exception as exc:  # noqa: BLE001 - report to the client, keep the sim alive
            reply, arrays = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}, None
        reply.setdefault("episode_over", self.episode_over)
        reply.setdefault("skill_active", bool(self.skill_queue))
        try:
            protocol.send(self.client, reply, arrays)
        except OSError:
            self.client.close()
            self.client = None
        if header.get("cmd") == "bye" and self.client is not None:
            self.client.close()
            self.client = None
        return keep

    def handle(self, header: dict):
        cmd = header.get("cmd")
        sim = self.sim
        if cmd == "hello":
            return {"ok": True, "meta": {**sim.meta(), "gate": self.gate}}, None
        if cmd == "observe":
            obs = sim.observation(images=bool(header.get("images", True)))
            return {"ok": True, "t": sim.ticks / sim.hz, "task": sim.layout.task}, obs
        if cmd == "step" and self.skill_queue:
            return {"ok": False, "error": f"skill {self.skill_name!r} is still running"}, None
        if cmd == "step":
            acts = np.asarray(header["actions"], float).reshape(-1, 6)
            done = 0
            for a in acts:
                if self.episode_over:
                    break
                sim.step(a)
                self.actions.append(a)
                done += 1
                if self.on_step is not None and self.on_step():
                    self.episode_over = True
            return {"ok": True, "t": sim.ticks / sim.hz, "steps": done, "telemetry": sim.telemetry()}, None
        if cmd == "telemetry":
            return {"ok": True, "telemetry": sim.telemetry()}, None
        if cmd == "truth":
            if self.gate:
                return {"ok": False, "error": "ground truth is not available during a gate run"}, None
            return {"ok": True, "truth": sim.truth()}, None
        if cmd == "reset":
            if self.gate:
                return {"ok": False, "error": "reset is not available during a gate run"}, None
            sim.apply_layout(int(header["layout_id"]))
            self.episode_over = False
            return {"ok": True, "meta": sim.meta()}, None
        if cmd in ("skill", "fault") and self.gate:
            return {"ok": False, "error": f"{cmd} is not available during a gate run"}, None
        if cmd == "skill":
            # Blocking rescue skill (home, release, pick obj, place obj target); runs to completion.
            from .policies import skill_plan

            plan = skill_plan(header["name"], sim.truth(), sim.q(), sim.hz, sim.lower, sim.upper,
                              obj=header.get("object"), target=header.get("target"))
            if header.get("wait", True):
                for a in plan:
                    sim.step(a)
                    self.actions.append(a)
                return {"ok": True, "steps": len(plan), "t": sim.ticks / sim.hz, "telemetry": sim.telemetry()}, None
            self.skill_queue, self.skill_name = list(plan), header["name"]   # runs while the client polls
            return {"ok": True, "steps": len(plan), "t": sim.ticks / sim.hz, "skill_active": True}, None
        if cmd == "fault":
            kind, obj = header["kind"], header.get("object", sim.layout.target)
            if kind == "friction":
                mu, scale = header.get("mu"), header.get("scale")
                sim.set_friction(obj, mu=None if mu is None else float(mu),
                                 scale=None if scale is None else float(scale))
            elif kind == "force":
                sim.push(obj, header["force"], float(header.get("duration", 0.05)))
            else:
                return {"ok": False, "error": f"unknown fault {kind!r}; use friction or force"}, None
            return {"ok": True}, None
        if cmd == "bye":
            return {"ok": True}, None
        return {"ok": False, "error": f"unknown cmd {cmd!r}"}, None

    def wait_for_client(self, seconds: float, cancelled) -> bool:
        end = time.monotonic() + seconds
        while self.client is None and time.monotonic() < end:
            cancelled()
            self.poll(0.25)
        return self.client is not None

    def close(self):
        for s in (self.client, self.listener):
            try:
                if s is not None:
                    s.close()
            except OSError:
                pass
