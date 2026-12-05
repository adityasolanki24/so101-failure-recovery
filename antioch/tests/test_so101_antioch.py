"""Laptop tests (no Isaac): kinematics, layouts, scorer, scripted plan, wire protocol and server."""
import socket
import threading

import numpy as np
import pytest

from so101_antioch import kinematics as K
from so101_antioch import protocol
from so101_antioch.layouts import BOWL_RADIUS, LAYOUTS, layout
from so101_antioch.policies import EpisodeScorer, RandomPolicy, ScriptedPolicy
from so101_antioch.server import ArmServer


def test_layouts_fixed_and_split():
    assert [lay.layout_id for lay in LAYOUTS] == list(range(10))
    assert [lay.split for lay in LAYOUTS].count("held_out") == 3
    assert layout(0).blocks["red_block"][:2] == (0.205, 0.095)
    with pytest.raises(Exception):
        layout(10)


@pytest.mark.parametrize("lay", LAYOUTS, ids=lambda lay: f"layout-{lay.layout_id}")
def test_top_down_ik_reaches_block_and_bowl(lay):
    x, y, _ = lay.blocks[lay.target]
    q, err = K.solve_top_down([x, y, 0.008])
    assert err < 2e-3
    assert np.all(q >= K.LOWER - 1e-6) and np.all(q <= K.UPPER + 1e-6)
    _, err = K.solve_top_down([*lay.bowl, 0.032])
    assert err < 2e-3


def fake_truth(lay):
    t = {n: {"pos": [x, y, 0.01], "yaw": yaw} for n, (x, y, yaw) in lay.blocks.items()}
    t["bowl"] = {"pos": [*lay.bowl, 0.0], "radius": BOWL_RADIUS}
    return t


def test_scripted_plan_passes_over_block_and_bowl():
    lay = layout(0)
    pol = ScriptedPolicy(fake_truth(lay), lay.target, 30, K.LOWER, K.UPPER)
    tools = np.array([K.tool_pose(pol.act())[0] for _ in range(len(pol.plan))])
    assert pol.done
    block = np.array([*lay.blocks[lay.target][:2]])
    assert np.min(np.linalg.norm(tools[:, :2] - block, axis=1) + np.abs(tools[:, 2] - 0.008)) < 0.005
    assert np.min(np.linalg.norm(tools[:, :2] - np.array(lay.bowl), axis=1)) < 0.005
    assert len(pol.plan) / 30 < 15


def test_random_policy_bounded():
    pol = RandomPolicy(0, K.LOWER, K.UPPER)
    acts = np.array([pol.act() for _ in range(300)])
    assert np.all(acts >= K.LOWER) and np.all(acts <= K.UPPER)


def test_scorer_success_and_drop():
    s = EpisodeScorer("red_block", (0.2, -0.1), 30, 30)
    for i in range(30):          # lifted
        s.update(i / 30, {"red_block": np.array([0.2, 0.1, 0.06])})
    for i in range(30, 60):      # rests in bowl
        s.update(i / 30, {"red_block": np.array([0.21, -0.1, 0.01])})
    assert s.lifted and not s.dropped and s.success_t == pytest.approx(1.0, abs=0.05)
    d = EpisodeScorer("red_block", (0.2, -0.1), 30, 30)
    d.update(0, {"red_block": np.array([0.2, 0.1, 0.06])})
    d.update(0.1, {"red_block": np.array([0.2, 0.05, 0.01])})
    assert d.dropped and d.success_t is None


def test_protocol_roundtrip():
    a, b = socket.socketpair()
    img = np.random.default_rng(0).integers(0, 255, (48, 64, 3), dtype=np.uint8)
    protocol.send(a, {"cmd": "x", "v": 1}, {"img": img, "s": np.arange(6, dtype=np.float32)})
    header, arrays = protocol.recv(b)
    assert header["cmd"] == "x" and np.array_equal(arrays["img"], img) and arrays["s"].dtype == np.float32
    a.close(), b.close()


class FakeSim:
    hz = 30.0

    def __init__(self):
        self.ticks, self.q_ = 0, np.zeros(6)
        self.layout = layout(0)

    def meta(self):
        return {"hz": self.hz, "layout_id": 0, "split": "seen", "task": self.layout.task, "image_shape": [4, 4, 3]}

    def observation(self, images=True):
        o = {"observation.state": self.q_.astype(np.float32)}
        if images:
            o["observation.images.overhead"] = np.zeros((4, 4, 3), np.uint8)
            o["observation.images.wrist"] = np.zeros((4, 4, 3), np.uint8)
        return o

    def step(self, a):
        self.q_, self.ticks = np.asarray(a, float), self.ticks + 1

    def telemetry(self):
        return {"q": self.q_.tolist()}

    def truth(self):
        return {"red_block": {"pos": [0, 0, 0]}}


def _serve(server, stop):
    while not stop.is_set():
        if not server.poll(0.02) or server.episode_over and server.client is None:
            break


def test_gate_server_hides_truth_and_ends_episode():
    sim = FakeSim()
    server = ArmServer(sim, 0, gate=True, on_step=lambda: sim.ticks >= 5)
    port = server.listener.getsockname()[1]
    stop = threading.Event()
    th = threading.Thread(target=_serve, args=(server, stop), daemon=True)
    th.start()
    arm = protocol.AntiochArm("127.0.0.1", port, timeout=5)
    assert arm.meta["gate"] is True
    obs = arm.observation()
    assert obs["observation.images.wrist"].shape == (4, 4, 3) and obs["task"]
    with pytest.raises(RuntimeError):
        arm.truth()
    reply = arm.step_chunk(np.ones((8, 6)))
    assert reply["steps"] == 5 and reply["episode_over"] and sim.ticks == 5
    arm.close()
    th.join(2)
    stop.set()
    server.close()


def test_free_server_runs_skill_while_telemetry_flows():
    sim = FakeSim()
    sim.lower, sim.upper = K.LOWER, K.UPPER
    sim.q = lambda: sim.q_
    server = ArmServer(sim, 0, gate=False)
    port = server.listener.getsockname()[1]
    stop = threading.Event()
    th = threading.Thread(target=_serve, args=(server, stop), daemon=True)
    th.start()
    arm = protocol.AntiochArm("127.0.0.1", port, timeout=5)
    ticks = []
    arm.home(tick=ticks.append)
    assert np.allclose(sim.q_[:5], K.HOME[:5]) and len(ticks) >= 1
    stop.set()
    arm.close()
    th.join(2)
    server.close()
