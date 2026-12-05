"""Teacher-off learned-policy pick gate. Run with 'run --out DIR' or 'compare BEFORE AFTER'."""
import argparse
import asyncio
import base64
import hashlib
import json
import subprocess
import tempfile
import time
from pathlib import Path

import cv2
import mujoco
import numpy as np
from mcap.writer import Writer
from websockets.asyncio.server import serve
from websockets.sync.client import connect
from vlm_orchestrator.protocols.openpi_ws import OpenpiWsSession
from vlm_orchestrator.proxy import OrchestratorProxy, ProxyConfig
from vlm_orchestrator.strategies.base import StrategyContext
from vlm_orchestrator.strategies.passthrough import PassthroughStrategy
from vlm_orchestrator.utils import codec

from .backend import JOINTS
from .episode_log import IMAGE_SCHEMA, read_mcap
from .learned_client import unit_profile_metadata
from .pick_gate import GATE, GATE_SHA, LAYOUTS, PickScene, PickScore, digest

HZ = 30
WIDTH, HEIGHT = 640, 480
CHUNK = 40
ROOT = Path(__file__).resolve().parents[3]
NUMBERS = {"type": "array", "items": {"type": "number"}}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    # All writers are local to one evaluator process. Readers only see completed manifests.
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def revision(directory):
    return subprocess.check_output(["git", "-C", str(directory), "rev-parse", "HEAD"], text=True).strip()


class Evidence:
    def __init__(self, stream, *, spatial=False):
        self.writer = Writer(stream)
        self.writer.start(library="so101-teacher-off")
        self.channels = {}
        self.t0 = time.time_ns()
        for eye in ("overhead", "wrist"):
            self.register(f"/camera/{eye}", "foxglove.CompressedImage", IMAGE_SCHEMA)
        chunk_fields = {"tick": {"type": "integer"}, "state_rad": NUMBERS, "instruction": {"type": "string"},
                        "actions_rad": {"type": "array", "items": NUMBERS}}
        if spatial:
            chunk_fields.update(model_state_native=NUMBERS, overhead_rgb_sha256={"type": "string"})
        self.register("/so101/learned_chunk", "so101.LearnedChunk", {"type": "object", "properties": chunk_fields})
        self.register("/so101/control", "so101.PickControl", {"type": "object", "properties": {
            "tick": {"type": "integer"}, "observation_tick": {"type": "integer"}, "chunk_index": {"type": "integer"},
            "state_before_rad": NUMBERS, "requested_action_rad": NUMBERS, "applied_action_rad": NUMBERS,
            "state_after_rad": NUMBERS, "red_xyz_m": NUMBERS, "start_s": {"type": "number"},
            "end_s": {"type": "number"}, "physics_samples": {"type": "array", "items": {"type": "array"}}}})
        self.register("/so101/pick_outcome", "so101.PickOutcome", {"type": "object", "properties": {
            "success": {"type": "boolean"}, "reason": {"type": "string"}, "max_lift_m": {"type": "number"},
            "longest_hold_s": {"type": "number"}, "teacher_actions": {"type": "integer"}}})

    def register(self, topic, name, schema):
        sid = self.writer.register_schema(name, "jsonschema", json.dumps(schema).encode())
        self.channels[topic] = self.writer.register_channel(topic, "json", sid)

    def message(self, topic, t, tick, payload):
        ns = self.t0 + round(t * 1e9)
        self.writer.add_message(self.channels[topic], ns, json.dumps(payload, allow_nan=False).encode(), ns, sequence=tick)

    def images(self, t, tick, obs):
        ns = self.t0 + round(t * 1e9)
        for eye in ("overhead", "wrist"):
            image = obs[f"observation.images.{eye}"]
            ok, data = cv2.imencode(".png", np.ascontiguousarray(image[..., ::-1]))
            if not ok:
                raise RuntimeError("Could not encode the policy input")
            self.message(f"/camera/{eye}", t, tick, {"timestamp": {"sec": ns // 10**9, "nsec": ns % 10**9},
                "frame_id": eye, "format": "png", "data": base64.b64encode(data).decode("ascii")})


class LearnedBackend:
    """The passthrough proxy can access the model client and its RGB/joint inputs only."""
    def __init__(self, source, *, spatial=False):
        self.source = source
        self.spatial = spatial

    async def connect(self):
        return self

    async def recv_metadata(self):
        return {"actor": "learned_policy", "unit": "absolute_radians", "joints": list(JOINTS)}

    async def infer(self, request):
        q = np.concatenate((request["observation/joint_position"], request["observation/gripper_position"]))
        observation = {"observation.state": q, "observation.images.overhead": request["observation/exterior_image_1_left"],
                       "observation.images.wrist": request["observation/wrist_image_left"]}
        actions = await asyncio.to_thread(self.source.act, observation, request["prompt"])
        reply = {"actor": "learned_policy", "actions": np.asarray(actions)}
        if self.spatial:
            from .spatial_observation import model_input_trace
            reply.update(model_input_trace(q, observation["observation.images.overhead"], self.source.last_model_state))
        return reply

    async def close(self):
        pass  # The source is reset between episodes and closed by the run's owner.


class PickTrial:
    """One fresh websocket and one deterministic scene per first attempt."""
    def __init__(self, layout_id, directory, *, execute_steps=CHUNK, native_horizon=None, spatial_transform_sha=None):
        self.layout = LAYOUTS[layout_id]
        self.directory = directory
        self.native_horizon = native_horizon
        self.spatial_transform_sha = spatial_transform_sha
        self.max_chunk = CHUNK if native_horizon is None else native_horizon
        if type(self.max_chunk) is not int or self.max_chunk < 1:
            raise ValueError("Invalid policy horizon")
        if type(execute_steps) is not int or not 1 <= execute_steps <= self.max_chunk:
            raise ValueError(f"execute_steps must be 1..{self.max_chunk}")
        self.execute_steps = execute_steps

    async def serve(self, host, port, handle):
        async def on_session(ws):
            await handle(OpenpiWsSession(ws))
        async with serve(on_session, host, port, compression=None, max_size=None, ping_interval=None) as server:
            address = f"ws://{host}:{server.sockets[0].getsockname()[1]}"
            await asyncio.to_thread(self.simulate, address)

    def execute(self, source):
        source.reset(self.layout["seed"])
        backend = LearnedBackend(source, spatial=self.spatial_transform_sha is not None)
        proxy = OrchestratorProxy(ProxyConfig(host="127.0.0.1", port=0, frontend=self, backend=backend,
                                              strategy=PassthroughStrategy(StrategyContext(vlm=None))))
        proxy.serve_forever()
        return self.outcome

    def simulate(self, address):
        sim = PickScene(self.layout["id"], hz=HZ, width=WIDTH, height=HEIGHT)
        try:
            with connect(address, compression=None, max_size=None, ping_interval=None) as ws:
                meta = codec.unpackb(ws.recv(timeout=60))
                if meta != {"orchestrator": True, "actor": "learned_policy", "unit": "absolute_radians", "joints": list(JOINTS)}:
                    raise RuntimeError(f"Unexpected VoLo backend greeting: {meta}")
                with (self.directory / "episode.mcap").open("xb") as stream:
                    log = Evidence(stream, spatial=self.spatial_transform_sha is not None)
                    self.outcome = self.rollout(sim, ws, log)
                    log.writer.finish()
            sim.save_state(self.directory / "final_state.npz")
        finally:
            sim.env.close()

    def prepare(self, sim, score):
        return {}

    def rollout(self, sim, ws, log):
        packer = codec.Packer()
        initial_xyz = sim.object_pos(GATE["target"]).tolist()
        initial_state_sha = hashlib.sha256(sim.integration_state().astype("<f8").tobytes()).hexdigest()
        score = PickScore(initial_xyz[2])
        provenance = self.prepare(sim, score)
        start_tick = sim.ticks
        chunks = clipped = 0
        while sim.ticks < round(HZ * GATE["horizon_s"]) and score.reason is None:
            obs_tick = sim.ticks
            obs = sim.observation()
            q = obs["observation.state"]
            start = float(sim.env.data.time)
            log.images(start, obs_tick, obs)
            ws.send(packer.pack({"prompt": GATE["instruction"], "__episode_id": f"pick-{self.layout['id']}", "__step": obs_tick,
                "observation/joint_position": q[:5], "observation/gripper_position": q[5:],
                "observation/exterior_image_1_left": obs["observation.images.overhead"],
                "observation/wrist_image_left": obs["observation.images.wrist"]}))
            reply = codec.unpackb(ws.recv(timeout=300))
            actions = np.asarray(reply.get("actions"))
            if (reply.get("actor") != "learned_policy" or any(reply.get(f"orchestrator_{tool}") for tool in
                    ("grasp_tool", "place_tool", "tool_chain", "subgoals", "instruction", "flush_actions"))
                    or actions.ndim != 2 or actions.shape[1] != 6 or not 1 <= len(actions) <= self.max_chunk
                    or ((self.native_horizon is not None or self.execute_steps < self.max_chunk) and len(actions) != self.max_chunk)
                    or not np.isfinite(actions).all()):
                raise ValueError("Invalid learned-policy response from the passthrough proxy")
            chunks += 1
            trace = {}
            if self.spatial_transform_sha is not None:
                trace = {key: reply[key] for key in ("model_state_native", "overhead_rgb_sha256")}
            log.message("/so101/learned_chunk", start, obs_tick, {"tick": obs_tick, "state_rad": q.tolist(),
                        "instruction": GATE["instruction"], "actions_rad": actions.tolist(), **trace})
            for index, action in enumerate(actions[:self.execute_steps]):
                tick = sim.ticks
                before = sim.env.data.qpos[:6].tolist()
                start = float(sim.env.data.time)
                samples = sim.step(action, score)
                applied = sim.env.data.ctrl.tolist()
                clipped += int(not np.array_equal(action, applied))
                log.message("/so101/control", float(sim.env.data.time), tick, {"tick": tick, "observation_tick": obs_tick,
                    "chunk_index": index, "start_s": start, "end_s": float(sim.env.data.time), "state_before_rad": before,
                    "requested_action_rad": action.tolist(), "applied_action_rad": applied,
                    "state_after_rad": sim.env.data.qpos[:6].tolist(), "red_xyz_m": sim.object_pos(GATE["target"]).tolist(),
                    "physics_samples": samples})
                if score.reason or sim.ticks == round(HZ * GATE["horizon_s"]):
                    break
        outcome = {"layout_id": self.layout["id"], "split": self.layout["split"], "seed": self.layout["seed"],
            "initial_state_sha256": initial_state_sha, "initial_red_xyz_m": initial_xyz,
            "final_red_xyz_m": sim.object_pos(GATE["target"]).tolist(),
            "success": score.reason == "lifted_and_held", "reason": score.reason or "timeout",
            "max_lift_m": score.max_lift_m, "longest_hold_s": score.longest_hold_s,
            "duration_s": float(sim.env.data.time), "control_ticks": sim.ticks - start_tick, "teacher_actions": 0,
            "model_queries": chunks, "clipped_ticks": clipped, **provenance}
        if self.native_horizon is not None:
            outcome["native_horizon"] = self.native_horizon
        if self.spatial_transform_sha is not None:
            outcome["spatial_transform_sha256"] = self.spatial_transform_sha
        if self.execute_steps < self.max_chunk:
            outcome["execute_steps"] = self.execute_steps
        log.message("/so101/pick_outcome", float(sim.env.data.time), sim.ticks, outcome)
        return outcome


def contract(execute_steps=CHUNK):
    result = {"gate_sha256": GATE_SHA, "physics_dt_s": .005, "control_hz": HZ, "horizon_s": GATE["horizon_s"],
            "seeding": "deterministic scene; GR00T serving protocol does not expose a diffusion RNG seed",
            "camera": {"overhead": "overhead", "wrist": "wrist_cam", "rgb_hw": [HEIGHT, WIDTH]},
            "action_order": list(JOINTS), "action_units": "absolute radians", **unit_profile_metadata(), "teacher": "disabled",
            "chunk_execution": f"apply returned chunk (1..{CHUNK}) before re-observing",
            "physics_sample_order": ["t_s", "red_center_z_m", "fixed_jaw_positive_force",
                                     "moving_jaw_positive_force", "commanded_gripper_aperture"],
            "mujoco": mujoco.__version__, "sim_revision": revision(ROOT / "upstream/simulator"),
            "volo_revision": revision(ROOT / "upstream/volo-agent"),
            "scorer_sha256": sha(Path(__file__).with_name("pick_gate.py"))}
    if execute_steps != CHUNK:
        result.update(execute_steps=execute_steps, chunk_execution=f"apply first {execute_steps} returned actions before re-observing")
    return result


def validate_admission(meta):
    if (meta.get("action_hz") != HZ or meta.get("horizon") != CHUNK or not meta.get("artifact_identity")
            or any(meta.get(k) != v for k, v in unit_profile_metadata().items())
            or meta.get("semantics") != "so101-degrees-gripper-percent-v1"
            or meta.get("model_cameras") != ["observation.images.camera_0", "observation.images.camera_1"]):
        raise ValueError("Model admission does not match the frozen gate's rate, action semantics and camera inputs")


def run(directory, layout_ids, source, *, execute_steps=CHUNK):
    meta = source.metadata
    validate_admission(meta)
    settings = {"schema": "so101.teacher_off_run.v1", "gate": GATE, "contract": contract(execute_steps), "policy": meta}
    return evaluate_layout_set(directory, layout_ids, source, settings, execute_steps=execute_steps)


def publish_episode(stage, target):
    """Allow a transient Windows file handle to close before the atomic rename."""
    deadline = time.monotonic() + 2
    delay = .05
    while True:
        if target.exists():
            raise FileExistsError(f"Episode destination already exists: {target}")
        try:
            stage.rename(target)
            return
        except PermissionError as exc:
            remaining = deadline - time.monotonic()
            if getattr(exc, "winerror", None) != 5 or remaining <= 0:
                raise
            time.sleep(min(delay, remaining))
            delay = min(2 * delay, .4)


def evaluate_layout_set(directory, layout_ids, source, settings, *, execute_steps=CHUNK):
    if len(set(layout_ids)) != len(layout_ids):
        raise ValueError("Each layout must be evaluated exactly once per run")
    directory.mkdir(parents=True, exist_ok=True)
    manifest = directory / "run.json"
    if manifest.exists() and json.loads(manifest.read_text()) != settings:
        raise ValueError("Cannot mix different checkpoints or contracts in an existing run")
    write_json(manifest, settings)
    results = []
    for id_ in layout_ids:
        target = directory / f"layout-{id_}"
        if not target.exists():
            t0 = time.monotonic()
            with tempfile.TemporaryDirectory(dir=directory) as tmp:
                stage = Path(tmp) / target.name
                stage.mkdir()
                trial = PickTrial(id_, stage, execute_steps=execute_steps, native_horizon=settings["contract"].get("native_horizon"),
                                  spatial_transform_sha=settings["contract"].get("spatial_transform_sha256"))
                outcome = trial.execute(source)
                outcome.update({"run_sha256": digest(settings), "unit_profile": source.metadata["unit_profile"],
                                "unit_profile_sha256": source.metadata["unit_profile_sha256"], "wall_s": time.monotonic() - t0,
                                "mcap_sha256": sha(stage / "episode.mcap"), "final_state_sha256": sha(stage / "final_state.npz")})
                write_json(stage / "metadata.json", outcome)
                publish_episode(stage, target)
        report = read_result(directory, id_, digest(settings))
        print(f"Layout {id_} ({report['split']}): {report['reason']}, max lift {report['max_lift_m'] * 1000:.2f} mm", flush=True)
        results.append(report)
    return results


def read_result(directory, id_, run_sha):
    target = directory / f"layout-{id_}"
    row = json.loads((target / "metadata.json").read_text())
    run_contract = json.loads((directory / "run.json").read_text())["contract"]
    if (row["layout_id"] != id_ or row["seed"] != LAYOUTS[id_]["seed"] or row["split"] != LAYOUTS[id_]["split"]
            or row.get("execute_steps") != run_contract.get("execute_steps")
            or row.get("native_horizon") != run_contract.get("native_horizon")
            or row.get("spatial_transform_sha256") != run_contract.get("spatial_transform_sha256")
            or ("native_horizon" in run_contract and any(row.get(k) != run_contract.get(k)
                for k in ("unit_profile", "unit_profile_sha256")))
            or row["teacher_actions"] != 0 or row["run_sha256"] != run_sha or row["mcap_sha256"] != sha(target / "episode.mcap")
            or row["final_state_sha256"] != sha(target / "final_state.npz")):
        raise ValueError(f"Evidence or provenance mismatch in {target}")
    audit_recording(target / "episode.mcap", row)
    return row


def audit_recording(path, report, *, prefix_score=None):
    """Recompute the score and trace each applied action back to its model query."""
    recovery = report.get("recovery_snapshot", {})
    if bool(recovery) != (prefix_score is not None):
        raise ValueError("Recovery audit requires the score recreated from its original verified prefix")
    score = prefix_score if recovery else PickScore(report["initial_red_xyz_m"][2])
    query_at = None
    actions = []
    max_chunk = report.get("native_horizon", CHUNK)
    execute_steps = report.get("execute_steps", max_chunk)
    if type(max_chunk) is not int or type(execute_steps) is not int or not 1 <= execute_steps <= max_chunk:
        raise ValueError("Invalid execution horizon in recording")
    ticks = recovery.get("offset_tick", 0)
    queries = 0
    views = {"overhead": [], "wrist": []}
    query_times = []
    start_time = last_time = recovery.get("offset_s", 0.)
    origin_ns = None
    recorded = None
    for topic, stamp, row in read_mcap(path):
        if topic.startswith("/camera/"):
            views[topic.rsplit("/", 1)[1]].append(stamp)
        elif topic == "/so101/learned_chunk":
            if query_at is not None and ticks - query_at != min(execute_steps, len(actions)):
                raise ValueError("Model re-observed before executing the required prefix of the preceding chunk")
            query_at = row["tick"]
            if query_at != ticks or row["instruction"] != GATE["instruction"]:
                raise ValueError("Model query was not paired with its control tick and instruction")
            actions = row["actions_rad"]
            if origin_ns is None:
                origin_ns = stamp - round(start_time*1e9)
            if (not 1 <= len(actions) <= max_chunk or (("native_horizon" in report or execute_steps < max_chunk) and len(actions) != max_chunk)
                    or np.asarray(actions).shape != (len(actions), 6) or not np.isfinite(actions).all()
                    or stamp != origin_ns + round(last_time*1e9)):
                raise ValueError("Invalid recorded model chunk or query time")
            query_times.append(stamp)
            queries += 1
        elif topic == "/so101/control":
            if query_at is None:
                raise ValueError("Action precedes the first model query")
            index = ticks - query_at
            if (not 0 <= index < min(len(actions), execute_steps) or row["tick"] != ticks
                    or row["chunk_index"] != index or row["observation_tick"] != query_at
                    or row["requested_action_rad"] != actions[index] or row["start_s"] != last_time or score.reason):
                raise ValueError("Control trace differs from its returned action chunk or timing")
            for sample in row["physics_samples"]:
                if abs(sample[0] - last_time - .005) > 1e-9:
                    raise ValueError("Missing or duplicated physics sample")
                score.observe(*sample)
                last_time = sample[0]
            scheduled_end = round((ticks + 1) / (HZ * .005)) * .005
            if (last_time != row["end_s"] or stamp != origin_ns + round(last_time*1e9)
                    or last_time > scheduled_end + 1e-9 or (not score.reason and abs(last_time - scheduled_end) > 1e-9)):
                raise ValueError("Control end time differs from final physics sample")
            ticks += 1
        elif topic == "/so101/pick_outcome":
            if recorded is not None:
                raise ValueError("Duplicate MCAP outcome")
            recorded = row
    if (not recorded or any(report.get(k) != v for k, v in recorded.items())
            or any(stamps != query_times for stamps in views.values())
            or report["control_ticks"] <= 0 or ticks - recovery.get("offset_tick", 0) != report["control_ticks"]
            or queries != report["model_queries"]
            or (not score.reason and ticks != round(HZ * GATE["horizon_s"]))
            or report["success"] != (score.reason == "lifted_and_held")
            or report["reason"] != (score.reason or "timeout") or score.max_lift_m != report["max_lift_m"]
            or score.longest_hold_s != report["longest_hold_s"] or last_time != report["duration_s"]):
        raise ValueError("MCAP physical outcome, query images, or action counts differ from the report")
    if "spatial_transform_sha256" in report:
        from .spatial_observation import audit_trace
        audit_trace(path, report["spatial_transform_sha256"])


def summarize(directory):
    run = json.loads((directory / "run.json").read_text())
    if run["gate"] != GATE:
        raise ValueError("Run has a different frozen gate")
    rows = [read_result(directory, id_, digest(run)) for id_ in LAYOUTS]
    groups = {}
    for row in rows:
        group = groups.setdefault(row["split"], {"layouts": 0, "success": 0, "model_queries": 0, "clipped_ticks": 0,
                                                 "control_ticks": 0, "teacher_actions": 0, "wall_s": 0.0})
        group["layouts"] += 1
        for k in ("success", "model_queries", "clipped_ticks", "control_ticks", "teacher_actions", "wall_s"):
            group[k] += row[k]
    return {"run_sha256": digest(run), "contract": run["contract"], "policy": run["policy"],
            "splits": groups, "layouts": rows}


def compare(before, after, split="all"):
    runs = [json.loads((d / "run.json").read_text()) for d in (before, after)]
    if not all(r["contract"].get(k) == r["policy"].get(k) == v for r in runs for k, v in unit_profile_metadata().items()):
        raise ValueError("Candidate comparison requires the verified checkpoint-native joint unit profile in both manifests")
    if runs[0]["contract"] != runs[1]["contract"] or any(r["gate"] != GATE for r in runs):
        raise ValueError("Paired evaluation requires the same frozen gate, simulator, scoring and control contract")
    result = {"gate_sha256": GATE_SHA, "policies": [r["policy"] for r in runs], "splits": {}, "layouts": []}
    for id_, layout in LAYOUTS.items():
        if split != "all" and layout["split"] != split:
            continue
        old, new = [read_result(d, id_, digest(r)) for d, r in zip((before, after), runs, strict=True)]
        if old["initial_state_sha256"] != new["initial_state_sha256"]:
            raise ValueError(f"Different initial physics states for layout {id_}")
        group = result["splits"].setdefault(layout["split"], {"layouts": 0, "before": 0, "after": 0, "gained": 0, "lost": 0})
        group["layouts"] += 1
        group["before"] += int(old["success"])
        group["after"] += int(new["success"])
        group["gained"] += int(new["success"] and not old["success"])
        group["lost"] += int(old["success"] and not new["success"])
        result["layouts"].append({"id": id_, "split": layout["split"], "before": old, "after": new})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    evaluate = sub.add_parser("run")
    evaluate.add_argument("--out", type=Path, required=True)
    evaluate.add_argument("--layouts", nargs="+", type=int, choices=list(LAYOUTS), default=list(LAYOUTS))
    evaluate.add_argument("--execute-steps", type=int, choices=range(1, CHUNK+1), default=CHUNK, metavar="1..40",
                          help="Maximum returned actions applied per observation (default: full 40-action horizon)")
    audit = sub.add_parser("audit", help="Re-score and verify all ten completed recordings")
    audit.add_argument("run", type=Path)
    audit.add_argument("--out", type=Path)
    paired = sub.add_parser("compare")
    paired.add_argument("before", type=Path)
    paired.add_argument("after", type=Path)
    paired.add_argument("--out", type=Path)
    paired.add_argument("--split", choices=["all", "development", "held_out"], default="all")
    args = parser.parse_args()
    if args.command in ("audit", "compare"):
        result = summarize(args.run) if args.command == "audit" else compare(args.before, args.after, args.split)
        if args.out:
            write_json(args.out, result)
        print(json.dumps(result["splits"], indent=2))
        return
    from .learned_client import LearnedPolicyClient
    source = LearnedPolicyClient()
    try:
        run(args.out, args.layouts, source, execute_steps=args.execute_steps)
    finally:
        source.close()


if __name__ == "__main__":
    main()
