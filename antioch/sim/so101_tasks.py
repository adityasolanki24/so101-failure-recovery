"""Isaac SO-101 scenarios for the self-improving loop: scene check, the pick-and-place gate, and a sim-arm server."""
from typing import Literal

import antioch

from so101_antioch.layouts import LAYOUTS
from so101_antioch.protocol import PORT

logger = antioch.Logger("so101")
PHYSICS = antioch.SimulationConfig(physics_dt=1 / 150, render_dt=1 / 150, viewport_updates=True)
GATE_CASES = [antioch.case({"layout_id": lay.layout_id}, id=f"layout-{lay.layout_id}", tags=[lay.split])
              for lay in LAYOUTS]


def _png(path, rgb):
    from PIL import Image

    Image.fromarray(rgb).save(path)
    return path


@antioch.scenario(tags=["so101", "scene"], capture=False, config=PHYSICS)
def so101_scene_check(
    run: antioch.ScenarioRun,
    layout_id: int = antioch.param(0, ge=0, le=9),
    image_width: int = antioch.param(640, ge=64, le=1920),
    image_height: int = antioch.param(480, ge=48, le=1080),
) -> None:
    """Build the blocks scene, check both cameras render, and measure numpy FK against the Isaac asset."""
    import json
    from pathlib import Path

    import numpy as np

    from so101_antioch import kinematics as K
    from so101_antioch.isaac_scene import IsaacSO101

    out = Path("outputs/scene-check")
    out.mkdir(parents=True, exist_ok=True)
    sim = IsaacSO101(layout_id, image_size=(image_height, image_width))
    sim.build()
    first = sim.frames()
    for k, v in first.items():
        run.add_artifact(_png(out / f"{k}_home.png", v), name=f"{k}_home.png")
    # FK vs Isaac link frames at a few joint configurations (held with position targets).
    configs = [K.HOME, np.array([0.5, -0.3, 0.4, 1.0, 0.6, 0.3]), np.array([-0.6, 0.2, -0.3, 1.2, -0.8, 0.0]),
               np.array([0.2, 0.5, -0.9, 1.4, 1.2, 0.8])]
    fk_err, records = 0.0, []
    for cfg in configs:
        run.raise_if_cancelled()
        sim.set_joints(cfg)
        for _ in range(30):
            sim.step(cfg)
        q = sim.q()
        model = K.link_poses(q)
        row = {"q_cmd": cfg.tolist(), "q": q.tolist(), "links": {}}
        for link, path in sim.link_paths.items():
            pos, quat = sim.link_pose(link)
            err = float(np.linalg.norm(pos - model[link][0]))
            row["links"][link] = {"isaac": pos.tolist(), "fk": model[link][0].tolist(), "err_m": err}
            fk_err = max(fk_err, err)
        records.append(row)
    moved = sim.frames()
    for k, v in moved.items():
        run.add_artifact(_png(out / f"{k}_moved.png", v), name=f"{k}_moved.png")
    sim.set_joints(K.HOME)
    for _ in range(30):
        sim.step(K.HOME)
    final = sim.frames()
    logger.image("camera/overhead", final["overhead"])
    logger.image("camera/wrist", final["wrist"])
    for k, v in final.items():
        run.add_artifact(_png(out / f"{k}.png", v), name=f"{k}.png")
    blocks = {n: sim.block_pose(n)[0].tolist() for n in sim.blocks}
    report = {"meta": sim.meta(), "rigid_bodies": sim.rigid_bodies, "link_paths": sim.link_paths,
              "camera_paths": sim.camera_paths, "fk": records, "blocks": blocks}
    (out / "scene.json").write_text(json.dumps(report, indent=2))
    run.add_artifact(out / "scene.json")
    run.add_results({"fk_max_err_m": fk_err, "dof_names": sim.dof_names, "lower": sim.lower.tolist(),
                     "upper": sim.upper.tolist(), "gripper_link": sim.link_paths["gripper"],
                     "image_shape": [image_height, image_width, 3]})
    run.check("six SO-101 joints mapped", len(sim.idx) == 6, detail=str(sim.dof_names))
    for k in ("overhead", "wrist"):
        img = final[k]
        run.check(f"{k} camera renders", img.shape == (image_height, image_width, 3) and float(img.std()) > 5,
                  detail=f"shape {img.shape}, std {float(img.std()):.1f}")
    change = float(np.abs(moved["wrist"].astype(int) - first["wrist"].astype(int)).mean())
    run.check("wrist camera follows the arm", change > 3, detail=f"mean abs change {change:.1f}")
    run.check("blocks rest on the table", all(abs(p[2] - 0.01) < 0.004 for p in blocks.values()), detail=str(blocks))
    run.check("numpy FK matches Isaac links (< 5 mm)", fk_err < 0.005, detail=f"{fk_err * 1000:.2f} mm")
    sim.close()


@antioch.scenario(tags=["so101", "gate"], cases=GATE_CASES, capture=False, config=PHYSICS)
def so101_pick_place(
    run: antioch.ScenarioRun,
    layout_id: int = antioch.param(0, ge=0, le=9, description="fixed gate layout; 7-9 are held out"),
    policy_endpoint: Literal["scripted", "random", "relay"] = "scripted",
    time_limit_s: float = antioch.param(30.0, ge=5, le=600, description="sim seconds to get the block in"),
    connect_timeout_s: float = antioch.param(600.0, ge=10, le=3600, description="relay: wait for the client"),
    image_width: int = antioch.param(640, ge=64, le=1920),
    image_height: int = antioch.param(480, ge=48, le=1080),
    hz: float = antioch.param(25.0, ge=5, le=75, description="control rate; 150 Hz physics"),
    record_video: bool = True,
    seed: int = 0,
) -> None:
    """Gate episode: put the red block in the bowl. Checks: in target region, no drop, within time limit.

    scripted / random run inside the session. relay serves observations on the `sim.arm` route; run
    `python -m so101_antioch.relay` where the VLA server is reachable (see antioch-howto.md).
    """
    import json
    from pathlib import Path

    import numpy as np

    from so101_antioch.isaac_scene import IsaacSO101
    from so101_antioch.policies import EpisodeScorer, RandomPolicy, ScriptedPolicy
    from so101_antioch.server import ArmServer

    out = Path(f"outputs/gate/layout-{layout_id}")
    out.mkdir(parents=True, exist_ok=True)
    sim = IsaacSO101(layout_id, image_size=(image_height, image_width), hz=hz)
    sim.build()
    lay = sim.layout
    scorer = EpisodeScorer(lay.target, lay.bowl, time_limit_s, hz)
    video = run.record_video(name="overhead.mp4", camera=sim.camera_paths["overhead"], size=(640, 480), fps=15) \
        if record_video else None
    start = sim.frames()
    for k, v in start.items():
        run.add_artifact(_png(out / f"{k}_start.png", v), name=f"{k}_start.png")
    log = {"t": [], "state": [], "action": [], "target_pos": [], "tool_pos": [], "aperture": []}
    holding = []   # gripper aperture (0..1, VoLo scale) while the target is lifted; MuJoCo reads ~0.19
    hard_stop = time_limit_s + 5.0

    def after_step() -> bool:
        """Score the step; True ends the episode."""
        t = sim.ticks / hz
        positions = {n: sim.block_pose(n)[0] for n in sim.blocks}
        scorer.update(t, positions)
        log["t"].append(t)
        log["state"].append(sim.q())
        log["action"].append(np.asarray(sim.last_cmd, float))
        log["target_pos"].append(positions[lay.target])
        log["tool_pos"].append(sim.tool_pos())
        tel = sim.telemetry()
        log["aperture"].append(tel["aperture"])
        if positions[lay.target][2] > 0.035:
            holding.append(tel["aperture"])
        if sim.ticks % max(1, int(hz)) == 0:
            logger.scalar("gate/target_to_bowl_m", float(np.linalg.norm(positions[lay.target][:2] -
                                                                        np.asarray(lay.bowl))))
            logger.scalar("gate/target_z_m", float(positions[lay.target][2]))
        if sim.ticks % max(1, int(hz / 2)) == 0:
            f = sim.frames()
            logger.image("camera/overhead", f["overhead"])
            logger.image("camera/wrist", f["wrist"])
        return t >= hard_stop or (scorer.success_t is not None and t - scorer.success_t >= 1.0)

    relay_info = {}
    if policy_endpoint == "relay":
        server = ArmServer(sim, PORT, gate=True, on_step=after_step, logger=logger)
        logger.info(f"waiting up to {connect_timeout_s:.0f}s for a relay on sim.arm (port {PORT})")
        try:
            if not server.wait_for_client(connect_timeout_s, run.raise_if_cancelled):
                run.fail(f"no relay connected within {connect_timeout_s:.0f}s")
            while not server.episode_over:
                run.raise_if_cancelled()
                if not server.poll(0.05):
                    break   # client said bye
            # Finish scoring if the client quit early: hold the last command until the hard stop.
            while sim.ticks / hz < hard_stop and not (scorer.success_t is not None and
                                                      sim.ticks / hz - scorer.success_t >= 1.0):
                run.raise_if_cancelled()
                sim.step(sim.last_cmd)
                after_step()
        finally:
            relay_info = {"relay_connections": server.connections, "relay_requests": server.requests}
            server.close()
    else:
        policy = ScriptedPolicy(sim.truth(), lay.target, hz, sim.lower, sim.upper) \
            if policy_endpoint == "scripted" else RandomPolicy(seed + layout_id, sim.lower, sim.upper)
        while True:
            run.raise_if_cancelled()
            sim.step(policy.act())
            if after_step():
                break

    if video is not None:
        video.stop()
    final = sim.frames()
    for k, v in final.items():
        run.add_artifact(_png(out / f"{k}_final.png", v), name=f"{k}_final.png")
    target = sim.block_pose(lay.target)[0]
    dist = float(np.linalg.norm(target[:2] - np.asarray(lay.bowl)))
    shifts = [float(np.linalg.norm(sim.block_pose(n)[0][:2] - sim.start_pos[n][:2]))
              for n in sim.blocks if n != lay.target]
    in_region = scorer.in_region(target)
    within = scorer.success_t is not None and scorer.success_t <= time_limit_s
    passed = bool(in_region and not scorer.dropped and within)
    np.savez_compressed(out / "episode.npz", **{k: np.asarray(v) for k, v in log.items()})
    run.add_artifact(out / "episode.npz", description="t, state, action, target block and tool position per step")
    results = {"layout_id": layout_id, "split": lay.split, "policy": policy_endpoint, "task": lay.task,
               "pass": passed, "success_time_s": scorer.success_t, "time_limit_s": time_limit_s,
               "final_dist_to_bowl_m": dist, "final_target_pos": target.tolist(), "lifted": scorer.lifted,
               "dropped": scorer.dropped, "drop_detail": scorer.drop_detail, "off_table": scorer.off_table,
               "max_target_height_m": scorer.max_height, "distractor_max_shift_m": max(shifts),
               "steps": sim.ticks, "hz": hz,
               "aperture_holding": float(np.median(holding)) if holding else None, **relay_info}
    (out / "result.json").write_text(json.dumps(results, indent=2))
    run.add_artifact(out / "result.json")
    run.add_results({k: v for k, v in results.items() if v is not None})
    run.check("object in target region", in_region,
              detail=f"{dist * 100:.1f} cm from bowl centre (radius 5 cm), z {target[2] * 100:.1f} cm")
    run.check("no drop", not scorer.dropped, detail=scorer.drop_detail or f"lifted={scorer.lifted}")
    run.check("within time limit", within,
              detail=f"in bowl at {scorer.success_t:.1f}s" if scorer.success_t is not None
              else f"not in bowl by {time_limit_s:.0f}s")
    sim.close()


@antioch.scenario(tags=["so101", "server"], capture=False, config=PHYSICS)
def so101_arm_server(
    run: antioch.ScenarioRun,
    layout_id: int = antioch.param(0, ge=0, le=9),
    max_seconds: float = antioch.param(1800.0, ge=30, le=14400, description="wall-clock lifetime"),
    image_width: int = antioch.param(640, ge=64, le=1920),
    image_height: int = antioch.param(480, ge=48, le=1080),
    hz: float = antioch.param(25.0, ge=5, le=75, description="control rate; 150 Hz physics"),
) -> None:
    """Free sim arm for VoLo / the robot agent: observe, step, telemetry, truth, reset over the sim.arm route."""
    import time

    from so101_antioch.isaac_scene import IsaacSO101
    from so101_antioch.server import ArmServer

    sim = IsaacSO101(layout_id, image_size=(image_height, image_width), hz=hz)
    sim.build()
    server = ArmServer(sim, PORT, gate=False, logger=logger)
    logger.info(f"sim arm ready on port {PORT}; bind sim.arm locally and connect with so101_antioch.AntiochArm")
    t0 = time.monotonic()
    try:
        while time.monotonic() - t0 < max_seconds:
            run.raise_if_cancelled()
            server.poll(0.05)
    finally:
        run.add_results({"connections": server.connections, "requests": server.requests, "steps": sim.ticks})
        server.close()
        sim.close()
    run.check("served at least one client", server.connections > 0)
