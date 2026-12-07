"""Move only the rendered bowl at the final query and replay on the true layout."""

from types import SimpleNamespace

import numpy as np
from continual_tasks import new_scene
from episodes import digest, read, write
from handoff import advance, place_gate
from native_decoder_lessons import commands
from run_tracker import publish
from transport_audit import paired


def alternative(row):
    actual = np.array(row["bowl_xy"])
    blocks = np.array([q[:2] for q in row["blocks_xy_yaw"].values()])
    grid = np.array(
        [
            (x, y)
            for x in np.linspace(0.175, 0.265, 7)
            for y in np.linspace(-0.145, 0.145, 15)
        ]
    )
    clear = grid[
        np.linalg.norm(grid[:, None] - blocks[None, :], axis=2).min(1) >= 0.075
    ]
    if len(clear) == 0:
        raise ValueError("No admissible counterfactual")
    return clear[np.linalg.norm(clear - actual, axis=1).argmax()]


def act(row, prefix, tape):
    sim = new_scene(row)
    try:
        gate = place_gate(sim)
        advance(sim, gate, prefix)
        # Tick 252 is 60 ticks after the common handoff. Hold the terminal pose
        # if the judge ended either counterfactual sooner.
        advance(sim, gate, tape[:60])
        pos = sim.tool_pos()[:2].copy()
        advance(sim, gate, tape[60:])
        return pos, bool(gate.metrics()["success"])
    finally:
        sim.env.close()


def test_cue(student, camera, out, heads):
    pairs = []
    for bank in ("a", "b"):
        student.install(heads[bank])
        for i in range(32):
            if i % 8 == 0:
                publish(
                    out,
                    "verify",
                    "running",
                    "Moving only the bowl in the final camera views",
                    round_id=4,
                    done=(0 if bank == "a" else 32) + i,
                    total=64,
                    unit="paired camera interventions",
                )
            folder = out / "test" / bank / str(i)
            r = read(folder / "new_fit.json")
            row = r["layout"]
            original = np.array(row["bowl_xy"])
            other = alternative(row)
            prefix = np.load(folder / "shared.npz")["prefix"]
            true_tape = np.load(folder / "new_fit.npz")["actions"].reshape(-1, 6)
            sim = new_scene(row)
            try:
                gate = place_gate(sim)
                advance(sim, gate, prefix)
                result = {
                    "bank": bank,
                    "index": i,
                    "layout": row["id"],
                    "true": bool(r["metrics"]["success"]),
                    "alternative_xy": other.tolist(),
                    "queried": not bool(gate.reason),
                }
                if gate.reason:
                    pairs.append({**result, "wrong": result["true"]})
                    continue
                if digest(sim.integration_state()) != r["handoff"]:
                    raise ValueError("Cue test handoff differs")
                fake = {**row, "id": row["id"] + 100000, "bowl_xy": other.tolist()}
                proxy = SimpleNamespace(
                    layout=fake, env=sim.env, integration_state=sim.integration_state
                )
                obs = camera.observation(proxy)
                knots = student.query(obs, "place")[0]
                wrong_tape = commands(knots[:27], sim.env.data.ctrl.copy(), 4)
            finally:
                sim.env.close()
            true_xy, success = act(row, prefix, true_tape)
            if success != result["true"]:
                raise ValueError("Cue test replay differs")
            false_xy, wrong = act(row, prefix, wrong_tape)
            vector = other - original
            projection = 1000 * np.dot(
                false_xy - true_xy, vector / np.linalg.norm(vector)
            )
            pairs.append(
                {
                    **result,
                    "wrong": wrong,
                    "projection_mm": float(projection),
                    "bowl_shift_mm": float(1000 * np.linalg.norm(vector)),
                }
            )
            np.savez_compressed(folder / "wrong-bowl.npz", knots=knots)

    def scores(k):
        return np.array([[p[k] for p in pairs if p["bank"] == b] for b in ("a", "b")])

    queried = [p for p in pairs if p["queried"]]
    report = {
        "trials": pairs,
        "true_counts": scores("true").sum(1).tolist(),
        "wrong_counts": scores("wrong").sum(1).tolist(),
        "paired": paired(scores("true"), scores("wrong")),
        "queries": len(queried),
        "median_projection_mm": float(np.median([p["projection_mm"] for p in queried])),
        "median_bowl_shift_mm": float(np.median([p["bowl_shift_mm"] for p in queried])),
    }
    write(out / "bowl-cue.json", report)
