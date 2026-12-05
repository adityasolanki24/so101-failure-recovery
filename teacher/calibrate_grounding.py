"""Learn RGB target masks from counterfactual camera views of actual student misses."""

import argparse
import hashlib
import json
import shutil
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import cv2
import numpy as np
from audit_continual_picks import paired, score_grounded
from aux_scenes import _sample
from grounded_pick import (
    COLORS,
    ROOT,
    ColorScores,
    GroundedPolicy,
    instruction,
    new_sim,
    trial,
    word,
)
from scipy.ndimage import gaussian_filter
from visual_imitation import VisualPolicy

from so101_recovery.volo.pick_gate import GATE, digest
from so101_recovery.volo.teacher_off_eval import sha, write_json

SPEC = json.loads((ROOT / "training/grounded_pick_calibration_protocol.json").read_bytes())
OBSERVE = {0, 10, 20, 30, 40, 60, 90}
BINS = 32


def scene(split, i):
    if not 0 <= i < SPEC["splits"][split]:
        raise ValueError("Unregistered layout")
    domain = f"{SPEC['seed_domain']}/{split}/{i}".encode()
    seed = int.from_bytes(hashlib.sha256(domain).digest()[:4], "big")
    return _sample(i, seed, (82000 if split == "blind" else 81000) + i, split)


def bins(rgb):
    r, g, b = (rgb.astype(np.int32) // 8).transpose(2, 0, 1)
    return (r * BINS + g) * BINS + b


def teacher_mask(rgb):
    r, g, b = rgb.astype(np.int16).transpose(2, 0, 1)
    mask = ((r > 75) & (r > 1.8 * g) & (r > 1.8 * b)).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n < 2:
        return mask.astype(bool)
    return labels == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])


def teach_miss(job):
    state, i, c, out = job
    p = out / "acquisition" / str(i) / c
    miss = trial((state, "acquisition", i, c, instruction(c), p), get_layout=scene)
    if miss["success"]:
        return False
    sim = new_sim(scene("acquisition", i))
    try:
        hist = np.zeros((2, BINS**3), dtype=np.int64)
        rows = []
        scores = ColorScores(sim, c)
        with np.load(p / "trace.npz") as trace:
            for t, action in enumerate(trace["requested"]):
                if t in OBSERVE:
                    normal = sim.frames()["overhead"]
                    if hashlib.sha256(normal.tobytes()).hexdigest() != trace["camera_sha256"][t // 10, 0]:
                        raise ValueError("Student observation differs at replay")
                    red = sim.env.model.geom("red_block").rgba
                    target = sim.env.model.geom(c + "_block").rgba
                    a, b = red.copy(), target.copy()
                    try:
                        red[:], target[:] = b, a
                        taught = sim.frames()["overhead"]
                    finally:
                        red[:], target[:] = a, b
                    mask = teacher_mask(taught)
                    features = bins(normal)
                    hist[0] += np.bincount(features.ravel(), minlength=BINS**3)
                    hist[1] += np.bincount(features[mask], minlength=BINS**3)
                    rows.append(
                        {
                            "tick": t,
                            "visible_target_pixels": int(mask.sum()),
                            "normal_rgb": hashlib.sha256(normal.tobytes()).hexdigest(),
                            "mask_sha256": hashlib.sha256(mask.tobytes()).hexdigest(),
                        }
                    )
                sim.step(action, scores)
            np.testing.assert_array_equal(scores.history, trace["physics"])
        np.savez_compressed(p / "histograms.npz", hist=hist)
        write_json(
            p / "lesson.json",
            {
                "scene": miss["scene"],
                "target": c,
                "source_miss_trace": miss["trace_sha256"],
                "views": rows,
                "histogram_sha256": sha(p / "histograms.npz"),
            },
        )
        return True
    finally:
        sim.env.close()


class CalibratedPolicy(GroundedPolicy):
    def __init__(self, state, *, table):
        super().__init__(state)
        if state["rgb_head_sha256"] != sha(table):
            raise ValueError("Wrong RGB head")
        with np.load(table) as z:
            self.tables = {int(k): z[k] for k in z.files}

    def act(self, obs, prompt):
        c = int(np.argmax(self.votes.get(word(prompt), self.votes["red"])))
        if c == 0:
            return super().act(obs, prompt)
        rgb = obs["observation.images.overhead"]
        image = np.zeros_like(rgb)
        image[..., 0] = self.tables[c][bins(rgb)]
        return VisualPolicy.act(self, {**obs, "observation.images.overhead": image}, GATE["instruction"])


def fit(parent, out, workers):
    out.mkdir(parents=True, exist_ok=False)
    state = json.loads(parent.read_bytes())
    write_json(out / "before.json", state)
    jobs = [(state, i, c, out) for i in range(SPEC["splits"]["acquisition"]) for c in ("green", "blue")]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        count = sum(pool.map(teach_miss, jobs))
    hist_by_channel, lessons = {}, []
    for c in ("green", "blue"):
        hist = np.zeros((2, BINS**3), dtype=np.int64)
        for p in sorted((out / "acquisition").glob(f"*/{c}/lesson.json")):
            result = json.loads(p.read_bytes())
            if sha(p.with_name("histograms.npz")) != result["histogram_sha256"]:
                raise ValueError("Changed training view histogram")
            with np.load(p.with_name("histograms.npz")) as z:
                hist += z["hist"]
            lessons.append(sha(p))
        if hist[1].sum() == 0:
            raise ValueError("No target supervision")
        total, pos = [gaussian_filter(x.reshape((BINS,) * 3).astype(float), 1, mode="constant") for x in hist]
        idx = int(np.argmax(state["votes"][word(instruction(c))]))
        hist_by_channel[str(idx)] = ((pos > 0) & (pos >= 0.5 * total)).ravel().astype(np.uint8) * 255
    with (out / "rgb-head.npz").open("xb") as f:
        np.savez_compressed(f, **hist_by_channel)
    write_json(
        out / "after.json",
        {**state, "rgb_head_sha256": sha(out / "rgb-head.npz"), "calibration_lessons": lessons},
    )
    print(f"{count}/{len(jobs)} acquisition misses supplied mask supervision", flush=True)


def test_job(job, *, get_layout):
    state, arm, i, c, out = job
    policy = GroundedPolicy if arm == "before" else partial(CalibratedPolicy, table=out / "rgb-head.npz")
    return trial(
        (state, "blind", i, c, instruction(c), out / "blind" / str(i) / arm / c),
        get_layout=get_layout,
        policy_type=policy,
    )


def evaluate(out, workers, *, get_layout=scene, count=SPEC["splits"]["blind"]):
    states = {a: json.loads((out / (a + ".json")).read_bytes()) for a in ("before", "after")}
    (out / "blind").mkdir(exist_ok=False)
    jobs = [(states[a], a, i, c, out) for i in range(count) for a in states for c in COLORS]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for j, _ in enumerate(pool.map(partial(test_job, get_layout=get_layout), jobs)):
            if (j + 1) % 24 == 0:
                print(f"{j + 1}/{len(jobs)} teacher-off trials", flush=True)


def audit(
    out,
    dest,
    *,
    get_layout=scene,
    count=SPEC["splits"]["blind"],
    protocol="training/grounded_pick_calibration_protocol.json",
):
    matrix = {a: {c: [] for c in COLORS} for a in ("before", "after")}
    rows = []
    for i in range(count):
        ids = set()
        entry = {"layout": get_layout("blind", i), "arms": {}}
        for a, scores in matrix.items():
            entry["arms"][a] = {}
            for c in COLORS:
                p = out / "blind" / str(i) / a / c
                row = json.loads((p / "result.json").read_bytes())
                assert (
                    row["instruction"] == instruction(c)
                    and row["target"] == c
                    and row["seed"] == entry["layout"]["seed"]
                )
                assert row["model_sha256"] == digest(json.loads((out / (a + ".json")).read_bytes()))
                score_grounded(p / "trace.npz", row)
                ids.add((row["initial_state_sha256"], *row["first_camera_sha256"]))
                scores[c].append(row["success"])
                entry["arms"][a][c] = {
                    k: row[k]
                    for k in ["success", "reason", "peak_lift_mm", "hold_s", "trace_sha256", "cubes_picked"]
                }
        assert len(ids) == 1
        entry["initial_state_and_camera_digests"] = ids.pop()
        rows.append(entry)
    scores = {c: paired(matrix["before"][c], matrix["after"][c]) for c in COLORS}
    all_three = paired(*[list(map(all, zip(*matrix[a].values(), strict=True))) for a in ("before", "after")])
    lessons = [json.loads(p.read_bytes()) for p in sorted((out / "acquisition").glob("*/*/lesson.json"))]
    write_json(
        dest,
        {
            "protocol": protocol,
            "rgb_head_sha256": sha(out / "rgb-head.npz"),
            "scores": scores,
            "all_three": all_three,
            "verified_acquisition_misses": len(lessons),
            "views": sum(len(r["views"]) for r in lessons),
            "lessons": lessons,
            "trials": rows,
        },
    )
    print(json.dumps({"colors": scores, "all_three": all_three}, indent=2))


REPLICATION_PATH = "training/grounded_pick_replication_protocol.json"
REPLICATION = json.loads((ROOT / REPLICATION_PATH).read_bytes())


def replication_scene(split, index):
    if split != "blind" or not 0 <= index < REPLICATION["layouts"]:
        raise ValueError("Layout outside the independent replication")
    key = f"{REPLICATION['seed_domain']}/{split}/{index}".encode()
    seed = int.from_bytes(hashlib.sha256(key).digest()[:4], "big")
    return _sample(index, seed, 83000 + index, split)


def replicate(out, workers):
    release = ROOT / "docs/evidence"
    states = json.loads((release / "grounded-pick-checkpoints.json").read_bytes())
    table = release / "grounded-pick-rgb-head.npz"
    if (
        digest(states) != REPLICATION["checkpoints_canonical_json_sha256"]
        or sha(table) != REPLICATION["rgb_head_sha256"]
    ):
        raise ValueError("Published checkpoints differ from the registered replication")
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "before.json", states["after-blue"])
    write_json(out / "after.json", states["calibrated"])
    shutil.copyfile(table, out / "rgb-head.npz")
    cohort = {"count": REPLICATION["layouts"], "get_layout": replication_scene}
    evaluate(out, workers, **cohort)
    audit(out, out / "summary.json", protocol=REPLICATION_PATH, **cohort)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["fit", "evaluate", "audit", "replicate"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--parent", type=Path)
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.mode == "fit":
        fit(args.parent, args.output, args.workers)
    elif args.mode == "evaluate":
        evaluate(args.output, args.workers)
    elif args.mode == "replicate":
        replicate(args.output, args.workers)
    else:
        audit(args.output, args.receipt)
