"""Audit frozen native decoder comparisons against matched physics and applied action traces."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def load(path, count):
    doc = json.loads((path / "trials.json").read_bytes())
    trials = doc["trials"]
    if len(trials) != count or len({r["layout"] for r in trials}) != count:
        raise ValueError(f"Incomplete or duplicate layout at {path}")
    with np.load(path / "actions.npz", allow_pickle=False) as traces:
        if set(traces.files) != {str(r["layout"]) for r in trials}:
            raise ValueError(f"Missing actions at {path}")
        for r in trials:
            a = traces[str(r["layout"])]
            if (
                a.shape != (r["ticks"], 6)
                or hashlib.sha256(a.tobytes()).hexdigest() != r["applied_actions_sha256"]
            ):
                raise ValueError(f"Applied commands differ at {path}")
            ok = r["reason"] == "lifted_and_held"
            if (
                r["success"] != ok
                or r["teacher_actions"]
                or r["ticks"] > 240
                or (ok and (r["max_lift_m"] < 0.03 or r["hold_s"] < 0.4 - 1e-9))
            ):
                raise ValueError(f"Invalid physical verdict at {path}")
    return doc, {r["layout"]: r for r in trials}


def paired(a, b):
    if a.keys() != b.keys():
        raise ValueError("Unpaired layouts")
    delta = np.array([int(b[i]["success"]) - int(a[i]["success"]) for i in sorted(a)])
    gain = int((delta == 1).sum())
    loss = int((delta == -1).sum())
    n = gain + loss
    exact = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(gain, loss) + 1)) / 2**n)
    rng = np.random.default_rng(51203)
    ids = np.array(sorted(a))
    averages = np.zeros(20000)
    for cohort in np.unique(ids // 1000):
        v = delta[ids // 1000 == cohort]
        averages += rng.choice(v, (len(averages), len(v))).sum(1) / len(delta)
    interval = (100 * np.quantile(averages, [0.025, 0.975])).tolist()
    return {
        "layouts": len(delta),
        "paired_bootstrap_95_pp": interval,
        "gained": gain,
        "lost": loss,
        "net_points": round(100 * delta.mean(), 3),
        "exact_p": exact,
    }


def acquisition(study, stage, metadata, test_ids):
    (directory,) = [p for p in (study / "acquisition").iterdir() if (p / "trials.json").exists()]
    count = len(json.loads((directory / "trials.json").read_bytes())["trials"])
    doc, rows = load(directory, count)
    fixes = json.loads((study / "takeovers" / "verified.json").read_bytes())
    if set(rows) & test_ids or doc["split"] != "acquisition":
        raise ValueError("Acquisition overlaps the released evaluation")
    if (
        doc["checkpoint"] != metadata[stage]["checkpoint"]
        or fixes["checkpoint"] != doc["checkpoint"]
        or fixes["gate"] != doc["gate"]
    ):
        raise ValueError("The takeovers were scored for a different policy or gate")
    failed = {i for i, r in rows.items() if not r["success"]}
    if {r["layout"] for r in fixes["lessons"]} != failed or len(fixes["lessons"]) != len(failed):
        raise ValueError("The correction manifest does not match the learner's misses")
    verified = [r for r in fixes["lessons"] if "file" in r]
    for r in verified:
        query = rows[r["layout"]]["queries"][1]
        if (
            query["state_sha256"] != r["query_state_sha256"]
            or query["camera_sha256"] != r["query_cameras_sha256"]
        ):
            raise ValueError("Teacher did not start at the saved learner state and cameras")
        if r["lift_m"] < 0.03 or r["hold_s"] < 0.4 - 1e-9:
            raise ValueError("Correction failed the gate")
        file = study / "takeovers" / r["file"]
        if file.exists() and hashlib.sha256(file.read_bytes()).hexdigest() != r["sha256"]:
            raise ValueError("Corrupted teacher trajectory")
    return {
        "stage": stage,
        "attempts": count,
        "picked": count - len(failed),
        "misses": len(failed),
        "verified_takeovers": len(verified),
        "verified_four_tick_replays": sum(bool(r.get("stride4_verified")) for r in verified),
    }


def revisit_scores(study, transfer, meta):
    info = json.loads((transfer / "source.json").read_bytes())
    if info["study"] != study.name:
        raise ValueError("Revisit references a different study")
    original_path = study / "acquisition" / "round1"
    _, original = load(original_path, info["original_acquisition"])
    failures = {i for i, x in original.items() if not x["success"]}
    if failures != set(info["revisited_misses"]):
        raise ValueError("Incorrect revisited failure subset")
    scores = {}
    for split, ids in (("revisit", failures), ("retention", set(range(50000, 50016)))):
        arms = {}
        start = None
        for label in ("round1", "round2", "replay"):
            doc, rows = load(transfer / split / label, len(ids))
            if doc["split"] != ("acquisition" if split == "revisit" else "retention") or set(rows) != ids:
                raise ValueError("Unexpected transfer cohort")
            if (
                doc["checkpoint"] != meta[label]["checkpoint"]
                or info["policy_hashes"][label] != doc["checkpoint"]
            ):
                raise ValueError("Changed transfer weights")
            if doc["gate"] != meta[label]["gate"] or doc["parent"] != meta[label]["parent"]:
                raise ValueError("Changed transfer contract")
            if split == "revisit" and label == "round1" and any(rows[i] != original[i] for i in ids):
                raise ValueError("Changed pre-correction outcomes")
            keys = {
                i: (r["seed"], r["initial_state_sha256"], r["initial_cameras_sha256"])
                for i, r in rows.items()
            }
            if start is not None and start != keys:
                raise ValueError("Different transfer starts")
            start = keys
            arms[label] = rows
        scores[split] = describe(arms)
    return scores


def uniform_receipt(study, control):
    policy = study / "acquisition" / "round1"
    doc, rows = load(policy, 112)
    fits = json.loads((control / "random.json").read_bytes())
    takeovers = json.loads((control / "takeovers" / "verified.json").read_bytes())
    misses = {i for i, row in rows.items() if not row["success"]}
    selected = set(np.random.default_rng(90831).choice(sorted(rows), len(misses), replace=False).tolist())
    if takeovers["checkpoint"] != doc["checkpoint"] or takeovers["gate"] != doc["gate"]:
        raise ValueError("Uniform takeovers came from a different learner")
    lessons = takeovers["lessons"]
    if sorted(selected) != fits["selected_layouts"] or sorted(r["layout"] for r in lessons) != sorted(
        selected
    ):
        raise ValueError("Uniform sampling receipt differs from the fixed draw")
    if sorted(selected & misses) != fits["selected_were_misses"]:
        raise ValueError("Wrong initial outcomes for uniformly sampled homes")
    for lesson in lessons:
        source = rows[lesson["layout"]]
        if lesson["student_success"] != source["success"]:
            raise ValueError("Wrong original verdict for a sampled home")
        if "file" not in lesson:
            if not lesson.get("rejected"):
                raise ValueError("Unaccounted uniform teaching attempt")
            continue
        query = source["queries"][1]
        if (
            lesson["query_state_sha256"] != query["state_sha256"]
            or lesson["query_cameras_sha256"] != query["camera_sha256"]
            or lesson["lift_m"] < 0.03
            or lesson["hold_s"] < 0.4 - 1e-9
        ):
            raise ValueError("Uniform lesson failed its starting-state or physical audit")
        if lesson.get("stride4_verified") and (
            lesson["stride4_lift_m"] < 0.03 or lesson["stride4_hold_s"] < 0.4 - 1e-9
        ):
            raise ValueError("Uniform lesson failed its four-tick replay")
    home = json.loads((control / "lessons" / "second.json").read_bytes())
    homes = sum(r["layout"] in selected and r["stride4_verified"] for r in home["lessons"])
    fixes = sum(bool(r.get("stride4_verified")) for r in lessons)
    failed_homes = sum(r["layout"] in misses and r["stride4_verified"] for r in home["lessons"])
    targeted = json.loads((study / "takeovers" / "verified.json").read_bytes())
    failed_fixes = sum(bool(r.get("stride4_verified")) for r in targeted["lessons"])
    windows, tokens = 2 * homes + fixes, 48 * homes + 40 * fixes
    if (windows, tokens, fixes) != (
        fits["added_windows"],
        fits["added_tokens"],
        fits["verified_new_takeovers"],
    ):
        raise ValueError("Uniform label budget differs from the verified training manifest")
    return {
        "sampled": len(selected),
        "originally_missed": len(misses & selected),
        "verified_takeovers": fixes,
        "added_windows": windows,
        "added_tokens": tokens,
        "failure_only_windows": 2 * failed_homes + failed_fixes,
        "failure_only_tokens": 48 * failed_homes + 40 * failed_fixes,
    }


def check(study, physical=None, random=None, transfer=None):
    expected = None
    both = {}
    summary = {}
    meta = {}
    prior_hashes = {}
    scaled = (study / "confirm").is_dir()
    families = (
        ("test", "repeat", 72000, 32),
        ("confirm", "confirm_repeat", 75000, 64),
        ("phase_test", "phase_repeat", 77000, 32),
        ("few_test", "few_repeat", 79000, 32),
        ("feedback_test", "feedback_repeat", 81000, 32),
        ("mlp_confirm", "mlp_confirm_repeat", 83000, 64),
        ("ground_test", "ground_repeat", 85000, 32),
        ("position_test", "position_repeat", 87000, 32),
        ("grid_test", "grid_repeat", 89000, 32),
        ("residual_test", "residual_repeat", 91000, 32),
        ("mass_test", "mass_repeat", 93000, 32),
        ("mass_confirm", "mass_confirm_repeat", 95000, 32),
        ("joint_test", "joint_repeat", 97000, 32),
    )
    ((first, repeat, offset, size),) = [row for row in families if (study / row[0]).is_dir()]
    splits = ((first, offset, size), (repeat, offset + 1000, size))
    protocol = json.loads(Path(__file__).with_name("native_pairs_pilot.json").read_bytes())
    for split, start, size in splits:
        by_arm = {}
        dirs = sorted((study / split).iterdir())
        if scaled and physical is not None:
            dirs.append(physical / split / "physical")
        if first in ("few_test", "mass_test") and random is not None:
            dirs.append(random / split / "random")
        for path in dirs:
            if not path.is_dir():
                continue
            doc, rows = load(path, size)
            label = path.name
            if doc["parent"] != protocol["parent_weights"] or doc["gate"] != protocol["gate_sha256"]:
                raise ValueError("Unexpected parent or physical scoring gate")
            if label in ("parent", "matched-control"):
                identity = protocol["parent_weights"]
            else:
                folder = study / "weights" if (study / "weights").is_dir() else study
                if label in ("physical", "random"):
                    folder = {"physical": physical, "random": random}[label]
                identity = hashlib.sha256((folder / f"{label}.pt").read_bytes()).hexdigest()
            if identity != doc["checkpoint"]:
                raise ValueError(f"Frozen checkpoint differs at {path}")
            if set(rows) != set(range(start, start + size)) or doc["split"] != split:
                raise ValueError("Wrong cohort")
            if prior_hashes and prior_hashes.get(label) != doc["checkpoint"]:
                raise ValueError("Changed frozen checkpoint")
            contract = {
                k: doc[k]
                for k in ("parent", "checkpoint", "gate", "stride", "crop", "noise", "inference_steps")
            }
            contract.update(image_edge=doc.get("image_edge"), execution_knots=doc.get("execution_knots"))
            if label in meta and meta[label] != contract:
                raise ValueError(f"Changed inference contract at {path}")
            meta[label] = contract
            keys = {
                i: (r["seed"], r["initial_state_sha256"], r["initial_cameras_sha256"])
                for i, r in rows.items()
            }
            if expected is None:
                expected = keys
            if expected != keys:
                raise ValueError(f"Different starts at {path}")
            both.setdefault(label, {}).update(rows)
            by_arm[label] = rows
        required = {"round2", "round3", "replay"} if scaled else {"parent", "round1", "round2"}
        if not required <= by_arm.keys() or (prior_hashes and prior_hashes.keys() != by_arm.keys()):
            raise ValueError("Missing controls or round snapshots")
        summary[split] = describe(by_arm)
        prior_hashes = {a: meta[a]["checkpoint"] for a in by_arm}
        expected = None
    summary["combined"] = describe(both)
    if scaled:
        retention = {}
        for label in both:
            root = physical if label == "physical" else study
            doc, rows = load(root / "retention" / label, 16)
            if doc["checkpoint"] != meta[label]["checkpoint"] or set(rows) != set(range(50000, 50016)):
                raise ValueError("Retention checkpoint or offsets differ")
            if retention:
                reference = next(iter(retention.values()))
                if any(
                    any(
                        r[k] != reference[i][k]
                        for k in ("seed", "initial_state_sha256", "initial_cameras_sha256")
                    )
                    for i, r in rows.items()
                ):
                    raise ValueError("Unmatched retention starts")
            retention[label] = rows
        summary["retention"] = describe(retention)
    result = {"metadata": meta, "scores": summary}
    if (study / "acquisition").is_dir():
        stage = "round2" if scaled else "round1"
        result["acquisition"] = acquisition(study, stage, meta, set(both[stage]))
    if first in ("few_test", "mass_test") and random is not None:
        result["uniform_control"] = uniform_receipt(study, random)
    if transfer:
        result["transfer"] = revisit_scores(study, transfer, meta)
    return result


def describe(arms):
    comparisons = (
        [("round2", "round3"), ("round2", "replay"), ("replay", "round3")]
        if "round3" in arms
        else [("parent", "round1"), ("parent", "round2"), ("round1", "round2")]
    )
    if "replay" in arms and "round3" not in arms:
        comparisons.extend([("round1", "replay"), ("replay", "round2")])
    if "physical" in arms:
        comparisons.extend([("round2", "physical"), ("round3", "physical"), ("replay", "physical")])
    if "matched-control" in arms:
        comparisons.append(("matched-control", "round2"))
    if "random" in arms:
        comparisons.extend([("round1", "random"), ("random", "round2"), ("replay", "random")])
    if "motor-only" in arms:
        comparisons.append(("motor-only", "round2"))
    comparisons = [(a, b) for a, b in comparisons if a in arms and b in arms]
    return {
        "counts": {
            label: {
                "picked": sum(r["success"] for r in rows.values()),
                "attempts": len(rows),
                "successful_layouts": [i for i, r in rows.items() if r["success"]],
            }
            for label, rows in arms.items()
        },
        "paired": {f"{b}_vs_{a}": paired(arms[a], arms[b]) for a, b in comparisons},
    }


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("output", type=Path)
    args.add_argument("studies", nargs="+", type=Path)
    args.add_argument("--physical", type=Path)
    args.add_argument("--random", type=Path)
    args.add_argument("--mass-random", type=Path)
    args.add_argument("--transfers", nargs="+", default=[], type=Path)
    args = args.parse_args()
    transfers = {json.loads((p / "source.json").read_bytes())["study"]: p for p in args.transfers}
    result = {
        path.name: check(
            path,
            args.physical,
            args.mass_random if (path / "mass_test").is_dir() else args.random,
            transfers.get(path.name),
        )
        for path in args.studies
    }
    for source, confirmation in (("mlp-study", "mlp-confirm"), ("mass-study", "mass-confirm")):
        if source in result and confirmation in result:
            first = result[source]["metadata"]
            for arm, contract in result[confirmation]["metadata"].items():
                if first.get(arm) != contract:
                    raise ValueError(
                        f"Frozen confirmation changed the {arm} checkpoint or deployment contract"
                    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
