"""Bounded CUDA fit/timing probe on the frozen 16 demonstrations. Retain the original base and discard scratch updates."""
import argparse
import json
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies import make_pre_post_processors
from torch.utils.data import default_collate

from prepare_pi05 import PILOT, WEIGHTS, require, sha
from verify_pi05 import strict_base


def profile(root, out, microbatch):
    require(microbatch in (1, 2, 4, 8), "Unsupported prespecified profiling batch size")
    require(sha(root / "data/meta/teaching_sources.json") == PILOT, "Unexpected pilot")
    out.mkdir(parents=True, exist_ok=False)
    cap = 19 * (2**30)
    props = torch.cuda.get_device_properties(0)
    torch.cuda.set_per_process_memory_fraction(cap / props.total_memory, 0)
    torch.set_num_threads(2)
    torch.manual_seed(4100)
    begin = datetime.now(timezone.utc).isoformat()
    initial_free = torch.cuda.mem_get_info(0)[0]
    require(initial_free >= cap, "Insufficient free CUDA memory for the bounded shared probe")
    cfg = PreTrainedConfig.from_pretrained(root / "adapted")
    cfg.device = "cpu"
    cfg.pretrained_path = root / "adapted"
    cfg.validate_features()
    ds = LeRobotDataset("local/pi05-pilot16", root=root / "data", delta_timestamps={"action": [i/30 for i in range(50)]})
    meta = json.loads((root / "data/meta/teaching_sources.json").read_bytes())
    starts = []
    i = 0
    for item in meta["sources"]:
        starts.append(i)
        i += item["frames"]
    pre, post = make_pre_post_processors(cfg, pretrained_path=str(root / "adapted"),
                                        preprocessor_overrides={"device_processor": {"device": "cuda"}})
    model = strict_base(cfg, root / "adapted")
    model.to("cuda")
    cfg.device = "cuda"
    seed_row = ds[starts[0] + 24]
    seed_batch = pre(default_collate([seed_row]))
    for key in ("observation.state", "action"):
        lo, hi = (torch.as_tensor(ds.meta.stats[key][s]).float() for s in ("q01", "q99"))
        torch.testing.assert_close(seed_batch[key][0].cpu(), (seed_row[key] - lo) * 2 / (hi - lo) - 1,
                                   atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(post(seed_batch["action"])[0].cpu(), seed_row["action"], atol=2e-5, rtol=2e-5)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        pred = post(model.predict_action_chunk(seed_batch))
    require(pred.shape == (1, 50, 6) and torch.isfinite(pred).all(), "Invalid native GPU base action chunk")
    policy = model.wrap_with_peft(peft_cli_overrides={"method_type": "LORA", "r": 8})
    policy.train()
    trainable = [p for p in policy.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=5e-5, weight_decay=.01)
    intervals = []
    for step in range(10):
        torch.cuda.synchronize()
        t0 = time.monotonic()
        rows = [ds[starts[(step * microbatch + j) % 16] + 24] for j in range(microbatch)]
        require(all(not row["action_is_pad"].any() for row in rows), "Profile selected a padded target")
        batch = pre(default_collate(rows))
        torch.cuda.synchronize()
        t1 = time.monotonic()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, _ = policy(batch)
        torch.cuda.synchronize()
        t2 = time.monotonic()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        t3 = time.monotonic()
        require(torch.isfinite(loss), "Nonfinite training loss")
        row = {"microstep": step + 1, "data_s": t1-t0, "forward_s": t2-t1,
               "backward_optimizer_s": t3-t2, "end_to_end_s": t3-t0, "loss": float(loss.detach())}
        intervals.append(row)
        print(json.dumps(row), flush=True)
    peak = torch.cuda.max_memory_reserved(0)
    require(peak <= cap, "Reserved allocator memory exceeded its cap")
    speed = statistics.median(x["end_to_end_s"] for x in intervals[1:])
    result = {"schema": "so101.pi05_cuda_fit.v1", "pilot_source_sha256": PILOT, "base_weights_sha256": WEIGHTS,
              "gpu": props.name, "start_utc": begin, "end_utc": datetime.now(timezone.utc).isoformat(),
              "microbatch": microbatch, "optimizer_updates_scratch": 10, "allocator_cap_bytes": cap,
              "gpu_free_at_start_bytes": initial_free, "max_cuda_reserved_bytes": peak,
              "max_cuda_allocated_bytes": torch.cuda.max_memory_allocated(0), "zero_update_first_physical_action": pred[0,0].tolist(),
              "initial_chunk_shape": list(pred.shape), "steps": intervals, "median_microstep_s_after_first": speed,
              "estimated_299_update_wall_minutes_at_observed_rate": speed * 299 * (48 // microbatch) / 60,
              "checkpoint_saved": False}
    (out / "receipt.json").write_text(json.dumps(result, indent=2) + "\n")
    return {k: v for k, v in result.items() if k != "steps"}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--microbatch", type=int, default=2)
    a = p.parse_args()
    print(json.dumps(profile(a.root.resolve(), a.out.resolve(), a.microbatch), indent=2))
