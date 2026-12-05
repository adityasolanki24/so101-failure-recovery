"""Serve the source-matched 16-demo PI0.5 base or adapter through the native LeRobot endpoint."""
import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import draccus
import numpy as np
import torch
import yaml
from lerobot.configs.policies import PreTrainedConfig
from lerobot.inference import RemoteInferenceConfig
from lerobot.remote_inference import RemoteClient
from lerobot.remote_inference.configs import ServerConfig
from lerobot.remote_inference.deployment import _inference_identity, artifact_identity
from safetensors.numpy import load_file

from prepare_pi05 import CAMERAS, PILOT, REVISION, WEIGHTS, require, sha
from prepare_relative_groot import JOINTS, PROFILE


def model_contract(checkpoint, pilot):
    evidence = json.loads((pilot / "adapted/pi05_adaptation.json").read_bytes())
    require(evidence["dataset_manifest_sha256"] == PILOT and evidence["weights_sha256"] == WEIGHTS
            and evidence["revision"] == REVISION and evidence["native_unit_profile_sha256"] == PROFILE,
            "Unmatched zero-update pilot base")
    config = PreTrainedConfig.from_pretrained(checkpoint)
    config.validate_features()
    require(config.type == "pi05" and config.n_action_steps == config.chunk_size == 50
            and config.use_relative_actions is False and len(config.image_features) == 3
            and list(config.image_features)[:2] == CAMERAS and config.output_features["action"].shape == (6,),
            "Expected native six-action PI0.5 and two observed camera slots")
    scales = {}
    for prefix, key, fields in (("pre", "normalizer_processor", ("action", "observation.state")),
                                ("post", "unnormalizer_processor", ("action",))):
        proc = json.loads((checkpoint / f"policy_{prefix}processor.json").read_bytes())
        step, = [s for s in proc["steps"] if s["registry_name"] == key]
        require(step["config"]["norm_map"]["ACTION"] == "QUANTILES", "Expected pilot-only action quantiles")
        values = load_file(checkpoint / step["state_file"])
        for name in fields:
            for q in ("q01", "q99"):
                item = name + "." + q
                v = np.asarray(values[item], dtype=np.float32)
                np.testing.assert_array_equal(v, np.asarray(evidence["quantiles"][name][q], dtype=np.float32))
                scales[item] = v.tolist()
    std = hashlib.sha256(json.dumps(scales, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return {"family": "pi05", "base_checkpoint": "lerobot/pi05_base", "base_revision": REVISION,
            "model_camera_map": dict(zip(("overhead", "wrist"), CAMERAS, strict=True)), "model_joints": JOINTS,
            "camera_slots": ["overhead", "wrist", "masked"], "horizon": 50, "action_hz": 30,
            "unit_profile": "hqfang-molmoact2-so101-legacy-v1", "unit_profile_sha256": PROFILE,
            "normalization_sha256": std, "source_manifest_sha256": PILOT,
            "source_episode_indices": evidence["source_episode_indices"],
            "action_representation": "absolute calibrated degrees and gripper percent; native QUANTILES"}


def worker(args):
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy
    from lerobot.policies.pretrained import PreTrainedPolicy
    from lerobot.scripts.lerobot_policy_server import main
    from verify_pi05 import strict_base
    if args.device == "cuda":
        require(torch.cuda.mem_get_info(0)[0] >= 12 * (2**30), "GPU has insufficient free memory for inference")
        torch.cuda.set_per_process_memory_fraction(12 * (2**30) / torch.cuda.get_device_properties(0).total_memory, 0)
    torch.set_num_threads(4)
    def strict_load(cls, path, *, config, **kwargs):
        require(Path(path).resolve() == (args.pilot / "adapted").resolve(), "Unexpected underlying PI0.5 base")
        return strict_base(config, Path(path))
    def validate_observed_features(policy, features):
        # PI05's native image preprocessor generates the negative-image / false-mask
        # third slot when this configured empty camera is absent from the batch.
        expected = dict(policy.config.input_features)
        require(policy.config.empty_cameras == 1 and
                expected.pop("observation.images.empty_camera_0", None) is not None,
                "Expected exactly one native masked camera")
        require(set(expected) == {"observation.state", *CAMERAS}, "Unexpected observed camera contract")
        observed = SimpleNamespace(config=SimpleNamespace(input_features=expected))
        PreTrainedPolicy.validate_chunk_input_features(observed, features)
    PI05Policy.from_pretrained = classmethod(strict_load)
    PI05Policy.validate_chunk_input_features = validate_observed_features
    sys.argv = [sys.argv[0], "--config_path=" + str(args.output / "server.yaml")]
    main()


def serve(args):
    checkpoint = args.checkpoint.resolve()
    pilot = args.pilot.resolve()
    out = args.output.resolve()
    require(args.port in (17450, 17454), "Expected a reserved PI0.5 loopback port")
    contract = model_contract(checkpoint, pilot)
    paths = {"checkpoint": checkpoint}
    cfg = PreTrainedConfig.from_pretrained(checkpoint)
    if (checkpoint / "adapter_config.json").exists():
        adapter = json.loads((checkpoint / "adapter_config.json").read_bytes())
        require(cfg.use_peft and Path(adapter["base_model_name_or_path"]).resolve() == pilot / "adapted",
                "Adapter references a different base")
        from serve_smolvla import verified_optimizer_updates
        updates = verified_optimizer_updates(checkpoint)
        require(updates == args.updates and updates > 0, "Wrong trained optimizer count")
        paths["base"] = pilot / "adapted"
    else:
        require(checkpoint == pilot / "adapted" and args.updates == 0, "Expected the unchanged base checkpoint")
    settings = yaml.safe_load(args.template.read_text())
    settings["deployment"] = "pi05"
    settings["model"].update(repo_or_path=str(checkpoint), device=args.device)
    endpoint = f"tcp/127.0.0.1:{args.port}"
    settings["zenoh"]["listen_endpoints"] = [endpoint]
    settings["execution"].update(n_action_steps=50, warmup_calls=1, action_deadline_s=180., idle_timeout_s=300.)
    cfg.device = args.device
    cfg.validate_features()
    identity_settings = _inference_identity(draccus.decode(ServerConfig, settings), cfg)
    out.mkdir(parents=True, exist_ok=False)
    (out / "server.yaml").write_text(yaml.safe_dump(settings))
    argv = [sys.executable, __file__, "worker", str(pilot), str(checkpoint), str(args.template.resolve()), str(out),
            "--device", args.device]
    with (out / "server.log").open("x") as log:
        child = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
    (out / "server.pid").write_text(str(child.pid))
    try:
        until = time.monotonic() + 750
        # Hash the immutable checkpoint independently while the native policy
        # initializes its 4B-parameter base. Discovery still requires this exact pin.
        pin = artifact_identity(paths, identity_settings)
        while "Policy server ready" not in (out / "server.log").read_text(errors="replace"):
            require(child.poll() is None and time.monotonic() < until, "Server failed to warm. Inspect server.log")
            time.sleep(2)
        remote = RemoteClient.connect(RemoteInferenceConfig(endpoint=endpoint, deployment="pi05", expected_artifact=pin,
                                      semantics=settings["semantics"], action_timeout_s=180))
        try:
            require(remote.artifact_identity == pin and remote.capabilities.execution_steps == 50, "Wrong served model")
            receipt = {"artifact_identity": pin, "server_instance": remote.instance_id, "model_contract": contract,
                       "endpoint": endpoint,
                       "execution_device": args.device, "optimizer_updates": args.updates,
                       "checkpoint_config_sha256": sha(checkpoint / "config.json")}
            (out / "contract.json").write_text(json.dumps(receipt, indent=2) + "\n")
            print(json.dumps(receipt), flush=True)
        finally:
            remote.close()
        return child.wait()
    finally:
        if child.poll() is None:
            child.terminate()
            child.wait()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["serve", "worker", "contract"])
    for name in ("pilot", "checkpoint", "template", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--port", type=int, default=17450)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cpu")
    p.add_argument("--updates", type=int, default=0)
    a = p.parse_args()
    if a.mode == "worker":
        worker(a)
    elif a.mode == "contract":
        print(json.dumps(model_contract(a.checkpoint, a.pilot), indent=2))
    else:
        sys.exit(serve(a))
