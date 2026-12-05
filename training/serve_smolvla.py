"""Serve a pinned SmolVLA checkpoint and emit its validated VoLo contract after discovery."""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import draccus
import yaml
from lerobot.configs import PreTrainedConfig
from lerobot.inference import RemoteInferenceConfig
from lerobot.remote_inference import RemoteClient
from lerobot.remote_inference.configs import ServerConfig
from lerobot.remote_inference.deployment import _inference_identity, artifact_identity
from safetensors import safe_open
from smolvla_contract import contract


def verified_optimizer_updates(checkpoint):
    state = checkpoint.parent / "training_state"
    if not state.is_dir():
        return None
    progress = json.loads((state / "training_step.json").read_text())
    micro, accumulation = progress["step"], progress["grad_accum_steps"]
    if str(micro).zfill(len(checkpoint.parent.name)) != checkpoint.parent.name or micro % accumulation:
        raise ValueError("Native checkpoint is not a complete gradient accumulation boundary")
    with safe_open(state / "optimizer_state.safetensors", framework="pt") as weights:
        names = weights.keys()
        steps = [int(weights.get_tensor(key).item()) for key in names if key.endswith("/step")]
    if not steps or max(steps) != micro // accumulation:
        raise ValueError("Saved AdamW update counts differ from LeRobot training progress")
    return max(steps)


def serve(checkpoint, template, output, device, port, expected_updates=None):
    checkpoint = checkpoint.resolve()
    output.mkdir(exist_ok=False, parents=True)
    settings = yaml.safe_load(template.read_text())
    settings["deployment"] = "smolvla"
    model_contract = contract(checkpoint)
    updates = verified_optimizer_updates(checkpoint)
    if expected_updates is not None and expected_updates != updates:
        raise ValueError("The saved optimizer count differs from the requested development milestone")
    if "spatial_conditioning" in model_contract:
        (state,) = [feature for feature in settings["features"] if feature["name"] == "observation.state"]
        names = model_contract["model_state_names"]
        state.update(
            shape=[len(names)], names=names, semantics=model_contract["spatial_conditioning"]["version"]
        )
    settings["model"].update(repo_or_path=str(checkpoint), device=device)
    endpoint = f"tcp/127.0.0.1:{port}"
    settings["zenoh"]["listen_endpoints"] = [endpoint]
    settings["execution"].update(warmup_calls=1, action_deadline_s=30.0, idle_timeout_s=30.0)
    cfg = draccus.decode(ServerConfig, settings)
    policy = PreTrainedConfig.from_pretrained(checkpoint)
    policy.device = device
    pin = artifact_identity({"checkpoint": checkpoint}, _inference_identity(cfg, policy))
    path = output / "server.yaml"
    path.write_text(yaml.safe_dump(settings))
    log = output / "server.log"
    with log.open("w") as stream:
        worker = subprocess.Popen(
            [
                str(Path(sys.executable).with_name("lerobot-policy-server")),
                "--config_path=" + str(path.resolve()),
            ],
            stdin=subprocess.DEVNULL,
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    (output / "server.pid").write_text(str(worker.pid) + "\n")
    try:
        end = time.monotonic() + 180
        while time.monotonic() < end:
            if worker.poll() is not None:
                raise RuntimeError(log.read_text(errors="replace")[-2400:])
            if "Policy server ready" in log.read_text(errors="replace"):
                break
            time.sleep(1)
        else:
            raise TimeoutError("SmolVLA worker did not warm")
        client = RemoteClient.connect(
            RemoteInferenceConfig(
                endpoint=endpoint,
                deployment="smolvla",
                expected_artifact=pin,
                semantics=settings["semantics"],
                action_timeout_s=30,
            )
        )
        try:
            if client.artifact_identity != pin or client.capabilities.execution_steps != 50:
                raise RuntimeError("Warm service does not match the pinned 50-action checkpoint")
            receipt = {
                "artifact_identity": pin,
                "instance": client.instance_id,
                "execution_device": device,
                "model_contract": model_contract,
            }
        finally:
            client.close()
        if updates is not None:
            receipt["optimizer_updates"] = updates
        (output / "contract.json").write_text(json.dumps(receipt, indent=2) + "\n")
        return receipt
    except BaseException:
        worker.terminate()
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "server_template", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cpu")
    parser.add_argument("--port", type=int, default=17448)
    parser.add_argument(
        "--optimizer-updates", type=int, help="Verify native AdamW update count before serving"
    )
    args = parser.parse_args()
    print(
        json.dumps(
            serve(
                args.checkpoint,
                args.server_template,
                args.output,
                args.device,
                args.port,
                args.optimizer_updates,
            ),
            indent=2,
        )
    )
