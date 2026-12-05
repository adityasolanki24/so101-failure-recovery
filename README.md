# SO-101 failure recovery

VoLo watches a fast vision-language-action policy attempt a task, identifies a failed step, and hands the same scene to a recovery agent. Alloy holds the original attempt and the evidence for reviewing the correction. The team's learning objective is to improve the VLA's first-attempt success on unseen layouts with the teacher switched off.

[Architecture diagram and team responsibilities](docs/architecture.md) · [Verified cloud pick and 14-second replay](docs/cloud-pick.md)

[Real GR00T student, ASPIRE demonstrations and teacher-off experiment](docs/learned-pick.md)

## Standalone ASPIRE-inspired recovery demo

[The standalone demo](aspire_demo/README.md) generates a restricted Python recovery program with one vision-capable LLM, restores the same failed-state snapshot for every candidate, verifies the physical outcome and saves successful perception-based skills. It includes a native MuJoCo viewer, streamed code, top/wrist cameras, an architecture flowchart and automatic LeRobot v3 export of verified recovery demonstrations at 20 Hz. Training, held-out replay and manual episodes remain separate. Its configuration and dependencies are isolated in `aspire_demo/`. Normal demo runs now also record MCAP telemetry and upload to Alloy automatically; see [ASPIRE Alloy integration](aspire_demo/ALLOY.md).

```sh
cd aspire_demo
./run_demo.sh --manual --seed 7 --test-seeds 8 9 10
# For real LLM generation, copy .env.example to .env and set your key first.
./run_demo.sh --live --seed 7 --max-attempts 3
```

Real local runs recovered seed 7 and passed three new-state replays. Revision after a physical LLM-candidate failure, broader generalization and hardware recovery remain unverified. See [local evidence and limits](aspire_demo/EVIDENCE.md); historical logs and generated skills are not bundled.

## Reproduce the first miss

Clone the repo with both pinned dependencies. The simulator is private and shared with the four teammates. The NVIDIA VoLoAgent fork is public.

```sh
git clone --recurse-submodules https://github.com/adityasolanki24/so101-failure-recovery.git
cd so101-failure-recovery
```

Use Python 3.12. From the project root on Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements-sim.txt
.\.venv\Scripts\python examples/alloy_sim_pick.py outputs/first-miss --seed 42
```

On Linux use `python3.12 -m venv .venv`, activate with `source .venv/bin/activate`, and run the same pip and example commands with `python`. Use `MUJOCO_GL=egl` on a headless GPU worker with EGL or `MUJOCO_GL=osmesa` with OSMesa installed for CPU rendering. A plain clone can fetch the simulator later with `git submodule update --init`.

The example deliberately aims 30 mm off the block. At step 122 (4.88 s), the gripper has risen about 53 mm and the block is still on the table. The result is `missed_grasp`. The script creates a new output folder each time. Give subsequent runs fresh names. The original MCAP and its training-ineligible metadata are included for teammates who want to inspect the evidence immediately. [Reference recording](examples/recordings/offset-pick/) · [Inspect in Alloy](https://aus.usealloy.ai/storage/data?modal=inspect&files=sdk-uploads%252Fso101%252Fsimulation%252Fso101-sim-offset-pick-20261205-01%252Fso101-sim-offset-pick-20261205-01.mcap&size=245615)

## Run VoLo with a scripted rescue

From an activated simulation environment, run these commands. This is a separate, multi-block scenario. The student deliberately misses, the monitor detects the failure, and a scripted teacher gets a turn in the same scene. A simulator-state judge checks the result. The local Alloy mirror works offline.

```sh
python -m so101_recovery.volo --local outputs/local-alloy run-sim --fault missed_grasp --seed 0 --push
python -m so101_recovery.volo --local outputs/local-alloy failures
python -m so101_recovery.volo --local outputs/local-alloy compare
python -m pytest -q
```

Set `PHYSICAL_AI_TEST_RENDER=1` to include the MCAP/camera regression test. The separate Antioch protocol, kinematics and scoring tests can run without a remote session with `python -m pytest -q antioch/tests`. [VoLo and hardware guide](docs/volo-howto.md) · [Failure-monitor evaluation](docs/volo-sim-eval.md) · [Antioch setup](docs/antioch-howto.md)

## Which VoLo is running?

| Entry point | Implementation | What it exercises |
| --- | --- | --- |
| `so101-recovery run-sim` | Aryan’s SO-101 runner, maintained in [the team package](src/so101_recovery/volo/) | MuJoCo, a simulated VLA, step monitoring, a scripted rescue and the episode recorder. |
| `python -m so101_recovery.volo.proxy_pick` | The SO-101 runner connected over WebSocket to Aryan’s pinned NVIDIA `OrchestratorProxy` | Direct, passthrough and supervised trials from the same seed. The supervisor dispatches the teacher using the proxy’s grasp-tool interface. |
| `vlm-orchestrator` | [Aryan’s fork of NVIDIA VoLoAgent](https://github.com/AryanRai/VoLoAgent/tree/a082e528c188a92119a5b1fefcc9a21170232844), pinned under `upstream/volo-agent` | The upstream proxy between an evaluation client and a policy server. This revision includes Aryan’s Azure Astra changes and Molmo2 decoder offload. |

The integrated MuJoCo trial sends overhead RGB, wrist RGB, five arm-joint positions and one gripper position through the proxy. It executes six absolute joint targets in radians. The simulated student deliberately misses the red block. The SO-101 monitor reports the miss, a deterministic team strategy inside the NVIDIA proxy decides the handoff, and its grasp tool returns the scripted teacher's movements. The student resumes to place the block. The physical LeRobot policy endpoint is a separate integration. [SO-101 proxy bridge](src/so101_recovery/volo/proxy_pick.py) · [Proxy protocols](https://github.com/AryanRai/VoLoAgent/tree/a082e528c188a92119a5b1fefcc9a21170232844/vlm_orchestrator/protocols)

Run the comparison from an activated simulation environment. Use a fresh run ID. On a headless CPU worker set `MUJOCO_GL=osmesa`.

```sh
python -m so101_recovery.volo.proxy_pick --seed 0 --run-id my-first-proxy-pick
python examples/render_proxy_pick.py outputs/proxy-pick/my-first-proxy-pick/my-first-proxy-pick-supervised/episode.mcap outputs/proxy-pick/my-first-proxy-pick/episode.mp4
python examples/export_proxy_rescue.py outputs/proxy-pick/my-first-proxy-pick/my-first-proxy-pick-supervised outputs/proxy-pick/my-first-proxy-pick/teacher-segment
```

`summary.json` checks the unrounded commands, joint positions and block positions across all three trials at each tick, the final bowl placement, and the measured lift during recovery. The supervised MCAP includes one pair of cameras per control tick, the teacher interval and the proxy handoff event. The episode's `outcome=failure` describes the original student attempt. `goal_ok` reports whether the scene reached the goal after recovery. The export selects the verified teacher interval and pairs each executed command with both RGB images and joint state from the preceding tick. It produces a NumPy dataset and a review manifest linked to the original MCAP by SHA-256.

For an existing checkout, pull the latest commit and run these commands from the activated project environment. The proxy tests run entirely on loopback with test models.

```sh
git submodule update --init --recursive
python -m pip install -r requirements-sim.txt
python -m pytest -q upstream/volo-agent/tests/test_proxy.py upstream/volo-agent/tests/test_astra_parameters.py
```

On Windows PowerShell, set `$env:PYTHONUTF8 = "1"` if redirecting the proxy’s Unicode help or log output.

## Work with live Alloy

Use Python 3.12 for the SDK. Install `requirements-alloy.txt` into your chosen environment and run the following. The interactive login verifies access and stores the key in the OS credential store. A cloud worker can supply `ALLOY_API_KEY` and `ALLOY_DATA_URL` through its environment.

```sh
python examples/alloy_storage.py login
python examples/alloy_storage.py check
python examples/alloy_storage.py upload outputs/first-miss/alloy --path so101/simulation/YOUR-UNIQUE-RUN
```

Choose a new destination for each upload. To query the recording from Claude Code, open this repo, select the Alloy connection in `/mcp`, and authenticate to the team workspace. Ask how far the gripper and the block each rose between steps 90 and 122. The VoLo CLI uses environment credentials for live uploads and review. [Alloy SDK](https://docs.usealloy.ai/docs/storage/sdk/quickstart) · [Alloy MCP](https://docs.usealloy.ai/docs/integrations/coding-agents)

## Ownership and interfaces

| Area | Owner | Code or handoff |
| --- | --- | --- |
| VoLo planner, monitor, VLA client, simulated rescue | Aditya and Aryan | [Runtime](src/so101_recovery/volo/) |
| Windows arm laptop and live Alloy workflow | Aditya | [Recording and upload examples](examples/) |
| Singapore cloud VLA endpoint | Aryan | [Cloud setup and service boundaries](cloud/README.md) |
| Coding agent for the real recovery | Leo and Aniela | [Teacher interface](teacher/README.md) |
| Post-training and checkpoint evaluation | Owner to confirm | [Training handoff](training/README.md) |

The MuJoCo workflow uses a simulated policy and scripted rescue. The hardware client and remote-policy adapter are present. A complete physical rescue, live learned-policy run and trained checkpoint are pending. The optional Antioch project provides an Isaac scene, a simulated arm server and fixed-layout evaluation tools.

## Sources

This repository started on 5 December 2026. The shared simulator, robot models and earlier prep remain an explicitly pinned dependency under `upstream/simulator`. That checkout includes upstream copies of VoLo. Edit and run this team's version under `src/so101_recovery/volo`. The robot assets retain the licenses and provenance supplied with the dependency. [Simulator revision](https://github.com/AryanRai/physical-ai-hackathon/tree/51000db6100f6f4e3770ebc567a2f4ab3d760a97) · [Public VoLo](https://github.com/AryanRai/VoLoAgent)

Aryan authored the SO-101 VoLo and Antioch branches imported here. The original branch commits credit Claude as a co-author. Aditya's day-of workflow supplied the live Alloy example and evidence. AI tools used include Claude Code for Alloy analysis and Codex for the recording workflow, repository integration and verification. [VoLo source](https://github.com/AryanRai/physical-ai-hackathon/tree/51000db6100f6f4e3770ebc567a2f4ab3d760a97) · [Antioch source](https://github.com/AryanRai/physical-ai-hackathon/tree/28404bbb012de55b63605f9afd3710b5ceca7af6)
