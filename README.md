# SO-101 failure recovery

VoLo watches a fast vision-language-action policy attempt a task, identifies a failed step, and hands the same scene to a recovery agent. Alloy holds the original attempt and the evidence for reviewing the correction. The team's learning objective is to improve the VLA's first-attempt success on unseen layouts with the teacher switched off.

[Architecture diagram and team responsibilities](docs/architecture.md) · [Verified cloud pick and 14-second replay](docs/cloud-pick.md)

[Physical VLA control through the generic SO-101 interface](docs/hardware-vla.md)

[Real GR00T student, ASPIRE demonstrations and teacher-off experiment](docs/learned-pick.md)

[How the VLA learns from complete picks and corrections](docs/vla-training-design.md)

**The fine-tuned GR00T picked the block on its own.** Training on 16 ASPIRE episodes took GR00T from **0/7 to 2/7** development picks. Across six fresh attempts on those two successful layouts, the original scored **0/6** and V3 scored **2/6**, picking once in each layout. We then moved the cube 3 or 6 mm around those two successful starting layouts. V3 lifted and held it on **6/16** new positions, with every action coming from the student. The original scored **0/16** on the same 16 starts, a **37.5-percentage-point** increase on this local test. On the broader blind set, original GR00T and V3 each scored **0/32**. [Watch both models on the same shifted cube](docs/evidence/groot-local-tolerance-paired-pick.mp4) · [All 16 paired results](docs/evidence/groot-local-tolerance.json) · [Pick map](docs/presentation/teacher-off-pick-map.png) · [Broader blind results](docs/evidence/groot-blind32-comparison.json)

On SmolVLA's separate blind cohort, the original scored **0/32** and the 500-update checkpoint **1/32** across all finalized recordings. Its 57.18 mm pick occurred when a trial restarted after an interruption. Across the **30 uninterrupted first attempts, both models scored 0/30**. [Blind trial evidence and replay](docs/smolvla-evaluation.md)

A second SmolVLA used the red block’s position and visible area measured from the overhead camera. On seven familiar layouts, the calibrated original scored **0/7** and the 1,500-update student **1/7**. It lifted the cube **47.96 mm** and held for **0.4 s** with zero teacher actions. [Paired development outcomes](docs/evidence/smolvla-spatial-1500-paired.json) · [Watch the pick](docs/evidence/smolvla-spatial-development-pick.mp4)

For π₀.₅, the original and checkpoints at 43, 128, 214 and 299 optimizer updates each scored **0/7**. All 35 teacher-off attempts ended without lifting the cube. [π₀.₅ training and paired evaluations](training/pi05.md)

The separate single-task visual regression experiment checks the quality of the demonstrations. Its scores are excluded from the VLA results. [Data-quality experiment](docs/visual-imitation.md)

## Reproduce a model-authored recovery

The [judge presentation](https://docs.google.com/presentation/d/1Y-k1T2ZbasOhRN37xfBVlWhwnXZf8b6bJ97VEg3eIB0/present) contains the recorded comparisons. Open the [interactive pipeline](docs/presentation/pipeline.html) locally or play the [36-second diagram](docs/presentation/pipeline.mp4). The workstation can also run the saved ASPIRE programs again in MuJoCo, query the original evidence in hosted Alloy, rebuild the LeRobot episode and replay the six measured student trials. The cloud training stage displays the completed A100 receipt. Start the local presenter from the team experiment checkout with the archived lesson and the two evaluation environments.

```powershell
$env:PYTHONPATH='.;src;antioch;upstream/volo-agent;teacher'
.venv/Scripts/python teacher/present_pipeline.py --alloy-python ../physical-ai-hackathon/.venv-alloy/Scripts/python.exe --dataset-python ../physical-ai-hackathon/.venv-so101/Scripts/python.exe
```

Open the loopback address printed by the command and choose **Run in MuJoCo** for the ASPIRE-to-Alloy lesson. Choose **Replay original vs V3** to run both sets of recorded motor commands from the identical 3 mm shift. MuJoCo regenerates both camera views at every policy query and checks the measured outcome. For this comparison the experiment checkout needs the [archived recordings](docs/evidence/groot-local-tolerance-archive.json) extracted into `outputs/teacher-off/groot-local-tolerance`. The offline diagram and [paired video](docs/evidence/groot-local-tolerance-paired-pick.mp4) also open directly.

The learned GR00T student runs through Aryan’s VoLo proxy in MuJoCo. On development layout 2 it reopened its gripper with zero lift. GPT-6.2 Astra wrote two recovery programs in succession. NVIDIA ASPIRE ran each from the same failed state. The revised program lifted the cube 47 mm and held it between both jaws for 0.4 seconds. The 217-frame LeRobot episode contains both cameras, observed joints and the teacher’s actual actions. Cloud training and teacher-off evaluation use separate processes. [Inspect the verified recovery in Alloy](https://aus.usealloy.ai/storage/data?modal=inspect&files=sdk-uploads%252Fso101%252Fteacher-off%252Fso101-teach-20261205%252Flive-aspire-v3%252Flayout-2%252Fattempt-2%252Freview.mcap&size=45323955) · [Live lesson and GPU training recipe](teacher/live_aspire.md)

From a recursive checkout in the activated Python 3.12 simulation environment, run:

```sh
python -m pip install -r requirements-sim.txt -r teacher/requirements.txt
python teacher/replay_live_lesson.py
```

The command fetches the team’s immutable 103 MB source recording with authenticated `gcloud`. Supply `--archive PATH` to use a local copy. It replays the student actions in MuJoCo, runs the two original model responses through the ASPIRE executor, regenerates both camera streams and compares every applied control and physics sample. A fresh model invocation and checkpoint training have separate commands in the [lesson guide](teacher/live_aspire.md). The independently trained V3 student previously picked from home on two of seven development layouts. The three original held-out layouts produced zero picks. [Paired student results](docs/learned-pick.md)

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
.\.venv\Scripts\python -m pip install -r requirements-sim.txt -c requirements-sim-constraints.txt
.\.venv\Scripts\python examples/check_sim_versions.py
.\.venv\Scripts\python examples/alloy_sim_pick.py outputs/first-miss --seed 42
```

On Linux use `python3.12 -m venv .venv`, activate with `source .venv/bin/activate`, and run the same pip and example commands with `python`. Use `MUJOCO_GL=egl` on a headless GPU worker with EGL or `MUJOCO_GL=osmesa` with OSMesa installed for CPU rendering. A plain clone can fetch the simulator later with `git submodule update --init`.

The GR00T teacher-off recordings used CPython 3.12.4 on Windows. The constraints pin the physics, camera, proxy and MCAP packages measured in that installation. Each run manifest also records its MuJoCo version and both upstream Git revisions. The SmolVLA evaluator accepts a recorded run manifest to rerun the pinned policy and verify matching initial physics and camera pixels. [Simulation constraints](requirements-sim-constraints.txt) · [SmolVLA evaluation and reproduction](docs/smolvla-evaluation.md)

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

The examples above include the original scripted demo and the learned-policy MuJoCo experiment. The Singapore worker serves learned student checkpoints. The simulation workstation executes and records actions, and the cloud training job consumes verified demonstrations. Leo and Aniela’s hosted recovery service and a full physical SO-101 trial remain open integration steps. The optional Antioch project provides an Isaac scene, a simulated arm server and fixed-layout evaluation tools.

## Sources

This repository started on 5 December 2026. The shared simulator, robot models and earlier prep remain an explicitly pinned dependency under `upstream/simulator`. That checkout includes upstream copies of VoLo. Edit and run this team's version under `src/so101_recovery/volo`. The robot assets retain the licenses and provenance supplied with the dependency. [Simulator revision](https://github.com/AryanRai/physical-ai-hackathon/tree/51000db6100f6f4e3770ebc567a2f4ab3d760a97) · [Public VoLo](https://github.com/AryanRai/VoLoAgent)

Aryan authored the SO-101 VoLo and Antioch branches imported here. The original branch commits credit Claude as a co-author. Aditya's day-of workflow supplied the live Alloy example and evidence. AI tools used include Claude Code for Alloy analysis and Codex for the recording workflow, repository integration and verification. [VoLo source](https://github.com/AryanRai/physical-ai-hackathon/tree/51000db6100f6f4e3770ebc567a2f4ab3d760a97) · [Antioch source](https://github.com/AryanRai/physical-ai-hackathon/tree/28404bbb012de55b63605f9afd3710b5ceca7af6)
