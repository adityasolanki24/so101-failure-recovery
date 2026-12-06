# SO-101 failure recovery and VLA training

The latest pick, place and push system adds a learned Cartesian recovery head after 40 native GR00T commands. Its diagram shows where the teacher supplies supervision and which inputs the deployed student sees. [Three-skill system diagram](landmark-learning.md#what-changed) · [Animated data flow and fitted weights](https://adityasolanki24.github.io/so101-failure-recovery/run-tracker.html?study=landmark&round=3&step=train)

The learning experiment tests one instruction, “pick up the red block.” VoLo calls GR00T, which produces the arm commands. ASPIRE can demonstrate a full pick or start at the state where the student missed. A separate cloud training job uses those demonstrations to update GR00T's weights. At evaluation, only the student controls the arm. [Paired experiment and evidence](learned-pick.md)

The teacher-off evaluation produced **0/7 original and 2/7 fine-tuned V3 picks** on the seven development starts. After moving the block 3–6 mm around the two successful starts, the original scored **0/16** and V3 scored **6/16** on the identical nearby positions. Both checkpoints scored **0/32** on the broader blind set. [Shifted pick video](evidence/groot-local-tolerance-first-pick.mp4) · [16 Alloy trial receipts](evidence/groot-local-tolerance-v3-alloy.json)

In the measured experiment, Codex authored the teacher programs. The pinned NVIDIA ASPIRE executor ran those programs, using RGB-D localization and inverse-kinematics tools to control the simulated arm. The coordinated stages ran as separate jobs. The learned-policy evaluation uses Aryan’s VoLo proxy in passthrough mode, with planning and recovery disabled on purpose. The wider runtime design also supports handing a live miss to Leo and Aniela's coding-agent service; connecting that service is still pending. Hosted Alloy contains the student MCAPs, both camera views, the applied commands and the independently measured outcomes. [Teacher implementation](../teacher/README.md) · [Evaluation path](../src/so101_recovery/volo/teacher_off_eval.py) · [Hosted Alloy trial verification](evidence/groot-v3-alloy.json)

A separate trial tested the model-driven teacher directly. GR00T V3 reopened its jaws on development layout 2 with zero block lift. GPT-6.2 Astra received the failure views and an ASPIRE grasp skill, then wrote a recovery program. Its first program lifted 12.0 mm before the object slipped. The model received that feedback and wrote a revision. Executed from the same failed state, the revision achieved 47.0 mm lift and 0.4 seconds of bilateral hold. This fresh trial supplies a teacher example and stays outside the frozen V4 training mix. [Model-authoring and execution path](../teacher/live_candidate.py) · [NVIDIA ASPIRE's coding-agent interface](https://github.com/NVlabs/ASPIRE#run-with-a-coding-agent)

The integrated repository also includes the team's ASPIRE recovery demo, with an LLM generating programs, a MuJoCo executor, skill replay and Alloy recording. The physical arm has a separate SO-101 hardware adapter for the laptop. The teacher-off scores reported here come from MuJoCo. [Team recovery demo and recorded validation](../aspire_demo/EVIDENCE.md) · [Alloy integration validation](../aspire_demo/ALLOY_VALIDATION.md) · [Hardware interface](hardware-vla.md)

Hosted Alloy records 187 actions for the first model-authored attempt and 178 for the revision, with an overhead and wrist image for each action. The SQL outcomes include the model name and generated program hash. Each run also has a JSON sidecar with the program, the model response and ASPIRE tool trace. [First attempt in Alloy](https://aus.usealloy.ai/storage/data?modal=inspect&files=sdk-uploads%252Fso101%252Fteacher-off%252Fso101-teach-20261205%252Flive-aspire-v3%252Flayout-2%252Fattempt-1%252Freview.mcap&size=48142043) · [Successful revision in Alloy](https://aus.usealloy.ai/storage/data?modal=inspect&files=sdk-uploads%252Fso101%252Fteacher-off%252Fso101-teach-20261205%252Flive-aspire-v3%252Flayout-2%252Fattempt-2%252Freview.mcap&size=45323955)

```mermaid
flowchart TB
    subgraph Runtime["Online control and recording"]
        V["VoLo orchestrator · Aditya and Aryan<br/>subgoal, controller selection and failure monitoring"]
        P["Student VLA · Singapore GPU<br/>GR00T N1.7 · overhead RGB, wrist RGB and six joint positions"]
        E["Execution host · MuJoCo for this experiment<br/>apply six joint targets and capture synchronized observations"]
        J["Pick judge · MuJoCo physics<br/>intended block rises ≥30 mm with bilateral contact for ≥0.4 s"]
        V -->|"subgoal and current observation"| P
        P -->|"absolute joint targets"| E
        E -->|"new observation"| V
        E -->|"block height and jaw contacts"| J
    end
    subgraph Teaching["Collecting training demonstrations"]
        A["ASPIRE harness · coding agent and robot tools<br/>intended team owners Leo and Aniela"]
        D["Restore original reset or exact near-miss snapshot<br/>check source state hash"]
        N["Additional synthetic training scenes<br/>sample block positions and rotations from frozen training seeds"]
        V -->|"failed subgoal, trace and images"| A
        J -->|"failed first attempt"| D
        D -->|"full demonstration or corrective suffix"| A
        N -->|"full demonstration from home"| A
        A -->|"RGB-D localization, approach, grasp and lift commands"| E
    end
    subgraph Evidence["Evidence and offline training"]
        R["Recorder · both cameras, state, applied action,<br/>controller ID and timestamps"]
        L[("Alloy · MCAP, queryable verdict and source links")]
        X["Dataset exporter · LeRobot v3<br/>accepted demonstrations with scene, controller and source provenance"]
        T["Cloud A100 · offline fine-tuning<br/>pinned parent GR00T weights + supervised 40-action chunks"]
        C["Versioned candidate checkpoint"]
        E --> R
        R --> L
        J -->|"source-linked verdict"| L
        L -.->|"review and source linkage"| X
        R -->|"lossless teacher frames, state and applied actions"| X
        X --> T --> C
    end
    subgraph Evaluation["Independent evaluation"]
        B["Base and candidate · separate policy deployments<br/>same frozen layouts, cameras, joint mapping, action rate and judge"]
        O["Expert-state diagnostic<br/>compare predicted commands at the same images and joints"]
        S["Compare first-attempt picks<br/>development selection, then held-out results"]
        C --> B
        C --> O
        P -.->|"original checkpoint"| B
        B -->|"teacher disabled in every trial"| S
    end
```

For the physical SO-101, the laptop owns the cameras, USB connection, control and recording. It can send observations to VoLo and the VLA over the network. The MuJoCo experiment checks block height and contact directly. A physical deployment needs its own measured success check. The simulator judge computes the verdict and Alloy stores it alongside the recorded evidence. Offline training runs on the cloud A100.

## Deployment diagram and component ownership

[How GR00T learns from ASPIRE, which data to collect and how to test the next checkpoint](vla-training-design.md)

![SO-101 system architecture showing VoLo, the student VLA and ASPIRE, the robot execution and recording interfaces, Alloy review, and the teacher-off checkpoint release gate](architecture.png)

[Zoomable vector diagram](architecture.svg) · [Editable diagrams.net source](architecture.drawio) · [Full-resolution PNG](architecture.png)

This view follows C4 labeling conventions. A filled circle identifies a component exercised in the learned-policy simulation. A hollow diamond marks a planned integration. The release arrow shows the path for promoting an accepted checkpoint. [C4 diagram notation](https://c4model.com/diagrams/notation) · [Learned-policy experiment](learned-pick.md)

## During a task

Aditya and Aryan own VoLo. Given “put the red block in the bowl,” VoLo plans a pick and a place. For each step it asks the student VLA for movements. The Windows laptop reads the SO-101 cameras and joints, applies the commands and records what actually happened. In MuJoCo the simulator plays that role and can run on a cloud CPU. VoLo can run in the cloud when its observation and execution interfaces are reachable. The physical arm's USB and camera connections stay on the laptop.

VoLo checks each subgoal against the scene. A closed gripper by itself is weak evidence. For a pick, check that the intended block rises and stays held. For a place, check that the released block stays inside the bowl. MuJoCo supplies object state for these checks. The physical version needs observable evidence from the cameras and gripper, with uncertain outcomes sent for review.

If the student misses, VoLo pauses it. In the proposed design, Leo and Aniela's ASPIRE receives the failed subgoal, latest observation and trace. It retrieves relevant skills, writes or adapts a recovery program and calls robot tools through the executor. The laptop or simulator applies those commands to the same scene. VoLo checks again. A pass lets the VLA resume with a fresh observation. A failed recovery returns the trace to ASPIRE for a bounded retry or ends the episode. ASPIRE can keep a validated skill for another recovery.

## After a task

The recorder captures both camera streams, joint positions, applied commands, timestamps, active controller and outcome from the start of the attempt. Aditya's Alloy workflow keeps the whole episode available for replay and query. A reviewer or explicit rule uses that evidence to accept a particular teacher-controlled interval. For example, a later successful place does not qualify the student's earlier empty grasp as a successful pick.

The dataset exporter pairs each observation with the next applied teacher command. It saves the selected interval as a LeRobot episode, with its instruction, units and link to the original recording. A reusable ASPIRE skill is code. A LeRobot episode is a demonstration of what the robot saw and did.

Offline cloud GPU training combines many accepted examples and earlier demonstrations into a new VLA checkpoint. Evaluate the old and new checkpoints on the same held-out layouts, with ASPIRE and rescue disabled for both. Compare first-attempt pick and final placement success. Promote a checkpoint only after it meets the team's evaluation criterion. The training owner is still to be assigned.

## What the seeded demo exercises

The earlier seed-0 MuJoCo demo ran Aryan’s NVIDIA VoLo WebSocket proxy, a deliberately faulty simulated student, a scripted recovery and a simulator-state outcome check. It recorded a miss, recovery and final placement. The subsequent experiment used learned GR00T inference, upstream ASPIRE demonstrations, cloud fine-tuning and a teacher-off comparison. All measured outcomes here are in simulation. [Seeded proxy pick](reproduction.md#which-volo-is-running) · [Learned-policy experiment](learned-pick.md)

## Interface contracts

| Interface | Payload and behavior | Verification or handoff |
| --- | --- | --- |
| VoLo ↔ student | VoLo sends the current subgoal, overhead and wrist images and six joint positions. The student returns a chunk of six-channel absolute joint targets. | The Singapore GR00T service uses LeRobot remote inference over Zenoh. The client sends two 640×480 RGB frames per query, converts to the checkpoint's native joint frame and consumes a 40-action chunk at 30 Hz. |
| VoLo → recovery | Pause student commands and pass the failed subgoal, scene, trace and evidence. For inline recovery, continue the failed scene. For first-attempt teaching, restore the original start. | Seed 0 used the fork’s grasp-tool dispatch. The learned experiment replayed hash-matched states and ran Codex-generated programs through the pinned ASPIRE executor. Leo and Aniela own the intended hosted coding-agent service. |
| Controller → execution host | Apply six commanded joint targets. On hardware the Windows laptop owns the USB arm and cameras. The existing robot-tool adapter supports home, pick, place and release through Model Context Protocol (MCP) over standard I/O. | In the learned experiment, GR00T commands reach MuJoCo through the VoLo proxy. ASPIRE's teacher calls simulator tools directly through its executor. A physical deployment would connect the hosted agent to the laptop-side executor. |
| Execution host and VoLo → recorder | Timestamp both RGB views, joint state, applied command, active controller, subgoal and verdict. Keep the initial student failure and the final task outcome. | The 30 Hz teacher captures both images at each control tick. The student evaluator records both images at each model query and all applied actions between queries. The physics judge samples block height and jaw contacts every 5 ms. |
| Alloy and recorder → dataset export | Store the MCAP and JSON verdict in Alloy. The exported source includes its hash, the teacher interval and the gate criteria. Pair each observation with the applied teacher command. | The V3 dataset contains 3,050 synchronized transitions. The V4 mix adds 5,632 transitions from 32 approved scenes. The exporter verifies the lossless images and joint values from the source recording and publishes the versioned LeRobot dataset in private GCS. |
| Training → evaluation → inference | Fine-tune GR00T on accepted demonstrations. Keep held-out layouts out of training. Evaluate both checkpoints with rescue disabled. | The A100 training job saves a versioned checkpoint and a receipt linking the weights to their parent and dataset. An isolated service runs the candidate. The judge requires a 30 mm rise with bilateral contact sustained for 0.4 seconds. The team reviews results before changing its shared deployment. |

[Cloud evidence and Alloy SQL query](cloud-pick.md) · [Cloud deployment](../cloud/README.md) · [SO-101 adapters](../src/so101_recovery/volo/backend.py) · [Training and export](../training/README.md)
