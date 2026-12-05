# SO-101 failure recovery and VLA training

The learning experiment tests one instruction, “pick up the red block.” The student first tries alone. After a miss, ASPIRE demonstrates a complete pick from the original scene. Offline training changes the student's weights. The final test resets the scene again and lets the student attempt the pick with every recovery route disabled. [Paired experiment and evidence](learned-pick.md)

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
    subgraph Teaching["Demonstration after a development miss"]
        A["ASPIRE harness · coding agent and robot tools<br/>intended team owners Leo and Aniela"]
        D["Matched development reset<br/>verify original state hash, then replay the teaching program"]
        V -->|"failed subgoal, trace and images"| A
        J -->|"failed first attempt"| D
        D -->|"same starting scene"| A
        A -->|"RGB-D localization, approach, grasp and lift commands"| E
    end
    subgraph Evidence["Evidence and offline training"]
        R["Recorder · both cameras, state, applied action,<br/>controller ID and timestamps"]
        L[("Alloy · MCAP, queryable verdict and source links")]
        X["Dataset exporter · LeRobot v3<br/>accepted development episodes in checkpoint joint units"]
        T["Cloud A100 · offline fine-tuning<br/>original GR00T weights + teacher observations and actions"]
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
        S["Compare first-attempt picks<br/>development selection, then held-out results"]
        C --> B
        P -.->|"original checkpoint"| B
        B -->|"teacher disabled in every trial"| S
    end
```

For the physical SO-101, the laptop owns the cameras, USB connection, control and recording. It can send observations to VoLo and the VLA over the network. The MuJoCo experiment checks block height and contact directly. A physical deployment needs its own measured success check. Alloy stores the evidence and its verdict; the experiment's simulator judge computes that verdict. Training happens in the A100 box after the demonstration has been accepted.

## Seeded cloud run and broader deployment design

[How GR00T learns from ASPIRE, which data to collect and how to test the next checkpoint](vla-training-design.md)

![SO-101 system architecture showing VoLo, the student VLA and ASPIRE, the robot execution and recording interfaces, Alloy review, and the teacher-off checkpoint release gate](architecture.png)

[Zoomable vector diagram](architecture.svg) · [Editable diagrams.net source](architecture.drawio) · [Full-resolution PNG](architecture.png)

This earlier system view follows C4 labeling conventions. A filled circle identifies behavior exercised in the seeded cloud run. A hollow diamond identifies a target at the time of that run. The release arrow returns an accepted checkpoint to the student inference service. [C4 diagram notation](https://c4model.com/diagrams/notation) · [Current learned-policy experiment](learned-pick.md)

## During a task

Aditya and Aryan own VoLo. Given “put the red block in the bowl,” VoLo plans a pick and a place. For each step it asks the student VLA for movements. The Windows laptop reads the SO-101 cameras and joints, applies the commands and records what actually happened. In MuJoCo the simulator plays that role and can run on a cloud CPU. VoLo can run in the cloud when its observation and execution interfaces are reachable. The physical arm's USB and camera connections stay on the laptop.

VoLo checks each subgoal against the scene. A closed gripper by itself is weak evidence. For a pick, check that the intended block rises and stays held. For a place, check that the released block stays inside the bowl. MuJoCo supplies object state for these checks. The physical version needs observable evidence from the cameras and gripper, with uncertain outcomes sent for review.

If the student misses, VoLo pauses it. In the proposed design, Leo and Aniela's ASPIRE receives the failed subgoal, latest observation and trace. It retrieves relevant skills, writes or adapts a recovery program and calls robot tools through the executor. The laptop or simulator applies those commands to the same scene. VoLo checks again. A pass lets the VLA resume with a fresh observation. A failed recovery returns the trace to ASPIRE for a bounded retry or ends the episode. ASPIRE can keep a validated skill for another recovery.

## After a task

The recorder captures both camera streams, joint positions, applied commands, timestamps, active controller and outcome from the start of the attempt. Aditya's Alloy workflow keeps the whole episode available for replay and query. A reviewer or explicit rule uses that evidence to accept a particular teacher-controlled interval. For example, a later successful place does not qualify the student's earlier empty grasp as a successful pick.

The dataset exporter pairs each observation with the next applied teacher command. It saves the selected interval as a LeRobot episode, with its instruction, units and link to the original recording. A reusable ASPIRE skill is code. A LeRobot episode is a demonstration of what the robot saw and did.

Offline cloud GPU training combines many accepted examples and earlier demonstrations into a new VLA checkpoint. Evaluate the old and new checkpoints on the same held-out layouts, with ASPIRE and rescue disabled for both. Compare first-attempt pick and final placement success. Promote a checkpoint only after it meets the team's evaluation criterion. The training owner is still to be assigned.

## What the seeded demo exercises

The earlier seed-0 MuJoCo demo ran Aryan’s NVIDIA VoLo WebSocket proxy, a deliberately faulty simulated student, a scripted recovery and a simulator-state outcome check. It recorded a miss, recovery and final placement. The subsequent experiment used learned GR00T inference, upstream ASPIRE demonstrations, cloud fine-tuning and a teacher-off comparison. All measured outcomes here are in simulation. [Seeded proxy pick](../README.md#which-volo-is-running) · [Learned-policy experiment](learned-pick.md)

## Interface contracts

| Interface | Payload and behavior | Verification or handoff |
| --- | --- | --- |
| VoLo ↔ student | VoLo sends the current subgoal, overhead and wrist images and six joint positions. The student returns a chunk of six-channel absolute joint targets. | The Singapore GR00T service uses LeRobot remote inference over Zenoh. The client sends two 640×480 RGB frames per query, converts to the checkpoint's native joint frame and consumes a 40-action chunk at 30 Hz. |
| VoLo → recovery | Pause student commands and pass the failed subgoal, scene, trace and evidence. For inline recovery, continue the failed scene. For first-attempt teaching, restore the original start. | Seed 0 used the fork’s grasp-tool dispatch. The learned experiment replayed hash-matched states and ran Codex-generated programs through the pinned ASPIRE executor. Leo and Aniela own the intended hosted coding-agent service. |
| Controller → execution host | Apply commands from the selected controller. On hardware the Windows laptop owns the USB arm and cameras. The existing robot-tool adapter supports home, pick, place and release through Model Context Protocol (MCP) over standard I/O. | The simulated teacher’s actions passed through the proxy. The ASPIRE arrow shows the logical robot-tool call. A remotely hosted agent needs a connection to the laptop-side executor. |
| Execution host and VoLo → recorder | Timestamp both RGB views, joint state, applied command, active controller, subgoal and verdict. Keep the initial student failure and the final task outcome. | The supervised recording has 352 control ticks at 25 Hz. MuJoCo object state checked the pick and placement. A physical run needs camera and gripper evidence. |
| Alloy → dataset export | Store the full MCAP recording and JSON metadata. Keep a review record with the source hash, subgoal, teacher interval and criteria. Pair the preceding observation with each applied command. | The review and LeRobot v3 episode contain the same 180 actions from 3.00–10.20 s. The simulation uses six absolute joint targets in radians. The team’s private cloud bucket holds the episode and replay. |
| Training → evaluation → inference | Fine-tune GR00T on accepted demonstrations. Keep held-out layouts out of training. Evaluate both checkpoints with rescue disabled. | The A100 training job saves a versioned checkpoint and a receipt linking the weights to their parent and dataset. An isolated service runs the candidate. The judge requires a 30 mm rise with bilateral contact sustained for 0.4 seconds. The team reviews results before changing its shared deployment. |

[Cloud evidence and Alloy SQL query](cloud-pick.md) · [Cloud deployment](../cloud/README.md) · [SO-101 adapters](../src/so101_recovery/volo/backend.py) · [Training and export](../training/README.md)
