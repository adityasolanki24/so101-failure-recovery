# SO-101 failure recovery and VLA training

![SO-101 system architecture showing VoLo, the student VLA and ASPIRE, the robot execution and recording interfaces, Alloy review, and the teacher-off checkpoint release gate](architecture.png)

[Zoomable vector diagram](architecture.svg) · [Editable diagrams.net source](architecture.drawio) · [Full-resolution PNG](architecture.png)

This system view follows C4 labeling conventions for responsibilities and directed relationships. Host labels identify where work runs. A filled circle identifies behavior exercised in the seeded cloud run. A hollow diamond identifies a target integration or release step. The release arrow returns an accepted checkpoint to the student inference service. [C4 diagram notation](https://c4model.com/diagrams/notation)

## During a task

Aditya and Aryan own VoLo. Given “put the red block in the bowl,” VoLo plans a pick and a place. For each step it asks the student VLA for movements. The Windows laptop reads the SO-101 cameras and joints, applies the commands and records what actually happened. In MuJoCo the simulator plays that role and can run on a cloud CPU. VoLo can run in the cloud when its observation and execution interfaces are reachable. The physical arm's USB and camera connections stay on the laptop.

VoLo checks each subgoal against the scene. A closed gripper by itself is weak evidence. For a pick, check that the intended block rises and stays held. For a place, check that the released block stays inside the bowl. MuJoCo supplies object state for these checks. The physical version needs observable evidence from the cameras and gripper, with uncertain outcomes sent for review.

If the student misses, VoLo pauses it. In the proposed design, Leo and Aniela's ASPIRE receives the failed subgoal, latest observation and trace. It retrieves relevant skills, writes or adapts a recovery program and calls robot tools through the executor. The laptop or simulator applies those commands to the same scene. VoLo checks again. A pass lets the VLA resume with a fresh observation. A failed recovery returns the trace to ASPIRE for a bounded retry or ends the episode. ASPIRE can keep a validated skill for another recovery.

## After a task

The recorder captures both camera streams, joint positions, applied commands, timestamps, active controller and outcome from the start of the attempt. Aditya's Alloy workflow keeps the whole episode available for replay and query. A reviewer or explicit rule uses that evidence to accept a particular teacher-controlled interval. For example, a later successful place does not qualify the student's earlier empty grasp as a successful pick.

The dataset exporter pairs each observation with the next applied teacher command. It saves the selected interval as a LeRobot episode, with its instruction, units and link to the original recording. A reusable ASPIRE skill is code. A LeRobot episode is a demonstration of what the robot saw and did.

Offline cloud GPU training combines many accepted examples and earlier demonstrations into a new VLA checkpoint. Evaluate the old and new checkpoints on the same held-out layouts, with ASPIRE and rescue disabled for both. Compare first-attempt pick and final placement success. Promote a checkpoint only after it meets the team's evaluation criterion. The training owner is still to be assigned.

## What the seeded demo exercises

The integrated MuJoCo demo runs Aryan’s real NVIDIA VoLo WebSocket proxy, a deliberately faulty simulated student, a scripted recovery and a simulator-state outcome check. It records a measurable miss, recovery and final placement. The ASPIRE-generated program, learned VLA, physical run and checkpoint comparison are integration targets. [Run the proxy pick](../README.md#which-volo-is-running)

## Interface contracts

| Interface | Payload and behavior | Verification or handoff |
| --- | --- | --- |
| VoLo ↔ student | VoLo sends the current subgoal, overhead and wrist images and six joint positions. The student returns a chunk of six-channel absolute joint targets. | The seed-0 proxy ran OpenPI WebSocket on loopback. The cloud client uses LeRobot remote inference over Zenoh. Aryan’s handoff names Praxis-1 / GR00T as prospective models in Singapore. The endpoint, deployment, units and image shape need confirmation for a learned-policy run. |
| VoLo → recovery | Pause student commands and pass the failed subgoal, current scene, recent trace and failure evidence. Use the same scene for the recovery. Check the outcome before resuming. | The verified path used the fork’s grasp-tool dispatch and a scripted inverse-kinematics teacher. ASPIRE program generation and skill reuse are the target path. Its compute host is open. |
| Controller → execution host | Apply commands from the selected controller. On hardware the Windows laptop owns the USB arm and cameras. The existing robot-tool adapter supports home, pick, place and release through Model Context Protocol (MCP) over standard I/O. | The simulated teacher’s actions passed through the proxy. The ASPIRE arrow shows the logical robot-tool call. A remotely hosted agent needs a connection to the laptop-side executor. |
| Execution host and VoLo → recorder | Timestamp both RGB views, joint state, applied command, active controller, subgoal and verdict. Keep the initial student failure and the final task outcome. | The supervised recording has 352 control ticks at 25 Hz. MuJoCo object state checked the pick and placement. A physical run needs camera and gripper evidence. |
| Alloy → dataset export | Store the full MCAP recording and JSON metadata. Keep a review record with the source hash, subgoal, teacher interval and criteria. Pair the preceding observation with each applied command. | The review and LeRobot v3 episode contain the same 180 actions from 3.00–10.20 s. The simulation uses six absolute joint targets in radians. The team’s private cloud bucket holds the episode and replay. |
| Training → evaluation → inference | Fine-tune the base VLA on accepted episodes plus earlier demonstrations. Keep held-out layouts out of training. Evaluate both checkpoints with the same tasks and rescue disabled. Release only after the comparison meets the team’s criterion. | Cloud GPU training, the acceptance criterion, and the release owner remain open. This single recovered episode provides a demonstration for the dataset. |

[Cloud evidence and Alloy SQL query](cloud-pick.md) · [Cloud deployment](../cloud/README.md) · [SO-101 adapters](../src/so101_recovery/volo/backend.py) · [Training and export](../training/README.md)
