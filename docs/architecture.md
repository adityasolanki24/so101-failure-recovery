# How a missed grasp becomes a training example

![VoLo, ASPIRE, Alloy and the offline cloud training loop](architecture.png)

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
