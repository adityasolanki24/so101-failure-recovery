# Singapore MuJoCo pick and recovery

On 5 December 2026 the SO-101 put the red block in the bowl on seed 0. This run used MuJoCo 4.1.0 on a Singapore CPU worker in `asia-southeast1-b`. The WebSocket server ran the real orchestrator from Aryan’s NVIDIA VoLo fork. The student was a scripted policy with a deliberate grasp offset. A scripted inverse-kinematics teacher recovered the pick in the same scene. [Playback, 14 seconds](evidence/seed0-cloud.mp4) · [Inspect the supervised run in Alloy](https://aus.usealloy.ai/storage/data?modal=inspect&files=sdk-uploads%252Fso101%252Fepisodes%252Fso101-aryan-proxy-20261205025417%252Fso101-aryan-proxy-20261205025417-supervised%252Fepisode.mcap&size=911559) · [Team cloud artifacts](https://console.cloud.google.com/storage/browser/alloy-hack-so101-data/runs/so101-aryan-proxy-20261205025417?project=alloy-hack-so101)

| Simulated time | What happened |
| --- | --- |
| 0 to 3.00 s | The simulated student closed its gripper. The red block rose by at most 0.14 mm. VoLo classified the step as `missed_grasp` and the proxy authorized one handoff. |
| 3.00 to 10.20 s | The teacher homed, grasped and lifted the red block. Its maximum rise was 57.13 mm. It was still 56.8 mm above the handoff height at the end of teacher control. |
| 10.20 to 14.08 s | The student resumed and placed the block. Its center finished about 20 mm from the center of the white bowl target, inside the judge's 45 mm acceptance radius. |

The proxy routed 172 student actions and 180 teacher actions. The recorder captured 352 pairs of overhead and wrist images plus joint state and applied commands at 25 Hz. The three trials took about 11 minutes 41 seconds of combined cloud runtime. The supervised trial took 2 minutes 55 seconds.

The direct and passthrough trials used the same scripted rescue for comparison. Within this cloud run, both proxy trials reproduced the direct trial’s unrounded joint commands, positions and target-object positions to an absolute tolerance of `1e-6`. These are routing and trajectory checks. A teacher-off evaluation of learned checkpoints is a separate experiment. [Run measurements](evidence/seed0-cloud.json)

Alloy keeps the first-attempt failure and the successful final outcome together. The episode metadata records `outcome=failure`, `first_failure=missed_grasp`, `rescued_steps=1` and `goal_ok=true`. The teacher-only dataset contains 180 observation/action pairs. It starts with the observation at 3.00 s and ends with the action applied by 10.20 s. The segment manifest identifies it as machine-verified simulation data and preserves the source MCAP SHA-256. The LeRobot v3 dataset uses inline RGB images and six absolute joint targets in radians. [Export instructions](../training/README.md)

The original recording exposes its channel counts in hosted SQL. A companion review MCAP declares the fields for each selected action and for the verdict. Its source hash points back to the recording. In Alloy’s SQL Workbench, the following query returns the simulated outcome. [Inspect the indexed teacher actions](https://aus.usealloy.ai/storage/data?modal=inspect&files=sdk-uploads%252Fso101%252Freviews%252Fso101-aryan-proxy-20261205025417%252Fso101-aryan-proxy-20261205025417-supervised%252Freview.mcap&size=21566)

Hosted SQL returned all 180 teacher commands and both timestamps per command. Every command matched the exported float32 action, and the nanosecond timestamps matched exactly. The supervised MCAP retrieved from Alloy matched the cloud original byte for byte. [Alloy verification results](evidence/seed0-alloy.json)

```sql
SELECT data['first_failure'] AS first_failure,
       data['goal_ok'] AS final_goal,
       data['teacher_ticks'] AS teacher_actions,
       data['block_lift_m'] AS lift_m
FROM alloy.mesh.messages
WHERE file_id = '5fa942386d883d16'
  AND topic = '/so101/review/outcome'
```

The run ID is `so101-aryan-proxy-20261205025417`. [Team integration revision](https://github.com/adityasolanki24/so101-failure-recovery/tree/8a54032441a44c946daf40cdab5758325b1aaae4) · [VoLo fork revision](https://github.com/AryanRai/VoLoAgent/tree/a082e528c188a92119a5b1fefcc9a21170232844) · [SO-101 simulator revision](https://github.com/AryanRai/physical-ai-hackathon/tree/51000db6100f6f4e3770ebc567a2f4ab3d760a97)
