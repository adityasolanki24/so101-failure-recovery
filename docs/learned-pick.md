# Can a taught VLA pick the block on its own?

The original student is GR00T N1.7, served in Singapore by LeRobot 0.7.0 under the deployment name `groot`. Its SO-101 weights are pinned to `hqfang/groot-so100_101` revision `f5e17af8948a647e4c23186a27927bf73d6d784e`. The client maps the overhead and wrist cameras to the two deployed views, converts five arm joints to degrees and the native gripper range to 0–100%, and applies the returned chunks through Aryan’s VoLo proxy. [Source checkpoint](https://huggingface.co/hqfang/groot-so100_101/tree/f5e17af8948a647e4c23186a27927bf73d6d784e)

## Teacher-off results

| Checkpoint | First-attempt development picks | Held-out picks | Best development lift |
| --- | ---: | ---: | ---: |
| Original GR00T, calibrated | 0/7 | 0/3 | 0 mm |
| V1, six ASPIRE demonstrations | 0/7 | Unopened | 14.8 mm |
| V2, twelve ASPIRE demonstrations | 0/7 | Unopened | 5.8 mm |

These are the primary trials. Each checkpoint received the same 40-action execution horizon, and every movement came from the student. The held-out candidate trial follows model selection.

## Calibrating the original VLA

The student receives “pick up the red block” and eight simulated seconds per frozen layout, with recovery disabled. The independent MuJoCo judge requires at least 30 mm of lift and positive contact from both jaws for 0.4 continuous seconds. [Frozen layouts and gate](../src/so101_recovery/volo/pick_gate.json)

The initial calibration run scored 0/7 development and 0/3 held out. Actuator limits clipped commands on 903 of 2,400 ticks. We identified a mismatch between the simulator’s modern LeRobot joint frame and the checkpoint’s MolmoAct2 SO-101 frame. In checkpoint degrees, shoulder lift is 90° minus the modern angle, and elbow flex is 90° plus the modern angle. The inverse conversion applies to outgoing targets. The official reference simulator and the team simulator produced identical gripper poses at all three checked joint configurations. The calibrated profile and its hash now travel with every baseline trial, training dataset and candidate evaluation. The initial trials are retained as calibration evidence. [LeRobot joint-frame specification](https://huggingface.co/docs/lerobot/main/en/molmoact2#joint-frame-transform-so-100101-zero-shot) · [Initial replay](evidence/groot-base-pick.mp4) · [Initial Alloy and GCS evidence](evidence/groot-base-pick.json)

The calibrated baseline used an isolated A100 replica of the occupied team service. LeRobot independently reported the identical deployment artifact hash on the two hosts. Across 56 model queries and 2,191 commands, it scored **0/7 on development and 0/3 held out**. Eight trials timed out and two reopened early. Maximum lift was zero on every layout. Clipping fell to 101 commands, all on development layout 3. These are the original-student results used for the paired experiment. [Calibrated baseline replay](evidence/groot-base-native-pick.mp4) · [Calibrated trial evidence](evidence/groot-base-native-pick.json)

## Teaching and evaluation protocol

For development failures, reset to the baseline’s initial simulator state and match its state hash. Give the coding agent the failed trace and images. Run its generated skill through the pinned ASPIRE executor with the SO-101 camera and robot tools. The independent gate reviews each trajectory. Save successful first-attempt demonstrations with the source run, applied actions, timestamps and lossless RGB frames. Exclude rejected attempts and layouts 7–9 from training.

Candidate v1 uses accepted demonstrations from layouts 0, 1, 2, 3, 4 and 6 where the calibrated base failed. Development layout 5 is reserved for checking transfer and subsequent teaching. Preserve the checkpoint’s native state/action representation, saved vision processors and 40-step action horizon. Freeze the vision and language backbone and the diffusion model, then fit the trainable action-head projections. The planned first training run uses 300 AdamW updates with batch size four, peak learning rate 0.0003, a 5% warmup, a cosine schedule and seed 4100. Each candidate starts from a named checkpoint.

Use the seven development results to select a checkpoint. Primary selection is the number of successful independent picks. If needed, use sustained bilateral hold duration to compare failures. Freeze model selection before testing the candidate on the three held-out layouts. Keep the base and candidate on the same simulator, positions, cameras, control rate, action limits and judge. The serving interface does not expose the model’s diffusion random seed. Report the counts and retained videos for the actual trials.

ASPIRE passed the gate on all seven corrected development misses. V1 uses 1,030 synchronized actions from six complete demonstrations. Layout 5 adds 172 independently verified actions and stays outside v1 training. The upstream ASPIRE executor ran Codex-generated programs using an RGB-D localizer and an inverse-kinematics robot tool. The student sees RGB and joint positions. All seven teacher trajectories reproduce their recorded physics on replay, and hosted Alloy SQL returns the 1,202 timestamped action rows. [Example teacher episode in Alloy](https://aus.usealloy.ai/storage/data?modal=inspect&files=sdk-uploads%252Fso101%252Freviews%252Fso101-teach-20261205%252Fnative%252Flayout-0%252Freview.mcap&size=42953311) · [Private teaching archive](https://console.cloud.google.com/storage/browser/alloy-hack-so101-data/runs/so101-teach-20261205/native/teaching)

The Singapore A100 completed the 300-update run. The optimization loop took 89 seconds; model loading, checkpoint writing and weight verification brought the measured training command to 179.5 seconds. A numerical comparison found changed weights in the sampled state encoder, action encoder and action decoder. The sampled vision and language tensors matched the base weights exactly. [Training receipt and sampled weights](evidence/groot-v1-training.json)

V1 scored **0/7** with the teacher off on development. On layout 1 the block rose 12.4 mm during bilateral contact and 14.8 mm at its highest point. The gripper reopened before reaching the 30 mm criterion. The original VLA reached zero lift on this layout. V1 moved the block on layouts 0, 1 and 2. [Nine-second comparison of base, teacher and V1](evidence/groot-v1-layout-1.mp4) · [V1 development results and contact traces](evidence/groot-v1-development.json)

V2 adds six verified ASPIRE demonstrations starting from recorded pre-contact states along the original student's failed trajectories. Its 12 episodes contain 1,993 synchronized applied actions. Development layout 5 and all held-out layouts remain outside training. V2 started from the same original checkpoint and fitted the action projections and diffusion transformer for 1,800 updates, batch size four, peak learning rate 0.0001. Its 1.419 billion trainable parameters included the diffusion output projection. The full command took 13 minutes 35 seconds. The primary evaluation uses the same 40-command execution horizon as the original student. [V2 training receipt](evidence/groot-v2-training.json)
