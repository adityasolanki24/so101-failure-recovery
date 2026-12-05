# Can a taught VLA pick the block on its own?

The original student is GR00T N1.7, served in Singapore by LeRobot 0.7.0 under the deployment name `groot`. Its SO-101 weights are pinned to `hqfang/groot-so100_101` revision `f5e17af8948a647e4c23186a27927bf73d6d784e`. The client maps the overhead and wrist cameras to the two deployed views, converts five arm joints to degrees and the native gripper range to 0–100%, and applies the returned chunks through Aryan’s VoLo proxy. [Source checkpoint](https://huggingface.co/hqfang/groot-so100_101/tree/f5e17af8948a647e4c23186a27927bf73d6d784e)

## Baseline

The student received “pick up the red block” and eight simulated seconds per frozen layout, with every recovery route disabled. The independent MuJoCo judge required a lift of at least 30 mm and positive contact from both jaws for 0.4 continuous seconds. Success was 0/7 on development layouts and 0/3 on held-out layouts. Across the ten trials no red block rose above its initial height. Joint limits clipped one or more returned targets on 903 of 2,400 ticks. [Replay of layout 0](evidence/groot-base-pick.mp4) · [Alloy and GCS evidence](evidence/groot-base-pick.json) · [Frozen layouts and gate](../src/so101_recovery/volo/pick_gate.json)

## Teaching and evaluation protocol

For development failures, reset to the baseline’s initial simulator state and match its state hash. Give the coding agent the failed trace and images. Run its generated skill through the pinned ASPIRE executor with the SO-101 camera and robot tools. The independent gate reviews each trajectory. Save successful first-attempt demonstrations with the source run, applied actions, timestamps and lossless RGB frames. Exclude rejected attempts and layouts 7–9 from training.

Candidate v1 uses accepted demonstrations from development layouts 0, 1, 2, 3, 4 and 6. Preserve the checkpoint’s native state/action representation, saved vision processors and 40-step action horizon. Freeze the vision and language backbone and the diffusion model, then fit the trainable action-head projections. The planned first training run uses 300 AdamW updates with batch size four, peak learning rate 0.0003, a 5% warmup, a cosine schedule and seed 4100. Each candidate starts from a named checkpoint.

Use the seven development results to select a checkpoint. Primary selection is the number of successful independent picks. If needed, use sustained bilateral hold duration to compare failures. Freeze model selection before testing the candidate on the three held-out layouts. Keep the base and candidate on the same simulator, positions, cameras, control rate, action limits and judge. The serving interface does not expose the model’s diffusion random seed. Report the counts and retained videos for the actual trials.
