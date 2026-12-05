# Cloud post-training

The student is the VLA checkpoint that VoLo calls. This repo currently provides episode evidence, review decisions and an evaluation interface. The cloud fine-tuning entry point and its owner are still to be supplied.

1. Select approved episode references with `python -m so101_recovery.volo approved` in the environment connected to Alloy. Use the same store for upload and review.
2. Within each approved episode, select successful teacher-controlled ranges. The MCAP contains policy labels, step summaries, timestamps, joint state and camera frames. Align observed images and joint state with the teacher action actually executed. Preserve episode ID, run ID, source, units and time range. Verify camera coverage and action units against the checkpoint's dataset schema.
3. Mix verified corrections with earlier successful demonstrations, fine-tune on the cloud GPU and save a versioned checkpoint. The included seed-42 offset pick contains only a failure and is marked ineligible.
4. Compare the original and fine-tuned checkpoints on the same held-out layouts with rescue disabled. Report first-attempt success counts, total trials and elapsed time. Point inference at the selected checkpoint after the evaluation.

[Episode format and review](../docs/volo-howto.md) · [Antioch evaluation](../docs/antioch-howto.md)
