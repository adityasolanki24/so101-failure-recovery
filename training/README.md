# Cloud post-training

The student is the VLA checkpoint that VoLo calls. This repo currently provides episode evidence, review decisions and an evaluation interface. The cloud fine-tuning entry point and its owner are still to be supplied.

For the seeded simulated pick, [export_proxy_rescue.py](../examples/export_proxy_rescue.py) creates a teacher-only NumPy dataset and a machine-verified simulation manifest. It checks the proxy handoff, contiguous teacher ticks, final lift, bowl placement and synchronized cameras. The [integrated pick command](../README.md#which-volo-is-running) reproduces the source episode.

To write the selected segment as a local LeRobot v3 episode, run the following in a dataset environment with `lerobot==0.4.4` installed. This image-backed export reopens the saved episode and compares all decoded camera pixels, joint states and commands against the input. The six channels use simulator radians, including the gripper. Map them to the target checkpoint's units and normalization when combining datasets. The source recording hash and teacher interval travel with the dataset in `meta/source_segment.json`.

```sh
python examples/lerobot_proxy_rescue.py outputs/proxy-pick/my-first-proxy-pick/teacher-segment outputs/proxy-pick/my-first-proxy-pick/lerobot
```

The segment export also writes `review.mcap` for Alloy. Its `/so101/review/outcome` topic links the source recording hash to the verified subgoal and time range. Its `/so101/review/teacher_action` topic holds one row per selected command with the preceding joint observation and both timestamps. The original MCAP retains the two camera views. [Cloud example and recording](../docs/cloud-pick.md)

1. Select approved episode references with `python -m so101_recovery.volo approved` in the environment connected to Alloy. Use the same store for upload and review.
2. Within each approved episode, select successful teacher-controlled ranges. The MCAP contains policy labels, step summaries, timestamps, joint state and camera frames. Align observed images and joint state with the teacher action actually executed. Preserve episode ID, run ID, source, units and time range. Verify camera coverage and action units against the checkpoint's dataset schema.
3. Mix verified corrections with earlier successful demonstrations, fine-tune on the cloud GPU and save a versioned checkpoint. The included seed-42 offset pick contains only a failure and is marked ineligible.
4. Compare the original and fine-tuned checkpoints on the same held-out layouts with rescue disabled. Report first-attempt success counts, total trials and elapsed time. Point inference at the selected checkpoint after the evaluation.

[Episode format and review](../docs/volo-howto.md) · [Antioch evaluation](../docs/antioch-howto.md)
