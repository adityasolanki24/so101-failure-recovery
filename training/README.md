# Cloud post-training

For the native decoder experiments, start with the [model derivation](../docs/native-vla-math.md) and [two-round learning study](../docs/native-decoder-learning.md). The same [teacher-off evaluator](../teacher/eval_native_decoder.py) runs the frozen checkpoints from home. The [paired audit](compare_native_decoders.py) verifies action traces and initial cameras.

| Native decoder experiment | Training entry point | Evaluation plan |
| --- | --- | --- |
| Native pick retention while learning placement | [Matched training](native_retention/train.py) · [Shared native weights](native_retention/student.py) | [Protocol](native_retention/protocol.json) · [Physical replay and metrics](native_retention/audit.py) |
| Post-push visual placement and failure-selected teaching | [Controller](placement_feedback/controller.py) · [Teacher and distillation](placement_feedback/train.py) | [Paired protocol](placement_feedback/protocol.json) · [Outcomes](../docs/placement-feedback.md) |
| GR00T motor retraining, longer tasks and the Sawyer transfer | [Native fit](transfer_native_fit.py) · [All 50 Meta-World tasks](transfer_full_metaworld.py) | [Protocol](transfer_benchmark_protocol.json) · [Results and reproduction](../docs/transfer-benchmark.md) |
| GR00T with a learned Cartesian recovery head | [Waypoint fitting](landmark_policy.py) · [Sequential updates](landmark_sequential.py) | [Methods and results](../docs/landmark-learning.md) · [Live deployment](landmark_deploy.py) |
| Continual pick, place and push | [Three-task worker](continual_rounds.py) · [Native student update](continual_student.py) | [Live tracker and protocol](../docs/continual-run-tracker.md) · [Saved-state recovery test](continual_recoveries.py) |
| Final projection and original four-step flow | [One-step ridge update](native_decoder_fit.py) · [Four-step fit](native_multistep_decoder.py) | [One-step protocol](native_decoder_protocol.json) · [Four-step protocol](native_four_step_protocol.json) |
| Both native motor layers | [Native decoder training](native_decoder_mlp.py) | [Discovery](native_mlp_protocol.json) · [Independent frozen confirmation](native_mlp_confirmation.json) |
| Camera attention and replanning | [Native attention updates](native_attention_decoder.py) · [Grounded native weights](native_grounded_decoder.py) · [Receding horizon](native_feedback_decoder.py) | [Exact-state takeovers](../teacher/native_decoder_takeovers.py) |
| More misses and physical selection | [Larger acquisition cohort](scale_native_corrections.py) · [Simulated selection and joint substitutions](native_physical_fit.py) | Two 64-layout cohorts and 16 retention layouts |
| Early camera connection and native motor decoder | [Visual conditioning](native_visual_conditioning.py) · [Workcell fitting](native_workcell_decoder.py) | [Eight-miss curriculum](native_few_shot_protocol.json) |
| Position in the stock visual and action layers | [Protected channels](native_residual_study.py) · [Mass-normalized attention](native_mass_attention.py) | [Native-weight study](native_residual_protocol.json) · [Mass-normalized study](native_mass_protocol.json) · [Independent confirmation](native_mass_confirmation.json) |
| Joint visual and motor learning from the same native misses | [Native key, value and motor-layer calibration](native_joint_calibration.py) | [Validation criterion and held-out cohorts](native_joint_calibration_protocol.json) |
| Revisiting misses and matching fresh labels | [Revisit and retention](revisit_native_misses.py) · [Uniform new-data training](native_random_lessons.py) | [Uniform-control protocol](native_uniform_control.json) |

## Earlier experiments

| Experiment | Frozen training or evaluation plan | Results |
| --- | --- | --- |
| Retrain native GR00T on matched target shifts and learner-state corrections | [Two-round protocol](native_pairs_pilot.json) · [Trainer](train_native_pairs.py) | [Physical results and retention](../docs/evidence/native-pairs-pilot.json) |
| Retrain a structured visual head using verified misses | [Contextual readout](vlm_spatial_readout.py) · [Patch refiner and replay control](vlm_patch_refinement.py) | [Study and training commands](../docs/native-pair-experiment.md) · [Paired results](../docs/evidence/vlm-readout-study.json) |
| Teach green and blue, then improve perception from misses | [Word grounding](grounded_pick_protocol.json) · [Detector fitting](grounded_pick_calibration_protocol.json) · [Independent replication](grounded_pick_replication_protocol.json) | [Study, released weights and commands](../docs/continual-learning.md) |
| Continue native GR00T V5 on three verified regrasp episodes | [V6 update](groot_onpolicy_experiment.json) · [Short-horizon control](groot_v6_reobserve_protocol.json) | [Training receipt](../docs/evidence/groot-v6-training.json) · [Nine teacher-off trials](../docs/evidence/groot-v6-regrasp-evaluation.json) |
| Match V3 training with state-relative arm commands | [Fixed data, optimizer and evaluation cohorts](groot_relative_v3_protocol.json) | [Training and decoder probe](../docs/evidence/groot-relative-v3-training.json) · [42 matched trials](../docs/evidence/groot-relative-v3-evaluation.json) |

The V6 run used the native trainer with the V5 checkpoint, three-episode recovery dataset and a fresh output directory.

```sh
python training/finetune_groot.py candidate-v5/checkpoints/last/pretrained_model \
  v5-onpolicy/lerobot-dataset candidate-v6 --parent-run candidate-v5 \
  --steps 800 --batch-size 4 --learning-rate 0.000025 --tune-diffusion
```

The student is the GR00T VLA checkpoint that VoLo calls. For this experiment, a cloud A100 fine-tunes its action projections using only simulator-verified teacher demonstrations from failed development starts. Evaluation reloads the saved candidate and gives it the same camera, joint and language inputs as the base checkpoint. [Experiment protocol and results](../docs/learned-pick.md)

## GR00T first-attempt training

Run the exporter in the dataset environment with LeRobot 0.4.4 and the team package installed. Each accepted teacher episode supplies two lossless RGB views, the pre-command joint state and the actual applied command at 30 Hz. The exporter verifies frame hashes, the frozen gate, the corrected base's failed recording and its initial state before writing a local LeRobot v3 dataset.

```sh
python training/export_pick_demos.py outputs/aspire-teaching-native/accepted outputs/teacher-off/groot-base-native dataset-calibrated-v1 --layouts 0 1 2 3 4 6
```

Copy the entire resulting dataset to the trainer. From the LeRobot 0.7.0 GPU environment, run the commands below. The preparation script verifies the original SO-101 weights and reconstructs the two-camera configuration used for inference. The fine-tuning entry point checks the dataset's checkpoint and calibration provenance, invokes LeRobot training, and returns the path to the final checkpoint. Serve this checkpoint in a separate deployment for evaluation.

```sh
python training/prepare_groot_base.py models
python training/finetune_groot.py models/groot-so101-2cam dataset-calibrated-v1 candidate-v1 --steps 300 --batch-size 4
```

For the second experiment, add the verified pre-contact corrections, train the action diffusion transformer as well as the projections, and use the full 40-action policy horizon. The 12 episodes comprise 1,993 frames. [Pre-contact collection and export](../teacher/extra_precontact.md)

```sh
python training/finetune_groot.py models/groot-so101-2cam dataset-calibrated-v2 candidate-v2 --steps 1800 --batch-size 4 --learning-rate 0.0001 --tune-diffusion
```

GR00T’s training sampler needs 40 consecutive actions starting at each observation. The last 39 frames of an episode can supply action targets but the sampler skips them as starting observations. For a dataset that covers the final lift, `teacher/record_hold_tail.py` replays the verified pick and records 40 further observations while the robot maintains its final applied joint targets. Each new frame has fresh RGB images and a measured joint state. The recorder checks both jaw forces and block height on every 5 ms physics step. Pass these continuations to the mixed dataset exporter with `--hold-tails`. The original pick verdict and time remain linked to the recording.

## Train with state-relative arm targets

The [NVIDIA SO101 example](https://github.com/NVIDIA/Isaac-GR00T/blob/main/examples/SO100/README.md) uses future arm targets relative to the current state and absolute gripper targets. In this experiment the starting model is a previously trained, two-camera `hqfang/groot-so100_101` derivative. Its weights learned the earlier absolute representation and need a training run with the new labels. The NVIDIA example initializes from the upstream GR00T model.

Run in the same LeRobot 0.7.0 environment as the ordinary training wrapper. Set the three paths to the parent **run**, verified LeRobot dataset and a **new** directory. Preparation copies the weights, fits 40 separate arm min/max rows over complete within-episode windows, and verifies every training target through the serialized training and inference processors. For each of the five arm joints the label at offset `k` is `action[t+k] - observation.state[t]`. The gripper retains the original percentage scale and uses one training min/max pair.

```sh
PARENT=candidate-v2
DATA=dataset-calibrated-v3
START=relative-warm-start
python training/prepare_relative_groot.py "$PARENT" "$DATA" "$START"
python training/finetune_groot.py "$START" "$DATA" relative-candidate \
  --parent-run "$PARENT" --relative-warm-start --steps 2400 --batch-size 4 \
  --learning-rate 0.00005 --tune-diffusion
```

For a single-layout fit, pass the same `--train-layout N` to both commands. Training checks the parent receipts, weights, processor files and ordered numeric samples used to fit the statistics. The existing camera inputs and calibrated wire units carry over. The server decodes the entire chunk with its prediction-time observation. Serve the resulting `relative-candidate/checkpoints/last/pretrained_model` with [the chunk server configuration](../cloud/groot-candidate.yaml).

To check a real sampled chunk on a development demonstration, the command below loads the exact chunk server worker and movie-frame inputs on CPU. It compares its canonical output with an independent decode of the same sampled values. The [verification receipt](relative_processor_verification.json) records data and weight hashes and numerical errors for the V2-to-relative conversion on V3 demonstrations.

```sh
CUDA_VISIBLE_DEVICES='' python training/verify_relative_serving.py "$START" "$DATA" cloud/groot-candidate.yaml --index 50
```

## Earlier scripted recovery example

For the seeded simulated pick, [export_proxy_rescue.py](../examples/export_proxy_rescue.py) creates a teacher-only NumPy dataset and a machine-verified simulation manifest. It checks the proxy handoff, contiguous teacher ticks, final lift, bowl placement and synchronized cameras. The [integrated pick command](../docs/reproduction.md#which-volo-is-running) reproduces the source episode.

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

## Standalone recovery-program demonstrations

The independent [ASPIRE-inspired demo](../aspire_demo/README.md#lerobot-demonstrations-for-future-vla-fine-tuning) now writes verified recoveries in LeRobot v3 format automatically. Its contract is **20 Hz, absolute actuator targets in simulator radians for all six channels**, with `observation.images.top` and `observation.images.wrist`. It keeps successful LLM recoveries, new-state validation replays and manual tests in separate datasets and records source hashes in `meta/recovery_sources.json`.

These recovery-state demonstrations use a different contract from the calibrated 30 Hz first-attempt GR00T data above. They are not accepted by `export_pick_demos.py` or automatically compatible with its checkpoint calibration. Map units, gripper calibration, camera keys, action semantics and timing for the intended VLA before combining or training. No fine-tuning was performed as part of the standalone export.
