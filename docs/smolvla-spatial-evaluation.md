# Validate the optional nine-value SmolVLA observation

The proposed spatial input appends three values to SmolVLA's six observed joints. An offline replay checked the transform at 54 actual development query times, using overhead RGB and encoders saved by the original six-input evaluators. The independent component and centroid calculations agreed exactly in float32 on every query. This receipt measures feature extraction. Learned pick performance requires a separate trial with a checkpoint fitted for nine inputs. [Replay receipt](evidence/smolvla-spatial-input-validation.json)

The extractor uses the full 640 × 480 overhead RGB before model resizing. It finds the largest 8-connected component whose red channel exceeds 75 and exceeds 1.8 times each other channel. Its output order is normalized horizontal centroid, normalized vertical centroid and component area divided by 350 pixels, capped at one. A component with fewer than 50 pixels has zero centroid values. An empty mask yields three zeros. Each query starts with its current image. [Exact transform](../src/so101_recovery/volo/spatial_target.py) · [Calibration and state ordering](../src/so101_recovery/volo/spatial_observation.py)

From the simulation environment, the following command verifies the source manifests and MCAPs, records their checkpoint identities, and pairs each overhead image with its six encoders. It compares the extracted features with an independently implemented integer threshold and SciPy component labeling.

```sh
python teacher/verify_spatial_inputs.py outputs/teacher-off/smolvla-base112-dev outputs/teacher-off/groot-native-v3 --out outputs/spatial-input-replay.json
python -m pytest -q tests/test_spatial_observation.py
```

## Serving and evaluation design

1. Declare the spatial checkpoint separately. Its model state, wire feature names and preprocessor must accept nine float32 values. The action decoder must accept six native calibrated joint targets. Bind the transform version and source SHA-256, camera, ordered state and action names, and the fitted nine-state and six-action mean/std tensors to its artifact receipt.
2. On each observation, calibrate the six MuJoCo joints, append the three values from that observation's overhead RGB and submit the resulting vector alongside the same overhead and wrist images. Record the nine transmitted values and overhead image digest at the model query tick. Recompute the nine values from recorded joints and decoded pixels during the audit.
3. Compare base and tuned spatial checkpoints under the same transform, input normalization, two cameras, runtime device, native 50-action execution, 30 Hz control and existing physical gate. Any comparison with the six-state model must identify the changed representation. The 32 reserved native SmolVLA layouts belong to their pre-registered six-state comparison.

Once the separate spatial checkpoint service and its matching `VOLO_SMOLVLA_CONTRACT` are available, grade the seven original development layouts and verify every stored model input offline. The recorded chunk contains the exact nine float32 state values transmitted by the worker and the SHA-256 of the synchronized overhead RGB pixels.

```sh
python teacher/eval_alternative.py run --cohort spatial_development --artifact "$SPATIAL_PIN" --out outputs/spatial-smolvla-dev
python teacher/eval_alternative.py audit outputs/spatial-smolvla-dev --out outputs/spatial-smolvla-dev-receipt.json
```

## Reproduce the cloud training run

Start with the 112 approved episodes and the pinned LeRobot 0.7.0 environment described in the [native SmolVLA training guide](../training/smolvla.md). Install its SmolVLA dependencies, including `num2words`, in the environment used by both the trainer and the policy server. The four dataset and checkpoint arguments below are local directories. The data converter derives its three extra observations from each recorded overhead image and retains the original six motor targets.

```sh
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
export HF_HOME="$PWD/smolvla-cache"
python training/prepare_spatial_dataset.py dataset-calibrated-v4-expanded dataset-spatial112
python training/prepare_smolvla.py dataset-spatial112 base-spatial112 --spatial
export HF_HUB_OFFLINE=1
python training/finetune_smolvla.py base-spatial112 dataset-spatial112 train-spatial112 \
  --device cuda --steps 1500 --batch-size 16 --learning-rate 0.0001 --save-every 500
```

The run uses 19,989 recorded frames, two camera views and a native 50-action output. The planned comparisons use the original spatial checkpoint and the 500- and 1,500-update checkpoints. They use CPU inference for all three development arms. The original checkpoint scored 0/7. [Original spatial checkpoint trials](evidence/smolvla-spatial-base112-dev.json)

The A100 completed all 1,500 optimizer updates in 740 seconds with batch size 16. The team archived the original and both trained checkpoints with their normalization and optimizer state. The model has nine observation channels and predicts six motor targets throughout. [Verified private archive and checkpoint receipts](evidence/smolvla-spatial-training-archive.json)
