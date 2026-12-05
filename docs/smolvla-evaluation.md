# Evaluate or reproduce a SmolVLA pick

Each episode starts the SO-101 at home with a fixed scene, resets the model session and asks it to pick the red block. The policy gets two 640 × 480 RGB views and six joint positions. The passthrough proxy applies a native 50-action chunk at 30 Hz and then requests fresh observations. MuJoCo checks both force-bearing jaw contacts every 5 ms. A pick passes after the red block stays at least 30 mm above its starting height in bilateral contact for 0.4 seconds. First reopening after closure or reaching eight simulated seconds ends the attempt.

Use a recursive clone, the simulator dependencies and an activated Python 3.12 environment as described in the [simulator setup](reproduction.md#reproduce-the-first-miss). The evaluator requires a live, compatible SmolVLA service reachable through the configured model client. Obtain the exact served artifact SHA-256 for each model. Set the route to the matching deployment before each `run` or `reproduce` command.

On the machine with the served checkpoint files, generate its camera, calibration and normalization receipt. Provide that receipt to the simulation process through `VOLO_SMOLVLA_CONTRACT`. Use the checkpoint directory that produced the pinned deployment. Set `VOLO_VLA_ENDPOINT` to the reachable inference endpoint and `VOLO_VLA_DEPLOYMENT` to its deployment name. Repeat when switching policies. [Receipt generator](../training/smolvla_contract.py) · [Policy client](../src/so101_recovery/volo/smolvla_client.py)

```sh
python training/smolvla_contract.py "$SERVED_CHECKPOINT" "$SERVED_ARTIFACT_PIN" > smolvla-contract.json
export VOLO_SMOLVLA_CONTRACT="$PWD/smolvla-contract.json"
```

## Development

The calibrated pretrained base scored **0/7** on the original development layouts. The red block stayed at table height in every trial. Five attempts ended when the gripper reopened and two timed out. The CPU model supplied 19 chunks of 50 actions. The simulator executed 739 control ticks with the teacher disabled. [Per-layout results and recording hashes](evidence/smolvla-base112-dev.json)

The 500-, 1,500- and 3,000-update checkpoints each scored 0/7 on development. The registered tie-break selected 500 updates before the first blind query. Across all 32 finalized blind recordings, the original scored **0/32** and the selected policy **1/32**. On layout 30007 it made three native predictions, executed 150 commands and reached **57.18 mm** of lift with a **0.4 s** hold. Worker logs show that this slot had received a prediction before it was interrupted and restarted. Layout 30009 was also interrupted and restarted, and its completed attempt missed. On the **30 uninterrupted first attempts, the original and trained models each scored 0/30**. The first-attempt outcomes for the two interrupted slots are unknown. After the VM restarted, the remaining 23 tuned trials ran on another physical GPU of the same A100 model. [Matched outcomes](evidence/smolvla-blind32-comparison.json) · [Interruption record](evidence/smolvla-blind-interruptions.json) · [GPU identities](evidence/smolvla-accelerator-restart.json) · [Recorded pick](evidence/smolvla-blind30007-pick.mp4) · [Hosted outcome](evidence/smolvla-selected500-blind30007-alloy.json)

The following shell examples use `BASE_PIN` and `TUNED_PIN` for the respective `sha256:…` artifact identities. The base uses the pretrained network weights and the same dataset-derived state/action normalization as the tuned network. This pair measures the effect of updating the weights with that calibration fixed. `development` runs the seven original development layouts. `original_ten` also includes the three previously opened benchmark layouts. Geometry, scorer, control rate and policy input sizes match the GR00T experiment. SmolVLA's native action horizon and camera/joint/normalization contract are recorded separately.

```sh
python teacher/eval_alternative.py run --cohort development --artifact "$BASE_PIN" --out outputs/smol-base-dev
python teacher/eval_alternative.py run --cohort development --artifact "$TUNED_PIN" --out outputs/smol-tuned-dev
python teacher/eval_alternative.py audit outputs/smol-base-dev --out outputs/smol-base-dev-receipt.json
python teacher/eval_alternative.py compare outputs/smol-base-dev outputs/smol-tuned-dev --out outputs/smol-dev-comparison.json
```

## Spatially conditioned SmolVLA

The policy receives both RGB images, six joints, and the red target’s centroid and area measured from the overhead RGB image. All six motor commands come from the native policy. With the same 112 training episodes, the calibrated original and 500-update checkpoint each scored **0/7** on development. The 1,500-update checkpoint scored **1/7**. In layout 3 it raised the cube **47.96 mm** and held it for **0.4 s** on its first attempt, with the teacher off. Both models started from matching physics states and camera images. [500-update comparison](evidence/smolvla-spatial-500-paired.json) · [1,500-update comparison](evidence/smolvla-spatial-1500-paired.json) · [Alloy verdict](evidence/smolvla-spatial-1500-d3-alloy.json) · [Training archives](evidence/smolvla-spatial-training-archive.json) · [Recorded pick](evidence/smolvla-spatial-development-pick.mp4)

We selected the 1,500-update checkpoint after seeing its development pick and registered a fresh repeat of all seven starts. The original finished **0/7**. The tuned evaluator disconnected on the first layout before saving a scored episode, so this repeat has **zero completed pairs**. [Repeat protocol](../training/smolvla_spatial_repeat.json) · [Original recordings audit](evidence/smolvla-spatial-fresh-base.json) · [Paired completion record](evidence/smolvla-spatial-fresh-repeat.json)

## Freeze and grade the independent cohort

The separate prefix-10 development experiment uses the calibrated base and the 500-update candidate. Both CUDA policies return 50 commands, and the simulator applies ten before updating both camera views and all six joint readings. Run `teacher/eval_alternative.py run --cohort smolvla_prefix10_development --selection docs/evidence/smolvla-prefix10-selection.json --artifact "$PIN" --out "$OUTPUT"` once per served artifact. The native full-50 selection below uses its original CPU development trials. [Frozen prefix-10 protocol](evidence/smolvla-prefix10-selection.json) · [SmolVLA execution-length ablation, Table 13](https://arxiv.org/html/2506.01844v1#S4.T13)

Both prefix-10 policies scored **0/7** on the same A100-SXM4-40GB. The base raised the red block by at most 5.02 mm. The 500-update candidate reached 0.00 mm. All 14 initial states, complete returned chunks, executed prefixes and physics traces passed the audit. Mean episode wall time was 11.15 seconds for the base and 15.99 seconds for the candidate. The positive-result condition for opening 16 additional reserved transfer layouts was unmet. [Matched recording evidence](evidence/smolvla-prefix10-paired.json) · [Sealed transfer registration](../teacher/prefix10_transfer_split.json)

The seed registration reserves 32 fresh layouts on the same stratified 4 × 8 grid. The evaluator checks for collisions with the ten original scene seeds, all 96 registered auxiliary training seeds and the previous 32 blind seeds. Run the 500-, 1500- and 3000-update candidates on CPU development once each. The freeze command audits all 28 MCAPs across base and candidates, selects the highest qualifying-pick count and resolves ties in favor of fewer optimizer updates. Both blind arms use the matched CUDA backend. Preserve the selection and use the selected tuned pin before requesting any blind prediction. [Seed assignments](../teacher/alternative_split.json) · [Registered model selection rule](../training/smolvla_experiment.json)

```sh
python teacher/eval_alternative.py freeze --base-run outputs/smol-base-dev --updates-500 outputs/smol-500-dev --updates-1500 outputs/smol-1500-dev --updates-3000 outputs/smol-3000-dev --out outputs/smol-pair-selection.json
python teacher/eval_alternative.py run --cohort alternative_blind32 --selection outputs/smol-pair-selection.json --artifact "$BASE_PIN" --out outputs/smol-base-blind
python teacher/eval_alternative.py run --cohort alternative_blind32 --selection outputs/smol-pair-selection.json --artifact "$TUNED_PIN" --out outputs/smol-tuned-blind
python teacher/eval_alternative.py compare outputs/smol-base-blind outputs/smol-tuned-blind --out outputs/smol-blind-comparison.json
```

## Reproduce a recorded run

Point the client at the original checkpoint and supply the reference folder or its `run.json`. Use a fresh output directory. The command reconstructs the cohort from the recorded seeds and validates the artifact, complete model contract, simulator, physics gate and generated layouts before executing. With the original episode folders alongside the manifest, it also re-audits both recordings and verifies that the complete initial physics state and decoded RGB from both cameras match for each available episode. The resulting `reproduction.json` lists which sources were checked. An inference server that samples actions can produce a different trajectory after receiving the same inputs.

```sh
python teacher/eval_alternative.py reproduce --from-run outputs/smol-tuned-dev/run.json --out outputs/smol-tuned-dev-repeat
```

Each layout folder contains the lossless RGB supplied on each query, complete returned chunks, requested and applied actions, 5 ms physics samples and final verdict in `episode.mcap`, plus the final MuJoCo state and artifact hashes. The offline `compare` command verifies this evidence and checks matched initial states before reporting gains and losses. For the GR00T 40-step protocol, use the [original evaluator](../src/so101_recovery/volo/teacher_off_eval.py).
