# Learning from failed picks

A simulated SO-101 arm learned to pick green and blue blocks while retaining its red-block grasp. On a second set of 32 fresh layouts, retraining its color detector on views from actual misses doubled the number of layouts where it could pick **every requested color, from 14 to 28**. Each instruction starts a separate attempt from the same initial scene. [Per-layout outcomes](evidence/grounded-calibration-fresh32.json)

## Round 1 · Teach the instruction

Three blocks are on the table. A student trained on 96 red-block demonstrations starts with a visual motor decoder that predicts joint trajectories from the target's image position. For an unfamiliar color word it initially attempts red. We tried green and then blue on eight acquisition layouts. All 16 initial attempts missed the requested target. ASPIRE produced seven verified green demonstrations and five blue ones. For each successful demonstration the learner compared three color proposals against the applied joint trajectory and associated the instruction with the lowest-error proposal. The motor decoder stayed fixed. [Protocol](../training/grounded_pick_protocol.json) · [Model checkpoints](evidence/grounded-pick-checkpoints.json)

| Teacher-off policy on the first 32 blind layouts | Red | Green | Blue | All three on the same layout |
| --- | ---: | ---: | ---: | ---: |
| Red parent | 32 | 0 | 0 | 0 |
| After green lessons | 32 | 20 | 0 | 0 |
| After blue lessons | 32 | 20 | 11 | 3 |
| Same final policy, cyclically swapped instructions | 0 | 0 | 0 | 0 |

The blue update preserved every green and red success on these layouts. Cycling the words while keeping the evaluator’s requested target fixed eliminated all 63 successes. Only three layouts passed the stricter three-color test after teaching (paired two-sided exact *p* = 0.25 against the parent). The replay shows the first layout on which the student picked all three colors. [384 attempts](evidence/continual-grounding-fresh32.json) · [Three synchronized replays](evidence/continual-grounding-three-targets.mp4)

## Round 2 · Teach the detector from its own misses

The original threshold sometimes found no blue pixels on a visible block. On a new set of 24 acquisition layouts, the round-one student missed eight green and twelve blue picks in 48 attempts. We collected seven views from each of those 20 failed trajectories. For each view, the simulator temporarily recolored the target red so the existing red detector could supply a training mask. The learner fit a smoothed RGB histogram to the original pixels and those masks. Evaluation used the normal camera image. The language mapping and joint decoder stayed frozen. [Protocol](../training/grounded_pick_calibration_protocol.json) · [Trained RGB head](evidence/grounded-pick-rgb-head.npz)

| Same 32 new layouts before and after training | Before | After | Newly passed | Newly missed |
| --- | ---: | ---: | ---: | ---: |
| Red picks | 32 | 32 | 0 | 0 |
| Green picks | 25 | 32 | 7 | 0 |
| Blue picks | 18 | 28 | 11 | 1 |
| **Layouts passing all three** | **14** | **28** | **15** | **1** |

Individual picks rose from 75/96 to 92/96. The unit for inference is the layout. The paired two-sided exact test on the all-three outcome gives *p* = 0.00052. Four layouts still missed blue. The different baseline counts in rounds one and two come from independent draws of 32 layouts. The experiment covers three color words, one camera configuration and one simulated grasp. It uses privileged rendering when teaching the detector. [192 matched attempts](evidence/grounded-calibration-fresh32.json)

### Independent replication on 64 more layouts

We froze both published checkpoints and the next 64 seeds before running this comparison. On the new layouts, successful red/green/blue picks changed from **63/39/40 to 63/58/62**. The student went from 142/192 to 183/192 individual picks. All three targets succeeded on **24/64 layouts before calibration and 55/64 afterward**. Thirty-three layouts gained the all-three outcome and two lost it (paired two-sided exact *p* = 3.67 × 10⁻⁸). The larger sample includes one red miss in both arms. [Registration](../training/grounded_pick_replication_protocol.json) · [384 rollouts and per-layout outcomes](evidence/grounded-replication-64.json)

![All-three-color outcomes for each layout before and after calibration. The first test gained 15 layouts and lost one. The independent replication gained 33 and lost two.](static/images/continual-layout-outcomes.png)

## Recovery after a native GR00T miss

On the original wider set, native GR00T V3 missed all 32 first attempts. Starting from those actual end states, the visual student trained on 96 demonstrations recovered **30/32** with the teacher off and up to eight additional seconds. We replayed the recorded native commands and fallback commands from home in one continuous scene. Every original and recovery physics sample matched, as did the images at every fallback policy query. These layouts had already been evaluated during the earlier study. [Continuous replay audit](evidence/groot-two-stage-replay.json)

We also fitted a short recovery trajectory from three verified V5 takeovers. The adapted controller passed 3/3 training states (parent 2/3) and one earlier saved takeover (parent 0/1). Across the 32 V3 misses, the adapter gained two and lost four relative to the visual fallback, finishing at 28/32 (paired *p* = 0.6875). The simpler fallback had the higher observed recovery yield. Both figures describe a second attempt. [Protocol](../training/recovery_transfer_protocol.json) · [Paired recovery scores](evidence/recovery-transfer.json) · [Learned adapter](evidence/recovery-transfer-adapter.npz)

## Native GR00T V6

We continued V5 on the three verified, camera-guided regrasp episodes (528 frames). The native trainer updated the action projector and diffusion model for 800 steps at batch size four on an 80 GB A100. The saved weights differ from V5, and the optimizer state records step 800. [Training and checkpoint checksums](evidence/groot-v6-training.json) · [Training protocol](../training/groot_onpolicy_experiment.json)

| Teacher-off starting state and query cadence | V5 | V6 | V6 peak lifts across the three trials |
| --- | ---: | ---: | --- |
| Three training takeovers, execute 40 commands | 0/3 | 0/3 | 2.3, 2.4, 3.6 mm |
| One earlier takeover repeated three times, execute 40 | 0/3 | 0/3 | 0.4, 12.8, 3.3 mm |
| Same earlier takeover, reobserve every eight commands | 0/3 | 0/3 | 5.3, 2.7, 16.4 mm |

On the three training takeovers, each model received the same starting state as the successful teacher. We compared its first sampled 40-command chunk to the teacher’s applied commands. Mean absolute error across five arm joints fell from 8.99° to 5.82° and gripper error from 0.433 to 0.222 radians. Most of the reduction came from the third takeover. This post-hoc measurement uses one model draw per training state. None of the nine V6 rollouts reached the 30 mm lift threshold. [All nine trials and baselines](evidence/groot-v6-regrasp-evaluation.json) · [First-chunk diagnostic](evidence/groot-v6-first-chunk.json) · [Eight-command control protocol](../training/groot_v6_reobserve_protocol.json)

## Native GR00T with state-relative arm commands

We reran V3 training from the same V2 weights and 16 demonstrations (3,050 frames), keeping the batch size, seed, learning rate and 2,400 optimizer updates. The change was the action representation. At each of 40 future offsets, the model predicts the five arm targets relative to the observed joint positions. The gripper target stays absolute. Training-only statistics normalize the labels. A separate serving check on a real 40 × 6 prediction from the trained checkpoint reproduced the independently decoded commands exactly. [Experiment plan](../training/groot_relative_v3_protocol.json) · [Trained checkpoint and decoder check](evidence/groot-relative-v3-training.json)

| Native GR00T from reset | Historical absolute V3 | State-relative V3 |
| --- | ---: | ---: |
| Seven development layouts | 2/7 | 1/7 |
| Original held-out layouts | 0/3 | 0/3 |
| Wider set | 0/32 | 0/32 |

The successful layouts changed. The relative checkpoint picked on layout 3, where the absolute checkpoint had missed. Its lift reached 41.8 mm. It missed both earlier V3 successes on layouts 0 and 1. Each checkpoint contributed one native sampling draw per layout. We verified matching initial state hashes on all 42 layouts. [All matched outcomes](evidence/groot-relative-v3-evaluation.json) · [Physics-verified pick replay](evidence/groot-relative-v3-pick.mp4) · [Replay provenance](evidence/groot-relative-v3-replay.json)

## Reproduce the studies

The [native rollout release](https://github.com/adityasolanki24/so101-failure-recovery/releases/tag/groot-followup-v1) contains all nine V6 trials and all 42 state-relative GR00T trials with executed controls, camera observations and physics outcomes. Compare downloads against the [native archive checksums](evidence/groot-followup-archives.json). The native checkpoint and optimizer files reside in the team’s cloud archive. Their storage generations and checksums are in the training receipts.

Use the pinned simulation environment and import paths from the [setup guide](reproduction.md). Run commands from the repository root and choose new output directories. The gate checks the requested cube every 5 ms and requires 30 mm of lift with both jaws exerting force continuously for 0.4 seconds within the eight-second attempt.

```sh
python teacher/grounded_pick.py acquire outputs/my-words
python teacher/grounded_pick.py evaluate outputs/my-words
python teacher/audit_continual_picks.py grounding outputs/my-words outputs/my-words-summary.json

python teacher/calibrate_grounding.py fit outputs/my-colors --parent outputs/my-words/after-blue.json
python teacher/calibrate_grounding.py evaluate outputs/my-colors
python teacher/calibrate_grounding.py audit outputs/my-colors --receipt outputs/my-colors-summary.json

# Load both released checkpoints directly and run the independent 64-layout comparison.
python teacher/calibrate_grounding.py replicate outputs/my-replication
```

The recovery comparison also requires the archived native source trials and V5 teaching captures at the paths used in the [recovery runner](../teacher/recovery_transfer.py).

```sh
python teacher/recovery_transfer.py outputs/my-recoveries
python teacher/audit_continual_picks.py recovery outputs/my-recoveries outputs/my-recovery-summary.json
python teacher/verify_two_stage_replay.py outputs/teacher-off/blind32-v3 outputs/my-recoveries outputs/my-continuous-replay.json
```

The public release includes the [motor weights](evidence/visual-imitation-student.npz), [word checkpoints](evidence/grounded-pick-checkpoints.json), [RGB head](evidence/grounded-pick-rgb-head.npz), [raw rollout downloads](https://github.com/adityasolanki24/so101-failure-recovery/releases/tag/continual-picks-v1) and [archive checksums](evidence/continual-research-archives.json).

With Python 3.11+ and NumPy, you can verify the published counts directly from the downloaded ZIPs without installing the simulator. The [standalone scorer](../examples/audit_released_picks.py) checks the archive and trace hashes and recomputes each pick from jaw contact, lift and elapsed time.

```sh
python examples/audit_released_picks.py continual-grounding-1.zip grounded-calibration-2.zip grounded-replication-64.zip recovery-transfer-1.zip
```
