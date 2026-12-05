# Does the teacher data encode a working pick?

**Yes for this simulated station.** A single-task visual student learned from 96 verified ASPIRE picks. With the teacher disabled, it picked from home on **6/7 development layouts** and **32/32 separate evaluation layouts**. The 32 layouts span both sides of the work surface and vary cube position, yaw, distractors and bowl placement. In every successful trial the cube cleared 30 mm with positive force at both jaws continuously for 0.4 seconds. Peak lifts ranged from 51.50 to 55.62 mm. The original GR00T, V3 and V4 scored 0/32 on the same initial MuJoCo states. [Per-trial hashes and measurements](evidence/visual-imitation-evaluation.json) · [First evaluation layout, both cameras](evidence/visual-imitation-layout20000.mp4)

The student measures the red cube’s center in the overhead RGB image. A cubic ridge regression maps this image position to expert joint targets at each point in the grasp and lift. When the arm obscures the view, the student can first run a camera-clearing motion learned from the training demonstrations. It interpolates the approach from its own joint positions and sends ten absolute six-joint targets at a time through Aryan’s VoLo proxy. Training receives image pixels and recorded applied actions. The teacher trace supplies the alignment time across demonstrations. No teacher, depth sensor, IK call or simulator object position enters inference. [Student and fitting code](../teacher/visual_imitation.py)

We also deliberately broke the training data correspondence. Each of the same 96 camera observations was paired with a different episode’s joint trajectory using a fixed permutation, and we refit the identical model. The shuffled student scored **0/32**, compared with **32/32** using the correct pairs. All 32 starting states matched. This control shows that synchronized image-to-action supervision accounts for the picks in this configuration. [Paired negative control](evidence/visual-imitation-negative-control.json)

This method assumes a fixed camera, a red target, one instruction, and a fixed type of grasp. It tests whether the recorded demonstrations can support an autonomous pick. The native GR00T and SmolVLA experiments measure how well pretrained language-conditioned policies learn from the same station. The 32 scenes were separate from training. Their GR00T outcomes were already known when this student was designed. Its fitted checkpoint and program were frozen before its first prediction on those scenes. [Frozen model](https://github.com/adityasolanki24/so101-failure-recovery/commit/a6f8f19) · [Matched GR00T results](evidence/groot-blind32-comparison.json)

## Repeat the pick evaluation

Use the repository’s pinned simulation environment and ASPIRE requirements, then run the released model through VoLo and MuJoCo. All output includes both camera streams at inference time, action chunks, applied commands and physics measurements.

```sh
python teacher/visual_imitation.py evaluate docs/evidence/visual-imitation-student.npz outputs/my-visual-dev development
python teacher/visual_imitation.py evaluate docs/evidence/visual-imitation-student.npz outputs/my-visual-32 auxiliary32
```

## Refit from the expert demonstrations

The private 20.8 MB bundle contains just the 96 training views used in the fit, applied joint sequences, per-frame hashes and source manifests. Its SHA-256 is `f892217a04509a4831afe9716cfb3f79ee4e80df2dccdf67af7ac03fcb63fb59`. We extracted this published training bundle and refitted the model. The resulting checkpoint matched the released model byte for byte, SHA-256 `8c60cf7fd8ecb158061337ff20581de56eb44031fab3a43726d3315fe818c227`. The LeRobot release for native VLA training contains both cameras at every recorded step. [Expanded LeRobot dataset](../teacher/aux_data.md)

```sh
gcloud storage cp "gs://alloy-hack-so101-data/runs/so101-teach-20261205/calibrated/training/visual-imitation/training.zip#1796448625453113" training.zip
python -m zipfile -e training.zip outputs/visual-training
python teacher/visual_imitation.py fit outputs/refit.npz outputs/visual-training/accepted
python teacher/visual_imitation.py evaluate outputs/refit.npz outputs/refit-eval auxiliary32
```
