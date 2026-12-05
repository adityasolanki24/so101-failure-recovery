# RecoverArm · Teach the Miss

Can a robot learn from the pick it just missed? On a simulated SO-101 arm, GR00T tries to pick up a red block. When it fails, a coding agent writes a recovery program, ASPIRE executes it, and MuJoCo checks the grip. We use verified demonstrations to train the student, then switch the teacher off to measure what it learned.

**[Project page and replay](https://adityasolanki24.github.io/so101-failure-recovery/)** · [Full report](https://adityasolanki24.github.io/so101-failure-recovery/report.html) · [Pitch deck (PDF)](docs/presentation/Teach-the-Miss.pdf) · [Browse the evidence](docs/evidence/README.md)

## What the student learned

After training on 16 ASPIRE episodes, GR00T V3 picked the block on two familiar layouts. It also picked at six nearby cube positions. The gain stopped at the wider blind test. A pick required at least 30 mm of lift with force from both jaws for 0.4 continuous seconds.

| Teacher-off GR00T test | Original | V3 | Recorded outcomes |
| --- | ---: | ---: | --- |
| Seven development layouts | 0/7 | **2/7** | [Development and original held-out trials](docs/evidence/groot-v3-evaluation.json) |
| Three fresh attempts at each of the two successful starts | 0/6 | **2/6** | [Exact-start repeats](docs/evidence/groot-repeatability.json) |
| Cube shifted 3 or 6 mm around those two starts | 0/16 | **6/16** | [Matched positions](docs/evidence/groot-local-tolerance.json) · [Side-by-side replay](https://adityasolanki24.github.io/so101-failure-recovery/evidence/groot-local-tolerance-paired-pick.mp4) |
| Wider blind layouts | 0/32 | **0/32** | [All three checkpoints, including V4](docs/evidence/groot-blind32-comparison.json) |

On its own blind cohort, SmolVLA recorded **1/32** finalized picks after fine-tuning, with the sole pick on a restarted trial. Both policies scored **0/30** on uninterrupted first attempts. A spatially conditioned SmolVLA improved from **0/7 to 1/7** on development. Its fresh repeat produced zero completed pairs. The original π₀.₅ and all four tuned checkpoints scored **0/7** each. [SmolVLA evaluations](docs/smolvla-evaluation.md) · [π₀.₅ pilot](training/pi05.md)

## Find your way around

| I want to… | Start here |
| --- | --- |
| Watch the experiment or present it | [Project page](https://adityasolanki24.github.io/so101-failure-recovery/) · [Interactive pipeline](https://adityasolanki24.github.io/so101-failure-recovery/presentation/pipeline.html) · [Presenter notes and slide downloads](docs/presentation/present.md) |
| Check a number against its trials | [Evidence index](docs/evidence/README.md) · [Detailed GR00T analysis](docs/learned-pick.md) |
| Understand the system | [Architecture](docs/architecture.md) · [How complete picks and corrections enter training](docs/vla-training-design.md) |
| Run a demo or replay a recording | [Standalone ASPIRE-inspired demo](aspire_demo/README.md) · [Reproduction and setup](docs/reproduction.md) |
| Work on the runtime or a physical arm | [VoLo runtime](src/so101_recovery/volo/) · [Proxy and hardware guide](docs/volo-howto.md) · [Physical VLA interface](docs/hardware-vla.md) |
| Collect lessons, train, or serve a policy | [Teacher](teacher/README.md) · [Training](training/README.md) · [Cloud inference](cloud/README.md) · [Antioch simulation](docs/antioch-howto.md) |

The project page, videos, and trial summaries are public. Replaying the full experiments requires access to the pinned simulator and, for some runs, the team's cloud archives or served checkpoints. The standalone demo bundles its own simulation assets. [Access and setup by task](docs/reproduction.md) · [Contributors and source provenance](docs/reproduction.md#ownership-and-interfaces)
