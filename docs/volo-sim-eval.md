# VoLo SO-101: sim failure-monitor eval (2026-12-05)

- **Scene:** MuJoCo `so101-blocks`: red, blue and a lookalike green 2 cm block, plus a bowl. Block positions are
  jittered ±8 mm per seed.
- **Instruction:** "put the red block and the blue block in the bowl", planned as 4 steps.
- **Policy:** the fake VLA (`volo/sim.py: FakeVLA`), which fails on purpose in one class per episode. Rescue is
  the scripted agent (`SimSkills`), the stand-in for the robot MCP.
- **Seeds:** 100–109, held out. Tuning used seeds 0–5.
- **Command:** `python -m so101_recovery.volo eval --seeds 10 --seed0 100 --push`, on the code in this commit.

## Confusion table: injected class vs the first failure VoLo reported

| injected \ first failure | none | missed_grasp | dropped | wrong_object | missed_target | stuck | collision | knocked | wrong_plan | perception | correct |
|---|---|---|---|---|---|---|---|---|---|---|---|
| none | 9 | . | 1 | . | . | . | . | . | . | . | 9/10 |
| missed_grasp | . | 10 | . | . | . | . | . | . | . | . | 10/10 |
| dropped | . | . | 10 | . | . | . | . | . | . | . | 10/10 |
| wrong_object | . | . | . | 10 | . | . | . | . | . | . | 10/10 |
| missed_target | . | . | . | . | 10 | . | . | . | . | . | 10/10 |
| stuck | . | . | . | . | . | 10 | . | . | . | . | 10/10 |
| collision | . | . | . | . | . | . | 10 | . | . | . | 10/10 |
| knocked | . | . | . | . | . | . | . | 10 | . | . | 10/10 |
| wrong_plan | . | . | . | . | . | . | . | . | 10 | . | 10/10 |
| perception | . | . | . | . | . | . | . | . | . | 10 | 10/10 |

Overall 99/100.

**The one miss** (`none`, seed 104) is a real slip, not a false alarm. In the clean episode, the blue block
slipped out of the gripper while it was being lowered over the bowl. The jaw snapped shut, and the block fell
into the bowl. The monitor reported `dropped`, which is what physically happened. Seed 104 also shows this slip
as a second record in the missed_grasp and wrong_object episodes.

## How to read this

- **In sim, the camera check is a ground-truth judge** (`judge.SimStateJudge`).
  - The table tests the robot-signal rules (gripper, load, motion) and VoLo's step, rescue and class logic.
  - It does not test VLM accuracy: wrong_object, missed_target, knocked and the camera half of missed_grasp come
    from the judge.
  - On the arm, `VLMJudge` replaces it, and its own errors add to these.
- **Each fault is physical,** so the rules see real signals:
  - grasp 3 cm off;
  - a slip mid-carry (friction drop plus a 0.3 N tug);
  - grasp the lookalike;
  - release 9 cm off target;
  - freeze or oscillate;
  - drive into the table;
  - sweep the lookalike;
  - a 3.5 cm calibration offset shared with the agent;
  - a planner that forgets the second block.
- **Thresholds were tuned on sim telemetry** and need re-tuning on the arm (volo-howto.md, section 2).

## Rescue (the scripted agent redoing the failed step)

| injected | episodes finished after rescue | aborted |
|---|---|---|
| missed_grasp, wrong_object, stuck, collision, knocked | 10/10 each | 0 |
| perception | 0 | 10 (by design: the agent shares the bad calibration, which is how perception is told apart) |
| dropped, missed_target | 0 | 10 each: the sim agent's re-pick fails (see "Known gaps") |
| wrong_plan | none run: VoLo records it, with no re-planning yet | 0 |

## Agent vs VLA telemetry (`python -m so101_recovery.volo compare`, per step)

| policy | steps | ok rate | mean duration s | joint path rad | mean abs load | jerk |
|---|---|---|---|---|---|---|
| vla (fake) | 310 | 0.72 | 3.99 | 3.58 | 0.34 | 60.5 |
| agent (scripted) | 92 | 0.67 | 4.95 | 2.64 | 0.25 | 43.9 |

The fake VLA's ok rate is low by design, since it fails on purpose. In sim, the comparison only shows that the
plumbing works. On the arm, these columns compare the real VLA against the robot MCP's scripts.

## Cost

- 100 episodes took 1.2 s of wall time each on 8 vCPU (a CPU-only cloud VM). Each episode is about 8–20 s of sim
  time.
- The run produced 43 MB of episodes, and 37 MB in the local Alloy mirror (MCAP + metadata only).
