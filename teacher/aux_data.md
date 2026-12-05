# Auxiliary simulated expert picks

The original GR00T development set has six training placements. This collection adds synthetic SO-101 table scenes to test whether a policy can learn the pick across more block positions. Each independently sampled expert episode starts from the standard robot home pose.

## Sampling protocol

Before collecting any episodes, we froze 32 training seeds and 32 separate evaluation seeds. Each group uses separate SHA-256 seed derivation. A training draw places one red cube in each cell of a 4 × 8 grid spanning 185–277 mm forward and 130 mm either side of center. NumPy PCG64 samples its position within the cell and its yaw between −45° and 45°. Blue and green cubes and the bowl have independent positions subject to 47 mm cube clearance and 75 mm bowl-center clearance. Each layout is determined entirely by its seed and grid cell. [Frozen split](aux_split.json) · [Sampler](aux_scenes.py)

Two further groups of 32 training seeds were pre-registered independently. They use the same grid and placement distribution. Their seed sets are disjoint from each other, the first training cohort, and the 32 reserved evaluation seeds. The initial 32-scene release can be evaluated separately from either expansion. [Expansion split](aux_expansion_split.json)

## Teacher and verification

The Codex-authored program runs in NVlabs ASPIRE's public tool registry. It localizes the cube from the overhead RGB-D view, clears the view if the arm occludes it, then commands approach, closure and vertical lift with differential IK. Its tools expose the camera-derived block estimate and robot motion. Each seed receives a single attempt with the same program. [ASPIRE program](aux_pick.cap.py) · [Collector and physics replay](aux_collect.py)

The physics judge requires a 30 mm rise with positive-force contact from both jaws for 0.4 seconds before the eight-second horizon. A successful pick must then sustain its lift and contacts at every 5 ms physics sample through 40 further 30 Hz control ticks. Both 640 × 480 cameras record real RGB frames for every tick. An independent simulator replay verifies the initial integration state, every requested and applied command, all observed joints and timestamps, and all physics samples.

The export retains the calibrated V3 LeRobot sources and adds only accepted independent expert episodes. Each added episode carries the training seed, scene, original initial-state and program hashes, gate tick, and measured hold length. The exporter checks both decoded camera streams and all six native state/action channels against the source. Per-episode provenance distinguishes the original first attempts, corrections and auxiliary expert episodes. [LeRobot exporter](../training/export_aux_picks.py)

## First training draw

All 32 pre-registered placements passed on the first attempt, with 16 targets on each side of the arm. The red cubes rose 52.83–55.16 mm before satisfying the judge. The recordings contributed 5,632 control transitions, including 1,280 measured post-success hold ticks. The resulting training mix has 38 complete first-attempt demonstrations and 10 correction episodes, for 8,682 transitions across 48 episodes. At 40 actions per window, 6,810 observations have complete future action windows. The private storage receipt records the archive, source lineage and immutable object generations. [Seed pre-registration](https://console.cloud.google.com/storage/browser/_details/alloy-hack-so101-data/runs/so101-teach-20261205/calibrated/auxiliary-v4/aux_split.json?project=alloy-hack-so101) · [Verified release receipt](https://console.cloud.google.com/storage/browser/_details/alloy-hack-so101-data/runs/so101-teach-20261205/calibrated/auxiliary-v4/storage-receipt.json?project=alloy-hack-so101)

## Additional training draws

All 64 additional pre-registered scenes passed their first expert pickup and the 40-tick hold. The two draws contributed 11,307 control transitions. Their peak rises before the judge passed ranged from 52.81 to 54.44 mm. Together the three draws provide 96 independent synthetic first attempts. The expanded mix contains 102 complete first attempts and 10 correction episodes, with 19,989 control transitions and 15,621 complete 40-action windows. [Expansion pre-registration](https://console.cloud.google.com/storage/browser/_details/alloy-hack-so101-data/runs/so101-teach-20261205/calibrated/auxiliary-v4/aux_expansion_split.json?project=alloy-hack-so101)

The expanded archive has SHA-256 `43af042d31c0f0013df01e4f4b5ef3acb9dbb1b29533ee1751caf35248e270bc` and private object generation `1796448277832604`. All 63 archive members passed independent byte verification. The 64-scene lineage bundle includes every command, physics sample and scene state, with both camera digests for each observed frame. The full LeRobot dataset holds the lossless images. [Expanded private storage receipt](https://console.cloud.google.com/storage/browser/_details/alloy-hack-so101-data/runs/so101-teach-20261205/calibrated/auxiliary-v4-expanded/storage-receipt.json?project=alloy-hack-so101)
