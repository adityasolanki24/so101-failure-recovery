# Development pre-contact corrections

Dataset v2 adds one ASPIRE correction per original development training layout. The calibrated base checkpoint supplies the first 15, 30 or 45 commands. Each prefix ends before the gripper closes or either jaw touches the red block. ASPIRE takes over from that exact integration state, with the original block height, eight-second horizon and 0.4-second bilateral lift-and-hold criterion.

Run these commands in the simulation environment from the repository root. Use fresh output paths.

```sh
python teacher/extra_prepare_starts.py outputs/teacher-off/groot-base-native outputs/extra-starts
for layout in 0 1 3 4 6; do
  python teacher/extra_precontact.py outputs/teacher-off/groot-base-native outputs/extra-starts outputs/extra-corrections --layout "$layout"
done
python teacher/extra_precontact.py outputs/teacher-off/groot-base-native outputs/extra-starts outputs/extra-corrections --layout 2 --program teacher/pick_red.cap.py
```

The generated camera-clear program on layout 2 moves the arm to expose the full red face. The initial direct approach saw only 50 red pixels and failed to lift the block. Each source manifest records the selected program, base MCAP hash, offset tick, offset integration-state hash and independent verdict. Recorded images retain their original absolute tick in their filenames.

In the LeRobot 0.4.4 dataset environment, build a fresh dataset from six initial-state episodes and six pre-contact corrections. Layout 5 remains reserved for development validation. Layouts 7–9 remain the held-out evaluation set.

```sh
python training/export_extra_picks.py outputs/aspire-teaching-native/accepted outputs/extra-corrections/accepted outputs/teacher-off/groot-base-native outputs/dataset-calibrated-v2
```

The exporter stores the native checkpoint units for both observed joints and applied commands. Each LeRobot episode starts with frame 0. Its `source_kind`, `offset_s`, `source_tick_offset` and source-state hashes in `meta/teaching_sources.json` link it to the simulator clock and baseline recording.
