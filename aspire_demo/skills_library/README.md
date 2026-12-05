# Verified skills

Only LLM-generated policies that finish without execution errors and pass physical verification are saved here. The human-authored primitive test in `examples/manual_recovery.py` remains separate.

This checkout starts with an empty skill library. Historical local runs with `gpt-6.2-astra` saved skills after recovering the seed-7 failed snapshot; the unchanged programs also succeeded on new failed states for seeds 8, 9 and 10. Those generated folders are no longer present. See [EVIDENCE.md](../EVIDENCE.md) for historical local-run references.

Every generated skill folder contains `skill.md`, `policy.py` and `validation.json`. Validation distinguishes the original snapshot from new-state replays and preserves failures when they occur. These results do not establish generalization beyond the documented small distribution or hardware validation. Later runs automatically retrieve relevant saved skills.
