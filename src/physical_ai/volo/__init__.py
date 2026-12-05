"""VoLo for the SO-101: plan a long-horizon task, run each step on a VLA, monitor it, classify failures,
rescue with the scripted agent, and log episodes for Alloy.

Modules: failures (classes and records), planner, monitor (robot-signal rules + camera check), judge (VLM or sim
state check), backend (VoLo PolicyBackend for the SO-101: LeRobot async VLA + scripted fallback), runner (the
VoLo step loop), episode_log (MCAP + metadata sidecar), alloy (Alloy SDK upload / approve / compare, with a local
stand-in), alloy_mcp (stand-in MCP server), sim (MuJoCo blocks scene, fake VLA with injected faults), cli.
"""
