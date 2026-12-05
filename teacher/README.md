# Recovery agent

Leo and Aniela own the coding agent. VoLo calls its MCP server over standard input/output. The current adapter expects `pick(object)`, `place(object, target)`, `release()` and `home()`. A skill call returns after its motion ends. VoLo continues reading robot telemetry while the call runs. [Adapter](../src/so101_recovery/volo/backend.py) · [Runner](../src/so101_recovery/volo/runner.py)

Start with the missed grasp at step 122 in the [reference episode](../examples/recordings/offset-pick/). The MCAP contains evidence; reproduce the seeded trial to get a simulator you can control. The first integration target is to lift the block from the failed state without resetting the scene. Record the teacher's actual commands, joint states, synchronized camera frames and a lift verdict, linked to the original run and episode.

The current multi-block simulator provides a working scripted teacher in [sim.py](../src/so101_recovery/volo/sim.py). The physical coding-agent service is pending.
