# Compute and deployment

| Job | Where it runs | Interface |
| --- | --- | --- |
| MuJoCo simulation | A workstation with OpenGL or a Linux worker with EGL/OSMesa | Run the root simulation quick start with the pinned simulator. |
| Physical SO-101 | Aditya's Windows laptop | USB and cameras stay with the laptop. VoLo sends observations to the cloud VLA and executes the returned action chunk. |
| VLA inference | Aryan's planned Singapore GPU service | The client reads `VOLO_VLA_ENDPOINT` and `VOLO_VLA_DEPLOYMENT`. Get the current endpoint and deployment from Aryan. |
| VLA post-training | Cloud GPU, allocated separately from an inference run | Read verified teacher segments, produce a checkpoint and evaluate it before deployment. |
| Optional Isaac simulation | Antioch | Use its isolated environment and the relay documented in the Antioch guide. |

This repository includes the inference client. Server provisioning for the learned policy, its model weights and the post-training job are still team handoffs. The shared simulator dependency includes the earlier team's cloud management tools and runbook. [Hardware guide](../docs/volo-howto.md) · [Antioch and relay](../docs/antioch-howto.md) · [Training handoff](../training/README.md)
