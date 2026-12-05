# Matched SmolVLA experiment

The starting policy is the public 450M-parameter SmolVLA checkpoint. Its original weights and the pinned SmolVLM backbone are verified independently. The two real image inputs occupy its documented top and wrist slots. The policy pads and resizes each image with its native 512 × 512 transform and predicts 50 absolute joint targets. Both comparison arms run at 30 Hz and use the same normalization fitted to the 112 approved episodes. The original-weight arm already has access to those joint statistics. [SmolVLA model](https://huggingface.co/lerobot/smolvla_base) · [Official SO100 fine-tuning example](https://huggingface.co/docs/lerobot/smolvla)

Use LeRobot 0.7.0 with its SmolVLA and remote inference dependencies and `num2words`. Give the process an isolated Hugging Face cache. The preparation command downloads the two pinned public snapshots and records their hashes, the training manifest, and the fitted mean and standard deviation of each joint. The verification command runs a genuine sampled chunk through LeRobot's serving worker and checks the native decoder against an independent calculation.

```sh
export HF_HOME="$PWD/smolvla-cache"
DATA=dataset-calibrated-v4-expanded
python training/prepare_smolvla.py "$DATA" smolvla-base
export HF_HUB_OFFLINE=1
CUDA_VISIBLE_DEVICES='' python training/verify_smolvla.py smolvla-base "$DATA" cloud/groot-candidate.yaml
```

The trainer freezes the vision-language backbone and trains the action expert and state projection. It uses the native action-padding mask. The released dataset has 19,989 observations and 14,501 complete 50-action windows. A batch of 32 over 3,000 optimizer updates draws 96,000 observations. With a physical batch of 16, two native micro-batches make one optimizer update. The native checkpoint directory uses the micro-batch count. [Registered milestones and selection rule](smolvla_experiment.json)

```sh
python training/finetune_smolvla.py smolvla-base "$DATA" smolvla-tuned \
  --steps 3000 --batch-size 16 --accumulation 2 --save-every 500
# 500 completed optimizer updates at two micro-batches per update.
python training/finetune_smolvla.py smolvla-base "$DATA" smolvla-tuned --package-step 1000
```

The first command packages the last checkpoint automatically. Intermediate checkpoints can be packaged after LeRobot advances its `last` pointer. Packaging verifies a changed learned action tensor, an unchanged frozen vision tensor, and the full six-channel normalization used by each native processor.

Start a checkpoint in a new serving directory. The launcher calculates the native artifact identity from the absolute checkpoint path and the effective server configuration. It connects to the warmed worker, checks that identity and the 50-action horizon, and writes `contract.json`, `server.log` and `server.pid`.

```sh
python training/serve_smolvla.py smolvla-base cloud/groot-candidate.yaml smol-serving --device cuda --port 17448
```

On the simulation host, set `VOLO_VLA_ENDPOINT`, `VOLO_VLA_DEPLOYMENT=smolvla`, `VOLO_SMOLVLA_CONTRACT` to that receipt, and `VOLO_VLA_EXPECTED_ARTIFACT` to its verified pin. The existing `VOLO_VLA_CLIENT_COMMAND` can run this checkout's `learned_client.py --stdio` inside the LeRobot environment. The client applies the same exported physical joint frame to observations and returned targets. [Evaluation commands](../teacher/eval_alternative.py)
