# CNN for the F1 racer: learn first, then design

Goal: understand how a CNN can replace the hand-written track detector, well enough to design
the new system yourself. Same format as the PPO course (fiche style, interactive pages).

## Learning path

| # | Page | Core question | Project anchor |
|---|---|---|---|
| 0 | What the detector does today | What does mask → scan → centre compute, and where does it fail? | `src/leatherback_racer/vision/track_detector.py`, `scripts/eval_isaac_drive.py` |
| 1 | An image as a tensor | What is a 128×128×3 frame to a network? Normalisation, batches of 64 envs | `TiledCameraCfg` 128×128 in `env_cfg.py` |
| 2 | Convolution | Kernel, stride, padding, channels; why a 3×3 filter can find a yellow edge | the yellow mask as a hand-made "filter" |
| 3 | Depth and receptive field | How stacked layers see bigger areas; downsampling | near/far bands = what the net must "see" |
| 4 | From feature map to numbers | Flatten vs global pooling vs spatial softmax (keypoints) | e_lat, e_heading are positions in the image |
| 5 | Three ways to train it | (a) end-to-end with PPO, (b) supervised on oracle labels, (c) PPO + auxiliary loss | oracle gives free labels: `record_isaac_drive.py` |
| 6 | Memory | Frame stack vs GRU vs the detector's ring buffer | `memory_len=10` ring buffer |
| 7 | Augmentation and visual DR | Random shift, colour jitter (RAD/DrQ); why pixels need more DR than features | DR events in `env_cfg.py` |
| 8 | Cost | Params, FLOPs, GPU memory at 64 envs × 30 Hz; rendering cost | training throughput today |
| 9 | Seeing inside | Activation maps, saliency: is it looking at the lines? | overlay video like `eval_isaac_drive.py --video` |
| 10 | Design the system | Choose architecture, training route, metrics; write the design | → design doc |

## Recommended route (to discuss at page 10)

1. Supervised first: CNN predicts oracle `e_lat`, `e_heading` from recorded frames. Cheap, no RL.
2. Compare against the detector on the same recording (wrong-side count, correlation).
3. Only then plug it into PPO (frozen encoder → fine-tune).

## Status

- [ ] Pages 0–10
- [ ] Design doc
