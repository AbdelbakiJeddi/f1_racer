# F1 Racer

Vision-based autonomous racing for the **NVIDIA Leatherback** car in **Isaac Lab 3.0**.

A PPO policy learns to drive procedurally generated tracks from a single onboard camera plus the car's own motion
state. It never sees ground-truth track coordinates. Only the critic gets privileged ground truth during training.

## Highlight

![Trained policy driving an unseen procedural track](assets/demo.gif)

- **Asymmetric actor-critic PPO** (RSL-RL): 7D vision actor, 8D privileged critic.
- **Classical GPU vision**: yellow-line mask (`R + G - 2B`) with near/far lookahead scans. No neural network.
- **Procedural tracks** from splines, with an analytical oracle for ground truth.
- **Leatherback car** with double-wishbone suspension and four-wheel drive.
- **Single-lap evaluation** on unseen tracks, live vision HUD, keyboard teleop.

**Procedural tracks**: four generators, any seed gives a new unseen track.

![Four procedural track types: organic, wavy_circle, circuit, f1](assets/tracks.png)

![Onboard camera and vision HUD](assets/vision_hud.png)

## Requirements

- Linux (Ubuntu 22.04 / 24.04), NVIDIA GPU with CUDA
- Python 3.12
- [Isaac Lab 3.0](https://github.com/isaac-sim/IsaacLab)
- [uv](https://docs.astral.sh/uv/getting-started/installation/)

## Installation

```bash
git clone https://github.com/AbdelbakiJeddi/f1_racer.git
cd f1_racer

# point the project at your Isaac Lab checkout
ln -s /path/to/IsaacLab IsaacLab

cd f1_racer_rl
uv sync --extra isaacsim   # Isaac Sim rendering, needed for the camera and HUD
```

This installs both the `f1_racer_rl` task package and the root `leatherback-racer` package.

## Quick start

Custom scripts run from the repo root (`f1_racer/`). Shorthand used below:

```bash
alias f1py='uv run --project f1_racer_rl --extra isaacsim python'
```

### Train

```bash
cd f1_racer_rl
uv run --extra isaacsim isaaclab train --rl_library rsl_rl \
  --task F1RacerRl-F1-Racer-F1-Car --num_envs 64 --max_iterations 500
```

Useful flags: `--viz kit` to watch, `--checkpoint latest` to resume. Logs and checkpoints go to `logs/rsl_rl/`.

### Evaluate

```bash
# replay in the training env
cd f1_racer_rl
uv run --extra isaacsim isaaclab play --rl_library rsl_rl \
  --task F1RacerRl-F1-Racer-F1-Car --checkpoint latest --viz kit

# one lap on a fresh unseen track (from repo root)
f1py scripts/test_single_lap.py --track_type organic --seed 123
```

`test_single_lap.py` flags:

| Flag | Default | Description |
| --- | --- | --- |
| `--track_type` | `organic` | `organic`, `wavy_circle`, `circuit`, `f1` |
| `--seed` | `123` | Track seed |
| `--radius` / `--amplitude` | `13.0` / `2.2` | Track size and curviness, metres |
| `--checkpoint` | `latest` | Policy checkpoint |
| `--chase_cam` | off | Third-person camera |
| `--no_show_vision` | — | Hide the live HUD |
| `--record_video` | off | Save the HUD to an mp4 path |

Outputs land in `outputs/eval_track/`.

### Other tools

| Command | Purpose |
| --- | --- |
| `f1py scripts/teleop_car.py` | Drive manually: `WASD`/arrows, `Space` handbrake, `R` reset |
| `f1py scripts/test_vision_pipeline_live.py --steps 30` | Vision vs oracle dashboard |
| `f1py scripts/preview_tracks.py` | Top-down track previews, no Isaac |
| `f1py scripts/test_top_speed.py` | Speed limit sweep |
| `uv run --project f1_racer_rl tensorboard --logdir logs/rsl_rl` | Training curves |

## How it works

1. A 128×128 nose camera renders each frame.
2. The detector scans two lookahead rows for the yellow boundaries: lateral error, heading error, confidence.
3. The actor adds forward/lateral velocity, yaw rate and steering angle: 7D input.
4. The critic sees oracle ground-truth errors instead.
5. Reward: centre-line tracking, progress, heading alignment, boundary distance, steering smoothness.
6. Episodes end when the car leaves the track or rolls over.

The same spline builds the track mesh, the spawn line and the oracle, so any seed is a valid unseen test track.
Details: [`ARCHITECTURE.md`](ARCHITECTURE.md).

## License

BSD-3-Clause, see [`LICENSE`](LICENSE). The Leatherback asset and parts of the task scaffolding come from
[Isaac Lab](https://github.com/isaac-sim/IsaacLab) and keep their original copyright headers.
