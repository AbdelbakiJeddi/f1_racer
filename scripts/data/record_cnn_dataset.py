"""Record camera frames + oracle labels on one procedural f1 track, for training the vision CNN.

A proportional controller on the oracle errors drives each env around the lap while weaving
toward a moving lateral target, so frames cover centred, off-centre and near-line views. The
track is generated into outputs/ (the env's own track asset is not touched). Domain
randomisation from the env config (lighting, start point, mass, friction) stays on.

Run one track per process (from f1_racer/):
    f1_racer_rl/.venv/bin/python scripts/data/record_cnn_dataset.py --track_seed 0 --visualizer none
All training and test tracks:
    for s in 0 1 2 3 4 5 6 7 100 101; do
        f1_racer_rl/.venv/bin/python scripts/data/record_cnn_dataset.py --track_seed $s --visualizer none; done

Output: outputs/cnn_data/seed_<s>.npz
    frames     (T, 128, 128, 3) uint8
    lat_norm   (T,) oracle lateral error / half track width (+ = car left of centre)
    heading    (T,) oracle heading error, rad (+ = car points left of the track)
    detector   (T, 3) the hand-written detector's [e_lat, e_heading, confidence] on the same frame
    env_id, step (T,) where each frame came from
"""

from __future__ import annotations

import argparse
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--track_seed", type=int, required=True)
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--steps", type=int, default=600, help="control steps (30 Hz)")
parser.add_argument("--every", type=int, default=2, help="keep one frame every N steps")
parser.add_argument("--out_dir", default="outputs/cnn_data")

from isaaclab.app import AppLauncher  # noqa: E402

AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
simulation_app = AppLauncher(args, enable_cameras=True).app

import f1_racer_rl.tasks  # noqa: E402, F401
import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from f1_racer_rl.tasks.f1_racer.config.f1_car.env_cfg import F1RacerEnvCfg  # noqa: E402
from isaaclab.utils.math import euler_xyz_from_quat  # noqa: E402
from pxr import Usd, UsdGeom  # noqa: E402

from leatherback_racer.track import TrackOracle  # noqa: E402
from leatherback_racer.track.procedural import ProceduralTrack, TrackConfig  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
K_LAT, K_HEAD = 2.0, 1.5  # steer per metre of lateral error, per radian of heading error


def write_track(seed: int, out: Path) -> tuple[str, str]:
    track = ProceduralTrack(TrackConfig(track_type="f1", seed=seed))
    out.mkdir(parents=True, exist_ok=True)
    npz, usd = out / f"track_f1_{seed}.npz", out / f"track_f1_{seed}.usd"
    np.savez(npz, centerline=track.centerline, tangents=track.tangents, normals=track.normals,
             left_line=track.left_line, right_line=track.right_line,
             track_width=track.cfg.track_width, is_closed=track.is_closed)
    usd.unlink(missing_ok=True)
    stage = Usd.Stage.CreateNew(str(usd))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    track.build_usd_meshes(stage, root_path="/Track")
    stage.SetDefaultPrim(stage.GetPrimAtPath("/Track"))
    stage.GetRootLayer().Save()
    return str(usd), str(npz)


def main() -> None:
    out_dir = ROOT / args.out_dir
    usd, npz = write_track(args.track_seed, out_dir / "tracks")

    cfg = F1RacerEnvCfg()
    cfg.scene.num_envs = args.num_envs
    cfg.scene.track.spawn.usd_path = usd
    cfg.observations.policy.enable_corruption = False  # store the detector's clean output
    cfg.rerender_on_reset = True  # otherwise the first frame after a reset shows the old pose
    # the oracle is a singleton: load this track before the env's terms ask for it
    TrackOracle.reset_instance()
    oracle = TrackOracle.get_instance(device=cfg.sim.device, npz_path=npz)
    half_width = oracle.track_width / 2.0

    env = gym.make("F1RacerRl-F1-Racer-F1-Car", cfg=cfg)
    base = env.unwrapped
    robot, camera, dev = base.scene["robot"], base.scene["camera"], base.device
    obs, _ = env.reset()

    g = torch.Generator(device=dev).manual_seed(args.track_seed)
    n = args.num_envs
    amp = torch.rand(n, device=dev, generator=g) * 0.35  # weave amplitude, m
    period = 60 + torch.rand(n, device=dev, generator=g) * 120  # steps
    phase = torch.rand(n, device=dev, generator=g) * 6.283
    speed = 1.0 + torch.rand(n, device=dev, generator=g) * 2.0  # m/s
    throttle = (2.0 * speed / cfg.actions.drive.max_speed - 1.0).clamp(-1, 1)

    frames, lat, head, det, env_id, stamp = [], [], [], [], [], []
    for step in range(args.steps):
        pos = robot.data.root_pos_w.torch[:, :2] - base.scene.env_origins[:, :2]
        _, _, yaw = euler_xyz_from_quat(robot.data.root_quat_w.torch)
        q = oracle.query(pos, yaw)
        target = amp * torch.sin(2 * torch.pi * step / period + phase)
        steer = -K_LAT * (q["lateral_error"][:, 0] - target) - K_HEAD * q["heading_error"][:, 0]
        steer = (steer + 0.1 * torch.randn(n, device=dev, generator=g)).clamp(-1, 1)

        # skip each episode's first steps: the image and the pose may not match yet
        keep = (base.episode_length_buf >= 2).cpu()
        if step % args.every == 0 and keep.any():
            frames.append(camera.data.output["rgb"][..., :3].to(torch.uint8).cpu()[keep])
            lat.append((q["lateral_error"][:, 0] / half_width).cpu()[keep])
            head.append(q["heading_error"][:, 0].cpu()[keep])
            det.append(obs["policy"][:, :3].cpu()[keep])
            env_id.append(torch.arange(n)[keep])
            stamp.append(torch.full((n,), step)[keep])

        obs, *_ = env.step(torch.stack([steer, throttle], dim=-1))
        if step % 100 == 0:
            print(f"seed {args.track_seed}: step {step}/{args.steps}")

    path = out_dir / f"seed_{args.track_seed}.npz"
    np.savez_compressed(path, frames=torch.cat(frames).numpy(), lat_norm=torch.cat(lat).numpy(),
                        heading=torch.cat(head).numpy(), detector=torch.cat(det).numpy(),
                        env_id=torch.cat(env_id).numpy(), step=torch.cat(stamp).numpy())
    print(f"saved {path}: {sum(len(f) for f in frames)} frames")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
