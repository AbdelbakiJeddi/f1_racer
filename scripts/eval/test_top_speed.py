"""Find the car's usable top speed: for each commanded speed, reset, drive straight, measure.

Each level starts from rest, so distance stays bounded (~v * hold_s) on the 500 m ground plane.
Only the rollover termination is kept; off-track and time-out are disabled so a failure means physics.

Run (from f1_racer/), Isaac Sim window with chase camera:
    f1_racer_rl/.venv/bin/python scripts/eval/test_top_speed.py --visualizer kit --real_time
No window, numbers only:
    f1_racer_rl/.venv/bin/python scripts/eval/test_top_speed.py --visualizer none
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--max_test", type=float, default=30.0, help="highest commanded speed, m/s")
parser.add_argument("--step_size", type=float, default=1.0, help="speed increment, m/s")
parser.add_argument("--hold_s", type=float, default=2.0, help="seconds held at speed, after the ramp")
parser.add_argument("--accel", type=float, default=6.0, help="launch acceleration, m/s^2 (training: 3.0 * 4.0 / 2)")
parser.add_argument("--real_time", action="store_true", help="pace the sim to wall clock")

from isaaclab.app import AppLauncher  # noqa: E402

AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
simulation_app = AppLauncher(args, enable_cameras=True).app  # the scene has the onboard camera

import f1_racer_rl.tasks  # noqa: E402, F401
import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from f1_racer_rl.tasks.f1_racer.config.f1_car.env_cfg import F1RacerEnvCfg  # noqa: E402
from isaaclab.utils.math import euler_xyz_from_quat  # noqa: E402

TILT_WARN = 0.10  # rad (~6 deg): pitch/roll above this means wheels are lifting
TRACK_WARN = 0.90  # actual/commanded below this means the wheels can't hold the target


def make_env():
    cfg = F1RacerEnvCfg()
    cfg.scene.num_envs = 1
    cfg.actions.drive.max_speed = args.max_test
    cfg.actions.drive.min_speed = 0.0
    # throttle slew is in action units/s, so scale it to keep the launch at --accel m/s^2
    cfg.actions.drive.max_throttle_rate = 2.0 * args.accel / args.max_test
    cfg.terminations.off_track = None
    cfg.terminations.time_out = None
    cfg.terminations.lap_completed = None
    cfg.episode_length_s = 1e6
    # chase camera: follows the car instead of a fixed world point
    cfg.viewer.origin_type = "asset_root"
    cfg.viewer.asset_name = "robot"
    cfg.viewer.env_index = 0
    cfg.viewer.eye = (-4.0, -4.0, 2.5)
    cfg.viewer.lookat = (0.0, 0.0, 0.0)
    vis = cfg.sim.default_visualizer_cfg
    for key, value in (("origin_type", "asset_root"), ("asset_name", "robot"), ("env_index", 0),
                       ("eye", (-4.0, -4.0, 2.5)), ("lookat", (0.0, 0.0, 0.0))):
        if hasattr(vis, key):
            setattr(vis, key, value)
    return gym.make("F1RacerRl-F1-Racer-F1-Car", cfg=cfg)


def run_level(env, robot, cmd: float, dt: float) -> dict:
    steps = int(round((cmd / args.accel + args.hold_s) / dt))
    env.reset()
    throttle = float(np.clip(2.0 * cmd / args.max_test - 1.0, -1.0, 1.0))
    action = torch.tensor([[0.0, throttle]], device=env.unwrapped.device)
    speed, tilt, rolled = [], [], False
    for _ in range(steps):
        t0 = time.perf_counter()
        _, _, terminated, _, _ = env.step(action)
        speed.append(float(robot.data.root_lin_vel_w.torch[0, :2].norm()))
        roll, pitch, _ = euler_xyz_from_quat(robot.data.root_quat_w.torch)
        tilt.append(max(abs(float(torch.atan2(torch.sin(roll), torch.cos(roll))[0])),
                        abs(float(torch.atan2(torch.sin(pitch), torch.cos(pitch))[0]))))
        if terminated.any():
            rolled = True
            break
        if args.real_time:
            time.sleep(max(0.0, dt - (time.perf_counter() - t0)))
    tail = speed[-max(1, int(0.5 / dt)):]  # last 0.5 s = steady state
    steady = float(np.mean(tail))
    return {"cmd": cmd, "steady": steady, "peak": max(speed), "ratio": steady / cmd if cmd else 1.0,
            "tilt": max(tilt), "rolled": rolled}


def main() -> None:
    env = make_env()
    robot = env.unwrapped.scene["robot"]
    dt = env.unwrapped.step_dt

    print(f"\n{'cmd':>6} {'steady':>8} {'peak':>8} {'ratio':>6} {'tilt°':>6}  status")
    rows = []
    for cmd in np.arange(args.step_size, args.max_test + 1e-6, args.step_size):
        r = run_level(env, robot, float(cmd), dt)
        flags = (["ROLLOVER"] if r["rolled"] else []) + (["TILT"] if r["tilt"] > TILT_WARN else []) \
            + (["SLIP"] if r["ratio"] < TRACK_WARN else [])
        r["status"] = ",".join(flags) or "ok"
        rows.append(r)
        print(f"{r['cmd']:6.1f} {r['steady']:8.2f} {r['peak']:8.2f} {r['ratio']:6.2f} "
              f"{np.degrees(r['tilt']):6.1f}  {r['status']}")
        if r["rolled"]:
            break  # faster levels will only roll sooner

    ok = [r for r in rows if r["status"] == "ok"]
    print(f"\nhighest clean level: {ok[-1]['cmd']:.1f} m/s (steady {ok[-1]['steady']:.2f})" if ok
          else "\nno clean level")
    out = Path(__file__).resolve().parents[2] / "outputs/top_speed_results.npy"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, np.array([[r["cmd"], r["steady"], r["peak"], r["ratio"], r["tilt"]] for r in rows]))
    print(f"saved {out}")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
