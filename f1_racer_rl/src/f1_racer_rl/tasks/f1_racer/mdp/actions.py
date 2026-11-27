# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Action terms for the Leatherback racing car."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers.action_manager import ActionTerm, ActionTermCfg
from isaaclab.utils import configclass

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedEnv


class LeatherbackDriveAction(ActionTerm):
    """Processes normalized steering and throttle commands for the Leatherback robot."""

    cfg: LeatherbackDriveActionCfg
    _asset: Articulation

    def __init__(self, cfg: LeatherbackDriveActionCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)

        # Find steering knuckle joint indices
        self._steer_joint_ids, self._steer_joint_names = self._asset.find_joints(
            "Knuckle__Upright__Front_.*"
        )
        # Find left drive wheel joint indices
        self._left_wheel_ids, self._left_wheel_names = self._asset.find_joints(
            "Wheel__.*_Left"
        )
        # Find right drive wheel joint indices
        self._right_wheel_ids, self._right_wheel_names = self._asset.find_joints(
            "Wheel__.*_Right"
        )

        # Buffers for target commands
        self._raw_actions = torch.zeros(
            self.num_envs, self.action_dim, device=self.device
        )
        self._prev_raw_actions = torch.zeros(
            self.num_envs, self.action_dim, device=self.device
        )
        self._processed_actions = torch.zeros(
            self.num_envs, self.action_dim, device=self.device
        )
        self._current_steer = torch.zeros(self.num_envs, 1, device=self.device)
        self._current_throttle = torch.full(
            (self.num_envs, 1), -1.0, device=self.device
        )

        self._steer_targets = torch.zeros(
            self.num_envs, len(self._steer_joint_ids), device=self.device
        )
        self._left_wheel_targets = torch.zeros(
            self.num_envs, len(self._left_wheel_ids), device=self.device
        )
        self._right_wheel_targets = torch.zeros(
            self.num_envs, len(self._right_wheel_ids), device=self.device
        )

        # Latency: slot 0 holds the newest action, slot k the action from k control steps ago
        self._action_history = torch.zeros(
            self.num_envs, self.cfg.max_delay_steps + 1, self.action_dim, device=self.device
        )
        self._delay = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._env_index = torch.arange(self.num_envs, device=self.device)
        self._reset_delay(slice(None))

    @property
    def action_dim(self) -> int:
        return 2  # [steering, throttle]

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw_actions

    @property
    def prev_raw_actions(self) -> torch.Tensor:
        return self._prev_raw_actions

    @property
    def delta_actions(self) -> torch.Tensor:
        return self._raw_actions - self._prev_raw_actions

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._processed_actions

    def process_actions(self, actions: torch.Tensor):
        self._prev_raw_actions[:] = self._raw_actions
        self._raw_actions[:] = actions
        self._action_history = torch.roll(self._action_history, shifts=1, dims=1)
        self._action_history[:, 0] = actions
        delayed = self._action_history[self._env_index, self._delay]
        self._processed_actions = torch.clamp(delayed, -1.0, 1.0)

        steer_action = self._processed_actions[:, 0:1]  # [-1.0, 1.0]
        throttle_action = self._processed_actions[:, 1:2]  # [-1.0, 1.0]

        # Steering angle target in radians with servo rate limiting and EMA low-pass filtering
        target_steer = steer_action * self.cfg.max_steer_angle + self.cfg.steer_trim
        alpha = self.cfg.steer_filter_alpha
        filtered_steer = (1.0 - alpha) * self._current_steer + alpha * target_steer

        # Enforce physical servo slew rate limit
        max_steer_delta = self.cfg.max_steer_rate * self._env.step_dt
        steer_delta = torch.clamp(
            filtered_steer - self._current_steer, -max_steer_delta, max_steer_delta
        )
        self._current_steer = self._current_steer + steer_delta
        self._steer_targets = self._current_steer.repeat(1, len(self._steer_joint_ids))

        # Smooth throttle transitions to eliminate longitudinal jerking
        max_throttle_delta = self.cfg.max_throttle_rate * self._env.step_dt
        throttle_delta = torch.clamp(
            throttle_action - self._current_throttle,
            -max_throttle_delta,
            max_throttle_delta,
        )
        self._current_throttle = self._current_throttle + throttle_delta

        # Forward speed mapping: [-1, 1] -> [min_speed, max_speed]
        speed = (
            0.5
            * (self._current_throttle + 1.0)
            * (self.cfg.max_speed - self.cfg.min_speed)
            + self.cfg.min_speed
        )
        target_omega = speed / self.cfg.wheel_radius  # (num_envs, 1) rad/s

        # In official NVIDIA Leatherback, both left and right wheels rotate with positive velocity for forward motion
        self._left_wheel_targets = target_omega.repeat(1, len(self._left_wheel_ids))
        self._right_wheel_targets = target_omega.repeat(1, len(self._right_wheel_ids))

    def apply_actions(self):
        # Apply front wheel steering angles (position control)
        self._asset.set_joint_position_target_index(
            target=self._steer_targets, joint_ids=self._steer_joint_ids
        )
        # Apply 4-wheel drive velocities (velocity control)
        self._asset.set_joint_velocity_target_index(
            target=self._left_wheel_targets, joint_ids=self._left_wheel_ids
        )
        self._asset.set_joint_velocity_target_index(
            target=self._right_wheel_targets, joint_ids=self._right_wheel_ids
        )

    def _reset_delay(self, env_ids: torch.Tensor | slice) -> None:
        """Pick each reset env's latency and clear its action history."""
        count = self.num_envs if isinstance(env_ids, slice) else len(env_ids)
        self._delay[env_ids] = torch.randint(0, self.cfg.max_delay_steps + 1, (count,), device=self.device)
        # the car spawns stopped and straight: steer 0, throttle -1 (= min_speed), not 0 (= half speed)
        self._action_history[env_ids] = torch.tensor([0.0, -1.0], device=self.device)

    def reset(self, env_ids: torch.Tensor | None = None):
        self._reset_delay(slice(None) if env_ids is None else env_ids)
        if env_ids is None:
            self._raw_actions.zero_()
            self._prev_raw_actions.zero_()
            self._processed_actions.zero_()
            self._current_steer.zero_()
            self._current_throttle.fill_(-1.0)
        else:
            self._raw_actions[env_ids] = 0.0
            self._prev_raw_actions[env_ids] = 0.0
            self._processed_actions[env_ids] = 0.0
            self._current_steer[env_ids] = 0.0
            self._current_throttle[env_ids] = -1.0


@configclass
class LeatherbackDriveActionCfg(ActionTermCfg):
    """Configuration for Leatherback continuous Ackermann steering and 4-wheel drive."""

    class_type: type[ActionTerm] = LeatherbackDriveAction

    max_steer_angle: float = 0.45
    """Maximum front knuckle steering angle in radians (default: ~25.8 deg)."""

    max_delay_steps: int = 2
    """Max action latency in control steps, sampled per env at reset (2 steps = 67 ms at 30 Hz)."""

    steer_trim: float = -0.00065
    """Fine steering trim offset in radians to guarantee dead-straight tracking."""

    max_steer_rate: float = 3.0
    """Maximum steering slew rate in rad/s (~170 deg/s, eliminates servo shaking)."""

    steer_filter_alpha: float = 0.30
    """First-order low-pass exponential moving average filter for smooth physical steering."""

    max_throttle_rate: float = 3.0
    """Maximum throttle slew rate per second to prevent abrupt acceleration jerks."""
    """Maximum steering slew rate in rad/s (~340 deg/s, eliminates servo jitter/wobble)."""

    max_speed: float = 4.0
    """Maximum driving speed in m/s (calibrated for stable 4-wheel ground contact without pitch-up)."""

    min_speed: float = 0.0
    """Minimum driving speed in m/s (0.0 prevents moving backwards)."""

    wheel_radius: float = 0.052
    """Effective wheel radius in meters."""
