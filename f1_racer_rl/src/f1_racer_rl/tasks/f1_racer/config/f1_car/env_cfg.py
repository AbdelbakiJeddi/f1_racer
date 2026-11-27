# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Environment configuration for the Leatherback F1 racing car task."""

from isaaclab_visualizers.kit import KitVisualizerCfg

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.physics import PhysxAutoCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import TiledCameraCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import GaussianNoiseCfg
from isaaclab_ov.physics import OvPhysxCfg
from isaaclab_physx.physics import PhysxCfg

from isaaclab_tasks.utils import PresetCfg

from f1_racer_rl.assets import F1_RACER_RL_ASSETS_DIR, LEATHERBACK_CFG

from ... import mdp

##
# Physics Presets
##


@configclass
class F1RacerPhysicsCfg(PresetCfg):
    """Physics presets for the F1 Racer environment."""

    isaacsim_physx: PhysxCfg = PhysxCfg()
    ovphysx: OvPhysxCfg = OvPhysxCfg()
    physx: PhysxAutoCfg = PhysxAutoCfg(isaacsim_physx=isaacsim_physx, ovphysx=ovphysx)
    default: PhysxAutoCfg = physx


##
# Scene Definition
##


@configclass
class F1RacerSceneCfg(InteractiveSceneCfg):
    """Configuration for the F1 Racer racing arena scene."""

    # Dark tarmac ground plane
    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(
            size=(500.0, 500.0),
            color=(0.12, 0.12, 0.12),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=2.5,
                dynamic_friction=2.0,
                restitution=0.0,
            ),
        ),
    )

    # Standalone racing corridor boundary ribbons
    track = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Track",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(F1_RACER_RL_ASSETS_DIR / "track.usd"),
            visible=True,
        ),
    )

    # Leatherback racing car articulation
    robot: ArticulationCfg = LEATHERBACK_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

    # Forward-facing onboard camera mounted on the chassis nose looking along the track
    camera: TiledCameraCfg = TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/Rigid_Bodies/Chassis/front_camera",
        offset=TiledCameraCfg.OffsetCfg(
            pos=(35.0, 0.0, 15.0),
            rot=(0.0, 0.130526, 0.0, 0.991445),
            convention="world",
        ),
        spawn=sim_utils.PinholeCameraCfg(focal_length=12.0, horizontal_aperture=20.955),
        data_types=["rgb"],
        width=128,
        height=128,
        update_period=0.0,
    )

    # Lighting: balanced dome ambient + angled distant sunlight to prevent camera glare
    dome_light = AssetBaseCfg(
        prim_path="/World/DomeLight",
        spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=600.0),
    )

    sun_light = AssetBaseCfg(
        prim_path="/World/SunLight",
        spawn=sim_utils.DistantLightCfg(
            color=(1.0, 0.98, 0.92),
            intensity=1000.0,
            angle=0.53,
        ),
        init_state=AssetBaseCfg.InitialStateCfg(
            rot=(0.65328, 0.27060, 0.27060, 0.65328),
        ),
    )


##
# MDP Settings
##


@configclass
class ActionsCfg:
    """Action specifications for the MDP."""

    # Continuous Ackermann steering + 4-wheel drive velocity targets
    drive = mdp.LeatherbackDriveActionCfg(
        asset_name="robot",
        max_steer_angle=0.45,
        max_speed=3.0,
        min_speed=0.0,
    )


@configclass
class ObservationsCfg:
    """Observation specifications for state-based RL."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Observations for policy (Actor: vision-extracted track errors + vehicle dynamics)."""

        # noise stands in for detector error the sim does not produce (blur, worn paint, glare)
        vision_state = ObsTerm(
            func=mdp.CarObservations.vision_track_state,
            noise=GaussianNoiseCfg(std=0.02),
            params={
                "sensor_cfg": SceneEntityCfg("camera"),
                "asset_cfg": SceneEntityCfg("robot", joint_names=["Knuckle__Upright__Front_.*"]),
            },
        )

        def __post_init__(self) -> None:
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        """Observations for critic."""

        privileged_state = ObsTerm(
            func=mdp.CarObservations.privileged_track_state,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=["Knuckle__Upright__Front_.*"])},
        )

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class EventCfg:
    """Configuration for reset events and domain randomization."""

    # Reset car root pose onto the track centerline
    reset_pose = EventTerm(
        func=mdp.CarEvents.reset_pose_on_track,
        mode="reset",
        params={
            "random_start_point": True,  # any point on the lap, so no corner is seen more than others
            "lateral_range": 0.2,  # m off the centreline (half width 0.6, wheels at +/-0.14)
            "yaw_noise_range": 0.15,  # rad (~9 deg) off the track direction
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )

    # Reset knuckle steering and wheel rotational velocities
    reset_joints = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "position_range": (0.0, 0.0),
            "velocity_range": (0.0, 0.0),
        },
    )

    # --- Domain randomization: the policy must not depend on one exact car or one exact light ---

    # Tyre grip, once per env at startup (ground: static 2.5 / dynamic 2.0)
    wheel_friction = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (1.6, 2.6),
            "dynamic_friction_range": (1.3, 2.1),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
            "make_consistent": True,
        },
    )

    # Chassis mass +/-15% (battery, sensors), inertia rescaled with it
    chassis_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="Chassis"),
            "mass_distribution_params": (0.85, 1.15),
            "operation": "scale",
        },
    )

    # Light level changes what the yellow mask sees; global lights, so resample on a timer
    lighting = EventTerm(
        func=mdp.CarEvents.randomize_lighting,
        mode="interval",
        interval_range_s=(5.0, 15.0),
        is_global_time=True,
        params={"dome_intensity_range": (350.0, 900.0), "sun_intensity_range": (500.0, 1500.0)},
    )


@configclass
class RewardsCfg:
    """Reward terms for path centering, forward racing, and lap completion."""

    # (1) Primary task: Gaussian reward for remaining centered between boundary lines
    centering = RewTerm(func=mdp.CarRewards.centering, weight=1.0, params={"std": 0.25})


    # (2) Speed: velocity projected along the track tangent (m/s)
    progress = RewTerm(func=mdp.CarRewards.forward_progress, weight=2.0)

    # (3) Heading: alignment of car with track tangent direction
    heading = RewTerm(func=mdp.CarRewards.heading_alignment, weight=0.5)

    # (4) Penalty for slow runs (speed along tangent below 1.5 m/s)
    slow_speed = RewTerm(func=mdp.slow_speed_penalty, weight=-1.0, params={"min_speed": 1.5})

    # (6) Penalty for straying close to or outside the boundary ribbons
    boundary = RewTerm(
        func=mdp.CarRewards.boundary_penalty,
        weight=-2.0,
        params={"margin_threshold": 0.50},
    )

    # (7) Action smoothness: penalize physical knuckle angular velocity (wheel shaking)
    steering_smoothness = RewTerm(
        func=mdp.CarRewards.steering_smoothness,
        weight=-0.15,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=["Knuckle__Upright__Front_.*"])},
    )

    # (8) Action rate: penalize rapid back-and-forth steering action jitter
    steering_rate = RewTerm(
        func=mdp.CarRewards.steering_rate,
        weight=-0.1,
    )


@configclass
class TerminationsCfg:
    """Termination terms for the MDP."""

    # (1) Episode timeout
    time_out = DoneTerm(func=mdp.time_out, time_out=True)

    # (2) Off-track: ends the episode when any wheel touches a boundary line
    off_track = DoneTerm(func=mdp.CarTerminations.off_track, params={"line_thickness": 0.08})

    # (3) Vehicle rollover or flip
    rollover = DoneTerm(func=mdp.CarTerminations.rollover, params={"max_tilt_rad": 0.785})

    # (4) Full turn / lap completed
    lap_completed = DoneTerm(func=mdp.lap_completed)


##
# Environment Configuration
##


@configclass
class F1RacerEnvCfg(ManagerBasedRLEnvCfg):
    """Configuration for the Leatherback F1 Racer environment."""

    # Simulation settings
    sim: sim_utils.SimulationCfg = sim_utils.SimulationCfg(
        dt=1.0 / 120.0,
        render_interval=4,
        physics=PhysxCfg(),
    )

    # Scene settings (isolated parallel environments)
    scene: F1RacerSceneCfg = F1RacerSceneCfg(num_envs=32, env_spacing=40.0)

    # MDP specifications
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    events: EventCfg = EventCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    def __post_init__(self) -> None:
        """Post initialization."""
        # 120 Hz physics with decimation=4 -> 30 Hz control
        self.decimation = 4
        self.episode_length_s = 40.0

        # Free overview camera letting the user look at all environments and freely navigate the viewport
        self.sim.default_visualizer_cfg = KitVisualizerCfg(
            eye=(25.0, 15.0, 12.0),
            lookat=(15.0, 5.0, 0.0),
            origin_type="world",
        )
        self.viewer.origin_type = "world"
        self.viewer.eye = (25.0, 15.0, 12.0)
        self.viewer.lookat = (15.0, 5.0, 0.0)
