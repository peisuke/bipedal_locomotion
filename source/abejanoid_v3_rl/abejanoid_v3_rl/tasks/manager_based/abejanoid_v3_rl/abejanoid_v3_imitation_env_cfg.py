# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import math

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass

from . import mdp

##
# Pre-defined configs
##

from .abejanoid_v3 import ABEJANOID_CFG

##
# Scene definition
##


@configclass
class AbejanoidRlSceneCfg(InteractiveSceneCfg):
    """Configuration for a cart-pole scene."""

    # terrain
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0, restitution=0.0),
        debug_vis=False,
    )

    # robot
    robot: ArticulationCfg = ABEJANOID_CFG.replace(
        prim_path="{ENV_REGEX_NS}/Robot"
    )

    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*_foot",  # Only track feet contacts
        history_length=3,
        track_air_time=True
    )
    # lights
    dome_light = AssetBaseCfg(
        prim_path="/World/DomeLight",
        spawn=sim_utils.DomeLightCfg(color=(0.9, 0.9, 0.9), intensity=500.0),
    )


##
# MDP settings
##


@configclass
class ActionsCfg:
    """Action specifications for the MDP."""
    xc330_effort = mdp.JointEffortActionCfg(
       asset_name="robot",
        joint_names=[
            "left_hip_joint",
            "right_hip_joint",
        ],
        scale=100.0 # DC motor: much higher scale for stronger actions
    )
    xl330_effort = mdp.JointEffortActionCfg(
        asset_name="robot",
        joint_names=[
            "left_knee_joint",
            "right_knee_joint",  
            "left_ankle_joint",
            "right_ankle_joint",
        ],
        scale=100.0 # DC motor: much higher scale for stronger actions
    )


@configclass
class ObservationsCfg:
    """Observation specifications for the MDP."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Observations for policy group."""

        base_height = ObsTerm(func=mdp.base_pos_z)
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.25)
        base_yaw_roll = ObsTerm(func=mdp.base_yaw_roll)
        base_angle_to_target = ObsTerm(func=mdp.base_angle_to_target, params={"target_pos": (1000.0, 0.0, 0.0)})
        base_up_proj = ObsTerm(func=mdp.base_up_proj)
        base_heading_proj = ObsTerm(func=mdp.base_heading_proj, params={"target_pos": (1000.0, 0.0, 0.0)})
        joint_pos_norm = ObsTerm(func=mdp.joint_pos_limit_normalized)
        joint_vel_rel = ObsTerm(func=mdp.joint_vel_rel, scale=0.1)
        feet_body_forces = ObsTerm(
            func=mdp.body_incoming_wrench,
            scale=0.01,
            params={"asset_cfg": SceneEntityCfg("robot", body_names=["left_motor_1", "right_motor_1"])},  # v2と同じLeft, Right順に修正
        )
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    # observation groups
    policy: PolicyCfg = PolicyCfg()
    
    def use_student_as_policy(self):
        """Switch policy group to use student observations."""
        self.policy = self.student



@configclass
class EventCfg:
    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={"pose_range": {"z": (0.00, 0.02)}, "velocity_range": {}},
    )

    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={
            "position_range": (0.05, 0.05),
            "velocity_range": (-0.05, 0.05),
        },
    )
    

@configclass
class RewardsCfg:
    """Reward terms for the MDP."""

    # (2) Stay alive bonus
    alive = RewTerm(func=mdp.is_alive, weight=2.0) # Restored for stability
    
    # (3) Reward for non-upright posture
    upright = RewTerm(func=mdp.upright_posture_bonus, weight=0.5, params={"threshold": 0.85}) # Restored for stability
    
    # (5) Penalty for large action commands
    action_l2 = RewTerm(func=mdp.action_l2, weight=-0.0001) # DC motor: reduced action penalty
    
    # (6) Penalty for energy consumption
    energy = RewTerm(
        func=mdp.power_consumption,
        weight=-0.0001,
        params={
            "gear_ratio": {
                "right_hip_joint": 4.5,
                "right_knee_joint": 2.25,
                "right_ankle_joint": 2.25,
                "left_hip_joint": 4.5,
                "left_knee_joint": 2.25,
                "left_ankle_joint": 2.25,
            }
        },
    ) # DC motor: much reduced energy penalty
    
    link_rel_imit = RewTerm(
        func=mdp.link_relative_position_imitation_reward,
        weight=20.0,  # ここは外側の大域 weight（まずは小さめに）
        params={
            "data_path": "logs/rsl_rl/abejanoid_v3_rl/2025-11-26_11-08-28/saved_actions_59999.pt",
            "reference_env_id": 0,
            "reference_episode_id": 0,
            "important_link_indices": [17, 18],
            "x_scale": 1.0,
        },
    )
    
@configclass
class TerminationsCfg:
    """Termination terms for the MDP."""

    # (1) Terminate if the episode length is exceeded
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    
    # (2) Terminate if the robot falls
    torso_height = DoneTerm(func=mdp.root_height_below_minimum, params={"minimum_height": 0.10}) # DC motor: more lenient termination

    # (3) Imitation learning specific termination (not used in RL)
    imitation = DoneTerm(
        func=mdp.link_relative_position_imitation, 
        params={
            "data_path": "logs/rsl_rl/abejanoid_v3_rl/2025-11-26_11-08-28/saved_actions_59999.pt",
            "reference_env_id": 0,
            "reference_episode_id": 0,
            "important_link_indices": [17, 18],
            "x_scale": 1.0,
            "max_distance": 0.06
        }
    )


##
# Environment configuration
##


@configclass
class AbejanoidImitationEnvCfg(ManagerBasedRLEnvCfg):
    # Scene settings
    scene: AbejanoidRlSceneCfg = AbejanoidRlSceneCfg(num_envs=4096, env_spacing=1.0)
    # Basic settings
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    events: EventCfg = EventCfg()
    # MDP settings
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    # Post initialization
    def __post_init__(self) -> None:
        """Post initialization."""
        # general settings
        self.decimation = 2
        self.episode_length_s = 10
        # viewer settings
        self.viewer.eye = (4.0, 0.0, 3.0)
        # simulation settings
        self.sim.dt = 1 / 120
        self.sim.render_interval = self.decimation

        self.sim.physx.bounce_threshold_velocity = 0.2

        # default friction material
        self.sim.physics_material.static_friction = 1.0
        self.sim.physics_material.dynamic_friction = 1.0
        self.sim.physics_material.restitution = 0.0

        self.scene.contact_forces.update_period = self.sim.dt


