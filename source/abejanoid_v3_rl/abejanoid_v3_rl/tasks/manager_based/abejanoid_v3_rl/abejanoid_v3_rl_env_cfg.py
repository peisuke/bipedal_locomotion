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
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise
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
        scale=1.0 # DC motor: much higher scale for stronger actions
        #scale=0.3 # DC motor: much higher scale for stronger actions
    )
    xl330_effort = mdp.JointEffortActionCfg(
        asset_name="robot",
        joint_names=[
            "left_knee_joint",
            "right_knee_joint",  
            "left_ankle_joint",
            "right_ankle_joint",
        ],
        scale=1.0 # DC motor: much higher scale for stronger actions
        #scale=0.2 # DC motor: much higher scale for stronger actions
    )


@configclass
class ObservationsCfg:
    """Observation specifications for the MDP."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Observations for policy group."""

        base_height = ObsTerm(func=mdp.base_pos_z, noise=Unoise(n_min=-0.0005, n_max=0.0005))
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel, noise=Unoise(n_min=-0.03, n_max=0.03))
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.25, noise=Unoise(n_min=-0.04, n_max=0.04))
        base_yaw_roll = ObsTerm(func=mdp.base_yaw_roll, noise=Unoise(n_min=-0.02, n_max=0.02))
        base_angle_to_target = ObsTerm(func=mdp.base_angle_to_target, params={"target_pos": (1000.0, 0.0, 0.0)})
        base_up_proj = ObsTerm(func=mdp.base_up_proj, noise=Unoise(n_min=-0.006, n_max=0.006))
        base_heading_proj = ObsTerm(func=mdp.base_heading_proj, params={"target_pos": (1000.0, 0.0, 0.0)})
        joint_pos_norm = ObsTerm(func=mdp.joint_pos_limit_normalized, noise=Unoise(n_min=-0.02, n_max=0.02))
        joint_vel_rel = ObsTerm(func=mdp.joint_vel_rel, scale=0.1, noise=Unoise(n_min=-0.05, n_max=0.05))
        feet_body_forces = ObsTerm(
            func=mdp.body_incoming_wrench,
            scale=0.01,
            params={"asset_cfg": SceneEntityCfg("robot", body_names=["left_motor_1", "right_motor_1"])},  # v2と同じLeft, Right順に修正
        )
        actions = ObsTerm(func=mdp.last_action)
        #clock = ObsTerm(func=mdp.clock, params={"cycle_time": 0.64})

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class StudentCfg(ObsGroup):
        """Observations for student policy - IMU-based sensors only."""

        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.25, noise=Unoise(n_min=-0.04, n_max=0.04))
        base_yaw_roll = ObsTerm(func=mdp.base_yaw_roll, noise=Unoise(n_min=-0.02, n_max=0.02))
        joint_pos_norm = ObsTerm(func=mdp.joint_pos_limit_normalized, noise=Unoise(n_min=-0.02, n_max=0.02))
        joint_vel_rel = ObsTerm(func=mdp.joint_vel_rel, scale=0.1, noise=Unoise(n_min=-0.05, n_max=0.05))
        #base_ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.25)
        #base_yaw_roll = ObsTerm(func=mdp.base_yaw_roll)
        #joint_pos_norm = ObsTerm(func=mdp.joint_pos_limit_normalized)
        #joint_vel_rel = ObsTerm(func=mdp.joint_vel_rel, scale=0.1)
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    # observation groups
    policy: PolicyCfg = PolicyCfg()
    student: StudentCfg = StudentCfg()
    
    def use_student_as_policy(self):
        """Switch policy group to use student observations."""
        self.policy = self.student



@configclass
class EventCfg:
    """Configuration for events."""
    # startup
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.8, 1.2),
            "dynamic_friction_range": (0.6, 1.0),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
        },
    )    
    
    add_base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base_link"),
            "mass_distribution_params": (-0.01, 0.01),
            "operation": "add",
        },
    )

    base_com = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base_link"),
            "com_range": {"x": (-0.001, 0.001), "y": (-0.001, 0.001), "z": (-0.001, 0.001)},
        },
    )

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
    
    # interval
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(5.0, 10.0),
        params={"velocity_range": {"x": (-0.001, 0.001), "y": (-0.001, 0.001)}},
    )

@configclass
class RewardsCfg:
    """Reward terms for the MDP."""

    # (1) Reward for moving forward
    progress = RewTerm(func=mdp.progress_reward, weight=5.0, params={"target_pos": (1000.0, 0.0, 0.0)}) # Enhanced for better forward motion
    
    # (2) Stay alive bonus
    alive = RewTerm(func=mdp.is_alive, weight=1.0) # Restored for stability
    
    # (3) Reward for non-upright posture
    upright = RewTerm(func=mdp.upright_posture_bonus, weight=0.5, params={"threshold": 0.85}) # Restored for stability
    
    # (4) Reward for moving in the right direction
    move_to_target = RewTerm(
        func=mdp.move_to_target_bonus, weight=1.0, params={"threshold": 0.9, "target_pos": (1000.0, 0.0, 0.0)}
    ) # Stricter direction control
    
    # (5) Penalty for large action commands
    lin_vel_z_l2 = RewTerm(func=mdp.lin_vel_z_l2, weight=-2.0)
    ang_vel_xy_l2 = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.0001)
    action_l2 = RewTerm(func=mdp.action_l2, weight=-0.00001)
    #action_l2 = RewTerm(func=mdp.action_l2, weight=-0.001)
    flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=-2.0)
    dof_torques_l2 = RewTerm(
        func=mdp.joint_torques_l2, 
        weight=-1.0e-3
    )
    dof_acc_l2 = RewTerm(
        func=mdp.joint_acc_l2,
        weight=-1.0e-9
    )
    
    #gait_phase_reward = RewTerm(
    #    func=mdp.gait_phase_reward,
    #    weight=5.0,
    #    params={
    #        "asset_cfg": SceneEntityCfg("robot", body_names=[
    #            "left_foot", "right_foot"
    #        ]),
    #        "sensor_cfg": SceneEntityCfg("contact_forces", body_names=[
    #            "left_foot", "right_foot"
    #        ]),
    #        "phase_offset": 0.5,
    #    },
    #)
    
    # Target speed tracking reward (based on analysis of good trajectory)
    #target_speed_tracking = RewTerm(func=mdp.target_speed_tracking_reward, weight=5.0, params={"target_speed": 0.358})
    
    # Reference height reward (based on reference trajectory distribution)
    #reference_height = RewTerm(func=mdp.reference_height_reward, weight=2.0, params={"target_height": 0.1709, "target_std": 0.008})

    #dof_pos_limits = RewTerm(
    #    func=mdp.joint_pos_limits,
    #    weight=-1.0,
    #    params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*"])},
    #)
    
    # Reward for single foot contact (proper walking gait)
    #single_legs_contact = RewTerm(
    #    func=mdp.single_foot_contact_reward,
    #    weight=1.0,  # Reward for single foot contact (proper walking gait)
    #    params={
    #        "sensor_cfg": SceneEntityCfg("contact_forces", body_names=[
    #            "right_foot", "left_foot"
    #        ])
    #    },
    #)
    #
    #jump_penalty = RewTerm(
    #    func=mdp.jump_penalty,
    #    weight=-5.0,  # Reward for single foot contact (proper walking gait)
    #    params={
    #        "sensor_cfg": SceneEntityCfg("contact_forces", body_names=[
    #            "right_foot", "left_foot"
    #        ])
    #    },
    #)

    #feet_air_time = RewTerm(
    #    func=mdp.feet_air_time,
    #    weight=2.0,
    #    params={
    #        "sensor_cfg": SceneEntityCfg("contact_forces", body_names=[
    #            "left_foot", "right_foot"
    #        ]),
    #        "threshold": 0.3,
    #    },
    #) # Original air time reward - commented out
    
    feet_air_time_positive_biped = RewTerm(
        func=mdp.feet_air_time_positive_biped,
        weight=4.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=[
                "left_foot", "right_foot"
            ]),
            "threshold": 0.4,
        },
    )
    
    feet_slide = RewTerm(
        func=mdp.feet_slide,
        weight=-2.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=[
                "left_foot", "right_foot"
            ]),
            "asset_cfg": SceneEntityCfg("robot", body_names=[
                "left_foot", "right_foot"
            ]),
        },
    )   
    
    termination_penalty = RewTerm(func=mdp.is_terminated, weight=-200.0)
    
    ## 新しい条件付き空中時間報酬 - 片足接地時のみ適用
    #single_support_air_time = RewTerm(
    #    func=mdp.conditional_feet_air_time,
    #    weight=4.0,
    #    params={
    #        "sensor_cfg": SceneEntityCfg("contact_forces", body_names=[
    #            "right_foot", "left_foot"
    #        ]),
    #        "threshold": 0.3,
    #    },
    #)
    
    # 一定の範囲を超えたらペナルティを与える
    feet_x_range = RewTerm(
        func=mdp.feet_x_range_penalty,
        weight=-2.0,
        params={
            "left_x_range": (-0.08, 0.04),   # 左足X範囲 (参照軌跡 mean±2std)
            "right_x_range": (-0.08, 0.04),  # 右足X範囲 (参照軌跡 mean±2std)
        },
    )

@configclass
class TerminationsCfg:
    """Termination terms for the MDP."""

    # (1) Terminate if the episode length is exceeded
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    
    # (2) Terminate if the robot falls
    torso_height = DoneTerm(func=mdp.root_height_below_minimum, params={"minimum_height": 0.10}) # DC motor: more lenient termination
    
    # (3) Terminate if any joint position is out of limits
    #joint_pos_out_of_limit = DoneTerm(func=mdp.joint_pos_out_of_limit)


##
# Environment configuration
##


@configclass
class AbejanoidRlEnvCfg(ManagerBasedRLEnvCfg):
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
        self.decimation = 8
        #self.decimation = 6
        self.episode_length_s = 20
        # viewer settings
        self.viewer.eye = (4.0, 0.0, 3.0)
        # simulation settings
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        
        self.scene.contact_forces.update_period = self.sim.dt


@configclass
class AbejanoidRlEnvPlayCfg(AbejanoidRlEnvCfg):
    def __post_init__(self):
        # post init of parent
        super().__post_init__()

        # make a smaller scene for play
        self.scene.num_envs = 64
        
        # remove random pushing
        self.events.push_robot = None