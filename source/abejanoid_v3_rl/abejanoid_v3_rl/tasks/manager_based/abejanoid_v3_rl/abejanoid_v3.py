"""Configuration for the Mujoco Humanoid robot."""

from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.actuators import DCMotorCfg, ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg

# ---- DYNAMIXEL-based motor curves ----
xc330_act = DCMotorCfg(
    joint_names_expr=[
        "right_hip_joint",
        "left_hip_joint",
    ],
    saturation_effort=0.6,
    effort_limit_sim=0.2,
    velocity_limit=13.75,        
    stiffness=80.0,
    damping=2.0,
    #stiffness=1.0,             # was 6.0, now matches v2 xl330_act
    #damping=0.1,                # was 0.05, now matches v2 xl330_act
    viscous_friction=0.0,
    friction=0.0,
    dynamic_friction=0.0,
)

xl330_act = DCMotorCfg(
    joint_names_expr=[
        "right_knee_joint",
        "left_knee_joint",
        "right_ankle_joint",
        "left_ankle_joint",
    ],
    # motor curve (XL330-M288-T @ ~5V)
    saturation_effort=0.52,     # N·m
    effort_limit=0.17,      # N·m (20%目安)
    velocity_limit=10.79,    # rad/s  (103 rpm)
    stiffness=50.0,             # was 6.0, now matches v2 xl330_act
    damping=0.8,                # was 0.05, now matches v2 xl330_act
    #stiffness=1.0,             # was 6.0, now matches v2 xl330_act
    #damping=0.1,                # was 0.05, now matches v2 xl330_act
    viscous_friction=0.0,
    friction=0.0,
    dynamic_friction=0.0,
)

xc330_imp = ImplicitActuatorCfg(
    joint_names_expr=[
        "right_hip_joint",
        "left_hip_joint",
    ],
    effort_limit=0.6,
    velocity_limit=1.0,
    stiffness=80.0,
    damping=2.0,
)

xl330_imp = ImplicitActuatorCfg(
    joint_names_expr=[
        "right_knee_joint",
        "left_knee_joint",
        "right_ankle_joint",
        "left_ankle_joint",
    ],
    effort_limit=0.6,
    velocity_limit=1.0,
    stiffness=80.0,
    damping=2.0,
)

ABEJANOID_CFG = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/Robot",
    spawn=sim_utils.UsdFileCfg(
        #usd_path="/home/ubuntu/workspace/src/abejanoid_v3/model/usd/abejanoid_v3_soft_limit.usd",
        #usd_path="/home/ubuntu/workspace/src/abejanoid_v3/abejanoid_v3_rl/model/usd/abejanoid_v3.usd",
        usd_path="/home/ubuntu/workspace/src/abejanoid_v3/model/usd/abejanoid_v3.usd",
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=None,
            max_depenetration_velocity=10.0,
            enable_gyroscopic_forces=True,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True,
            solver_position_iteration_count=4,
            solver_velocity_iteration_count=0,
            sleep_threshold=0.005,
            stabilization_threshold=0.001,
        ),
        copy_from_source=False,
        activate_contact_sensors=True,
    ),
    #init_state=ArticulationCfg.InitialStateCfg(
    #    pos=(0.0, 0.0, 0.189),
    #    joint_pos={
    #        '.*': 0.0,
    #    },
    #),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.185),
        joint_pos={
            'left_hip_joint': -0.22,
            'right_hip_joint': 0.22,
            'left_knee_joint': 0.7,
            'right_knee_joint': -0.7,
            'left_ankle_joint': -0.4,
            'right_ankle_joint': 0.4
        },
    ),
    actuators={
        # 指定ジョイントだけを DCMotor で明示駆動
        "xc330": xc330_act,
        "xl330": xl330_act,
    },
    #soft_joint_pos_limit_factor=0.8,
)
