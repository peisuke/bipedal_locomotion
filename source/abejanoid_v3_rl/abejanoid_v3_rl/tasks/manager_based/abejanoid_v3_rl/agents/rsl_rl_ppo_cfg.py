# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg, RslRlSymmetryCfg
import torch
from tensordict import TensorDict

# joint_names = ['left_hip_joint', 'right_hip_joint', 'left_knee_joint', 'right_knee_joint', 'left_ankle_joint', 'right_ankle_joint']

def get_mirror_observation(obs):
    """Mirror observations for left-right symmetry.
    
    Observation structure (42 dimensions total):
    [0]     base_height         (1D)
    [1-3]   base_lin_vel       (3D: x,y,z)  
    [4-6]   base_ang_vel       (3D: x,y,z)
    [7-8]   base_yaw_roll      (2D: yaw,roll)
    [9]     base_angle_to_target (1D)
    [10]    base_up_proj       (1D)
    [11]    base_heading_proj  (1D)
    [12-17] joint_pos_norm     (6D: L1,R1,L2,R2,L3,R3)
    [18-23] joint_vel_rel      (6D: L1,R1,L2,R2,L3,R3)
    [24-35] feet_body_forces   (12D: L_fx,L_fy,L_fz,L_mx,L_my,L_mz,R_fx,R_fy,R_fz,R_mx,R_my,R_mz)
    [36-41] actions            (6D: L1,R1,L2,R2,L3,R3)
    """
    flipped_obs = obs.clone()
    o = flipped_obs["policy"].clone()
    f = flipped_obs["policy"].clone()

    # Base linear velocity: negate Y (lateral)
    f[:,2] = -o[:,2]     # base_lin_vel_y
    
    # Base angular velocity: negate X (roll) and Z (yaw), Y (pitch) stays same
    f[:,4] = -o[:,4]     # base_ang_vel_x (roll rate)
    # f[:,5] = o[:,5]    # base_ang_vel_y (pitch rate) - stays the same (no change needed)
    f[:,6] = -o[:,6]     # base_ang_vel_z (yaw rate)
    
    # Base orientation: negate yaw and roll
    f[:,7] = -o[:,7]     # yaw
    f[:,8] = -o[:,8]     # roll
    
    # Base angle to target: negate
    f[:,9] = -o[:,9]     # angle_to_target

    # Joint positions: swap left-right with sign flip
    # Original: [L1,R1,L2,R2,L3,R3] -> Mirrored: [-R1,-L1,-R2,-L2,-R3,-L3]
    f[:,12] = -o[:,13]   # L1 = -R1
    f[:,13] = -o[:,12]   # R1 = -L1  
    f[:,14] = -o[:,15]   # L2 = -R2
    f[:,15] = -o[:,14]   # R2 = -L2
    f[:,16] = -o[:,17]   # L3 = -R3
    f[:,17] = -o[:,16]   # R3 = -L3
    
    # Joint velocities: swap left-right with sign flip
    f[:,18] = -o[:,19]   # L1_vel = -R1_vel
    f[:,19] = -o[:,18]   # R1_vel = -L1_vel
    f[:,20] = -o[:,21]   # L2_vel = -R2_vel
    f[:,21] = -o[:,20]   # R2_vel = -L2_vel
    f[:,22] = -o[:,23]   # L3_vel = -R3_vel
    f[:,23] = -o[:,22]   # R3_vel = -L3_vel

    # Contact forces: swap left-right feet with appropriate sign changes
    # Left foot forces [24-29]: fx,fy,fz,mx,my,mz
    # Right foot forces [30-35]: fx,fy,fz,mx,my,mz
    # Mirror: Left <- -Right, Right <- -Left (negate Y components for lateral symmetry)
    
    # Left foot <- Right foot (with sign flips)
    f[:,24] = o[:,30]    # L_fx = R_fx (negate lateral force)
    f[:,25] = -o[:,31]   # L_fy = -R_fy (keep medial force)
    f[:,26] = o[:,32]    # L_fz = R_fz (keep vertical force)
    f[:,27] = -o[:,33]   # L_mx = -R_mx (negate roll moment)
    f[:,28] = o[:,34]    # L_my = R_my (keep pitch moment)  
    f[:,29] = -o[:,35]   # L_mz = -R_mz (keep yaw moment)
    
    # Right foot <- Left foot (with sign flips)
    f[:,30] = o[:,24]    # R_fx = L_fx (negate lateral force)
    f[:,31] = -o[:,25]   # R_fy = -L_fy (keep medial force)
    f[:,32] = o[:,26]    # R_fz = L_fz (keep vertical force)
    f[:,33] = -o[:,27]   # R_mx = -L_mx (negate roll moment)
    f[:,34] = o[:,28]    # R_my = L_my (keep pitch moment)
    f[:,35] = -o[:,29]   # R_mz = -L_mz (keep yaw moment)

    # Previous actions: swap left-right with sign flip  
    f[:,36] = -o[:,37]   # prev_L1 = -prev_R1
    f[:,37] = -o[:,36]   # prev_R1 = -prev_L1
    f[:,38] = -o[:,39]   # prev_L2 = -prev_R2
    f[:,39] = -o[:,38]   # prev_R2 = -prev_L2
    f[:,40] = -o[:,41]   # prev_L3 = -prev_R3
    f[:,41] = -o[:,40]   # prev_R3 = -prev_L3
    
    flipped_obs.set_("policy", f)
    return flipped_obs

def get_mirror_actions(actions: torch.Tensor) -> torch.Tensor:
    """Mirror actions for left-right symmetry.
    
    Left-right mirror means swapping left and right joints:
    - Original: [left=-10°, right=30°] 
    - Mirrored: [left=-30°, right=10°] (swap values, keep as is)
    
    This is equivalent to swapping left=30° and right=-10°
    
    Joint order: [left_hip_joint, right_hip_joint, left_knee_joint, right_knee_joint, left_ankle_joint, right_ankle_joint]
    """
    if actions is None:
        return None

    _actions = torch.clone(actions)
    flip_actions = torch.zeros_like(_actions)

    # Swap left and right WITH sign change
    # Left joints: positive = forward
    # Right joints: positive = backward (opposite!)
    # So we need to negate when swapping
    flip_actions[..., 0] = -_actions[..., 1]  # left_hip_joint = -right_hip_joint
    flip_actions[..., 1] = -_actions[..., 0]  # right_hip_joint = -left_hip_joint
    flip_actions[..., 2] = -_actions[..., 3]  # left_knee_joint = -right_knee_joint
    flip_actions[..., 3] = -_actions[..., 2]  # right_knee_joint = -left_knee_joint
    flip_actions[..., 4] = -_actions[..., 5]  # left_ankle_joint = -right_ankle_joint
    flip_actions[..., 5] = -_actions[..., 4]  # right_ankle_joint = -left_ankle_joint

    return flip_actions


def data_augmentation_func(env, obs, actions):
    mirror_obs_batch = None
    mirror_actions_batch = None

    if obs is not None:
        mirror_obs = get_mirror_observation(obs)
        mirror_obs_batch = TensorDict.cat([obs, mirror_obs], dim=0)

    if actions is not None:
        mirror_actions = get_mirror_actions(actions)
        mirror_actions_batch = torch.cat([actions, mirror_actions], dim=0)

    return mirror_obs_batch, mirror_actions_batch


@configclass
class AbejanoidPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 50000
    save_interval = 1000
    experiment_name = "abejanoid_v3_rl"
    wandb_project = "abejanoid_v3"
    clip_actions = 10.0
    
    obs_groups = {"policy": ["policy"], "critic": ["policy"]}
    
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_obs_normalization=True,
        critic_obs_normalization=True,
        actor_hidden_dims=[128, 128, 128],
        critic_hidden_dims=[128, 128, 128],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.02,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=3.0e-4,
        # schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        #symmetry_cfg = RslRlSymmetryCfg(
        #    use_data_augmentation=True,
        #    use_mirror_loss=True,
        #    mirror_loss_coeff=3.0,
        #    data_augmentation_func=data_augmentation_func,
        #)
    )
