# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg, RslRlSymmetryCfg
import torch
from tensordict import TensorDict

# joint_names = [
    # 'left_hip_joint',
    # 'right_hip_joint',
    # 'left_knee_joint',
    # 'right_knee_joint',
    # 'left_ankle_joint',
    # 'right_ankle_joint'
    # ]

@configclass
class AbejanoidImitationPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 16
    max_iterations = 30000
    save_interval = 1000
    experiment_name = "abejanoid_v3_imitaion_ppo"
    wandb_project = "abejanoid_v3_imitaion_ppo"
    clip_actions = 30.0
    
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
        value_loss_coef=0.5,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.02,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-4,
        #schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )
