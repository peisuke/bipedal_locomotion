# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import (
    RslRlDistillationAlgorithmCfg,
    RslRlDistillationRunnerCfg,
    RslRlDistillationStudentTeacherCfg,
)


@configclass
class AbejanoidDistillationRunnerCfg(RslRlDistillationRunnerCfg):
    """Configuration for distillation runner for Abejanoid robot."""
    
    num_steps_per_env = 24
    max_iterations = 30000
    save_interval = 1000
    experiment_name = "abejanoid_v3_rl"  # Same as teacher model
    run_name = "distillation"  # Will append to timestamp
    wandb_project = "abejanoid_v3_distillation"
    clip_actions = 10.0
    
    # Define observation groups for distillation
    # Student uses reduced observation set (no force sensors)
    # Teacher uses full observation set (including force sensors)
    obs_groups = {"policy": ["student"], "teacher": ["policy"]}
    
    policy = RslRlDistillationStudentTeacherCfg(
        init_noise_std=1.0,
        noise_std_type="scalar",
        student_obs_normalization=True,
        teacher_obs_normalization=True,
        
        # Student network (smaller for deployment)
        student_hidden_dims=[128, 128, 128],
        
        # Teacher network (same as trained PPO model)
        teacher_hidden_dims=[128, 128, 128],
        
        activation="elu",
    )
    
    algorithm = RslRlDistillationAlgorithmCfg(
        num_learning_epochs=8,
        learning_rate=1.0e-4,
        gradient_length=15,
        max_grad_norm=1.0,
        optimizer="adam",
        loss_type="mse",
    )
