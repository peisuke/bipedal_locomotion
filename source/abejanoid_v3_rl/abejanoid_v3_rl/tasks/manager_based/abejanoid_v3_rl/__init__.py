# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import gymnasium as gym

from . import agents

##
# Register Gym environments.
##

gym.register(
    id="Template-Abejanoid-Rl-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.abejanoid_v3_rl_env_cfg:AbejanoidRlEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:AbejanoidPPORunnerCfg",
        "rsl_rl_distillation_cfg_entry_point": f"{agents.__name__}.rsl_rl_distillation_cfg:AbejanoidDistillationRunnerCfg",
        "rsl_rl_cfg_finetuning_entry_point": f"{agents.__name__}.rsl_rl_student_ppo_cfg:AbejanoidStudentPPORunnerCfg",
    },
)

gym.register(
    id="Template-Abejanoid-Imitation-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.abejanoid_v3_imitation_env_cfg:AbejanoidImitationEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_imitation_cfg:AbejanoidImitationPPORunnerCfg",
    },
)

gym.register(
    id="Template-Abejanoid-Rl-Old-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.abejanoid_v3_rl_env_old_cfg:AbejanoidRlEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_old_cfg:AbejanoidPPORunnerCfg",
    },
)

gym.register(
    id="Template-Abejanoid-Rl-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.abejanoid_v3_rl_env_cfg:AbejanoidRlEnvPlayCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:AbejanoidPPORunnerCfg",
    },
)
