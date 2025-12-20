# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils
import isaaclab.utils.string as string_utils
from isaaclab.assets import Articulation
from isaaclab.sensors import ContactSensor
from isaaclab.managers import ManagerTermBase, RewardTermCfg, SceneEntityCfg
from isaaclab.utils.math import wrap_to_pi
from isaaclab.utils.math import quat_apply_inverse


from . import observations as obs

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def upright_posture_bonus(
    env: ManagerBasedRLEnv, threshold: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Reward for maintaining an upright posture."""
    up_proj = obs.base_up_proj(env, asset_cfg).squeeze(-1)
    return (up_proj > threshold).float()


def move_to_target_bonus(
    env: ManagerBasedRLEnv,
    threshold: float,
    target_pos: tuple[float, float, float],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward for moving to the target heading."""
    heading_proj = obs.base_heading_proj(env, target_pos, asset_cfg).squeeze(-1)
    return torch.where(heading_proj > threshold, 1.0, heading_proj / threshold)


def alternating_gait_reward(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces"),
    threshold: float = 0.1
) -> torch.Tensor:
    """Reward for alternating left-right foot contact pattern."""
    
    # get contact sensor data
    contact_sensor: ContactSensor = env.scene[sensor_cfg.name]
    
    # get contact forces - use net_forces_w which is the correct attribute
    contact_forces = contact_sensor.data.net_forces_w  # Shape: [num_envs, num_bodies, 3]
    
    # get contact forces for left and right foot (assuming body order: left_foot, right_foot)
    left_contact_force = contact_forces[:, 0]  # left foot
    right_contact_force = contact_forces[:, 1]  # right foot
    
    # check if feet are in contact (force magnitude > threshold)
    left_contact = torch.norm(left_contact_force, dim=-1) > threshold
    right_contact = torch.norm(right_contact_force, dim=-1) > threshold
    
    # create reward tensor
    reward = torch.zeros(env.num_envs, device=env.device)
    
    # reward alternating contact pattern
    # if only left foot is in contact
    left_only = left_contact & ~right_contact
    # if only right foot is in contact  
    right_only = right_contact & ~left_contact
    
    # reward single foot contact (natural walking)
    reward += left_only.float() * 0.1
    reward += right_only.float() * 0.1
    
    # penalize both feet down simultaneously (less natural)
    both_contact = left_contact & right_contact
    reward -= both_contact.float() * 0.05
    
    # strong penalty for both feet up (jumping/falling)
    no_contact = ~left_contact & ~right_contact
    reward -= no_contact.float() * 0.2
    
    return reward


class progress_reward(ManagerTermBase):
    """Reward for making progress towards the target."""

    def __init__(self, env: ManagerBasedRLEnv, cfg: RewardTermCfg):
        # initialize the base class
        super().__init__(cfg, env)
        # create history buffer
        self.potentials = torch.zeros(env.num_envs, device=env.device)
        self.prev_potentials = torch.zeros_like(self.potentials)

    def reset(self, env_ids: torch.Tensor):
        # extract the used quantities (to enable type-hinting)
        asset: Articulation = self._env.scene["robot"]
        # compute projection of current heading to desired heading vector
        target_pos = torch.tensor(self.cfg.params["target_pos"], device=self.device)
        to_target_pos = target_pos - asset.data.root_pos_w[env_ids, :3]
        # reward terms
        self.potentials[env_ids] = -torch.norm(to_target_pos, p=2, dim=-1) / self._env.step_dt
        self.prev_potentials[env_ids] = self.potentials[env_ids]

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        target_pos: tuple[float, float, float],
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ) -> torch.Tensor:
        # extract the used quantities (to enable type-hinting)
        asset: Articulation = env.scene[asset_cfg.name]
        # compute vector to target
        target_pos = torch.tensor(target_pos, device=env.device)
        to_target_pos = target_pos - asset.data.root_pos_w[:, :3]
        to_target_pos[:, 2] = 0.0
        # update history buffer and compute new potential
        self.prev_potentials[:] = self.potentials[:]
        self.potentials[:] = -torch.norm(to_target_pos, p=2, dim=-1) / env.step_dt

        return self.potentials - self.prev_potentials


class foot_slip_penalty(ManagerTermBase):
    """Penalty for sliding of stance feet along the ground."""

    def __init__(self, env: ManagerBasedRLEnv, cfg: RewardTermCfg):
        super().__init__(cfg, env)

    def reset(self, env_ids: torch.Tensor):
        return

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        contact_sensor_cfg: SceneEntityCfg,
        axis: int = 0,
        vel_threshold: float = 0.05,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ) -> torch.Tensor:
        """
        Penalty for sliding of stance feet along the ground.
        """
        # Get contact sensor data  
        contact_sensor: ContactSensor = env.scene[contact_sensor_cfg.name]
        net_forces = contact_sensor.data.net_forces_w  # (4096, 2, 3)
        contact_norm = torch.linalg.norm(net_forces, dim=-1)  # (4096, 2)
        foot_contact = contact_norm > 1.0  # (4096, 2) bool
        
        # Get foot velocities - extract indices 17 and 18 from body_lin_vel
        asset: Articulation = env.scene[asset_cfg.name]
        body_lin_vel = asset.data.body_lin_vel_w  # (4096, 19, 3)
        
        # Extract foot velocities: [left_foot=17, right_foot=18] -> reorder to [right_foot, left_foot] to match contact sensor
        foot_vel = body_lin_vel[:, [18, 17], :]  # (4096, 2, 3) - [right_foot, left_foot]
        
        # Calculate slip along specified axis
        v = torch.abs(foot_vel[..., axis])  # (4096, 2)
        contact_mask = foot_contact.to(v.dtype)  # (4096, 2)
        v_contact = v * contact_mask  # (4096, 2) - only stance feet
        
        # Ignore small velocities as noise
        slip_amount = torch.clamp(v_contact - vel_threshold, min=0.0)  # (4096, 2)
        
        # Sum slip^2 for both feet
        slip_sq = slip_amount**2  # (4096, 2)
        slip_sum = slip_sq.sum(dim=-1)  # (4096,)
        
        return -slip_sum


class split_stance_penalty(ManagerTermBase):
    """Penalty for maintaining a large split stance with both feet on the ground."""

    def __init__(self, env: ManagerBasedRLEnv, cfg: RewardTermCfg):
        super().__init__(cfg, env)

    def reset(self, env_ids: torch.Tensor):
        return

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        contact_sensor_cfg: SceneEntityCfg,
        max_allow_dist: float = 0.35,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ) -> torch.Tensor:
        """
        Penalty for large split stance with both feet on ground.
        """
        # Get contact sensor data
        contact_sensor: ContactSensor = env.scene[contact_sensor_cfg.name]
        net_forces = contact_sensor.data.net_forces_w  # (4096, 2, 3)
        contact_norm = torch.linalg.norm(net_forces, dim=-1)  # (4096, 2)
        foot_contact = contact_norm > 1.0  # (4096, 2) bool
        
        # Check if both feet are in contact
        both_contact = (foot_contact.sum(dim=-1) == 2)  # (4096,) bool
        
        # Get foot positions - extract indices 17 and 18 from body_pos_w
        asset: Articulation = env.scene[asset_cfg.name]
        body_pos = asset.data.body_pos_w  # (4096, 19, 3)
        
        # Extract foot positions: [left_foot=17, right_foot=18] -> reorder to [right_foot, left_foot] to match contact sensor
        foot_pos = body_pos[:, [18, 17], :]  # (4096, 2, 3) - [right_foot, left_foot]
        x_r = foot_pos[:, 0, 0]  # right foot X
        x_l = foot_pos[:, 1, 0]  # left foot X
        
        # Calculate X distance between feet
        dist = torch.abs(x_r - x_l)  # (4096,)
        excess = torch.clamp(dist - max_allow_dist, min=0.0)  # (4096,)
        
        # Only apply penalty when both feet are in contact
        excess = excess * both_contact.to(excess.dtype)  # (4096,)
        
        return -(excess**2)


class lead_leg_switch_reward(ManagerTermBase):
    """Reward for alternating which leg is leading (ahead in x)."""

    def __init__(self, env: ManagerBasedRLEnv, cfg: RewardTermCfg):
        super().__init__(cfg, env)
        # -1: none, 0: right lead, 1: left lead
        self.lead_leg_state = torch.full(
            (env.num_envs,),
            -1,
            device=env.device,
            dtype=torch.int64,
        )
        # 時間[s]
        self.time_since_switch = torch.zeros(
            env.num_envs,
            device=env.device,
            dtype=torch.float32,
        )

    def reset(self, env_ids: torch.Tensor):
        # エピソードリセットされた env について state を初期化
        self.lead_leg_state[env_ids] = -1
        self.time_since_switch[env_ids] = 0.0

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        contact_sensor_cfg: SceneEntityCfg,     # 互換性のため（使用しない）
        min_step_switch_time: float = 0.2,
        min_lead_dist: float = 0.05,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ) -> torch.Tensor:
        """
        Reward for alternating lead leg switches.
        """
        dt = env.step_dt

        # Get foot positions - extract indices 17 and 18 from body_pos_w
        asset: Articulation = env.scene[asset_cfg.name]
        body_pos = asset.data.body_pos_w  # (4096, 19, 3)
        
        # Extract foot positions: [left_foot=17, right_foot=18] -> reorder to [right_foot, left_foot]
        foot_pos = body_pos[:, [18, 17], :]  # (4096, 2, 3) - [right_foot, left_foot]
        x_r = foot_pos[:, 0, 0]  # right foot X
        x_l = foot_pos[:, 1, 0]  # left foot X

        dist = x_r - x_l  # >0: right ahead, <0: left ahead

        # Determine current lead leg
        new_state = torch.full_like(self.lead_leg_state, -1)

        right_ahead = dist > min_lead_dist
        left_ahead = dist < -min_lead_dist

        new_state[right_ahead] = 0  # right lead
        new_state[left_ahead] = 1   # left lead
        # どちらも十分前でない場合は -1 のまま

        # Update time since last switch
        self.time_since_switch += dt

        # Detect switches
        has_prev = self.lead_leg_state >= 0
        switched = (new_state != self.lead_leg_state) & has_prev & (new_state >= 0)

        # Only reward switches after minimum time interval
        valid_switch = switched & (self.time_since_switch >= min_step_switch_time)

        # Reward: +1 for each valid switch
        reward = valid_switch.to(torch.float32)

        # Reset state/timer for environments that switched
        self.lead_leg_state = torch.where(
            valid_switch,
            new_state,
            self.lead_leg_state,
        )
        self.time_since_switch = torch.where(
            valid_switch,
            torch.zeros_like(self.time_since_switch),
            self.time_since_switch,
        )

        # Initialize state for first-time determination (no reward)
        not_set = (self.lead_leg_state < 0) & (new_state >= 0)
        self.lead_leg_state = torch.where(not_set, new_state, self.lead_leg_state)

        return reward


class target_speed_tracking_reward(ManagerTermBase):
    """Reward for approaching target speed, penalty for moving away from it."""

    def __init__(self, env: ManagerBasedRLEnv, cfg: RewardTermCfg):
        super().__init__(cfg, env)
        # Store previous velocity for each environment
        self.prev_velocity = torch.zeros(
            env.num_envs,
            device=env.device,
            dtype=torch.float32,
        )

    def reset(self, env_ids: torch.Tensor):
        # Reset previous velocity for specified environments
        self.prev_velocity[env_ids] = 0.0

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        target_speed: float = 0.5,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ) -> torch.Tensor:
        """
        Reward for approaching target speed using proper coordinate transformation.
        """
        # Get robot asset
        asset: Articulation = env.scene[asset_cfg.name]
        
        # Get world velocity and base orientation
        world_velocity = asset.data.root_lin_vel_w  # (num_envs, 3)
        base_quat = asset.data.root_quat_w  # (num_envs, 4)
        
        # Transform world velocity to body coordinate system
        body_velocity = quat_apply_inverse(base_quat, world_velocity)
        
        # Get forward speed (X-axis in body frame)
        current_velocity = body_velocity[:, 0]
        
        # Calculate distance from target speed
        prev_distance = torch.abs(self.prev_velocity - target_speed)
        current_distance = torch.abs(current_velocity - target_speed)
        
        # Calculate improvement (positive = closer to target, negative = further from target)
        improvement = prev_distance - current_distance
        
        # Update previous velocity
        self.prev_velocity = current_velocity.clone()
        
        return improvement


def reference_height_reward(
    env: ManagerBasedRLEnv,
    target_height: float = 0.1809,  # 参照モデルの平均高さ
    target_std: float = 0.0069,     # 参照モデルの標準偏差
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward for maintaining height close to reference trajectory distribution."""
    
    # Get robot asset
    asset: Articulation = env.scene[asset_cfg.name]
    
    # Get current base height (Z position)
    current_height = asset.data.root_pos_w[:, 2]
    
    # Calculate normalized distance from target height
    height_diff = torch.abs(current_height - target_height)
    normalized_diff = height_diff / target_std
    
    # Gaussian-like reward: higher reward for being closer to target
    # exp(-0.5 * (normalized_diff)^2) gives max reward of 1.0 at target_height
    reward = torch.exp(-0.5 * normalized_diff**2)
    
    return reward


def velocity_jerk_penalty(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Penalty for sudden velocity changes (jerk) to promote smooth motion."""
    
    # Get current base velocity
    asset: Articulation = env.scene[asset_cfg.name]
    current_velocity = asset.data.root_lin_vel_b[:, 0]  # X-axis (forward) velocity
    
    # Initialize previous velocity storage
    if not hasattr(env, '_prev_base_velocity'):
        env._prev_base_velocity = current_velocity.clone()
        return torch.zeros(env.num_envs, device=env.device)
    
    # Calculate velocity change (jerk)
    velocity_change = torch.abs(current_velocity - env._prev_base_velocity)
    
    # Update previous velocity
    env._prev_base_velocity = current_velocity.clone()
    
    # Return negative reward for large velocity changes
    return -velocity_change


def feet_average_x_position_reward(
    env: ManagerBasedRLEnv,
    target_x: float = -0.061,      # 参照軌跡の両足平均値
    tolerance: float = 0.02,       # 2cm の許容幅
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """
    Reward for keeping the average foot X position close to target value in base_link local coordinates.
    全リンク一気にクォータニオンで変換する方式 - link_position_imitation_rewardを参考
    
    Args:
        target_x: Target X position relative to base_link (negative = behind base)
        tolerance: Tolerance for X axis (how close to be for max reward)
    """
    # Get robot data
    asset: Articulation = env.scene[asset_cfg.name]
    current_link_positions = asset.data.body_pos_w  # (num_envs, num_links, 3)
    current_base_quat = asset.data.root_quat_w      # (num_envs, 4)
    
    # Get base position
    base_pos = current_link_positions[:, 0, :]  # (num_envs, 3)
    
    # Calculate relative positions for all links in world coordinates
    relative_pos_world = current_link_positions - base_pos.unsqueeze(1)  # (num_envs, num_links, 3)
    
    # Reshape for batch quaternion application: (num_envs * num_links, 3)
    relative_pos_world_flat = relative_pos_world.reshape(-1, 3)
    
    # Repeat base quaternion for each link: (num_envs * num_links, 4)
    num_links = current_link_positions.shape[1]
    base_quat_repeated = current_base_quat.unsqueeze(1).repeat(1, num_links, 1).reshape(-1, 4)
    
    # Transform all positions to base_link local coordinates at once
    from isaaclab.utils.math import quat_apply_inverse
    relative_pos_local_flat = quat_apply_inverse(base_quat_repeated, relative_pos_world_flat)
    
    # Reshape back to (num_envs, num_links, 3)
    relative_pos_local = relative_pos_local_flat.reshape(current_link_positions.shape)
    
    # Get foot positions in local coordinates: left_foot=18, right_foot=17
    left_foot_local = relative_pos_local[:, 18, :]   # (num_envs, 3)
    right_foot_local = relative_pos_local[:, 17, :]  # (num_envs, 3)
    
    # Calculate average foot position in local coordinates
    avg_foot_pos_local = (left_foot_local + right_foot_local) / 2.0  # (num_envs, 3)
    
    # Extract X component only
    current_x = avg_foot_pos_local[:, 0]  # (num_envs,)
    
    # Calculate error
    error_x = torch.abs(current_x - target_x)  # (num_envs,)
    
    # Calculate reward using exponential function (Gaussian-like)
    # reward = 1.0 when error = 0, decreases exponentially with distance
    reward = torch.exp(-(error_x / tolerance)**2)  # (num_envs,)
    
    return reward


def feet_x_range_penalty(
    env: ManagerBasedRLEnv,
    left_x_range: tuple = (-0.14, 0.02),    # 左足X範囲 (参照軌跡 mean±2std)
    right_x_range: tuple = (-0.14, 0.03),   # 右足X範囲 (参照軌跡 mean±2std)  
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """
    Penalty for foot X positions outside normal ranges - prevents excessive foot spreading in X direction.
    参照軌跡分析に基づくX方向範囲制限のみ。
    
    Args:
        left_x_range: 左足のX方向許容範囲 (min, max)
        right_x_range: 右足のX方向許容範囲 (min, max)
    """
    # Get robot data
    asset: Articulation = env.scene[asset_cfg.name]
    current_link_positions = asset.data.body_pos_w  # (num_envs, num_links, 3)
    current_base_quat = asset.data.root_quat_w      # (num_envs, 4)
    
    # Get base position
    base_pos = current_link_positions[:, 0, :]  # (num_envs, 3)
    
    # Calculate relative positions for all links in world coordinates
    relative_pos_world = current_link_positions - base_pos.unsqueeze(1)  # (num_envs, num_links, 3)
    
    # Reshape for batch quaternion application
    relative_pos_world_flat = relative_pos_world.reshape(-1, 3)
    num_links = current_link_positions.shape[1]
    base_quat_repeated = current_base_quat.unsqueeze(1).repeat(1, num_links, 1).reshape(-1, 4)
    
    # Transform all positions to base_link local coordinates at once
    from isaaclab.utils.math import quat_apply_inverse
    relative_pos_local_flat = quat_apply_inverse(base_quat_repeated, relative_pos_world_flat)
    relative_pos_local = relative_pos_local_flat.reshape(current_link_positions.shape)
    
    # Get foot positions in local coordinates: left_foot=18, right_foot=17
    left_foot_local = relative_pos_local[:, 18, :]   # (num_envs, 3)
    right_foot_local = relative_pos_local[:, 17, :]  # (num_envs, 3)
    
    # 範囲のスケールを計算
    left_x_span = left_x_range[1] - left_x_range[0]
    right_x_span = right_x_range[1] - right_x_range[0]
    
    # X範囲ペナルティのみ
    left_x_violation = torch.clamp(left_foot_local[:, 0] - left_x_range[1], min=0.0) + \
                       torch.clamp(left_x_range[0] - left_foot_local[:, 0], min=0.0)
    right_x_violation = torch.clamp(right_foot_local[:, 0] - right_x_range[1], min=0.0) + \
                        torch.clamp(right_x_range[0] - right_foot_local[:, 0], min=0.0)
    
    # 範囲でノーマライズしてからペナルティ計算（二乗して厳しくする）
    left_x_violation_norm = left_x_violation / left_x_span
    right_x_violation_norm = right_x_violation / right_x_span
    penalty = left_x_violation_norm**2 + right_x_violation_norm**2
    
    return penalty


def stand_fix_pos(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """
    Penalty for foot X positions outside normal ranges - prevents excessive foot spreading in X direction.
    参照軌跡分析に基づくX方向範囲制限のみ。
    
    Args:
        left_x_range: 左足のX方向許容範囲 (min, max)
        right_x_range: 右足のX方向許容範囲 (min, max)
    """
    # Get robot data
    asset: Articulation = env.scene[asset_cfg.name]
    current_link_positions = asset.data.body_pos_w  # (num_envs, num_links, 3)
    current_base_quat = asset.data.root_quat_w      # (num_envs, 4)
    
    # Get base position
    base_pos = current_link_positions[:, 0, :]  # (num_envs, 3)
    
    # Calculate relative positions for all links in world coordinates
    relative_pos_world = current_link_positions - base_pos.unsqueeze(1)  # (num_envs, num_links, 3)
    
    # Reshape for batch quaternion application
    relative_pos_world_flat = relative_pos_world.reshape(-1, 3)
    num_links = current_link_positions.shape[1]
    base_quat_repeated = current_base_quat.unsqueeze(1).repeat(1, num_links, 1).reshape(-1, 4)
    
    # Transform all positions to base_link local coordinates at once
    from isaaclab.utils.math import quat_apply_inverse
    relative_pos_local_flat = quat_apply_inverse(base_quat_repeated, relative_pos_world_flat)
    relative_pos_local = relative_pos_local_flat.reshape(current_link_positions.shape)
    
    # Get foot positions in local coordinates: left_foot=18, right_foot=17
    left_foot_local = relative_pos_local[:, 18, :]   # (num_envs, 3)
    right_foot_local = relative_pos_local[:, 17, :]  # (num_envs, 3)
    
    penalty = torch.abs(left_foot_local[:, 0] - right_foot_local[:, 0]) / 0.1
    
    return penalty.sum(dim=-1)



def feet_x_range_utilization_reward(
    env: ManagerBasedRLEnv,
    left_x_range: tuple = (-0.14, 0.02),    # 左足X範囲 (参照軌跡 mean±2std)
    right_x_range: tuple = (-0.14, 0.03),   # 右足X範囲 (参照軌跡 mean±2std)  
    min_foot_difference: float = 0.02,      # 最小足間距離（これより小さいとペナルティ）
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """
    Reward for foot separation - penalty when feet are too close, reward when they are spread apart.
    両足が近いとペナルティ、離れているとボーナス。交互歩行を促進。
    
    Args:
        left_x_range: 左足のX方向許容範囲 (min, max)
        right_x_range: 右足のX方向許容範囲 (min, max)
        min_foot_difference: 最小足間距離（X方向）
    """
    # Get robot data
    asset: Articulation = env.scene[asset_cfg.name]
    current_link_positions = asset.data.body_pos_w  # (num_envs, num_links, 3)
    current_base_quat = asset.data.root_quat_w      # (num_envs, 4)
    
    # Get base position
    base_pos = current_link_positions[:, 0, :]  # (num_envs, 3)
    
    # Calculate relative positions for all links in world coordinates
    relative_pos_world = current_link_positions - base_pos.unsqueeze(1)  # (num_envs, num_links, 3)
    
    # Reshape for batch quaternion application
    relative_pos_world_flat = relative_pos_world.reshape(-1, 3)
    num_links = current_link_positions.shape[1]
    base_quat_repeated = current_base_quat.unsqueeze(1).repeat(1, num_links, 1).reshape(-1, 4)
    
    # Transform all positions to base_link local coordinates at once
    from isaaclab.utils.math import quat_apply_inverse
    relative_pos_local_flat = quat_apply_inverse(base_quat_repeated, relative_pos_world_flat)
    relative_pos_local = relative_pos_local_flat.reshape(current_link_positions.shape)
    
    # Get foot positions in local coordinates: left_foot=18, right_foot=17
    left_foot_local = relative_pos_local[:, 18, :]   # (num_envs, 3)
    right_foot_local = relative_pos_local[:, 17, :]  # (num_envs, 3)
    
    # 両足のX方向の差を計算
    foot_x_difference = torch.abs(left_foot_local[:, 0] - right_foot_local[:, 0])
    
    # 最小足間距離より小さい場合はペナルティ
    insufficient_separation = torch.clamp(min_foot_difference - foot_x_difference, min=0.0)
    
    # ペナルティを正規化（最小距離で割る）
    separation_penalty = insufficient_separation / min_foot_difference
    
    # 足間距離が十分な場合はボーナス（最小距離を超えた分）
    extra_separation = torch.clamp(foot_x_difference - min_foot_difference, min=0.0)
    separation_bonus = torch.clamp(extra_separation / min_foot_difference, max=1.0)  # 最大1.0までのボーナス
    
    # 総合報酬（ペナルティは負、ボーナスは正）
    reward = -separation_penalty + separation_bonus
    
    return reward


class alternating_step_forward_reward(ManagerTermBase):
    """交互歩行促進報酬 - 足が空中にある間の前進量に応じて報酬"""

    def __init__(self, env: ManagerBasedRLEnv, cfg: RewardTermCfg):
        super().__init__(cfg, env)

        # 前フレームの足X位置
        self.prev_left_foot_x = torch.zeros(env.num_envs, device=env.device)
        self.prev_right_foot_x = torch.zeros(env.num_envs, device=env.device)
        
        # 初期化フラグ（初回のフレームでは計算をスキップ）
        self.is_initialized = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

        self.min_step_forward: float = cfg.params.get("min_step_forward", 0.0)
        self.contact_threshold: float = cfg.params.get("contact_threshold", 1.0)
        
        # 足のX範囲パラメータ（正規化用）
        self.left_x_range: tuple = cfg.params.get("left_x_range", (-0.08, -0.02))
        self.right_x_range: tuple = cfg.params.get("right_x_range", (-0.08, -0.02))
        
    def reset(self, env_ids: torch.Tensor):
        """環境リセット時の状態初期化"""
        self.prev_left_foot_x[env_ids] = 0.0
        self.prev_right_foot_x[env_ids] = 0.0
        self.is_initialized[env_ids] = False

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        min_step_forward: float = 0.0,  # 必要ならしきい値に使う
        contact_threshold: float = 1.0,
        left_x_range: tuple = None,
        right_x_range: tuple = None,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        contact_sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces"),
    ) -> torch.Tensor:
        if min_step_forward is None:
            min_step_forward = self.min_step_forward
        if contact_threshold is None:
            contact_threshold = self.contact_threshold
        if left_x_range is None:
            left_x_range = self.left_x_range
        if right_x_range is None:
            right_x_range = self.right_x_range
            
        # X範囲から正規化係数を計算
        left_x_span = left_x_range[1] - left_x_range[0]  # 左足の可動範囲
        right_x_span = right_x_range[1] - right_x_range[0]  # 右足の可動範囲
            
        # --- 接地状態の取得 ---
        contact_sensor: ContactSensor = env.scene[contact_sensor_cfg.name]
        net_forces = contact_sensor.data.net_forces_w  # (num_envs, num_bodies, 3)
        contact_force_norm = torch.linalg.norm(net_forces, dim=-1)

        left_contact = contact_force_norm[:, 1] > contact_threshold   # left_foot
        right_contact = contact_force_norm[:, 0] > contact_threshold  # right_foot

        # --- 足の位置を base ローカル座標で取得 ---
        asset: Articulation = env.scene[asset_cfg.name]
        current_link_positions = asset.data.body_pos_w
        current_base_quat = asset.data.root_quat_w
        base_pos = current_link_positions[:, 0, :]

        relative_pos_world = current_link_positions - base_pos.unsqueeze(1)
        relative_pos_world_flat = relative_pos_world.reshape(-1, 3)
        num_links = current_link_positions.shape[1]
        base_quat_repeated = current_base_quat.unsqueeze(1).repeat(1, num_links, 1).reshape(-1, 4)

        from isaaclab.utils.math import quat_apply_inverse
        relative_pos_local_flat = quat_apply_inverse(base_quat_repeated, relative_pos_world_flat)
        relative_pos_local = relative_pos_local_flat.reshape(current_link_positions.shape)

        left_foot_x = relative_pos_local[:, 18, 0]
        right_foot_x = relative_pos_local[:, 17, 0]

        reward = torch.zeros(env.num_envs, device=env.device)

        # 初期化されていない環境では計算をスキップ
        if not self.is_initialized.any():
            # 現在の位置を記録して、次フレームで使用
            self.prev_left_foot_x = left_foot_x.clone()
            self.prev_right_foot_x = right_foot_x.clone()
            self.is_initialized.fill_(True)
            return reward

        # --- 空中にある間の前進量に応じた報酬 ---

        # 左足：空中の環境（初期化された環境のみ）
        left_swing_right_stance = (~left_contact) & right_contact & self.is_initialized
        if left_swing_right_stance.any():
            delta_left = left_foot_x[left_swing_right_stance] - self.prev_left_foot_x[left_swing_right_stance]
            
            # 前に出た分だけ報酬（後退は0にする場合）
            delta_left = torch.clamp(delta_left, min=0.0)
            
            # min_step_forward を使って小さい動きを無視したい場合
            delta_left = torch.where(
                delta_left > min_step_forward,
                delta_left,
                torch.zeros_like(delta_left)
            )
                
            # X範囲で正規化（0-1の範囲に）
            normalized_delta_left = delta_left / left_x_span
            
            reward[left_swing_right_stance] += normalized_delta_left

        # 右足：空中の環境（初期化された環境のみ）
        right_swing_left_stance = (~right_contact) & left_contact & self.is_initialized
        if right_swing_left_stance.any():
            delta_right = right_foot_x[right_swing_left_stance] - self.prev_right_foot_x[right_swing_left_stance]
            delta_right = torch.clamp(delta_right, min=0.0)
            delta_right = torch.where(
                delta_right > min_step_forward,
                delta_right,
                torch.zeros_like(delta_right)
            )
            
            # X範囲で正規化（0-1の範囲に）
            normalized_delta_right = delta_right / right_x_span
            
            reward[right_swing_left_stance] += normalized_delta_right

        # --- 次フレーム用に状態更新 ---
        self.prev_left_foot_x = left_foot_x.clone()
        self.prev_right_foot_x = right_foot_x.clone()

        return reward
    
class alternating_step_forward_reward_v2(ManagerTermBase):
    """交互歩行促進報酬 - 足が空中にある間の前進量に応じて報酬"""

    def __init__(self, env: ManagerBasedRLEnv, cfg: RewardTermCfg):
        super().__init__(cfg, env)

        # 前フレームの接地状態
        self.prev_left_contact = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self.prev_right_contact = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

        # 前フレームの足X位置
        self.prev_left_foot_x = torch.zeros(env.num_envs, device=env.device)
        self.prev_right_foot_x = torch.zeros(env.num_envs, device=env.device)
        
        # 初期化フラグ（初回のフレームでは計算をスキップ）
        self.is_initialized = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

        self.contact_threshold: float = cfg.params.get("contact_threshold", 1.0)
        
        # 足のX範囲パラメータ（正規化用）
        self.left_x_range: tuple = cfg.params.get("left_x_range", (-0.08, -0.02))
        self.right_x_range: tuple = cfg.params.get("right_x_range", (-0.08, -0.02))
        
    def reset(self, env_ids: torch.Tensor):
        """環境リセット時の状態初期化"""
        self.prev_left_contact[env_ids] = False
        self.prev_right_contact[env_ids] = False
        self.prev_left_foot_x[env_ids] = 0.0
        self.prev_right_foot_x[env_ids] = 0.0
        self.is_initialized[env_ids] = False

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        contact_threshold: float = 1.0,
        left_x_range: tuple = None,
        right_x_range: tuple = None,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        contact_sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces"),
    ) -> torch.Tensor:
        if contact_threshold is None:
            contact_threshold = self.contact_threshold
        if left_x_range is None:
            left_x_range = self.left_x_range
        if right_x_range is None:
            right_x_range = self.right_x_range
            
        # X範囲から正規化係数を計算
        left_x_span = left_x_range[1] - left_x_range[0]  # 左足の可動範囲
        right_x_span = right_x_range[1] - right_x_range[0]  # 右足の可動範囲
            
        # --- 接地状態の取得 ---
        contact_sensor: ContactSensor = env.scene[contact_sensor_cfg.name]
        net_forces = contact_sensor.data.net_forces_w  # (num_envs, num_bodies, 3)
        contact_force_norm = torch.linalg.norm(net_forces, dim=-1)

        left_contact = contact_force_norm[:, 1] > contact_threshold   # left_foot
        right_contact = contact_force_norm[:, 0] > contact_threshold  # right_foot

        # --- 足の位置を base ローカル座標で取得 ---
        asset: Articulation = env.scene[asset_cfg.name]
        current_link_positions = asset.data.body_pos_w
        current_base_quat = asset.data.root_quat_w
        base_pos = current_link_positions[:, 0, :]

        relative_pos_world = current_link_positions - base_pos.unsqueeze(1)
        relative_pos_world_flat = relative_pos_world.reshape(-1, 3)
        num_links = current_link_positions.shape[1]
        base_quat_repeated = current_base_quat.unsqueeze(1).repeat(1, num_links, 1).reshape(-1, 4)

        from isaaclab.utils.math import quat_apply_inverse
        relative_pos_local_flat = quat_apply_inverse(base_quat_repeated, relative_pos_world_flat)
        relative_pos_local = relative_pos_local_flat.reshape(current_link_positions.shape)

        left_foot_x = relative_pos_local[:, 18, 0]
        right_foot_x = relative_pos_local[:, 17, 0]

        reward = torch.zeros(env.num_envs, device=env.device)

        # 初期化されていない環境では計算をスキップ
        if not self.is_initialized.any():
            # 現在の位置を記録して、次フレームで使用
            self.prev_left_contact = left_contact.clone()
            self.prev_right_contact = right_contact.clone()
            self.prev_left_foot_x = left_foot_x.clone()
            self.prev_right_foot_x = right_foot_x.clone()
            self.is_initialized.fill_(True)
            return reward

        # --- 空中にある間の前進量に応じた報酬 ---

        # 左足：空中の環境（初期化された環境のみ）
        left_swing_right_stance = (~left_contact) & right_contact & self.is_initialized
        if left_swing_right_stance.any():
            delta_left = left_foot_x[left_swing_right_stance] - self.prev_left_foot_x[left_swing_right_stance]
            delta_left = torch.clamp(delta_left, min=0.0)

            # 反対足より前に出した場合の前フレームからの前進に対する追加報酬
            # 現在反対足より前に出ているか確認
            current_ahead = left_foot_x[left_swing_right_stance] > right_foot_x[left_swing_right_stance]
            
            # 反対足より前に出ている状態での前進のみを追加報酬とする
            additional_progress = torch.zeros_like(delta_left)
            if current_ahead.any():
                additional_progress[current_ahead] = delta_left[current_ahead]
            
            normalized_delta_left = additional_progress / left_x_span
            
            reward[left_swing_right_stance] += normalized_delta_left

        # 右足：空中の環境（初期化された環境のみ）
        right_swing_left_stance = (~right_contact) & left_contact & self.is_initialized
        if right_swing_left_stance.any():
            delta_right = right_foot_x[right_swing_left_stance] - self.prev_right_foot_x[right_swing_left_stance]
            delta_right = torch.clamp(delta_right, min=0.0)

            current_ahead = right_foot_x[right_swing_left_stance] > left_foot_x[right_swing_left_stance]
            
            # 反対足より前に出ている状態での前進のみを追加報酬とする
            additional_progress = torch.zeros_like(delta_right)
            if current_ahead.any():
                additional_progress[current_ahead] = delta_right[current_ahead]
            
            normalized_delta_right = additional_progress / right_x_span
            
            reward[right_swing_left_stance] += normalized_delta_right

        # --- 次フレーム用に状態更新 ---
        self.prev_left_contact = left_contact.clone()
        self.prev_right_contact = right_contact.clone()
        self.prev_left_foot_x = left_foot_x.clone()
        self.prev_right_foot_x = right_foot_x.clone()

        return reward
    
    
class alternating_step_speed_reward(ManagerTermBase):
    """交互歩行促進報酬 - 足が空中にある間の速度ベース報酬"""

    def __init__(self, env: ManagerBasedRLEnv, cfg: RewardTermCfg):
        super().__init__(cfg, env)

        # 前フレームの接地状態
        self.prev_left_contact = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self.prev_right_contact = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

        # 前フレームの足X位置とベース位置
        self.prev_left_foot_x = torch.zeros(env.num_envs, device=env.device)
        self.prev_right_foot_x = torch.zeros(env.num_envs, device=env.device)
        self.prev_base_pos = torch.zeros(env.num_envs, 3, device=env.device)  # ワールド座標でのベース位置
        
        # 初期化フラグ（初回のフレームでは計算をスキップ）
        self.is_initialized = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

        self.contact_threshold: float = cfg.params.get("contact_threshold", 1.0)
        
        # 足のX範囲パラメータ（正規化用）
        self.left_x_range: tuple = cfg.params.get("left_x_range", (-0.08, -0.02))
        self.right_x_range: tuple = cfg.params.get("right_x_range", (-0.08, -0.02))
        
        # 位置重み調整係数
        self.position_weight_scale: float = cfg.params.get("position_weight_scale", 5.0)
        

    def reset(self, env_ids: torch.Tensor):
        """環境リセット時の状態初期化"""
        self.prev_left_contact[env_ids] = False
        self.prev_right_contact[env_ids] = False
        self.prev_left_foot_x[env_ids] = 0.0
        self.prev_right_foot_x[env_ids] = 0.0
        self.prev_base_pos[env_ids] = 0.0
        self.is_initialized[env_ids] = False

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        contact_threshold: float = None,
        left_x_range: tuple = None,
        right_x_range: tuple = None,
        position_weight_scale: float = None,  # sigmoid関数の調整係数
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        contact_sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces"),
    ) -> torch.Tensor:
        if contact_threshold is None:
            contact_threshold = self.contact_threshold
        if left_x_range is None:
            left_x_range = self.left_x_range
        if right_x_range is None:
            right_x_range = self.right_x_range
        if position_weight_scale is None:
            position_weight_scale = self.position_weight_scale
            
        # X範囲から正規化係数を計算
        left_x_span = left_x_range[1] - left_x_range[0]  # 左足の可動範囲
        right_x_span = right_x_range[1] - right_x_range[0]  # 右足の可動範囲
            
        # --- 接地状態の取得 ---
        contact_sensor: ContactSensor = env.scene[contact_sensor_cfg.name]
        net_forces = contact_sensor.data.net_forces_w  # (num_envs, num_bodies, 3)
        contact_force_norm = torch.linalg.norm(net_forces, dim=-1)

        left_contact = contact_force_norm[:, 1] > contact_threshold   # left_foot
        right_contact = contact_force_norm[:, 0] > contact_threshold  # right_foot

        # --- 足の位置を base ローカル座標で取得 ---
        asset: Articulation = env.scene[asset_cfg.name]
        current_link_positions = asset.data.body_pos_w
        current_base_quat = asset.data.root_quat_w
        base_pos = current_link_positions[:, 0, :]

        relative_pos_world = current_link_positions - base_pos.unsqueeze(1)
        relative_pos_world_flat = relative_pos_world.reshape(-1, 3)
        num_links = current_link_positions.shape[1]
        base_quat_repeated = current_base_quat.unsqueeze(1).repeat(1, num_links, 1).reshape(-1, 4)

        from isaaclab.utils.math import quat_apply_inverse
        relative_pos_local_flat = quat_apply_inverse(base_quat_repeated, relative_pos_world_flat)
        relative_pos_local = relative_pos_local_flat.reshape(current_link_positions.shape)

        left_foot_x = relative_pos_local[:, 18, 0]
        right_foot_x = relative_pos_local[:, 17, 0]
        
        # ベース位置（ワールド座標）
        base_pos = asset.data.root_pos_w  # (num_envs, 3)

        reward = torch.zeros(env.num_envs, device=env.device)

        # 初期化されていない環境では計算をスキップ
        if not self.is_initialized.any():
            # 現在の位置を記録して、次フレームで使用
            self.prev_left_contact = left_contact.clone()
            self.prev_right_contact = right_contact.clone()
            self.prev_left_foot_x = left_foot_x.clone()
            self.prev_right_foot_x = right_foot_x.clone()
            self.prev_base_pos = base_pos.clone()
            self.is_initialized.fill_(True)
            return reward

        # --- 空中にある間の相対速度ベースの報酬 ---
        
        # ベース（ボディ）の前進速度をローカル座標系で計算
        # 1. ワールド座標での位置差を計算
        base_vel_world = (base_pos - self.prev_base_pos) / env.step_dt  # (num_envs, 3)
        
        # 2. ロボットのローカル座標系での前進速度を取得
        from isaaclab.utils.math import quat_apply_inverse
        base_vel_local = quat_apply_inverse(current_base_quat, base_vel_world)  # (num_envs, 3)
        base_vel_x = base_vel_local[:, 0]  # ローカルX軸方向（前進方向）の速度

        # 左足：空中の環境（初期化された環境のみ）
        left_swing_right_stance = (~left_contact) & right_contact & self.is_initialized
        if left_swing_right_stance.any():
            # X軸位置差分（絶対値）
            delta_left = torch.abs(left_foot_x[left_swing_right_stance] - right_foot_x[left_swing_right_stance])
            normalized_delta_left = delta_left / left_x_span
            
            # X軸の足の速度
            left_foot_speed = (left_foot_x[left_swing_right_stance] - self.prev_left_foot_x[left_swing_right_stance]) / env.step_dt
            
            # ベースに対する相対速度（足がベースより速く前進している分）
            relative_speed = left_foot_speed - base_vel_x[left_swing_right_stance]
            forward_relative_speed = torch.clamp(relative_speed, min=0.0)  # ベースより速い前進のみ
            
            # 位置が近いほど高報酬（sigmoid関数で滑らかに制限）
            position_weight = torch.sigmoid(-normalized_delta_left * position_weight_scale)
            left_reward = forward_relative_speed * position_weight
                        
            reward[left_swing_right_stance] += left_reward

        # 右足：空中の環境（初期化された環境のみ）
        right_swing_left_stance = (~right_contact) & left_contact & self.is_initialized
        if right_swing_left_stance.any():
            # X軸位置差分（絶対値）
            delta_right = torch.abs(right_foot_x[right_swing_left_stance] - left_foot_x[right_swing_left_stance])
            normalized_delta_right = delta_right / right_x_span
            
            # X軸の足の速度
            right_foot_speed = (right_foot_x[right_swing_left_stance] - self.prev_right_foot_x[right_swing_left_stance]) / env.step_dt
            
            # ベースに対する相対速度（足がベースより速く前進している分）
            relative_speed = right_foot_speed - base_vel_x[right_swing_left_stance]
            forward_relative_speed = torch.clamp(relative_speed, min=0.0)  # ベースより速い前進のみ
            
            # 位置が近いほど高報酬（sigmoid関数で滑らかに制限）
            position_weight = torch.sigmoid(-normalized_delta_right * position_weight_scale)
            right_reward = forward_relative_speed * position_weight
            
            reward[right_swing_left_stance] += right_reward

        # --- 次フレーム用に状態更新 ---
        self.prev_left_contact = left_contact.clone()
        self.prev_right_contact = right_contact.clone()
        self.prev_left_foot_x = left_foot_x.clone()
        self.prev_right_foot_x = right_foot_x.clone()
        self.prev_base_pos = base_pos.clone()

        return reward


def torso_forward_lean_reward(
    env: ManagerBasedRLEnv,
    pitch_des: float = -0.10,   # 目標ピッチ [rad]（例: -0.10 ≒ -6° 前傾）
    pitch_tol: float = 0.10,    # 許容幅 [rad]（このくらいで報酬が 1/e 程度に落ちる）
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward for keeping the torso slightly leaned forward (sagittal plane).

    前傾（negative pitch）を目標にしている想定。
    pitch の符号は環境によって逆のことがあるので、
    一度ロボットを前傾させて、値の符号を確認してください。
    """

    # ルートリンクの姿勢を取得
    asset: Articulation = env.scene[asset_cfg.name]
    # (num_envs, 4) の quaternion を想定（w, x, y, z）
    root_quat = asset.data.root_quat_w

    # クォータニオン → オイラー角(roll, pitch, yaw) への変換
    roll, pitch, yaw = math_utils.euler_xyz_from_quat(root_quat)  # (N,)

    # 目標ピッチとの誤差
    err = pitch - pitch_des

    # ガウス型の報酬: err=0 で 1.0, |err| が pitch_tol 付近で ~0.37
    scaled = err / pitch_tol
    reward = torch.exp(-scaled * scaled)  # (N,)

    return reward


class joint_pos_limits_penalty_ratio(ManagerTermBase):
    """Penalty for violating joint position limits weighted by the gear ratio."""

    def __init__(self, env: ManagerBasedRLEnv, cfg: RewardTermCfg):
        # add default argument
        asset_cfg = cfg.params.get("asset_cfg", SceneEntityCfg("robot"))
        # extract the used quantities (to enable type-hinting)
        asset: Articulation = env.scene[asset_cfg.name]

        # resolve the gear ratio for each joint
        self.gear_ratio = torch.ones(env.num_envs, asset.num_joints, device=env.device)
        index_list, _, value_list = string_utils.resolve_matching_names_values(
            cfg.params["gear_ratio"], asset.joint_names
        )
        self.gear_ratio[:, index_list] = torch.tensor(value_list, device=env.device)
        self.gear_ratio_scaled = self.gear_ratio / torch.max(self.gear_ratio)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        threshold: float,
        gear_ratio: dict[str, float],
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ) -> torch.Tensor:
        # extract the used quantities (to enable type-hinting)
        asset: Articulation = env.scene[asset_cfg.name]
        # compute the penalty over normalized joints
        joint_pos_scaled = math_utils.scale_transform(
            asset.data.joint_pos, asset.data.soft_joint_pos_limits[..., 0], asset.data.soft_joint_pos_limits[..., 1]
        )
        # scale the violation amount by the gear ratio
        violation_amount = (torch.abs(joint_pos_scaled) - threshold) / (1 - threshold)
        violation_amount = violation_amount * self.gear_ratio_scaled

        return torch.sum((torch.abs(joint_pos_scaled) > threshold) * violation_amount, dim=-1)


class power_consumption(ManagerTermBase):
    """Penalty for the power consumed by the actions to the environment.

    This is computed as commanded torque times the joint velocity.
    """

    def __init__(self, env: ManagerBasedRLEnv, cfg: RewardTermCfg):
        # add default argument
        asset_cfg = cfg.params.get("asset_cfg", SceneEntityCfg("robot"))
        # extract the used quantities (to enable type-hinting)
        asset: Articulation = env.scene[asset_cfg.name]

        # resolve the gear ratio for each joint
        self.gear_ratio = torch.ones(env.num_envs, asset.num_joints, device=env.device)
        index_list, _, value_list = string_utils.resolve_matching_names_values(
            cfg.params["gear_ratio"], asset.joint_names
        )
        self.gear_ratio[:, index_list] = torch.tensor(value_list, device=env.device)
        self.gear_ratio_scaled = self.gear_ratio / torch.max(self.gear_ratio)

    def __call__(
        self, env: ManagerBasedRLEnv, gear_ratio: dict[str, float], asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
    ) -> torch.Tensor:
        # extract the used quantities (to enable type-hinting)
        asset: Articulation = env.scene[asset_cfg.name]
        # return power = torque * velocity (here actions: joint torques)
        return torch.sum(torch.abs(env.action_manager.action * asset.data.joint_vel * self.gear_ratio_scaled), dim=-1)

def foot_height_reward(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces"),
    min_height: float = 0.05,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Reward for lifting feet high during swing phase."""
    
    # get contact sensor data
    contact_sensor: ContactSensor = env.scene[sensor_cfg.name]
    contact_forces = contact_sensor.data.net_forces_w  # Shape: [num_envs, num_bodies, 3]
    
    # check if feet are in contact
    left_contact = torch.norm(contact_forces[:, 0], dim=-1) > 0.1  # left foot
    right_contact = torch.norm(contact_forces[:, 1], dim=-1) > 0.1  # right foot
    
    # get foot heights
    asset: Articulation = env.scene[asset_cfg.name]
    left_foot_idx = asset.find_bodies("left_foot")[0]
    right_foot_idx = asset.find_bodies("right_foot")[0]
    
    left_foot_height = asset.data.body_pos_w[:, left_foot_idx, 2]  # Z is up
    right_foot_height = asset.data.body_pos_w[:, right_foot_idx, 2]
    
    reward = torch.zeros(env.num_envs, device=env.device)
    
    # reward foot height when foot is NOT in contact (swing phase)
    left_swing = ~left_contact
    right_swing = ~right_contact
    
    # bonus for lifting feet above minimum height during swing
    left_height_bonus = torch.clamp((left_foot_height - min_height) * 2.0, 0.0, 0.2)
    right_height_bonus = torch.clamp((right_foot_height - min_height) * 2.0, 0.0, 0.2)
    
    reward += left_swing.float() * left_height_bonus.squeeze()
    reward += right_swing.float() * right_height_bonus.squeeze()
    
    return reward

def single_foot_contact_reward(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg
) -> torch.Tensor:
    """Reward for single foot contact during walking gait.
    
    Encourages proper walking where exactly one foot is in contact at a time.
    Returns 1 when exactly one foot is in contact (desired), 0 otherwise.
    Penalizes both legs in air (jumping) and both legs on ground (double support).
    """
    # extract the used quantities (to enable type-hinting)
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    
    # Get the contact forces for the specified bodies
    # net_forces_w shape: (N, B, 3) where N=num_envs, B=num_bodies
    contact_forces = contact_sensor.data.net_forces_w  # (N, 2, 3) for 2 feet
    
    # Check if bodies are in contact (non-zero force magnitude)
    force_magnitudes = torch.norm(contact_forces, dim=-1)  # (N, 2)
    in_contact = force_magnitudes > 0.1  # threshold for contact detection
    
    # Count number of feet in contact
    num_contacts = in_contact.sum(dim=-1)  # (N,)
    
    # Return 1 when exactly one foot is in contact (single support phase)
    single_support = (num_contacts == 1).float()
    
    return single_support


def jump_penalty(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    force_thresh: float = 0.1,
) -> torch.Tensor:
    """両足が空中なら即ペナルティを与える."""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]

    # (N, 2, 3) 想定
    contact_forces = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, :]
    force_mag = torch.norm(contact_forces, dim=-1)      # (N, 2)
    in_contact = force_mag > force_thresh               # (N, 2)

    num_contacts = in_contact.sum(dim=-1)               # (N,)
    both_air = (num_contacts == 0)

    penalty = both_air.float()
    return penalty


def feet_air_time(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, threshold: float
) -> torch.Tensor:
    """Reward long steps taken by the feet using L2-kernel.

    This function rewards the agent for taking steps that are longer than a threshold. This helps ensure
    that the robot lifts its feet off the ground and takes steps. The reward is computed as the sum of
    the time for which the feet are in the air.

    If the commands are small (i.e. the agent is not supposed to take a step), then the reward is zero.
    """
    # extract the used quantities (to enable type-hinting)
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    # compute the reward
    first_contact = contact_sensor.compute_first_contact(env.step_dt)[:, sensor_cfg.body_ids]
    last_air_time = contact_sensor.data.last_air_time[:, sensor_cfg.body_ids]
    reward = torch.sum((last_air_time - threshold) * first_contact, dim=1)
    return reward


def conditional_feet_air_time(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, threshold: float
) -> torch.Tensor:
    """条件付き空中時間報酬 - 片足接地時のみ空中時間を報酬として与える
    
    片足のみが接地している状態（single support phase）でのみ、
    もう片方の足の空中時間を報酬として与える。
    両足空中（ジャンプ）や両足接地時は報酬なし。
    """
    # 接地状態をチェック
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contact_forces = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, :]
    force_magnitudes = torch.norm(contact_forces, dim=-1)  # (N, 2)
    in_contact = force_magnitudes > 0.1  # threshold for contact detection
    
    # 接地している足の数をカウント
    num_contacts = in_contact.sum(dim=-1)  # (N,)
    
    # 片足のみ接地している状態かチェック
    is_single_support = (num_contacts == 1).float()  # (N,)
    
    # 元の空中時間報酬を計算
    first_contact = contact_sensor.compute_first_contact(env.step_dt)[:, sensor_cfg.body_ids]
    last_air_time = contact_sensor.data.last_air_time[:, sensor_cfg.body_ids]
    air_time_reward = torch.sum((last_air_time - threshold) * first_contact, dim=1)
    
    # 片足接地時のみ空中時間報酬を適用
    conditional_reward = air_time_reward * is_single_support
    
    return conditional_reward


def continuous_air_time_reward(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, threshold: float
) -> torch.Tensor:
    """現在空中の足に対してリアルタイムで報酬を与える
    
    片足のみが接地している状態（single support phase）でのみ、
    現在空中にある足の空中時間を継続的に報酬として与える。
    両足空中（ジャンプ）や両足接地時は報酬なし。
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    
    # 現在の接地状態をチェック
    contact_forces = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, :]
    force_magnitudes = torch.norm(contact_forces, dim=-1)  # (N, 2)
    in_contact = force_magnitudes > 0.1  # threshold for contact detection
    
    # 接地している足の数をカウント
    num_contacts = in_contact.sum(dim=-1)  # (N,)
    
    # 片足のみ接地している状態かチェック
    is_single_support = (num_contacts == 1).float()  # (N,)
    
    # 現在の空中時間を取得
    current_air_time = contact_sensor.data.current_air_time[:, sensor_cfg.body_ids]  # (N, 2)
    
    # 閾値を超えた空中時間のみを報酬として計算
    air_reward = torch.sum(torch.clamp(current_air_time - threshold, min=0.0), dim=1)  # (N,)
    
    # 片足支持状態でのみ報酬を適用
    return air_reward * is_single_support


def feet_air_time_positive_biped(env, threshold: float, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Reward long steps taken by the feet for bipeds.

    This function rewards the agent for taking steps up to a specified threshold and also keep one foot at
    a time in the air.

    If the commands are small (i.e. the agent is not supposed to take a step), then the reward is zero.
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    # compute the reward
    air_time = contact_sensor.data.current_air_time[:, sensor_cfg.body_ids]
    contact_time = contact_sensor.data.current_contact_time[:, sensor_cfg.body_ids]
    in_contact = contact_time > 0.0
    in_mode_time = torch.where(in_contact, contact_time, air_time)
    single_stance = torch.sum(in_contact.int(), dim=1) == 1
    reward = torch.min(torch.where(single_stance.unsqueeze(-1), in_mode_time, 0.0), dim=1)[0]
    reward = torch.clamp(reward, max=threshold)
    return reward


def feet_slide(env, sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Penalize feet sliding.

    This function penalizes the agent for sliding its feet on the ground. The reward is computed as the
    norm of the linear velocity of the feet multiplied by a binary contact sensor. This ensures that the
    agent is penalized only when the feet are in contact with the ground.
    """
    # Penalize feet sliding
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contacts = contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :].norm(dim=-1).max(dim=1)[0] > 1.0
    asset = env.scene[asset_cfg.name]

    body_vel = asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2]
    reward = torch.sum(body_vel.norm(dim=-1) * contacts, dim=1)
    return reward


class foot_stride_reward(ManagerTermBase):
    """足のストライド距離報酬 - 離陸位置と着地位置の距離を報酬として与える"""
    
    def __init__(self, env: ManagerBasedRLEnv, cfg: RewardTermCfg):
        super().__init__(cfg, env)
        # 前フレームの接地状態と離陸位置を記録（X-Y座標のみ）
        self.prev_left_contact = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)  # 左足の前回接地状態
        self.prev_right_contact = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)  # 右足の前回接地状態
        self.left_liftoff_pos = torch.zeros(env.num_envs, 2, device=env.device)  # 左足の離陸位置（X-Y座標）
        self.right_liftoff_pos = torch.zeros(env.num_envs, 2, device=env.device)  # 右足の離陸位置（X-Y座標）
    
    def reset(self, env_ids: torch.Tensor):
        # 環境リセット時の状態初期化
        self.prev_left_contact[env_ids] = False
        self.prev_right_contact[env_ids] = False
        self.left_liftoff_pos[env_ids] = 0.0
        self.right_liftoff_pos[env_ids] = 0.0
    
    def __call__(
        self,
        env: ManagerBasedRLEnv,
        sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces"),
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        min_stride: float = 0.05
    ) -> torch.Tensor:
        # 接触センサーデータを取得
        contact_sensor: ContactSensor = env.scene[sensor_cfg.name]
        contact_forces = contact_sensor.data.net_forces_w
        
        # 現在の接地状態を判定（力の大きさが閾値以上なら接地）
        left_contact = torch.norm(contact_forces[:, 0], dim=-1) > 0.1  # 左足の接地判定
        right_contact = torch.norm(contact_forces[:, 1], dim=-1) > 0.1  # 右足の接地判定
        
        # 足の位置を取得（X-Y座標のみ、高さは無視）
        asset: Articulation = env.scene[asset_cfg.name]
        left_foot_idx = asset.find_bodies("left_foot")[0]
        right_foot_idx = asset.find_bodies("right_foot")[0]
        left_foot_pos_xy = asset.data.body_pos_w[:, left_foot_idx, :2].squeeze(1)  # 左足のX-Y位置
        right_foot_pos_xy = asset.data.body_pos_w[:, right_foot_idx, :2].squeeze(1)  # 右足のX-Y位置
        
        reward = torch.zeros(env.num_envs, device=env.device)
        
        # 離陸を検出（前回接地 → 今回非接地）
        left_liftoff = self.prev_left_contact & ~left_contact  # 左足が離陸した環境を特定
        right_liftoff = self.prev_right_contact & ~right_contact  # 右足が離陸した環境を特定
        
        # 離陸位置を記録（歩幅計算の開始点）
        if left_liftoff.any():
            self.left_liftoff_pos[left_liftoff] = left_foot_pos_xy[left_liftoff]  # 左足離陸位置を保存
        if right_liftoff.any():
            self.right_liftoff_pos[right_liftoff] = right_foot_pos_xy[right_liftoff]  # 右足離陸位置を保存
        
        # 着地を検出（前回非接地 → 今回接地）
        left_landing = ~self.prev_left_contact & left_contact  # 左足が着地した環境を特定
        right_landing = ~self.prev_right_contact & right_contact  # 右足が着地した環境を特定
        
        # 着地時のストライド距離を計算して報酬を与える
        if left_landing.any():
            landing_indices = torch.where(left_landing)[0]  # 着地した環境のインデックス
            current_pos = left_foot_pos_xy[landing_indices]  # 現在の着地位置
            liftoff_pos = self.left_liftoff_pos[landing_indices]  # 対応する離陸位置
            left_stride_dist = torch.norm(current_pos - liftoff_pos, dim=-1)  # ストライド距離（離陸→着地）
            # ストライド距離の2乗を報酬として与える（大きな歩幅を強く奨励）
            left_stride_reward = left_stride_dist ** 2
            reward[landing_indices] += left_stride_reward
        
        if right_landing.any():
            landing_indices = torch.where(right_landing)[0]  # 着地した環境のインデックス
            current_pos = right_foot_pos_xy[landing_indices]  # 現在の着地位置
            liftoff_pos = self.right_liftoff_pos[landing_indices]  # 対応する離陸位置
            right_stride_dist = torch.norm(current_pos - liftoff_pos, dim=-1)  # ストライド距離（離陸→着地）
            # ストライド距離の2乗を報酬として与える（大きな歩幅を強く奨励）
            right_stride_reward = right_stride_dist ** 2
            reward[landing_indices] += right_stride_reward
        
        # 次回計算用に前回接地状態を更新
        self.prev_left_contact[:] = left_contact
        self.prev_right_contact[:] = right_contact
        
        return reward


class link_position_imitation_reward(ManagerTermBase):
    """模倣学習用報酬 - 参照軌跡のリンク位置に近づく報酬を与える"""
    
    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        
        # パラメータから参照軌跡の情報を取得
        data_path = cfg.params.get("data_path", "")
        reference_env_id = cfg.params.get("reference_env_id", 0)
        reference_episode_id = cfg.params.get("reference_episode_id", 0)
        
        # 軌跡データを読み込み
        if not data_path or data_path == "":
            raise ValueError(f"link_position_imitation_reward requires 'data_path' parameter but got empty path")
        
        print(f"[INFO] Loading reference data from: {data_path}")
        all_episodes = torch.load(data_path, map_location=env.device)
        
        # 指定された環境・エピソードのデータを取得
        if reference_env_id not in all_episodes:
            raise ValueError(f"Environment {reference_env_id} not found in trajectory data. Available environments: {list(all_episodes.keys())}")
        
        if reference_episode_id >= len(all_episodes[reference_env_id]):
            raise ValueError(f"Episode {reference_episode_id} not found for environment {reference_env_id}. Available episodes: 0-{len(all_episodes[reference_env_id])-1}")
        
        reference_episode = all_episodes[reference_env_id][reference_episode_id]
        
        # リンク位置軌跡を抽出
        link_positions = []
        for step in reference_episode:
            if "link_positions" not in step:
                raise ValueError(f"Trajectory data missing 'link_positions' key. Available keys: {list(step.keys())}")
            
            link_pos = step["link_positions"].squeeze(0)  # (19, 3) - 環境次元を削除
            link_positions.append(link_pos)
        
        # テンソルに変換して保存
        self.reference_link_positions = torch.stack(link_positions).to(env.device)  # (T, num_links, 3)
        self.trajectory_length = len(reference_episode)
        
        print(f"[INFO] Loaded reference trajectory: Env {reference_env_id}, Episode {reference_episode_id}")
        print(f"[INFO] Trajectory length: {self.trajectory_length} steps")
        print(f"[INFO] Reference link positions shape: {self.reference_link_positions.shape}")  # (T, num_links, 3)
        
        # 各環境の現在時刻ステップ（循環的に使用）
        self.current_step = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    
    def reset(self, env_ids):
        """エピソードリセット時に時刻ステップを0に戻す"""
        self.current_step[env_ids] = 0
    
    def __call__(
        self,
        env: ManagerBasedRLEnv,
        data_path: str,
        reference_env_id: int = 0,
        reference_episode_id: int = 0,
        important_link_indices: list = [0, 17, 18],
        weight_scale: float = 2.0,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
    ) -> torch.Tensor:
        # 現在のロボットのリンク位置を取得
        asset: Articulation = env.scene[asset_cfg.name]
        current_link_positions = asset.data.body_pos_w  # (num_envs, num_links, 3)
        
        # 参照軌跡を使用した模倣学習報酬（ベクトル化実装）
        # 現在の時刻ステップ（循環）
        time_steps = self.current_step % self.trajectory_length  # (num_envs,)
        
        # 参照位置を取得（重要リンクのみ）
        # time_stepsを使って各環境の対応する時刻の参照位置を取得
        reference_positions = self.reference_link_positions[time_steps, :, :][:, important_link_indices, :]  # (num_envs, num_important_links, 3)
        
        # 現在位置を取得（重要リンクのみ）
        current_positions = current_link_positions[:, important_link_indices, :]  # (num_envs, num_important_links, 3)
        
        # L1距離を計算
        position_errors = torch.norm(current_positions - reference_positions, p=1, dim=-1)  # (num_envs, num_important_links)
        
        # 平均誤差を計算し、報酬に変換（誤差が小さいほど高報酬）
        avg_errors = position_errors.mean(dim=-1)  # (num_envs,)
        reward = torch.exp(-avg_errors * weight_scale)  # 指数関数で誤差を報酬に変換
        
        # 時刻ステップを進める
        self.current_step += 1
        
        return reward


#class link_relative_position_imitation_reward(ManagerTermBase):
#    """模倣学習用報酬 - base_linkに対する相対的なリンク位置（向きを考慮）に近づく報酬を与える"""
#    
#    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
#        super().__init__(cfg, env)
#        
#        # パラメータから参照軌跡の情報を取得
#        data_path = cfg.params.get("data_path", "")
#        reference_env_id = cfg.params.get("reference_env_id", 0)
#        reference_episode_id = cfg.params.get("reference_episode_id", 0)
#        xy_scale = cfg.params.get("xy_scale", 1.0)
#        
#        # 軌跡データを読み込み
#        if not data_path or data_path == "":
#            raise ValueError(f"link_relative_position_imitation_reward requires 'data_path' parameter but got empty path")
#        
#        print(f"[INFO] Loading reference data for relative positioning from: {data_path}")
#        all_episodes = torch.load(data_path, map_location=env.device)
#        
#        # 指定された環境・エピソードのデータを取得
#        if reference_env_id not in all_episodes:
#            raise ValueError(f"Environment {reference_env_id} not found in trajectory data. Available environments: {list(all_episodes.keys())}")
#        
#        if reference_episode_id >= len(all_episodes[reference_env_id]):
#            raise ValueError(f"Episode {reference_episode_id} not found for environment {reference_env_id}. Available episodes: 0-{len(all_episodes[reference_env_id])-1}")
#        
#        reference_episode = all_episodes[reference_env_id][reference_episode_id]
#        
#        # リンク位置軌跡と姿勢軌跡を抽出
#        relative_link_positions = []
#        base_orientations = []
#        
#        for step in reference_episode:
#            if "link_positions" not in step:
#                raise ValueError(f"Trajectory data missing 'link_positions' key. Available keys: {list(step.keys())}")
#            if "link_orientations" not in step:
#                raise ValueError(f"Trajectory data missing 'link_orientations' key. Available keys: {list(step.keys())}")
#            
#            link_pos = step["link_positions"].squeeze(0)  # (19, 3)
#            link_orientations = step["link_orientations"].squeeze(0)  # (19, 4) - quaternions for all links
#            base_quat = link_orientations[0, :]  # base_linkの姿勢 (4,) - quaternion
#            base_pos = link_pos[0, :]  # base_linkの位置 (3,)
#            
#            # ワールド座標での相対位置
#            relative_pos_world = link_pos - base_pos.unsqueeze(0)  # (19, 3)
#            
#            # base_linkのローカル座標系に変換（姿勢を考慮）
#            from isaaclab.utils.math import quat_apply_inverse
#            relative_pos_local = quat_apply_inverse(base_quat.unsqueeze(0), relative_pos_world)  # (19, 3)
#            
#            # XY方向にスケーリングを適用（Z方向は維持）
#            scaled_relative_pos = relative_pos_local.clone()
#            scaled_relative_pos[:, 0] *= xy_scale  # X方向
#            scaled_relative_pos[:, 1] *= xy_scale  # Y方向
#            # Z方向（高さ）はそのまま
#            
#            relative_link_positions.append(scaled_relative_pos)
#            base_orientations.append(base_quat)
#        
#        # テンソルに変換して保存
#        self.reference_relative_positions = torch.stack(relative_link_positions).to(env.device)  # (T, num_links, 3)
#        self.reference_base_orientations = torch.stack(base_orientations).to(env.device)  # (T, 4)
#        self.trajectory_length = len(reference_episode)
#        
#        print(f"[INFO] Loaded relative reference trajectory with orientation: Env {reference_env_id}, Episode {reference_episode_id}")
#        print(f"[INFO] XY scaling factor: {xy_scale}")
#        print(f"[INFO] Trajectory length: {self.trajectory_length} steps")
#        print(f"[INFO] Reference relative positions shape: {self.reference_relative_positions.shape}")  # (T, num_links, 3)
#        
#        # 各環境の現在時刻ステップ（循環的に使用）
#        self.current_step = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
#    
#    def reset(self, env_ids):
#        """エピソードリセット時に時刻ステップを0に戻す"""
#        self.current_step[env_ids] = 0
#    
#    def __call__(
#        self,
#        env: ManagerBasedRLEnv,
#        data_path: str,
#        reference_env_id: int = 0,
#        reference_episode_id: int = 0,
#        important_link_indices: list = [0, 17, 18],
#        weight_scale: float = 2.0,
#        xy_scale: float = 1.0,
#        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
#    ) -> torch.Tensor:
#        # 現在のロボットのリンク位置と姿勢を取得
#        asset: Articulation = env.scene[asset_cfg.name]
#        current_link_positions = asset.data.body_pos_w  # (num_envs, num_links, 3)
#        current_base_quat = asset.data.root_quat_w  # (num_envs, 4)
#        
#        # base_linkからの相対位置を計算（向きを考慮）
#        current_base_positions = current_link_positions[:, 0, :]  # (num_envs, 3)
#        current_relative_positions_world = current_link_positions - current_base_positions.unsqueeze(1)  # (num_envs, num_links, 3)
#        
#        # base_linkのローカル座標系に変換（ベクトル化）
#        from isaaclab.utils.math import quat_apply_inverse
#        # quat_apply_inverseをベクトル化して一括計算
#        # current_base_quat: (num_envs, 4) -> (num_envs, 1, 4) for broadcasting
#        # current_relative_positions_world: (num_envs, num_links, 3)
#        base_quat_expanded = current_base_quat.unsqueeze(1)  # (num_envs, 1, 4)
#        
#        # Reshape for batch processing: (num_envs * num_links, 4) and (num_envs * num_links, 3)
#        batch_size = env.num_envs * current_relative_positions_world.shape[1]
#        base_quat_batched = base_quat_expanded.expand(-1, current_relative_positions_world.shape[1], -1).reshape(batch_size, 4)  # (num_envs * num_links, 4)
#        relative_pos_batched = current_relative_positions_world.reshape(batch_size, 3)  # (num_envs * num_links, 3)
#        
#        # Apply inverse quaternion transformation in batch
#        relative_pos_local_batched = quat_apply_inverse(base_quat_batched, relative_pos_batched)  # (num_envs * num_links, 3)
#        
#        # Reshape back to original format
#        current_relative_positions_local = relative_pos_local_batched.reshape(env.num_envs, current_relative_positions_world.shape[1], 3)  # (num_envs, num_links, 3)
#        
#        # 参照軌跡を使用した相対位置模倣学習報酬（ベクトル化実装）
#        # 現在の時刻ステップ（循環）
#        time_steps = self.current_step % self.trajectory_length  # (num_envs,)
#        
#        # 参照相対位置を取得（重要リンクのみ）
#        reference_relative_positions = self.reference_relative_positions[time_steps, :, :][:, important_link_indices, :]  # (num_envs, num_important_links, 3)
#        
#        # 現在相対位置を取得（重要リンクのみ）
#        current_relative_positions_important = current_relative_positions_local[:, important_link_indices, :]  # (num_envs, num_important_links, 3)
#        
#        # L2距離を計算
#        position_errors = torch.norm(current_relative_positions_important - reference_relative_positions, dim=-1)  # (num_envs, num_important_links)
#        
#        # 平均誤差を計算し、報酬に変換（誤差が大きいほど大きなペナルティ）
#        avg_errors = position_errors.mean(dim=-1)  # (num_envs,)
#        # 二乗ペナルティでハズレに対するペナルティを大きくする
#        reward = -(avg_errors ** 2) * weight_scale
#        
#        # 時刻ステップを進める
#        self.current_step += 1
#        
#        return reward
        
class link_relative_position_imitation_reward(ManagerTermBase):
    """模倣学習用報酬 - base_link に対する相対リンク位置（向き込み）を真似する."""

    def __init__(self, env: ManagerBasedRLEnv, cfg: RewardTermCfg):
        # ★ IsaacLab の他の Term と同じ順序にする: (env, cfg)
        super().__init__(cfg, env)

        # --------------------------------------------------
        # パラメータ取得
        # --------------------------------------------------
        params = cfg.params
        data_path: str = params.get("data_path", "")
        reference_env_id: int = params.get("reference_env_id", 0)
        reference_episode_id: int = params.get("reference_episode_id", 0)

        # 重要リンク (例: base, left_foot, right_foot)
        self.important_link_indices: list[int] = params.get(
            "important_link_indices", [0, 17, 18]
        )
        # Xのスケーリング係数（Xの範囲狭める）
        self.x_scale: float = params.get("x_scale", 1.0)
        self.sigma: float = params.get("sigma", 0.05)
        
        if not data_path:
            raise ValueError(
                "link_relative_position_imitation_reward requires 'data_path' in cfg.params"
            )

        print(f"[INFO] Loading reference data for relative positioning from: {data_path}")
        all_episodes = torch.load(data_path, map_location=env.device)

        if reference_env_id not in all_episodes:
            raise ValueError(
                f"Environment {reference_env_id} not found in trajectory data. "
                f"Available environments: {list(all_episodes.keys())}"
            )

        if reference_episode_id >= len(all_episodes[reference_env_id]):
            raise ValueError(
                f"Episode {reference_episode_id} not found for environment {reference_env_id}. "
                f"Available episodes: 0-{len(all_episodes[reference_env_id]) - 1}"
            )

        reference_episode = all_episodes[reference_env_id][reference_episode_id]

        # --------------------------------------------------
        # 参照軌跡から base 相対のリンク位置（ローカル座標）を作る
        # --------------------------------------------------
        relative_link_positions = []

        for step in reference_episode:
            if "link_positions" not in step:
                raise ValueError(
                    f"Trajectory data missing 'link_positions' key. "
                    f"Available keys: {list(step.keys())}"
                )
            if "link_orientations" not in step:
                raise ValueError(
                    f"Trajectory data missing 'link_orientations' key. "
                    f"Available keys: {list(step.keys())}"
                )

            # (19, 3)
            link_pos = step["link_positions"].squeeze(0)
            # (19, 4)
            link_orientations = step["link_orientations"].squeeze(0)

            base_quat = link_orientations[0, :]    # (4,)
            base_pos = link_pos[0, :]              # (3,)

            # base から見た相対位置 (world 座標)
            # -> (num_links, 3)
            relative_pos_world = link_pos - base_pos.unsqueeze(0)

            # quat_apply_inverse は (N,4),(N,3) 前提なので expand して揃える
            num_links = relative_pos_world.shape[0]
            base_quat_exp = base_quat.unsqueeze(0).expand(num_links, -1)  # (num_links, 4)

            # base ローカル座標系に変換
            relative_pos_local = quat_apply_inverse(base_quat_exp, relative_pos_world)  # (num_links, 3)

            # X スケーリング（X の誤差を強調する用途）
            if self.x_scale != 1.0:
                scaled_relative_pos = relative_pos_local.clone()
                scaled_relative_pos[:, 0] *= self.x_scale
            else:
                scaled_relative_pos = relative_pos_local

            relative_link_positions.append(scaled_relative_pos)

        # (T, num_links, 3)
        self.reference_relative_positions = torch.stack(relative_link_positions).to(env.device)
        self.trajectory_length = len(reference_episode)

        print(
            f"[INFO] Loaded relative reference trajectory: Env {reference_env_id}, "
            f"Episode {reference_episode_id}"
        )
        print(f"[INFO] X scaling factor: {self.x_scale}")
        print(f"[INFO] Trajectory length: {self.trajectory_length} steps")
        print(
            f"[INFO] Reference relative positions shape: "
            f"{self.reference_relative_positions.shape}"
        )

        # 各 env の「参照軌跡のどのステップを見ているか」
        self.current_step = torch.zeros(
            env.num_envs, dtype=torch.long, device=env.device
        )

    # --------------------------------------------------
    # Reset
    # --------------------------------------------------
    def reset(self, env_ids: torch.Tensor):
        """エピソードリセット時に時刻ステップを0に戻す"""
        self.current_step[env_ids] = 0

    # --------------------------------------------------
    # Call
    # --------------------------------------------------
    def __call__(
        self,
        env: ManagerBasedRLEnv,
        # 以下の引数は RewardsCfg.params との互換性のために残すが、
        # 実際のデータは __init__ 時に読み込んでいるのでここでは基本使わない
        data_path: str | None = None,
        reference_env_id: int = 0,
        reference_episode_id: int = 0,
        important_link_indices: list | None = None,
        x_scale: float | None = None,
        sigma: float | None = None,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ) -> torch.Tensor:
        # 実際に使うパラメータは self.* を優先
        if important_link_indices is None:
            important_link_indices = self.important_link_indices
        if x_scale is None:
            x_scale = self.x_scale
        if sigma is None:
            sigma = self.sigma
        # --------------------------------------------------
        # 現在のロボットのリンク位置・姿勢
        # --------------------------------------------------
        asset: Articulation = env.scene[asset_cfg.name]
        current_link_positions = asset.data.body_pos_w   # (N, num_links, 3)
        current_base_quat = asset.data.root_quat_w       # (N, 4)

        # base 位置
        current_base_positions = current_link_positions[:, 0, :]  # (N, 3)

        # base から見た相対位置 (world)
        current_relative_positions_world = (
            current_link_positions - current_base_positions.unsqueeze(1)
        )  # (N, num_links, 3)

        # base ローカル座標系に変換 (バッチ処理)
        num_envs, num_links, _ = current_relative_positions_world.shape
        base_quat_expanded = current_base_quat.unsqueeze(1).expand(-1, num_links, -1)
        base_quat_batched = base_quat_expanded.reshape(-1, 4)         # (N*num_links, 4)
        relative_pos_batched = current_relative_positions_world.reshape(-1, 3)  # (N*num_links, 3)

        relative_pos_local_batched = quat_apply_inverse(
            base_quat_batched, relative_pos_batched
        )  # (N*num_links, 3)

        current_relative_positions_local = relative_pos_local_batched.reshape(
            num_envs, num_links, 3
        )  # (N, num_links, 3)

        # --------------------------------------------------
        # 参照軌跡から対応ステップの相対位置を取り出す
        # --------------------------------------------------
        time_steps = self.current_step % self.trajectory_length  # (N,)

        # (N, num_links, 3) → 重要リンクのみ (N, K, 3)
        ref_all = self.reference_relative_positions[time_steps, :, :]  # (N, num_links, 3)
        reference_relative_positions = ref_all[:, important_link_indices, :]  # (N, K, 3)

        current_relative_positions_important = current_relative_positions_local[
            :, important_link_indices, :
        ]  # (N, K, 3)

        # --------------------------------------------------
        # L2 誤差 → 報酬
        # --------------------------------------------------
        position_errors = torch.norm(
            current_relative_positions_important - reference_relative_positions,
            dim=-1,
        )  # (N, K)

        avg_errors = position_errors.mean(dim=-1)  # (N,)
        reward = torch.exp(-(avg_errors / sigma)**2 )

        # 短時間の模倣は報酬を与えない        
        #coef = torch.clamp(self.current_step, max=100) / 100.0
        #reward = reward * coef
        
        # 参照の時刻ステップを進める（循環利用）
        self.current_step += 1

        return reward


class joint_angle_imitation_reward(ManagerTermBase):
    """模倣学習用報酬 - 参照軌跡のジョイント角度に近づく報酬を与える"""
    
    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        
        # パラメータから参照軌跡の情報を取得
        data_path = cfg.params.get("data_path", "")
        reference_env_id = cfg.params.get("reference_env_id", 0)
        reference_episode_id = cfg.params.get("reference_episode_id", 0)
        
        # 軌跡データを読み込み
        if not data_path or data_path == "":
            raise ValueError(f"joint_angle_imitation_reward requires 'data_path' parameter but got empty path")
        
        print(f"[INFO] Loading reference joint angle data from: {data_path}")
        all_episodes = torch.load(data_path, map_location=env.device)
        
        # 指定された環境・エピソードのデータを取得
        if reference_env_id not in all_episodes:
            raise ValueError(f"Environment {reference_env_id} not found in trajectory data. Available environments: {list(all_episodes.keys())}")
        
        if reference_episode_id >= len(all_episodes[reference_env_id]):
            raise ValueError(f"Episode {reference_episode_id} not found for environment {reference_env_id}. Available episodes: 0-{len(all_episodes[reference_env_id])-1}")
        
        reference_episode = all_episodes[reference_env_id][reference_episode_id]
        
        # ジョイント角度軌跡を抽出
        joint_angles = []
        
        for step in reference_episode:
            if "joint_positions" not in step:
                raise ValueError(f"Trajectory data missing 'joint_positions' key. Available keys: {list(step.keys())}")
            
            joint_pos = step["joint_positions"].squeeze(0)  # (num_joints,) - 環境次元を削除
            joint_angles.append(joint_pos)
        
        # テンソルに変換して保存
        self.reference_joint_angles = torch.stack(joint_angles).to(env.device)  # (T, num_joints)
        self.trajectory_length = len(reference_episode)
        
        print(f"[INFO] Loaded reference joint angle trajectory: Env {reference_env_id}, Episode {reference_episode_id}")
        print(f"[INFO] Trajectory length: {self.trajectory_length} steps")
        print(f"[INFO] Reference joint angles shape: {self.reference_joint_angles.shape}")  # (T, num_joints)
        
        # 各環境の現在時刻ステップ（循環的に使用）
        self.current_step = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    
    def reset(self, env_ids):
        """エピソードリセット時に時刻ステップを0に戻す"""
        self.current_step[env_ids] = 0
    
    def __call__(
        self,
        env: ManagerBasedRLEnv,
        data_path: str,
        reference_env_id: int = 0,
        reference_episode_id: int = 0,
        important_joint_indices: list = None,  # 特定ジョイントに限定する場合
        weight_scale: float = 1.0,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
    ) -> torch.Tensor:
        # 現在のロボットのジョイント角度を取得
        asset: Articulation = env.scene[asset_cfg.name]
        current_joint_angles = asset.data.joint_pos  # (num_envs, num_joints)
        
        # 各環境の現在時刻ステップに対応する参照ジョイント角度を取得
        reference_joint_angles = self.reference_joint_angles[self.current_step % self.trajectory_length]  # (num_envs, num_joints)
        
        # 重要なジョイントのみを比較する場合
        if important_joint_indices is not None:
            current_angles_subset = current_joint_angles[:, important_joint_indices]  # (num_envs, len(important_joint_indices))
            reference_angles_subset = reference_joint_angles[:, important_joint_indices]  # (num_envs, len(important_joint_indices))
        else:
            current_angles_subset = current_joint_angles
            reference_angles_subset = reference_joint_angles
        
        # 角度差を計算（L1ノルム使用）
        angle_differences = torch.norm(current_angles_subset - reference_angles_subset, p=1, dim=-1)  # (num_envs,)
        
        # 報酬は角度差が小さいほど大きくする（指数関数で変換）
        reward = torch.exp(-angle_differences * weight_scale)
        
        # 時刻ステップを進める
        self.current_step += 1
        
        return reward


class x_direction_imitation_reward(ManagerTermBase):
    """X方向のみの模倣学習用報酬 - 参照軌跡のX方向相対位置のみに近づく報酬を与える"""
    
    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        
        # パラメータから参照軌跡の情報を取得
        data_path = cfg.params.get("data_path", "")
        reference_env_id = cfg.params.get("reference_env_id", 0)
        reference_episode_id = cfg.params.get("reference_episode_id", 0)
        xy_scale = cfg.params.get("xy_scale", 1.0)
        
        # 軌跡データを読み込み
        if not data_path or data_path == "":
            raise ValueError(f"x_direction_imitation_reward requires 'data_path' parameter but got empty path")
        
        print(f"[INFO] Loading reference data for X-direction positioning from: {data_path}")
        all_episodes = torch.load(data_path, map_location=env.device)
        
        # 指定された環境・エピソードのデータを取得
        if reference_env_id not in all_episodes:
            raise ValueError(f"Environment {reference_env_id} not found in trajectory data. Available environments: {list(all_episodes.keys())}")
        
        if reference_episode_id >= len(all_episodes[reference_env_id]):
            raise ValueError(f"Episode {reference_episode_id} not found for environment {reference_env_id}. Available episodes: 0-{len(all_episodes[reference_env_id])-1}")
        
        reference_episode = all_episodes[reference_env_id][reference_episode_id]
        
        # X方向の相対位置のみを抽出
        relative_x_positions = []
        
        for step in reference_episode:
            if "link_positions" not in step:
                raise ValueError(f"Trajectory data missing 'link_positions' key. Available keys: {list(step.keys())}")
            if "link_orientations" not in step:
                raise ValueError(f"Trajectory data missing 'link_orientations' key. Available keys: {list(step.keys())}")
            
            link_pos = step["link_positions"].squeeze(0)  # (19, 3)
            link_orientations = step["link_orientations"].squeeze(0)  # (19, 4)
            base_quat = link_orientations[0, :]  # base_linkの姿勢 (4,)
            base_pos = link_pos[0, :]  # base_linkの位置 (3,)
            
            # ワールド座標での相対位置
            relative_pos_world = link_pos - base_pos.unsqueeze(0)  # (19, 3)
            
            # base_linkのローカル座標系に変換
            from isaaclab.utils.math import quat_apply_inverse
            relative_pos_local = quat_apply_inverse(base_quat.unsqueeze(0), relative_pos_world)  # (19, 3)
            
            # X方向のみ抽出してスケーリング適用
            relative_x = relative_pos_local[:, 0] * xy_scale  # (19,)
            
            relative_x_positions.append(relative_x)
        
        # テンソルに変換して保存
        self.reference_x_positions = torch.stack(relative_x_positions).to(env.device)  # (T, num_links)
        self.trajectory_length = len(reference_episode)
        
        print(f"[INFO] Loaded X-direction reference trajectory: Env {reference_env_id}, Episode {reference_episode_id}")
        print(f"[INFO] XY scaling factor: {xy_scale}")
        print(f"[INFO] Trajectory length: {self.trajectory_length} steps")
        print(f"[INFO] Reference X positions shape: {self.reference_x_positions.shape}")
        
        # 各環境の現在時刻ステップ（循環的に使用）
        self.current_step = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    
    def reset(self, env_ids):
        """エピソードリセット時に時刻ステップを0に戻す"""
        self.current_step[env_ids] = 0
    
    def __call__(
        self,
        env: ManagerBasedRLEnv,
        data_path: str,
        reference_env_id: int = 0,
        reference_episode_id: int = 0,
        important_link_indices: list = [0, 17, 18],
        weight_scale: float = 2.0,
        xy_scale: float = 1.0,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
    ) -> torch.Tensor:
        # 現在のロボットのリンク位置と姿勢を取得
        asset: Articulation = env.scene[asset_cfg.name]
        current_link_positions = asset.data.body_pos_w  # (num_envs, num_links, 3)
        current_base_quat = asset.data.root_quat_w  # (num_envs, 4)
        
        # base_linkからの相対位置を計算
        current_base_positions = current_link_positions[:, 0, :]  # (num_envs, 3)
        current_relative_positions_world = current_link_positions - current_base_positions.unsqueeze(1)  # (num_envs, num_links, 3)
        
        # base_linkのローカル座標系に変換（ベクトル化）
        from isaaclab.utils.math import quat_apply_inverse
        base_quat_expanded = current_base_quat.unsqueeze(1)  # (num_envs, 1, 4)
        
        # Reshape for batch processing
        batch_size = env.num_envs * current_relative_positions_world.shape[1]
        base_quat_batched = base_quat_expanded.expand(-1, current_relative_positions_world.shape[1], -1).reshape(batch_size, 4)
        relative_pos_batched = current_relative_positions_world.reshape(batch_size, 3)
        
        # Apply inverse quaternion transformation in batch
        relative_pos_local_batched = quat_apply_inverse(base_quat_batched, relative_pos_batched)
        
        # Reshape back and extract X direction only
        current_relative_positions_local = relative_pos_local_batched.reshape(env.num_envs, current_relative_positions_world.shape[1], 3)
        current_x_positions = current_relative_positions_local[:, :, 0]  # (num_envs, num_links) - X direction only
        
        # 参照軌跡を使用したX方向模倣学習報酬
        time_steps = self.current_step % self.trajectory_length  # (num_envs,)
        
        # 各環境の現在時刻に対応する参照X位置を取得
        reference_x_current = self.reference_x_positions[time_steps]  # (num_envs, num_links)
        
        # 重要なリンクのみ抽出
        current_x_subset = current_x_positions[:, important_link_indices]  # (num_envs, len(important_link_indices))
        reference_x_subset = reference_x_current[:, important_link_indices]  # (num_envs, len(important_link_indices))
        
        # X方向の差分を計算
        x_differences = torch.abs(current_x_subset - reference_x_subset)  # (num_envs, len(important_link_indices))
        
        # 平均誤差を計算
        avg_errors = torch.mean(x_differences, dim=-1)  # (num_envs,)
        
        # 報酬は差分が小さいほど大きくする（二次ペナルティ）
        reward = -(avg_errors ** 2) * weight_scale
        
        # 時刻ステップを進める
        self.current_step += 1
        
        return reward


def gait_phase_reward(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces", body_names=["right_foot", "left_foot"]),
    phase_offset: float = 0.5,
) -> torch.Tensor:
    """位相ベースの歩容報酬（スイング相で接地ペナルティ、スタンス相で足移動ペナルティ）"""
    
    # 観測値からsin/cos値を取得（42, 43番目）
    obs = env.obs_buf["policy"]
    sin_phase = obs[:, 42]  # sin(2π * phase)
    cos_phase = obs[:, 43]  # cos(2π * phase)
    
    # 位相を復元 (atan2でsin, cosから位相を求める)
    phase = torch.atan2(sin_phase, cos_phase) / (2 * torch.pi) % 1.0
    
    # 左右の位相（右足が0.5位相ずれ）
    phase_left = phase
    phase_right = (phase + phase_offset) % 1.0
    
    # スイング相マスク（位相0〜0.5がスイング）
    swing_mask_left = (phase_left < 0.5).float()
    swing_mask_right = (phase_right < 0.5).float()
    
    # 接触センサからの接触力を取得
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    contact_forces = contact_sensor.data.net_forces_w  # Shape: [num_envs, num_bodies, 3]
    
    # 右足、左足の順で取得
    grf_right = torch.norm(contact_forces[:, 0, :], dim=-1)  # right_foot
    grf_left = torch.norm(contact_forces[:, 1, :], dim=-1)   # left_foot
    
    # 足速度を取得 (body index: left_foot=17, right_foot=18)
    asset: Articulation = env.scene[asset_cfg.name]
    body_vel = asset.data.body_lin_vel_w
    vel_left = torch.norm(body_vel[:, 17, :], dim=-1)
    vel_right = torch.norm(body_vel[:, 18, :], dim=-1)
    
    # スイング相で接地していたらペナルティ
    r_grf = -(swing_mask_left * (1 - torch.exp(-0.01 * grf_left ** 2)) +
              swing_mask_right * (1 - torch.exp(-0.01 * grf_right ** 2)))
    
    # スタンス相で足が動いていたらペナルティ
    r_spd = -((1 - swing_mask_left) * (1 - torch.exp(-2 * vel_left ** 2)) +
              (1 - swing_mask_right) * (1 - torch.exp(-2 * vel_right ** 2)))
    
    return r_grf + r_spd