# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import SceneEntityCfg, ManagerTermBase, TerminationTermCfg as DoneTerm
from isaaclab.sensors import ContactSensor
from isaaclab.utils.math import quat_apply_inverse

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers.command_manager import CommandTerm


class link_relative_position_imitation(ManagerTermBase):
    """模倣学習用終了条件 - base_link に対する相対リンク位置（向き込み）を真似する.一定範囲を超えてしまったら終了"""

    def __init__(self, env: ManagerBasedRLEnv, cfg: DoneTerm):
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
        self.max_distance: float = params.get("max_distance", 0.03)
        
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
        max_distance: float | None = None,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ) -> torch.Tensor:
        # 実際に使うパラメータは self.* を優先
        if important_link_indices is None:
            important_link_indices = self.important_link_indices
        if x_scale is None:
            x_scale = self.x_scale
        if max_distance is None:
            max_distance = self.max_distance
            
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
        # L1 誤差が一定値を超えたら終了
        # --------------------------------------------------
        position_errors = torch.norm(
            current_relative_positions_important - reference_relative_positions,
            p=1,
            dim=-1,
        )  # (N, K)
        
        # 全リンクの誤差を合計
        total_errors = position_errors.sum(dim=-1)  # (N,)
        
        dones = total_errors > self.max_distance
        
        # 時刻ステップをインクリメント
        self.current_step += 1
        
        return dones


class alternating_step_failure(ManagerTermBase):
    """交互歩行失敗終了条件 - 反対足より前に出せずに着地した場合にエピソード終了"""
    
    def __init__(self, env: ManagerBasedRLEnv, cfg: DoneTerm):
        super().__init__(cfg, env)
        
        # 前フレームの接地状態を記録
        self.prev_left_contact = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self.prev_right_contact = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        
        # 離陸時の反対足の位置を記録（着地時の比較用）
        self.left_liftoff_opposite_pos = torch.zeros(env.num_envs, device=env.device)
        self.right_liftoff_opposite_pos = torch.zeros(env.num_envs, device=env.device)
        
        # 最初の数ステップは終了させない（初期化期間）
        self.step_count = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    
    def reset(self, env_ids: torch.Tensor):
        """環境リセット時の状態初期化"""
        self.prev_left_contact[env_ids] = False
        self.prev_right_contact[env_ids] = False
        self.left_liftoff_opposite_pos[env_ids] = 0.0
        self.right_liftoff_opposite_pos[env_ids] = 0.0
        self.step_count[env_ids] = 0
    
    def __call__(
        self,
        env: ManagerBasedRLEnv,
        min_step_forward: float = 0.01,
        contact_threshold: float = 1.0,
        grace_steps: int = 120,  # 初期化期間（2秒）
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        contact_sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces"),
    ) -> torch.Tensor:
        """
        Args:
            min_step_forward: 最小前進ステップ距離
            contact_threshold: 接地判定の力の閾値
            grace_steps: 終了判定を行わない初期化期間のステップ数
            asset_cfg: ロボットアセット設定
            contact_sensor_cfg: 接触センサー設定
        """
        self.step_count += 1
        
        # 初期化期間は終了させない
        if torch.all(self.step_count <= grace_steps):
            return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        
        # 接触センサーから接地状態を取得
        contact_sensor: ContactSensor = env.scene[contact_sensor_cfg.name]
        net_forces = contact_sensor.data.net_forces_w
        contact_force_norm = torch.linalg.norm(net_forces, dim=-1)
        
        # 左右足の接地状態（力の大きさで判定）
        left_contact = contact_force_norm[:, 1] > contact_threshold
        right_contact = contact_force_norm[:, 0] > contact_threshold
        
        # ロボットの足位置を取得
        asset: Articulation = env.scene[asset_cfg.name]
        current_link_positions = asset.data.body_pos_w
        current_base_quat = asset.data.root_quat_w
        base_pos = current_link_positions[:, 0, :]
        
        # 相対位置計算（base_linkローカル座標）
        relative_pos_world = current_link_positions - base_pos.unsqueeze(1)
        relative_pos_world_flat = relative_pos_world.reshape(-1, 3)
        num_links = current_link_positions.shape[1]
        base_quat_repeated = current_base_quat.unsqueeze(1).repeat(1, num_links, 1).reshape(-1, 4)
        
        relative_pos_local_flat = quat_apply_inverse(base_quat_repeated, relative_pos_world_flat)
        relative_pos_local = relative_pos_local_flat.reshape(current_link_positions.shape)
        
        # 足位置（X座標のみ）
        left_foot_x = relative_pos_local[:, 18, 0]
        right_foot_x = relative_pos_local[:, 17, 0]
        
        terminate = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        
        # 左足の離陸検出（前回接地、今回非接地）
        left_liftoff = self.prev_left_contact & (~left_contact)
        if left_liftoff.any():
            self.left_liftoff_opposite_pos[left_liftoff] = right_foot_x[left_liftoff]
        
        # 右足の離陸検出（前回接地、今回非接地）
        right_liftoff = self.prev_right_contact & (~right_contact)
        if right_liftoff.any():
            self.right_liftoff_opposite_pos[right_liftoff] = left_foot_x[right_liftoff]
        
        # 左足の着地検出と失敗判定
        left_landing = (~self.prev_left_contact) & left_contact
        if left_landing.any():
            grace_period_passed = self.step_count[left_landing] > grace_steps
            if grace_period_passed.any():
                grace_landing_indices = torch.where(left_landing & (self.step_count > grace_steps))[0]
                if len(grace_landing_indices) > 0:
                    forward_step = left_foot_x[grace_landing_indices] - self.left_liftoff_opposite_pos[grace_landing_indices]
                    failed_step = forward_step <= min_step_forward
                    terminate[grace_landing_indices] = failed_step
        
        # 右足の着地検出と失敗判定
        right_landing = (~self.prev_right_contact) & right_contact
        if right_landing.any():
            grace_period_passed = self.step_count[right_landing] > grace_steps
            if grace_period_passed.any():
                grace_landing_indices = torch.where(right_landing & (self.step_count > grace_steps))[0]
                if len(grace_landing_indices) > 0:
                    forward_step = right_foot_x[grace_landing_indices] - self.right_liftoff_opposite_pos[grace_landing_indices]
                    failed_step = forward_step <= min_step_forward
                    terminate[grace_landing_indices] = failed_step
        
        # 現在の接地状態を次回のために保存
        self.prev_left_contact = left_contact.clone()
        self.prev_right_contact = right_contact.clone()
        
        return terminate

