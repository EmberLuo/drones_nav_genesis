import torch
import genesis as gs
from genesis.utils.geom import quat_to_xyz, inv_quat, transform_quat_by_quat, quat_to_R, xyz_to_quat


class RewardMixin:
    def _reward_target(self):
        target_rew = torch.square(self.last_rel_pos) - torch.square(self.rel_pos)
        target_rew = torch.sum(target_rew, dim=1)
        return target_rew

    def _reward_smooth(self):
        smooth_rew = torch.sum(torch.square(self.actions - self.last_actions), dim=1)
        return smooth_rew

    def _reward_yaw(self):
        yaw = self.base_euler[:, 2]
        yaw = torch.where(yaw > 180, yaw - 360, yaw) / 180 * 3.14159
        yaw_rew = torch.exp(self.reward_cfg["yaw_lambda"] * torch.abs(yaw))
        return yaw_rew

    def _reward_angular(self):
        angular_rew = torch.norm(self.base_ang_vel / 3.14159, dim=1)
        return angular_rew

    def _reward_crash(self):
        crash_rew = torch.zeros((self.num_envs,), device=self.device, dtype=gs.tc_float)
        crash_rew[self.crash_condition] = 1
        return crash_rew

    def _reward_upright(self):
        yaw = quat_to_xyz(self.base_quat)[..., 2:3]
        zeros = torch.zeros_like(yaw)
        yaw_quat = xyz_to_quat(torch.cat([zeros, zeros, yaw], dim=-1))
        root_quat_local = transform_quat_by_quat(self.base_quat, inv_quat(yaw_quat))
        rotmat_local = quat_to_R(root_quat_local)
        norm_vec = rotmat_local[:, :, 2]
        return norm_vec[:, 2]

    # ===== New reward functions for comprehensive safety and navigation =====

    def _reward_safety_static(self):
        """Safety reward based on lidar distances to static obstacles.

        reward = log(lidar_range - distance), encouraging staying away from obstacles.
        """
        # Get raw lidar distances (unnormalized)
        lidar_distances = self._get_lidar_distances()  # [N, 1, H, V]
        lidar_distances = lidar_distances * self.lidar_range  # Restore to actual range

        # Safety reward: log of remaining distance to obstacle
        safety_reward = torch.log((self.lidar_range - lidar_distances).clamp(min=1e-6))
        # Average over all lidar beams
        safety_reward = safety_reward.mean(dim=(1, 2, 3))
        return safety_reward

    def _reward_safety_dynamic(self):
        """Safety reward based on distance to dynamic obstacles.

        Only active when dynamic obstacles are enabled.
        Returns 0 if no dynamic obstacles.
        """
        if not getattr(self, 'enable_dynamic_obstacles', False) or self.num_obstacles == 0:
            return torch.zeros(self.num_envs, device=self.device, dtype=gs.tc_float)

        # Compute distance to dynamic obstacles
        drone_pos = self.base_pos  # [N, 3]
        obs_pos = self.dyn_obs_state[:, :3]  # [num_obstacles, 3]

        # Compute pairwise distances: [N, num_obstacles]
        distances = torch.cdist(drone_pos, obs_pos)

        # Get minimum distance for each drone
        min_distances, _ = distances.min(dim=1)  # [N]

        # Safety reward: log of remaining distance
        safety_reward = torch.log((self.lidar_range - min_distances).clamp(min=1e-6))
        return safety_reward

    def _reward_vel(self):
        """Velocity reward: reward for moving towards the goal direction.

        reward = v · direction, where direction = (goal - pos) / distance
        """
        # Relative position to goal
        rel_pos = self.rel_pos  # [N, 3]
        distance = torch.norm(rel_pos, dim=1, keepdim=True).clamp(min=1e-6)

        # Direction towards goal (unit vector)
        direction = rel_pos / distance

        # Velocity in world frame
        velocity = self.base_lin_vel  # [N, 3]

        # Dot product: velocity magnitude in goal direction
        vel_reward = (velocity * direction).sum(dim=1)
        return vel_reward

    def _reward_height_penalty(self):
        """Penalty for flying too high or too low.

        Returns penalty when height is outside the configured range.
        """
        height_range = self.reward_cfg.get("height_range", [0.2, 4.0])
        min_height = height_range[0]
        max_height = height_range[1]

        height = self.base_pos[:, 2]  # [N]

        penalty = torch.zeros_like(height)

        # Penalty for flying too high
        high_mask = height > (max_height + 0.2)
        penalty[high_mask] = (height[high_mask] - max_height - 0.2) ** 2

        # Penalty for flying too low
        low_mask = height < (min_height - 0.2)
        penalty[low_mask] = (min_height - 0.2 - height[low_mask]) ** 2

        return penalty

    def _reward_base(self):
        """Base survival reward: constant reward for staying alive.

        Encourages the agent to survive longer episodes.
        """
        return torch.ones(self.num_envs, device=self.device, dtype=gs.tc_float)
