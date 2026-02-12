import torch
import genesis as gs
from genesis.utils.geom import quat_to_xyz, inv_quat, transform_quat_by_quat, quat_to_R, xyz_to_quat


class RewardMixin:
    def _reward_target(self):
        target_rew = torch.square(self.last_rel_pos) - torch.square(self.rel_pos)
        return torch.sum(target_rew, dim=1)

    def _reward_smooth(self):
        return torch.sum(torch.square(self.actions - self.last_actions), dim=1)

    def _reward_yaw(self):
        yaw = self.base_euler[:, 2]
        yaw = torch.where(yaw > 180, yaw - 360, yaw) / 180 * 3.14159
        return torch.exp(self.reward_cfg["yaw_lambda"] * torch.abs(yaw))

    def _reward_angular(self):
        return torch.norm(self.base_ang_vel / 3.14159, dim=1)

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

    def _reward_safety_static(self):
        lidar_distances = self._get_lidar_distances() * self.lidar_range
        safety_reward = torch.log((self.lidar_range - lidar_distances).clamp(min=1e-6))
        return safety_reward.mean(dim=(1, 2, 3))

    def _reward_safety_dynamic(self):
        if not getattr(self, "enable_dynamic_obstacles", False) or self.num_obstacles == 0:
            return torch.zeros(self.num_envs, device=self.device, dtype=gs.tc_float)

        drone_pos = self.base_pos
        obs_pos = self.dyn_obs_state[:, :3]
        distances = torch.cdist(drone_pos, obs_pos)
        min_distances, _ = distances.min(dim=1)
        return torch.log((self.lidar_range - min_distances).clamp(min=1e-6))

    def _reward_vel(self):
        rel_pos = self.rel_pos
        distance = torch.norm(rel_pos, dim=1, keepdim=True).clamp(min=1e-6)
        direction = rel_pos / distance
        velocity = self.base_lin_vel
        return (velocity * direction).sum(dim=1)

    def _reward_height_penalty(self):
        height_range = self.reward_cfg.get("height_range", [0.2, 4.0])
        min_height, max_height = height_range[0], height_range[1]

        height = self.base_pos[:, 2]
        penalty = torch.zeros_like(height)

        high_mask = height > (max_height + 0.2)
        penalty[high_mask] = (height[high_mask] - max_height - 0.2) ** 2

        low_mask = height < (min_height - 0.2)
        penalty[low_mask] = (min_height - 0.2 - height[low_mask]) ** 2

        return penalty

    def _reward_base(self):
        return torch.ones(self.num_envs, device=self.device, dtype=gs.tc_float)
