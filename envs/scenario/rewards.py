import torch
import genesis as gs
from genesis.utils.geom import quat_to_xyz, inv_quat, transform_quat_by_quat, quat_to_R, xyz_to_quat


class RewardMixin:
    def _reward_target(self):
        target_rew = torch.square(self.last_rel_pos) - torch.square(self.rel_pos)
        return torch.sum(target_rew, dim=1)

    def _reward_smooth(self):
        """Smoothness reward combining bodyrate penalty and action difference.
        
        Following paper formula: r_smoothness = ||ω|| + ||a - a_last||
        where ω is bodyrate and a is action vector.
        Note: Config reward_scales.smooth should be negative to make this a cost.
        """
        # Bodyrate penalty term: ||ω||
        term_omega = torch.norm(self.base_ang_vel, dim=1)  # [N]
        
        # Action difference term: ||a - a_last||
        term_actdiff = torch.sum(torch.abs(self.actions - self.last_actions), dim=1)  # [N]
        
        # Combine both terms (will be multiplied by negative scale in config)
        return term_omega + term_actdiff

    def _reward_yaw(self):
        rotmat = quat_to_R(self.base_quat)                            # [N, 3, 3]
        body_x = rotmat[:, :, 0]                                      # [N, 3] body x-axis in world frame
        vel = self.base_lin_vel                                       # [N, 3]
        vel_norm = torch.norm(vel, dim=1, keepdim=True).clamp(min=1e-6)
        vel_dir = vel / vel_norm                                      # [N, 3]
        return (body_x * vel_dir).sum(dim=1)                          # [N]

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
        """Safety reward based on minimum lidar distance to static obstacles.

        ESDF formulation: r = 1 - exp(-k * d²)
        where d is the minimum distance to nearest obstacle across all lidar beams.
        """
        # Get raw lidar distances (unnormalized)
        lidar_distances = self._get_lidar_distances() * self.lidar_range   # [N, 1, H, W] actual metres

        # Get minimum distance across all lidar beams for each environment
        min_distances = lidar_distances.amin(dim=(1, 2, 3))  # [N]

        # ESDF shaping: 1 - exp(-k * d²)
        k = self.reward_cfg.get("esdf_k", 2.0)
        return 1.0 - torch.exp(-k * min_distances.square())

    def _reward_safety_dynamic(self):
        """Safety reward based on distance to dynamic obstacles.

        ESDF formulation: r = 1 - exp(-k * d²)
        where d is the minimum distance to nearest dynamic obstacle.
        """
        if not getattr(self, "enable_dynamic_obstacles", False) or self.num_dynamic_obstacles == 0:
            return torch.zeros(self.num_envs, device=self.device, dtype=gs.tc_float)

        # Compute distance to dynamic obstacles
        drone_pos = self.base_pos  # [N, 3]
        obs_pos = self.dyn_obs_state  # [num_dynamic_obstacles, 3]

        # Compute pairwise distances: [N, num_dynamic_obstacles]
        distances = torch.cdist(drone_pos, obs_pos)

        # Get minimum distance for each drone
        min_distances, _ = distances.min(dim=1)  # [N]

        # ESDF shaping: 1 - exp(-k * d²)
        k = self.reward_cfg.get("esdf_k", 2.0)
        return 1.0 - torch.exp(-k * min_distances.square())

    def _reward_vel(self):
        v_max = self.reward_cfg.get("v_max", 3.0)
        speed = torch.norm(self.base_lin_vel, dim=1)
        excess = torch.clamp(speed - v_max, min=0.0)
        return -torch.exp(excess) + 1.0

    def _reward_thrust(self):
        # Penalise thrust deviation from hover: r_thrust = |T - T_hover|
        # throttle_cmd is in [0, 1]; hover throttle ≈ 1 / twr_max (normalised)
        hover_throttle = 1.0 / float(self.action_cfg.get("twr_max", 3.5))
        return torch.abs(self.throttle_cmd - hover_throttle)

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
