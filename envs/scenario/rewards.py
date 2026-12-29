import torch
import genesis as gs
from genesis.utils.geom import (
    quat_to_R,
    quat_to_xyz,
    inv_quat,
    transform_quat_by_quat,
    xyz_to_quat,
)


class RewardMixin:
    def _reward_target_progress(self):
        last_dist = torch.norm(self.last_rel_pos, dim=1)
        curr_dist = torch.norm(self.rel_pos, dim=1)
        return last_dist - curr_dist

    def _reward_target_distance(self):
        target_rew = torch.square(self.last_rel_pos) - torch.square(self.rel_pos)
        return torch.sum(target_rew, dim=1)

    def _reward_line_deviation(self):
        """Penalize lateral deviation from the respawn->goal line segment."""
        tol = float(self.reward_cfg.get("line_deviation_tolerance", 0.1))

        start = self.episode_start_pos
        goal = self.commands
        pos = self.base_pos

        line = goal - start
        line_len_sq = torch.sum(line * line, dim=1).clamp(min=1e-8)
        start_to_pos = pos - start

        # Projection coefficient on the start->goal segment.
        t = torch.sum(start_to_pos * line, dim=1) / line_len_sq
        t = torch.clamp(t, 0.0, 1.0)

        closest = start + t.unsqueeze(1) * line
        line_dist = torch.norm(pos - closest, dim=1)
        dist_excess = torch.clamp(line_dist - tol, min=0.0)
        return torch.square(dist_excess)

    def _reward_smooth(self):
        """Smoothness reward combining bodyrate penalty and action difference.
        
        Following paper formula: r_smoothness = ||ω|| + ||a - a_last||
        where ω is bodyrate and a is action vector.
        Note: Config reward_scales.smooth should be negative to make this a cost.
        """
        # Bodyrate penalty term: ||ω||
        term_omega = torch.norm(self.base_ang_vel, dim=1)  # [N]
        
        # Action difference term: ||a - a_last||
        term_actdiff = torch.norm(self.actions - self.last_actions, dim=1)  # [N]
        
        # Combine both terms (will be multiplied by negative scale in config)
        return term_omega + term_actdiff

    def _reward_yaw(self):
        rotmat = quat_to_R(self.base_quat)                            # [N, 3, 3]
        body_x = rotmat[:, :, 0]                                      # [N, 3] body x-axis in world frame
        vel = self.base_lin_vel                                       # [N, 3]
        vel_norm = torch.norm(vel, dim=1, keepdim=True).clamp(min=1e-6)
        vel_dir = vel / vel_norm                                      # [N, 3]
        return (body_x * vel_dir).sum(dim=1)                          # [N]

    def _reward_upright(self):
        # Remove yaw to make the reward insensitive to heading.
        yaw = quat_to_xyz(self.base_quat)[..., 2:3]
        zeros = torch.zeros_like(yaw)
        yaw_quat = xyz_to_quat(torch.cat([zeros, zeros, yaw], dim=-1))
        root_quat_local = transform_quat_by_quat(self.base_quat, inv_quat(yaw_quat))
        rotmat_local = quat_to_R(root_quat_local)
        norm_vec = rotmat_local[:, :, 2]
        return norm_vec[:, 2]

    def _reward_angular(self):
        return torch.norm(self.base_ang_vel / 3.14159, dim=1)

    def _reward_crash(self):
        crash_rew = torch.zeros((self.num_envs,), device=self.device, dtype=gs.tc_float)
        crash_rew[self.crash_condition] = 1
        return crash_rew

    def _reward_target_reached(self):
        target_reached = None
        if hasattr(self, "termination_reasons") and isinstance(self.termination_reasons, dict):
            target_reached = self.termination_reasons.get("target_reached", None)

        if target_reached is None:
            return torch.zeros((self.num_envs,), device=self.device, dtype=gs.tc_float)

        rew = torch.zeros((self.num_envs,), device=self.device, dtype=gs.tc_float)
        rew[target_reached] = 1
        return rew

    def _reward_ang_vel_termination(self):
        ang_vel_violation = None
        if hasattr(self, "termination_reasons") and isinstance(self.termination_reasons, dict):
            ang_vel_violation = self.termination_reasons.get("ang_vel_violation", None)

        if ang_vel_violation is None:
            return torch.zeros((self.num_envs,), device=self.device, dtype=gs.tc_float)

        rew = torch.zeros((self.num_envs,), device=self.device, dtype=gs.tc_float)
        rew[ang_vel_violation] = 1
        return rew

    def _min_static_obstacle_distance(self) -> torch.Tensor:
        if self.reward_cfg.get("geometry_esdf", False):
            idx = getattr(self, 'active_static_obstacle_indices', None)
            if not self.enable_static_obstacles or idx is None or idx.numel() == 0:
                return self.base_pos.new_full((self.num_envs,), float("inf"))
            return self._static_distances().amin(dim=1)
        if hasattr(self, "_get_lidar_min_distance_m"):
            return self._get_lidar_min_distance_m()
        # Fallback for legacy implementations.
        lidar_distances = self._get_lidar_distances()
        return lidar_distances.reshape(self.num_envs, -1).amin(dim=1)

    def _min_dynamic_obstacle_distance(self) -> torch.Tensor:
        if not getattr(self, "enable_dynamic_obstacles", False) or self.num_dynamic_obstacles == 0:
            return torch.full((self.num_envs,), float("inf"), device=self.device, dtype=gs.tc_float)

        # Distance from drone center to axis-aligned dynamic box surface.
        # For each env i and obstacle j:
        #   delta = |p_i - c_j| - half_size_j
        #   d_ij = ||max(delta, 0)||_2
        centers = self.dyn_obs_state.to(dtype=self.base_pos.dtype)                     # [M, 3]
        half_sizes = 0.5 * self.dyn_obs_sizes_tensor.to(dtype=self.base_pos.dtype)     # [M, 3]
        delta = torch.abs(self.base_pos.unsqueeze(1) - centers.unsqueeze(0)) - half_sizes.unsqueeze(0)
        outside = torch.clamp(delta, min=0.0)
        distances = torch.norm(outside, dim=2)                                          # [N, M]
        min_distances, _ = distances.min(dim=1)
        return min_distances

    def _reward_safety(self):
        """Unified ESDF safety reward from nearest static/dynamic obstacle."""
        min_static = self._min_static_obstacle_distance()
        min_dynamic = self._min_dynamic_obstacle_distance()
        min_distances = torch.minimum(min_static, min_dynamic)
        esdf_lambda = self.reward_cfg.get("esdf_lambda", 1.0)
        k = self.reward_cfg.get("esdf_k", 2.0)
        return -esdf_lambda * torch.exp(-k * min_distances.square())

    def _reward_vel(self):
        v_max = self.reward_cfg.get("v_max", 10.0)
        speed = torch.norm(self.base_lin_vel, dim=1)
        # Clamp excess to prevent exp() from overflowing
        excess = torch.clamp(speed - v_max, min=0.0, max=10.0)
        return -torch.exp(excess) + 1.0

    def _reward_thrust(self):
        # Paper-aligned normalized thrust penalty:
        # |T - g| / g == |T/g - 1|, where T/g is approximated by collective*twr_max.
        twr_max = float(self.action_cfg.get("twr_max", 3.5))
        collective = self.throttle_cmd.square()
        t_over_g = collective * twr_max
        return torch.abs(t_over_g - 1.0)

    def _reward_height_penalty(self):
        height_range = self.reward_cfg.get("height_range", [0.2, 4.0])
        min_height = float(height_range[0])
        max_height = float(height_range[1])
        # Penalty is computed in world frame with no extra dead-zone.
        height = self.base_pos[:, 2]
        penalty = torch.zeros_like(height)

        high_mask = height > max_height
        penalty[high_mask] = torch.square(height[high_mask] - max_height)

        low_mask = height < min_height
        penalty[low_mask] = torch.square(min_height - height[low_mask])

        return penalty
