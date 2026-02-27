import torch
import genesis as gs
from genesis.utils.geom import quat_to_R


class RewardMixin:
    def _height_for_penalty(self) -> torch.Tensor:
        """Return height in configured reference frame for z-penalty."""
        mode = str(self.reward_cfg.get("height_reference", "world")).lower()
        height_world = self.base_pos[:, 2]

        if mode in ("target", "goal", "command"):
            return height_world - self.commands[:, 2]
        if mode in ("episode_start", "relative_episode_start", "spawn"):
            return height_world - self.episode_start_pos[:, 2]
        if mode in ("init_state", "base_init", "relative_init"):
            return height_world - self.base_init_pos[2]
        return height_world

    def _reward_target(self):
        last_dist = torch.norm(self.last_rel_pos, dim=1)
        curr_dist = torch.norm(self.rel_pos, dim=1)
        return last_dist - curr_dist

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

    def _reward_angular(self):
        return torch.norm(self.base_ang_vel / 3.14159, dim=1)

    def _reward_crash(self):
        crash_rew = torch.zeros((self.num_envs,), device=self.device, dtype=gs.tc_float)
        crash_rew[self.crash_condition] = 1
        return crash_rew

    def _min_static_obstacle_distance(self) -> torch.Tensor:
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
        return esdf_lambda * (1.0 - torch.exp(-k * min_distances.square()))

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
        min_height = float(self.reward_cfg.get("z_min", height_range[0]))
        max_height = float(self.reward_cfg.get("z_max", height_range[1]))
        height = self._height_for_penalty()
        high_term = torch.clamp(height - max_height, min=0.0)
        low_term = torch.clamp(min_height - height, min=0.0)
        return torch.maximum(high_term, low_term)
