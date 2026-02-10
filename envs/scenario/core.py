import torch


def gs_rand_float(lower, upper, shape, device):
    return (upper - lower) * torch.rand(size=shape, device=device) + lower


class CoreMixin:
    def _resample_commands(self, envs_idx):
        self.commands[envs_idx] = self.next_commands[envs_idx]

        # Sample next commands with obstacle avoidance
        next_pos = self._sample_goal_avoiding_obstacles(
            len(envs_idx),
            self.command_cfg["pos_x_range"],
            self.command_cfg["pos_y_range"],
            self.command_cfg["pos_z_range"],
        )
        self.next_commands[envs_idx, 0] = next_pos[:, 0]
        self.next_commands[envs_idx, 1] = next_pos[:, 1]
        self.next_commands[envs_idx, 2] = next_pos[:, 2]

    def _sample_goal_avoiding_obstacles(self, n_envs, x_range, y_range, z_range):
        """Sample goal positions that avoid obstacles.
        
        Args:
            n_envs: number of environments to sample for
            x_range, y_range, z_range: [min, max] ranges for each coordinate
            
        Returns:
            positions: Tensor[n_envs, 3] of sampled positions
        """
        positions = torch.zeros(n_envs, 3, device=self.device)
        
        # Safety margin around obstacles
        safety_margin = getattr(self, 'obstacle_clear_radius', 1.0) * 0.5  # Allow closer than spawn point
        
        # Get obstacle positions if available
        static_obstacles = getattr(self, '_obstacle_positions_env', None)  # [num_obstacles, num_envs, 3]
        dyn_obstacles = getattr(self, 'dyn_obs_state', None)  # [num_obstacles, 13]
        
        max_attempts = 20
        for attempt in range(max_attempts):
            # Sample candidate positions
            positions[:, 0] = gs_rand_float(x_range[0], x_range[1], (n_envs,), self.device)
            positions[:, 1] = gs_rand_float(y_range[0], y_range[1], (n_envs,), self.device)
            positions[:, 2] = gs_rand_float(z_range[0], z_range[1], (n_envs,), self.device)
            
            # Check collisions with static obstacles (env 0 for shared map)
            valid_mask = torch.ones(n_envs, dtype=torch.bool, device=self.device)
            
            if static_obstacles is not None and static_obstacles.shape[0] > 0:
                # Check distance to each static obstacle for env 0
                for obs_idx in range(static_obstacles.shape[0]):
                    obs_pos = static_obstacles[obs_idx, 0, :2]  # [x, y] for env 0
                    dist_xy = torch.norm(positions[:, :2] - obs_pos.unsqueeze(0), dim=1)
                    # Simple collision: if too close to obstacle center
                    if attempt < max_attempts - 1:  # On last attempt, accept anything
                        valid_mask &= dist_xy > safety_margin
            
            # Check collisions with dynamic obstacles
            if dyn_obstacles is not None and dyn_obstacles.shape[0] > 0:
                # Check distance to each dynamic obstacle
                for obs_idx in range(dyn_obstacles.shape[0]):
                    obs_pos = dyn_obstacles[obs_idx, :2]  # [x, y]
                    dist_xy = torch.norm(positions[:, :2] - obs_pos.unsqueeze(0), dim=1)
                    if attempt < max_attempts - 1:
                        valid_mask &= dist_xy > safety_margin * 0.8  # Slightly smaller margin for dyn obs
            
            if valid_mask.all():
                break
            
            # For invalid positions, resample them
            invalid_count = (~valid_mask).sum().item()
            if invalid_count == 0:
                break
        
        return positions

    def _at_target(self):
        at_target = (
            (torch.norm(self.rel_pos, dim=1) < self.env_cfg["at_target_threshold"]).nonzero(as_tuple=False).flatten()
        )
        return at_target

    def get_observations(self):
        return self.obs_buf

    def get_privileged_observations(self):
        return None
