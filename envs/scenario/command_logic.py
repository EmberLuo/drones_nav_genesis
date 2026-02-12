import torch


def gs_rand_float(lower, upper, shape, device):
    return (upper - lower) * torch.rand(size=shape, device=device) + lower


class CommandMixin:
    def _resample_commands(self, envs_idx):
        if len(envs_idx) == 0:
            return

        self.commands[envs_idx] = self.next_commands[envs_idx]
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
        positions = torch.zeros(n_envs, 3, device=self.device)

        max_attempts = int(self.goal_sample_cfg.get("max_attempts", 20))
        base_margin = float(
            self.goal_sample_cfg.get("safety_margin", max(0.1, self.obstacle_clear_radius * 0.5))
        )
        dyn_scale = float(self.goal_sample_cfg.get("dynamic_margin_scale", 0.8))

        static_obstacles = getattr(self, "_obstacle_positions_env", None)
        dyn_obstacles = getattr(self, "dyn_obs_state", None)

        for attempt in range(max_attempts):
            positions[:, 0] = gs_rand_float(x_range[0], x_range[1], (n_envs,), self.device)
            positions[:, 1] = gs_rand_float(y_range[0], y_range[1], (n_envs,), self.device)
            positions[:, 2] = gs_rand_float(z_range[0], z_range[1], (n_envs,), self.device)

            valid_mask = torch.ones(n_envs, dtype=torch.bool, device=self.device)

            if static_obstacles is not None and static_obstacles.shape[0] > 0:
                for obs_idx in range(static_obstacles.shape[0]):
                    obs_pos = static_obstacles[obs_idx, 0, :2]
                    dist_xy = torch.norm(positions[:, :2] - obs_pos.unsqueeze(0), dim=1)
                    if attempt < max_attempts - 1:
                        valid_mask &= dist_xy > base_margin

            if dyn_obstacles is not None and dyn_obstacles.shape[0] > 0:
                for obs_idx in range(dyn_obstacles.shape[0]):
                    obs_pos = dyn_obstacles[obs_idx, :2]
                    dist_xy = torch.norm(positions[:, :2] - obs_pos.unsqueeze(0), dim=1)
                    if attempt < max_attempts - 1:
                        valid_mask &= dist_xy > (base_margin * dyn_scale)

            if valid_mask.all():
                break

        return positions

    def _at_target(self):
        return (
            (torch.norm(self.rel_pos, dim=1) < self.episode_cfg["at_target_threshold"])
            .nonzero(as_tuple=False)
            .flatten()
        )

    def get_observations(self):
        return self.obs_buf

    def get_privileged_observations(self):
        return None
