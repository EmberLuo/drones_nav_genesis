import torch


def gs_rand_float(lower, upper, shape, device):
    return (upper - lower) * torch.rand(size=shape, device=device) + lower


class GoalRespawnMixin:
    def _sample_respawn_outside_obstacle_region(self, envs_idx: torch.Tensor) -> torch.Tensor:
        """Sample respawn positions outside obstacle region but inside termination bounds."""
        n = len(envs_idx)
        if n == 0:
            return torch.zeros((0, 3), device=self.device, dtype=torch.float32)

        respawn_cfg = self.episode_cfg
        mode = str(respawn_cfg.get("respawn_mode", "outer_ring"))
        if mode != "outer_ring":
            return self.base_init_pos.view(1, 3).repeat(n, 1)

        margin = float(respawn_cfg.get("respawn_margin", 0.5))
        max_attempts = int(respawn_cfg.get("respawn_max_attempts", 64))
        dyn_clearance = float(respawn_cfg.get("respawn_dynamic_clearance", 0.8))

        outer_x = float(self.termination_cfg["max_rel_x"]) - 1e-3
        outer_y = float(self.termination_cfg["max_rel_y"]) - 1e-3
        inner_x_low = float(self.obstacle_x_range[0]) - margin
        inner_x_high = float(self.obstacle_x_range[1]) + margin
        inner_y_low = float(self.obstacle_y_range[0]) - margin
        inner_y_high = float(self.obstacle_y_range[1]) + margin

        spawn_z = float(self.base_init_pos[2].item())
        positions = torch.zeros((n, 3), device=self.device, dtype=torch.float32)
        valid_mask = torch.zeros((n,), device=self.device, dtype=torch.bool)

        dyn_xy = None
        if getattr(self, "enable_dynamic_obstacles", False) and getattr(self, "num_obstacles", 0) > 0:
            dyn_xy = self.dyn_obs_state[:, :2]

        for _ in range(max_attempts):
            invalid = (~valid_mask).nonzero(as_tuple=False).flatten()
            if len(invalid) == 0:
                break

            cand_x = gs_rand_float(-outer_x, outer_x, (len(invalid),), self.device)
            cand_y = gs_rand_float(-outer_y, outer_y, (len(invalid),), self.device)
            cand = torch.stack(
                [
                    cand_x,
                    cand_y,
                    torch.full((len(invalid),), spawn_z, device=self.device, dtype=torch.float32),
                ],
                dim=1,
            )

            outside_obstacle_region = (
                (cand[:, 0] < inner_x_low)
                | (cand[:, 0] > inner_x_high)
                | (cand[:, 1] < inner_y_low)
                | (cand[:, 1] > inner_y_high)
            )

            if dyn_xy is not None:
                dists = torch.cdist(cand[:, :2], dyn_xy)
                dyn_ok = dists.min(dim=1).values > dyn_clearance
            else:
                dyn_ok = torch.ones((len(invalid),), device=self.device, dtype=torch.bool)

            accepted = outside_obstacle_region & dyn_ok
            if accepted.any():
                accepted_ids = invalid[accepted]
                positions[accepted_ids] = cand[accepted]
                valid_mask[accepted_ids] = True

        remaining = (~valid_mask).nonzero(as_tuple=False).flatten()
        if len(remaining) > 0:
            # Fallback points on outer ring corners.
            fallback = torch.tensor(
                [
                    [outer_x, outer_y, spawn_z],
                    [outer_x, -outer_y, spawn_z],
                    [-outer_x, outer_y, spawn_z],
                    [-outer_x, -outer_y, spawn_z],
                ],
                device=self.device,
                dtype=torch.float32,
            )
            for i, rid in enumerate(remaining.tolist()):
                positions[rid] = fallback[i % fallback.shape[0]]

        return positions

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
