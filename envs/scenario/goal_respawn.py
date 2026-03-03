import torch

from envs.scenario.utils import gs_rand_float  # noqa: F401 (re-exported for backward compat)


class GoalRespawnMixin:
    def _sample_goal_uniform(self, n_envs: int) -> torch.Tensor:
        """Sample goals with the legacy uniform policy from command ranges.

        This is the active production path (a3b2fd7 semantics).
        """
        if n_envs <= 0:
            return torch.zeros((0, 3), device=self.device, dtype=torch.float32)

        if bool(self.goal_sample_cfg.get("avoid_static_obstacles", False)):
            return self._sample_goal_avoiding_static_obstacles(
                n_envs=n_envs,
                x_range=self.command_cfg["pos_x_range"],
                y_range=self.command_cfg["pos_y_range"],
                z_range=self.command_cfg["pos_z_range"],
            )

        positions = torch.zeros((n_envs, 3), device=self.device, dtype=torch.float32)
        positions[:, 0] = gs_rand_float(
            self.command_cfg["pos_x_range"][0],
            self.command_cfg["pos_x_range"][1],
            (n_envs,),
            self.device,
        )
        positions[:, 1] = gs_rand_float(
            self.command_cfg["pos_y_range"][0],
            self.command_cfg["pos_y_range"][1],
            (n_envs,),
            self.device,
        )
        positions[:, 2] = gs_rand_float(
            self.command_cfg["pos_z_range"][0],
            self.command_cfg["pos_z_range"][1],
            (n_envs,),
            self.device,
        )
        return positions

    def _goal_overlaps_active_static_obstacles(self, xy: torch.Tensor, margin: float) -> torch.Tensor:
        """Return overlap mask for candidate XY points against active static obstacles."""
        n = xy.shape[0]
        overlap = torch.zeros((n,), device=self.device, dtype=torch.bool)

        active_idx = getattr(self, "active_static_obstacle_indices", None)
        if active_idx is None or active_idx.numel() == 0:
            return overlap

        if not hasattr(self, "_obstacle_positions_env") or self._obstacle_positions_env.shape[0] == 0:
            return overlap

        centers = self._obstacle_positions_env[active_idx, 0, :2].to(dtype=xy.dtype)  # [M, 2]
        kinds = self.static_obs_kind_tensor[active_idx]

        cyl_mask = kinds == getattr(self, "STATIC_KIND_CYLINDER", 1)
        if torch.any(cyl_mask):
            cyl_centers = centers[cyl_mask]
            cyl_r = self.static_obs_radius_tensor[active_idx[cyl_mask]].to(dtype=xy.dtype) + float(margin)
            delta = xy.unsqueeze(1) - cyl_centers.unsqueeze(0)
            dist_sq = delta[:, :, 0] * delta[:, :, 0] + delta[:, :, 1] * delta[:, :, 1]
            overlap |= torch.any(dist_sq <= (cyl_r.unsqueeze(0) * cyl_r.unsqueeze(0)), dim=1)

        box_mask = kinds == getattr(self, "STATIC_KIND_BOX", 0)
        if torch.any(box_mask):
            box_centers = centers[box_mask]
            box_half = self.static_obs_box_half_width_tensor[active_idx[box_mask]].to(dtype=xy.dtype) + float(margin)
            delta = torch.abs(xy.unsqueeze(1) - box_centers.unsqueeze(0))
            inside = (delta[:, :, 0] <= box_half.unsqueeze(0)) & (delta[:, :, 1] <= box_half.unsqueeze(0))
            overlap |= torch.any(inside, dim=1)

        return overlap

    def _sample_goal_avoiding_static_obstacles(self, n_envs, x_range, y_range, z_range):
        positions = torch.zeros((n_envs, 3), device=self.device, dtype=torch.float32)
        if n_envs <= 0:
            return positions

        max_attempts = int(self.goal_sample_cfg.get("max_attempts", 40))
        margin = float(self.goal_sample_cfg.get("safety_margin", 0.3))
        valid = torch.zeros((n_envs,), device=self.device, dtype=torch.bool)

        for _ in range(max_attempts):
            invalid = (~valid).nonzero(as_tuple=False).flatten()
            if invalid.numel() == 0:
                break

            sample_n = int(invalid.numel())
            cand = torch.zeros((sample_n, 3), device=self.device, dtype=torch.float32)
            cand[:, 0] = gs_rand_float(x_range[0], x_range[1], (sample_n,), self.device)
            cand[:, 1] = gs_rand_float(y_range[0], y_range[1], (sample_n,), self.device)
            cand[:, 2] = gs_rand_float(z_range[0], z_range[1], (sample_n,), self.device)

            overlap = self._goal_overlaps_active_static_obstacles(cand[:, :2], margin=margin)
            accept = ~overlap
            if accept.any():
                accepted_ids = invalid[accept]
                positions[accepted_ids] = cand[accept]
                valid[accepted_ids] = True

        # Robust fallback if dense maps make pure rejection difficult.
        remaining = (~valid).nonzero(as_tuple=False).flatten()
        if remaining.numel() > 0:
            y_candidates = torch.linspace(
                float(y_range[0]), float(y_range[1]), steps=9, device=self.device
            )
            x_candidates = torch.tensor(
                [float(x_range[1]), float(x_range[1]) - 0.4, float(x_range[1]) - 0.8],
                device=self.device,
                dtype=torch.float32,
            )
            z_mid = 0.5 * (float(z_range[0]) + float(z_range[1]))

            for idx in remaining.tolist():
                assigned = False
                for xc in x_candidates.tolist():
                    for yc in y_candidates.tolist():
                        test_xy = torch.tensor([[xc, yc]], device=self.device, dtype=torch.float32)
                        if not bool(self._goal_overlaps_active_static_obstacles(test_xy, margin=margin)[0].item()):
                            positions[idx] = torch.tensor([xc, yc, z_mid], device=self.device, dtype=torch.float32)
                            assigned = True
                            break
                    if assigned:
                        break

                if not assigned:
                    positions[idx, 0] = float(x_range[1])
                    positions[idx, 1] = 0.0
                    positions[idx, 2] = z_mid

        return positions

    def _sample_respawn_outside_obstacle_region(self, envs_idx: torch.Tensor) -> torch.Tensor:
        """Sample respawn positions outside obstacle region but inside termination bounds."""
        n = len(envs_idx)
        if n == 0:
            return torch.zeros((0, 3), device=self.device, dtype=torch.float32)

        respawn_cfg = self.episode_cfg
        mode = str(respawn_cfg.get("respawn_mode", "outer_ring")).lower()
        if mode == "fixed":
            return self.base_init_pos.view(1, 3).repeat(n, 1)
        if mode in ("uniform", "goal_like", "random"):
            x_default = float(self.base_init_pos[0].item())
            y_default = float(self.base_init_pos[1].item())
            z_default = float(self.base_init_pos[2].item())
            x_range = respawn_cfg.get("respawn_pos_x_range", [x_default, x_default])
            y_range = respawn_cfg.get("respawn_pos_y_range", [y_default, y_default])
            z_range = respawn_cfg.get("respawn_pos_z_range", [z_default, z_default])
            x_min, x_max = float(x_range[0]), float(x_range[1])
            y_min, y_max = float(y_range[0]), float(y_range[1])
            z_min, z_max = float(z_range[0]), float(z_range[1])

            max_attempts = int(respawn_cfg.get("respawn_max_attempts", 64))
            dyn_clearance = float(respawn_cfg.get("respawn_dynamic_clearance", 0.8))
            avoid_static = bool(respawn_cfg.get("respawn_avoid_static_obstacles", True))
            static_margin = float(respawn_cfg.get("respawn_static_margin", 0.3))

            positions = torch.zeros((n, 3), device=self.device, dtype=torch.float32)
            valid_mask = torch.zeros((n,), device=self.device, dtype=torch.bool)

            dyn_xy = None
            if getattr(self, "enable_dynamic_obstacles", False) and getattr(self, "num_dynamic_obstacles", 0) > 0:
                dyn_xy = self.dyn_obs_state[:, :2]

            for _ in range(max_attempts):
                invalid = (~valid_mask).nonzero(as_tuple=False).flatten()
                if len(invalid) == 0:
                    break

                sample_n = int(len(invalid))
                cand = torch.zeros((sample_n, 3), device=self.device, dtype=torch.float32)
                cand[:, 0] = gs_rand_float(x_min, x_max, (sample_n,), self.device)
                cand[:, 1] = gs_rand_float(y_min, y_max, (sample_n,), self.device)
                cand[:, 2] = gs_rand_float(z_min, z_max, (sample_n,), self.device)

                if avoid_static:
                    static_ok = ~self._goal_overlaps_active_static_obstacles(
                        cand[:, :2], margin=static_margin
                    )
                else:
                    static_ok = torch.ones((sample_n,), device=self.device, dtype=torch.bool)

                if dyn_xy is not None:
                    dists = torch.cdist(cand[:, :2], dyn_xy)
                    dyn_ok = dists.min(dim=1).values > dyn_clearance
                else:
                    dyn_ok = torch.ones((sample_n,), device=self.device, dtype=torch.bool)

                accepted = static_ok & dyn_ok
                if accepted.any():
                    accepted_ids = invalid[accepted]
                    positions[accepted_ids] = cand[accepted]
                    valid_mask[accepted_ids] = True

            remaining = (~valid_mask).nonzero(as_tuple=False).flatten()
            if len(remaining) > 0:
                fallback = torch.zeros((len(remaining), 3), device=self.device, dtype=torch.float32)
                fallback[:, 0] = x_min
                fallback[:, 1] = torch.linspace(y_min, y_max, len(remaining), device=self.device)
                fallback[:, 2] = 0.5 * (z_min + z_max)
                positions[remaining] = fallback

            return positions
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
        if getattr(self, "enable_dynamic_obstacles", False) and getattr(self, "num_dynamic_obstacles", 0) > 0:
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
            slot = torch.remainder(
                torch.arange(remaining.shape[0], device=self.device),
                fallback.shape[0],
            ).to(torch.long)
            positions[remaining] = fallback[slot]

        return positions

    def _resample_commands(self, envs_idx):
        if len(envs_idx) == 0:
            return

        self.commands[envs_idx] = self.next_commands[envs_idx]
        next_pos = self._sample_goal_uniform(len(envs_idx))
        self.next_commands[envs_idx, 0] = next_pos[:, 0]
        self.next_commands[envs_idx, 1] = next_pos[:, 1]
        self.next_commands[envs_idx, 2] = next_pos[:, 2]

    def _sample_goal_avoiding_obstacles(self, n_envs, x_range, y_range, z_range):
        # Obstacle-aware goal sampling is intentionally kept for future use.
        # Current production behavior uses `_sample_goal_uniform`.
        positions = torch.zeros(n_envs, 3, device=self.device)

        max_attempts = int(self.goal_sample_cfg.get("max_attempts", 20))
        base_margin = float(
            self.goal_sample_cfg.get("safety_margin", max(0.1, self.obstacle_clear_radius * 0.5))
        )
        dyn_scale = float(self.goal_sample_cfg.get("dynamic_margin_scale", 0.8))

        static_obstacles = getattr(self, "_obstacle_positions_env", None)
        dyn_obstacles = getattr(self, "dyn_obs_state", None)
        static_xy = None
        dyn_xy = None

        if static_obstacles is not None and static_obstacles.shape[0] > 0:
            static_xy = static_obstacles[:, 0, :2].to(dtype=positions.dtype)
        if dyn_obstacles is not None and dyn_obstacles.shape[0] > 0:
            dyn_xy = dyn_obstacles[:, :2].to(dtype=positions.dtype)

        for attempt in range(max_attempts):
            positions[:, 0] = gs_rand_float(x_range[0], x_range[1], (n_envs,), self.device)
            positions[:, 1] = gs_rand_float(y_range[0], y_range[1], (n_envs,), self.device)
            positions[:, 2] = gs_rand_float(z_range[0], z_range[1], (n_envs,), self.device)

            if attempt >= (max_attempts - 1):
                break

            valid_mask = torch.ones(n_envs, dtype=torch.bool, device=self.device)

            if static_xy is not None:
                static_dist = torch.cdist(positions[:, :2], static_xy)
                valid_mask &= static_dist.amin(dim=1) > base_margin

            if dyn_xy is not None:
                dyn_dist = torch.cdist(positions[:, :2], dyn_xy)
                valid_mask &= dyn_dist.amin(dim=1) > (base_margin * dyn_scale)

            if bool(valid_mask.all()):
                break

        return positions

    def _at_target(self):
        return (
            (torch.norm(self.rel_pos, dim=1) < self.episode_cfg["at_target_threshold"])
            .nonzero(as_tuple=False)
            .flatten()
        )
