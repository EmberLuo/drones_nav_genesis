import torch

from envs.scenario.utils import gs_rand_float


class GoalRespawnMixin:
    def _reset_command_targets(self, envs_idx: torch.Tensor):
        if len(envs_idx) == 0:
            return

        curr_goals = self._sample_goal_uniform(len(envs_idx))
        if "min_goal_distance_m" in self.episode_cfg:
            minimum = max(float(self.episode_cfg["min_goal_distance_m"]),
                          float(self.episode_cfg["at_target_threshold"]))
            limits = curr_goals.new_tensor([
                self.termination_cfg["max_rel_" + axis] for axis in "xyz"
            ])
            starts = self.base_pos[envs_idx]
            for attempt in range(int(self.episode_cfg.get("respawn_max_attempts", 64))):
                delta = curr_goals - starts
                bad = (delta.norm(dim=1) < minimum) | (delta.abs() >= limits).any(dim=1)
                idx = bad.nonzero(as_tuple=True)[0]
                if not idx.numel():
                    break
                if attempt + 1 == int(self.episode_cfg.get("respawn_max_attempts", 64)):
                    raise ValueError("Could not draw valid start-goal pairs. Check spawn and goal bounds.")
                curr_goals[idx] = self._sample_goal_uniform(len(idx))
        self.commands[envs_idx, :3] = curr_goals

    def _get_goal_sample_ranges(self):
        x_range_cfg = self.command_cfg.get("pos_x_range", [0.0, 0.0])
        y_range_cfg = self.command_cfg.get("pos_y_range", [0.0, 0.0])
        z_range_cfg = self.command_cfg.get("pos_z_range", [0.0, 0.0])

        x_low = float(x_range_cfg[0])
        x_high = float(x_range_cfg[1])
        if hasattr(self, "_get_curriculum_goal_x_range"):
            try:
                x_low, x_high = self._get_curriculum_goal_x_range()
                x_low = float(x_low)
                x_high = float(x_high)
            except Exception:
                x_low = float(x_range_cfg[0])
                x_high = float(x_range_cfg[1])

        if x_low > x_high:
            x_low, x_high = x_high, x_low
        y_low = float(y_range_cfg[0])
        y_high = float(y_range_cfg[1])
        z_low = float(z_range_cfg[0])
        z_high = float(z_range_cfg[1])
        return (x_low, x_high), (y_low, y_high), (z_low, z_high)

    def _sample_goal_uniform(self, n_envs: int) -> torch.Tensor:
        """Sample 3D goals in the current curriculum band."""
        if n_envs <= 0:
            return torch.zeros((0, 3), device=self.device, dtype=torch.float32)

        x_range, y_range, z_range = self._get_goal_sample_ranges()
        if bool(self.goal_sample_cfg.get("avoid_static_obstacles", False)):
            return self._sample_goal_avoiding_static_obstacles(
                n_envs=n_envs,
                x_range=x_range,
                y_range=y_range,
                z_range=z_range,
            )

        positions = torch.zeros((n_envs, 3), device=self.device, dtype=torch.float32)
        positions[:, 0] = gs_rand_float(
            x_range[0],
            x_range[1],
            (n_envs,),
            self.device,
        )
        positions[:, 1] = gs_rand_float(
            y_range[0],
            y_range[1],
            (n_envs,),
            self.device,
        )
        # Increase target altitude variation alongside the distance curriculum.
        z_high = min(z_range[1], 1.2 + max(0., self.current_goal_distance_m-3.) * .15)
        positions[:, 2] = gs_rand_float(
            z_range[0],
            z_high,
            (n_envs,),
            self.device,
        )
        return positions

    def _goal_overlaps_active_static_obstacles(self, xy: torch.Tensor, margin: float) -> torch.Tensor:
        return self._goal_signed_clearance_to_static_obstacles(xy, margin) <= 0

    def _goal_signed_clearance_to_static_obstacles(self, xy, margin):
        # Endpoint strips must be free at every altitude, including under beams.
        idx = self.active_static_obstacle_indices
        centers = self._obstacle_positions_env[idx, 0, :2]
        outside = (xy[:, None] - centers).abs() - self.obstacle_sizes[idx, :2]/2
        return outside.relu().norm(dim=-1).amin(dim=1) - margin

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
            fallback_x_steps = max(9, int(self.goal_sample_cfg.get("fallback_grid_x_steps", 13)))
            fallback_y_steps = max(9, int(self.goal_sample_cfg.get("fallback_grid_y_steps", 17)))
            x_candidates = torch.linspace(
                float(x_range[1]), float(x_range[0]), steps=fallback_x_steps, device=self.device
            )
            y_candidates = torch.linspace(
                float(y_range[0]), float(y_range[1]), steps=fallback_y_steps, device=self.device
            )
            cand_xy = torch.cartesian_prod(x_candidates, y_candidates).to(dtype=torch.float32)
            overlap = self._goal_overlaps_active_static_obstacles(cand_xy, margin=margin)
            clearance = self._goal_signed_clearance_to_static_obstacles(cand_xy, margin=margin)
            x_pref = (cand_xy[:, 0] - float(x_range[0])) / max(1e-6, float(x_range[1]) - float(x_range[0]))
            y_center = 0.5 * (float(y_range[0]) + float(y_range[1]))
            y_penalty = torch.abs(cand_xy[:, 1] - y_center) / max(1e-6, float(y_range[1]) - float(y_range[0]))
            score = clearance + 0.2 * x_pref - 0.05 * y_penalty

            valid_ids = (~overlap).nonzero(as_tuple=False).flatten()
            if valid_ids.numel() > 0:
                ranked_ids = valid_ids[torch.argsort(score[valid_ids], descending=True)]
            else:
                ranked_ids = torch.argsort(score, descending=True)

            z_mid = 0.5 * (float(z_range[0]) + float(z_range[1]))
            num_ranked = int(ranked_ids.numel())

            for offset, idx in enumerate(remaining.tolist()):
                if num_ranked > 0:
                    sel = int(ranked_ids[offset % num_ranked].item())
                    positions[idx, 0] = float(cand_xy[sel, 0].item())
                    positions[idx, 1] = float(cand_xy[sel, 1].item())
                else:
                    positions[idx, 0] = float(x_range[1])
                    positions[idx, 1] = 0.5 * (float(y_range[0]) + float(y_range[1]))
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
