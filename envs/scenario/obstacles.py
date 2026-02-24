import math
import numpy as np
import torch
import genesis as gs

from envs.scenario.utils import gs_rand_float


class ObstacleMixin:
    def _setup_shared_map_strategy(self):
        self.enable_shared_map = bool(self.static_obs_cfg.get("enable_shared_map", True))
        self.resample_shared_map_on_reset = bool(self.static_obs_cfg.get("resample_shared_map_on_reset", True))
        self._shared_obstacle_positions = None

    @staticmethod
    def _env_ids_include_zero(env_ids):
        if isinstance(env_ids, torch.Tensor):
            return bool((env_ids == 0).any().item())
        if isinstance(env_ids, (list, tuple)):
            return 0 in env_ids
        return int(env_ids) == 0

    def _compute_box_local_vertices(self, width: float, depth: float, height: float) -> np.ndarray:
        hw, hd, hh = width / 2, depth / 2, height / 2
        return np.array(
            [
                [-hw, -hd, -hh],
                [hw, -hd, -hh],
                [hw, hd, -hh],
                [-hw, hd, -hh],
                [-hw, -hd, hh],
                [hw, -hd, hh],
                [hw, hd, hh],
                [-hw, hd, hh],
            ],
            dtype=np.float32,
        )

    def _setup_dynamic_obstacles(self):
        self.dyn_obs_cfg = self.dynamic_obs_cfg
        self.enable_dynamic_obstacles = bool(self.dyn_obs_cfg.get("enable", False))

        if not self.enable_dynamic_obstacles:
            self.num_dynamic_obstacles = 0
            self.dyn_obs_sizes_tensor = torch.zeros((0, 3), device=self.device, dtype=torch.float32)
            self.dyn_obs_is_2d_tensor = torch.zeros((0,), device=self.device, dtype=torch.float32)
            return

        self.num_dynamic_obstacles = int(self.dyn_obs_cfg.get("num_obstacles", 40))
        self.obs_sizes = self.dyn_obs_cfg.get("obs_size_categories", [0.25, 0.5, 0.75, 1.0])
        self.obs_height_3d = float(self.dyn_obs_cfg.get("obs_height_3d", 1.0))
        self.obs_height_2d = float(self.dyn_obs_cfg.get("obs_height_2d", 5.0))
        self.obs_z_2d = float(self.dyn_obs_cfg.get("obs_z_2d", 2.5))
        self.obs_spawn_z_range = self.dyn_obs_cfg.get("spawn_z_range", [0.5, 2.0])
        self.obstacles_per_category = int(self.dyn_obs_cfg.get("obstacles_per_category", 5))

        self.dyn_obs_entities = []
        self.dyn_obs_sizes = []
        self.dyn_obs_is_2d = []
        self.dyn_obs_local_verts_torch = []
        self.dyn_obs_init_pos = []

        dyn_obs_clear_total = self.obstacle_clear_radius + self.obstacle_clear_margin + float(
            self.dyn_obs_cfg.get("clear_extra_margin", 0.5)
        )

        spawn_x_range = self.obstacle_x_range
        spawn_y_range = self.obstacle_y_range

        n_size_categories = max(len(self.obs_sizes), 1)

        for i in range(self.num_dynamic_obstacles):
            category_idx = i // self.obstacles_per_category
            size_idx = category_idx % n_size_categories
            is_2d = category_idx >= n_size_categories

            width = float(self.obs_sizes[size_idx])
            height = self.obs_height_2d if is_2d else self.obs_height_3d

            x, y = self._sample_dyn_obs_position(spawn_x_range, spawn_y_range, width * 0.5, dyn_obs_clear_total)
            if is_2d:
                z = self.obs_z_2d
            else:
                z = torch.rand(1, device=self.device).item() * (
                    self.obs_spawn_z_range[1] - self.obs_spawn_z_range[0]
                ) + self.obs_spawn_z_range[0]

            self.dyn_obs_init_pos.append([x, y, z])

            entity = self.scene.add_entity(
                morph=gs.morphs.Box(pos=(x, y, z), size=(width, width, height)),
                material=gs.materials.Rigid(),
                surface=gs.surfaces.Default(color=(0.8, 0.2, 0.2)),
            )

            local_verts = self._compute_box_local_vertices(width, width, height)
            self.dyn_obs_entities.append(entity)
            self.dyn_obs_sizes.append((width, width, height))
            self.dyn_obs_is_2d.append(is_2d)
            self.dyn_obs_local_verts_torch.append(
                torch.tensor(local_verts, device=self.device, dtype=torch.float32)
            )

        self.dyn_obs_state = torch.zeros(self.num_dynamic_obstacles, 3, device=self.device)
        self.dyn_obs_goal = torch.zeros(self.num_dynamic_obstacles, 3, device=self.device)
        self.dyn_obs_vel = torch.zeros(self.num_dynamic_obstacles, 3, device=self.device)
        self.dyn_obs_step_count = 0

        for i, pos in enumerate(self.dyn_obs_init_pos):
            self.dyn_obs_state[i] = torch.tensor(pos, device=self.device)
            self.dyn_obs_goal[i] = self.dyn_obs_state[i]

        if self.dyn_obs_local_verts_torch:
            self.dyn_obs_local_verts_torch = torch.stack(self.dyn_obs_local_verts_torch, dim=0)
        else:
            self.dyn_obs_local_verts_torch = torch.zeros((0, 8, 3), device=self.device)

        self.dyn_obs_sizes_tensor = torch.tensor(self.dyn_obs_sizes, device=self.device, dtype=torch.float32)
        self.dyn_obs_is_2d_tensor = torch.tensor(self.dyn_obs_is_2d, device=self.device, dtype=torch.float32)

    def _sample_dyn_obs_position(self, x_range, y_range, half_size_xy, clear_radius):
        keepout_radius = clear_radius + half_size_xy
        keepout_sq = keepout_radius * keepout_radius

        max_attempts = int(self.dyn_obs_cfg.get("spawn_max_attempts", 50))
        for _ in range(max_attempts):
            x = torch.rand(1, device=self.device).item() * (x_range[1] - x_range[0]) + x_range[0]
            y = torch.rand(1, device=self.device).item() * (y_range[1] - y_range[0]) + y_range[0]

            dx = x - self.base_init_pos[0].item()
            dy = y - self.base_init_pos[1].item()
            if (dx * dx + dy * dy) >= keepout_sq:
                return x, y

        angle = torch.rand(1, device=self.device).item() * 2 * math.pi
        x = self.base_init_pos[0].item() + keepout_radius * math.cos(angle)
        y = self.base_init_pos[1].item() + keepout_radius * math.sin(angle)
        x = max(x_range[0], min(x_range[1], x))
        y = max(y_range[0], min(y_range[1], y))
        return x, y

    def move_dynamic_obstacle(self):
        if not getattr(self, "enable_dynamic_obstacles", False) or self.num_dynamic_obstacles == 0:
            return

        goal_dist = torch.norm(self.dyn_obs_state - self.dyn_obs_goal, dim=1)
        need_new_goal = goal_dist < float(self.dyn_obs_cfg.get("goal_change_threshold", 0.5))

        if need_new_goal.sum() > 0:
            local_range = self.dyn_obs_cfg.get("local_range", [3.0, 3.0, 1.5])
            new_goals = torch.zeros(need_new_goal.sum(), 3, device=self.device)
            new_goals[:, 0] = torch.rand(need_new_goal.sum(), device=self.device) * 2 * local_range[0] - local_range[0]
            new_goals[:, 1] = torch.rand(need_new_goal.sum(), device=self.device) * 2 * local_range[1] - local_range[1]

            for j, idx in enumerate(torch.where(need_new_goal)[0]):
                if self.dyn_obs_is_2d[idx]:
                    new_goals[j, 2] = self.obs_z_2d
                else:
                    new_goals[j, 2] = torch.rand(1, device=self.device) * local_range[2] + self.obs_spawn_z_range[0]

            self.dyn_obs_goal[need_new_goal] = new_goals

        interval_steps = max(1, int(float(self.dyn_obs_cfg.get("vel_update_interval", 2.0)) / self.dt))
        if self.dyn_obs_step_count % interval_steps == 0:
            vel_range = self.dyn_obs_cfg.get("vel_range", [0.5, 1.0])
            vel_norms = torch.rand(self.num_dynamic_obstacles, 1, device=self.device)
            vel_norms = vel_norms * (vel_range[1] - vel_range[0]) + vel_range[0]

            direction = self.dyn_obs_goal - self.dyn_obs_state
            norm = torch.norm(direction, dim=1, keepdim=True).clamp(min=1e-6)
            self.dyn_obs_vel = vel_norms * (direction / norm)

        self.dyn_obs_state += self.dyn_obs_vel * self.dt

        for i in range(self.num_dynamic_obstacles):
            if self.dyn_obs_is_2d[i]:
                self.dyn_obs_state[i, 2] = self.obs_z_2d

        for i, entity in enumerate(self.dyn_obs_entities):
            x, y, z = self.dyn_obs_state[i].cpu().numpy()
            entity.set_pos([x, y, z])

        self.dyn_obs_step_count += 1

    def _reset_dynamic_obstacles(self):
        if not getattr(self, "enable_dynamic_obstacles", False) or self.num_dynamic_obstacles == 0:
            return

        dyn_obs_clear_total = self.obstacle_clear_radius + self.obstacle_clear_margin + float(
            self.dyn_obs_cfg.get("clear_extra_margin", 0.5)
        )

        for i in range(self.num_dynamic_obstacles):
            category_idx = i // self.obstacles_per_category
            size_idx = category_idx % max(len(self.obs_sizes), 1)
            is_2d = category_idx >= max(len(self.obs_sizes), 1)

            width = float(self.obs_sizes[size_idx])
            x, y = self._sample_dyn_obs_position(self.obstacle_x_range, self.obstacle_y_range, width * 0.5, dyn_obs_clear_total)
            if is_2d:
                z = self.obs_z_2d
            else:
                z = torch.rand(1, device=self.device).item() * (
                    self.obs_spawn_z_range[1] - self.obs_spawn_z_range[0]
                ) + self.obs_spawn_z_range[0]

            self.dyn_obs_state[i] = torch.tensor([x, y, z], device=self.device)
            self.dyn_obs_vel[i] = 0.0

            local_range = self.dyn_obs_cfg.get("local_range", [3.0, 3.0, 1.5])
            self.dyn_obs_goal[i, 0] = torch.rand(1, device=self.device) * 2 * local_range[0] - local_range[0]
            self.dyn_obs_goal[i, 1] = torch.rand(1, device=self.device) * 2 * local_range[1] - local_range[1]
            if is_2d:
                self.dyn_obs_goal[i, 2] = self.obs_z_2d
            else:
                self.dyn_obs_goal[i, 2] = torch.rand(1, device=self.device) * local_range[2] + self.obs_spawn_z_range[0]

            vel_range = self.dyn_obs_cfg.get("vel_range", [0.5, 1.0])
            vel_norm = torch.rand(1, device=self.device) * (vel_range[1] - vel_range[0]) + vel_range[0]
            direction = self.dyn_obs_goal[i] - self.dyn_obs_state[i]
            norm = torch.norm(direction, dim=-1, keepdim=True).clamp(min=1e-6)
            self.dyn_obs_vel[i] = vel_norm * (direction / norm)

            self.dyn_obs_entities[i].set_pos([x, y, z])

        self.dyn_obs_step_count = 0

    def _check_dyn_obs_collision(self) -> torch.Tensor:
        if not getattr(self, "enable_dynamic_obstacles", False) or self.num_dynamic_obstacles == 0:
            return torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)

        drone_pos = self.base_pos
        obs_pos = self.dyn_obs_state

        distances = torch.cdist(drone_pos, obs_pos)
        min_distances, _ = distances.min(dim=1)

        collision_cfg = self.dyn_obs_cfg.get("collision", {})
        threshold = collision_cfg.get("threshold", None)
        if threshold is None:
            threshold = float(collision_cfg.get("obstacle_half_size", 0.3)) + float(
                collision_cfg.get("drone_radius", 0.2)
            )

        return min_distances < float(threshold)

    def _add_static_obstacles(self):
        if not self.enable_static_obstacles or self.num_static_obstacles <= 0:
            return

        colors = ((0.55, 0.55, 0.55), (0.62, 0.62, 0.62), (0.68, 0.68, 0.68), (0.74, 0.74, 0.74))
        sizes = []

        for obstacle_idx in range(self.num_static_obstacles):
            size = np.random.uniform(self.obstacle_size_min, self.obstacle_size_max).astype(np.float32)
            sizes.append(size)
            self.static_obs_entities.append(
                self.scene.add_entity(
                    morph=gs.morphs.Box(
                        size=tuple(size.tolist()),
                        pos=(0.0, 0.0, float(size[2] * 0.5)),
                        fixed=True,
                        collision=True,
                    ),
                    surface=gs.surfaces.Rough(
                        diffuse_texture=gs.textures.ColorTexture(color=colors[obstacle_idx % len(colors)]),
                    ),
                )
            )

        self.obstacle_sizes = torch.tensor(np.asarray(sizes), device=self.device, dtype=gs.tc_float)
        self._obstacle_positions_env = torch.zeros(
            (self.num_static_obstacles, self.num_envs, 3),
            device=self.device,
            dtype=gs.tc_float,
        )

    def _sample_obstacle_positions(self, env_ids, half_size_xy):
        n_envs = len(env_ids)
        x_low = float(self.obstacle_x_range[0])
        x_high = float(self.obstacle_x_range[1])
        y_low = float(self.obstacle_y_range[0])
        y_high = float(self.obstacle_y_range[1])

        px = gs_rand_float(x_low, x_high, (n_envs,), self.device)
        py = gs_rand_float(y_low, y_high, (n_envs,), self.device)

        keepout_radius = self.obstacle_clear_radius + self.obstacle_clear_margin + half_size_xy
        keepout_sq = keepout_radius * keepout_radius

        max_resample = int(self.static_obs_cfg.get("spawn_max_attempts", 24))
        for _ in range(max_resample):
            dx = px - self.base_init_pos[0]
            dy = py - self.base_init_pos[1]
            inside = (dx * dx + dy * dy) < keepout_sq
            if not torch.any(inside):
                break
            resample_num = int(inside.sum().item())
            px[inside] = gs_rand_float(x_low, x_high, (resample_num,), self.device)
            py[inside] = gs_rand_float(y_low, y_high, (resample_num,), self.device)

        dx = px - self.base_init_pos[0]
        dy = py - self.base_init_pos[1]
        inside = (dx * dx + dy * dy) < keepout_sq
        if torch.any(inside):
            eps = 1e-5
            norm = torch.sqrt(dx[inside] * dx[inside] + dy[inside] * dy[inside] + eps)
            px[inside] = self.base_init_pos[0] + dx[inside] / norm * keepout_radius
            py[inside] = self.base_init_pos[1] + dy[inside] / norm * keepout_radius
            px[inside] = torch.clamp(px[inside], x_low, x_high)
            py[inside] = torch.clamp(py[inside], y_low, y_high)

        return px, py

    def _reset_static_obstacles(self, envs_idx):
        if len(self.static_obs_entities) == 0 or len(envs_idx) == 0:
            return

        env_ids = (
            envs_idx
            if isinstance(envs_idx, torch.Tensor)
            else torch.tensor(envs_idx, device=self.device, dtype=gs.tc_int)
        )

        if self.enable_shared_map and len(env_ids) > 0:
            should_resample_shared = self._shared_obstacle_positions is None
            if self.resample_shared_map_on_reset and self._env_ids_include_zero(env_ids):
                should_resample_shared = True

            if should_resample_shared:
                env_0_id = torch.tensor([0], device=self.device, dtype=gs.tc_int)
                self._shared_obstacle_positions = []

                for obstacle_idx, _ in enumerate(self.static_obs_entities):
                    size = self.obstacle_sizes[obstacle_idx]
                    half_size_xy = torch.maximum(size[0], size[1]) * 0.5
                    px, py = self._sample_obstacle_positions(env_0_id, half_size_xy)
                    pz = torch.full((1,), size[2] * 0.5, device=self.device, dtype=gs.tc_float)
                    pos = torch.stack((px, py, pz), dim=1)
                    self._shared_obstacle_positions.append(pos)

            for obstacle_idx, obstacle in enumerate(self.static_obs_entities):
                pos = self._shared_obstacle_positions[obstacle_idx]
                pos_expanded = pos.expand(len(env_ids), -1)
                obstacle.set_pos(pos_expanded, envs_idx=env_ids, zero_velocity=True)
                self._obstacle_positions_env[obstacle_idx, env_ids, :] = pos_expanded

        else:
            for obstacle_idx, obstacle in enumerate(self.static_obs_entities):
                size = self.obstacle_sizes[obstacle_idx]
                half_size_xy = torch.maximum(size[0], size[1]) * 0.5
                px, py = self._sample_obstacle_positions(env_ids, half_size_xy)
                pz = torch.full((len(env_ids),), size[2] * 0.5, device=self.device, dtype=gs.tc_float)
                pos = torch.stack((px, py, pz), dim=1)
                obstacle.set_pos(pos, envs_idx=env_ids, zero_velocity=True)
                self._obstacle_positions_env[obstacle_idx, env_ids, :] = pos
