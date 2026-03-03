import math
from collections import deque

import numpy as np
import torch
import genesis as gs

from envs.scenario.utils import gs_rand_float, env_ids_include_zero


class ObstacleMixin:
    STATIC_KIND_BOX = 0
    STATIC_KIND_CYLINDER = 1

    def _setup_shared_map_strategy(self):
        self.enable_shared_map = bool(self.static_obs_cfg.get("enable_shared_map", True))
        self.resample_shared_map_on_reset = bool(self.static_obs_cfg.get("resample_shared_map_on_reset", True))
        self._shared_obstacle_positions = None
        self._shared_obstacle_active_indices = None

        shape_cfg = dict(self.static_obs_cfg.get("shape_mix", {}))
        self.static_shape_mix_enabled = bool(shape_cfg.get("enabled", False))
        self.static_cylinder_ratio = float(shape_cfg.get("cylinder_ratio", 0.5))
        self.static_cylinder_ratio = min(1.0, max(0.0, self.static_cylinder_ratio))

        radius_range = shape_cfg.get("radius_range", [0.5, 1.2])
        self.static_cylinder_radius_min = float(radius_range[0])
        self.static_cylinder_radius_max = float(radius_range[1])

        box_range = shape_cfg.get("box_width_range", [0.5, 1.2])
        self.static_box_width_min = float(box_range[0])
        self.static_box_width_max = float(box_range[1])

        default_height = float(self.obstacle_size_max[2]) if hasattr(self, "obstacle_size_max") else 2.0
        self.static_shape_height = float(shape_cfg.get("height", default_height))

        self.static_inter_obstacle_margin = float(self.static_obs_cfg.get("inter_obstacle_margin", 0.05))

        collision_cfg = dict(self.static_obs_cfg.get("collision", {}))
        self.static_collision_drone_radius = float(collision_cfg.get("drone_radius", 0.2))

        curriculum_cfg = dict(self.static_obs_cfg.get("curriculum", {}))
        self.static_curriculum_enabled = bool(curriculum_cfg.get("enabled", False))

        if self.static_curriculum_enabled:
            raw_stages = curriculum_cfg.get("stages", [self.num_static_obstacles])
            parsed = []
            for val in raw_stages:
                try:
                    iv = int(val)
                except Exception:
                    continue
                if iv > 0:
                    parsed.append(iv)
            if not parsed:
                parsed = [self.num_static_obstacles]
            self.static_curriculum_stages = sorted(parsed)
            self.static_curriculum_stage_idx = 0
            self.num_static_obstacles = int(max(self.static_curriculum_stages))
            self.current_static_obstacle_count = int(self.static_curriculum_stages[0])
            self.curriculum_success_window_episodes = int(
                curriculum_cfg.get("success_window_episodes", 200)
            )
            self.curriculum_promote_threshold = float(
                curriculum_cfg.get("promote_threshold", 0.7)
            )
            self._curriculum_success_history = deque(
                maxlen=max(1, self.curriculum_success_window_episodes)
            )
        else:
            self.static_curriculum_stages = [int(self.num_static_obstacles)]
            self.static_curriculum_stage_idx = 0
            self.current_static_obstacle_count = int(self.num_static_obstacles)
            self.curriculum_success_window_episodes = 0
            self.curriculum_promote_threshold = 1.0
            self._curriculum_success_history = deque(maxlen=1)

        self.current_static_cylinder_count = 0
        self.current_static_box_count = 0
        self.active_static_obstacle_indices = torch.zeros(
            (0,), device=self.device, dtype=torch.long
        )

        self.static_parking_pos = torch.tensor(
            [0.0, 0.0, -100.0], device=self.device, dtype=gs.tc_float
        )

    def _record_episode_success(self, success_mask: torch.Tensor):
        if not self.static_curriculum_enabled:
            return
        if success_mask.numel() == 0:
            return
        for v in success_mask.detach().to(dtype=torch.float32).cpu().tolist():
            self._curriculum_success_history.append(float(v))

    def _get_curriculum_success_rate(self) -> float:
        if not self.static_curriculum_enabled:
            return 0.0
        if len(self._curriculum_success_history) == 0:
            return 0.0
        return float(sum(self._curriculum_success_history) / len(self._curriculum_success_history))

    def _maybe_promote_curriculum_stage(self) -> bool:
        if not self.static_curriculum_enabled:
            return False
        if self.static_curriculum_stage_idx >= len(self.static_curriculum_stages) - 1:
            return False
        if len(self._curriculum_success_history) < self.curriculum_success_window_episodes:
            return False

        success_rate = self._get_curriculum_success_rate()
        if success_rate < self.curriculum_promote_threshold:
            return False

        self.static_curriculum_stage_idx += 1
        self.current_static_obstacle_count = int(
            self.static_curriculum_stages[self.static_curriculum_stage_idx]
        )
        self._shared_obstacle_positions = None
        self._shared_obstacle_active_indices = None
        print(
            "[curriculum] promoted to stage "
            f"{self.static_curriculum_stage_idx + 1}/{len(self.static_curriculum_stages)} "
            f"(active_obstacles={self.current_static_obstacle_count}, success_rate={success_rate:.3f})"
        )
        return True

    def _update_active_static_indices(self):
        if (not self.enable_static_obstacles) or self.num_static_obstacles <= 0:
            self.active_static_obstacle_indices = torch.zeros(
                (0,), device=self.device, dtype=torch.long
            )
            self.current_static_obstacle_count = 0
            self.current_static_cylinder_count = 0
            self.current_static_box_count = 0
            return

        requested = int(self.current_static_obstacle_count)
        requested = max(0, min(requested, int(self.num_static_obstacles)))

        if (not self.static_shape_mix_enabled) or requested == 0:
            active = torch.arange(requested, device=self.device, dtype=torch.long)
            self.current_static_obstacle_count = int(active.numel())
            self.current_static_cylinder_count = 0
            self.current_static_box_count = int(active.numel())
            self.active_static_obstacle_indices = active
            return

        total_cyl = int(getattr(self, "static_num_cylinders_total", 0))
        total_box = int(self.num_static_obstacles) - total_cyl

        desired_cyl = int(round(requested * self.static_cylinder_ratio))
        desired_cyl = max(0, min(desired_cyl, total_cyl))
        desired_box = requested - desired_cyl
        if desired_box > total_box:
            overflow = desired_box - total_box
            desired_box = total_box
            desired_cyl = min(total_cyl, desired_cyl + overflow)

        cyl_idx = torch.arange(desired_cyl, device=self.device, dtype=torch.long)
        box_idx = torch.arange(
            total_cyl, total_cyl + desired_box, device=self.device, dtype=torch.long
        )
        active = torch.cat([cyl_idx, box_idx], dim=0)

        self.current_static_obstacle_count = int(active.numel())
        self.current_static_cylinder_count = int(desired_cyl)
        self.current_static_box_count = int(desired_box)
        self.active_static_obstacle_indices = active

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

            x, y = self._sample_dyn_obs_position(
                spawn_x_range, spawn_y_range, width * 0.5, dyn_obs_clear_total
            )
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

        if self.num_dynamic_obstacles > 0:
            is_2d_mask = self.dyn_obs_is_2d_tensor > 0.5
            if torch.any(is_2d_mask):
                self.dyn_obs_state[is_2d_mask, 2] = self.obs_z_2d

        for i, entity in enumerate(self.dyn_obs_entities):
            entity.set_pos(self.dyn_obs_state[i])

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
            x, y = self._sample_dyn_obs_position(
                self.obstacle_x_range,
                self.obstacle_y_range,
                width * 0.5,
                dyn_obs_clear_total,
            )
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

    def _check_static_obs_collision(self) -> torch.Tensor:
        if (not self.enable_static_obstacles) or len(self.static_obs_entities) == 0:
            return torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)

        active_idx = getattr(self, "active_static_obstacle_indices", None)
        if active_idx is None or active_idx.numel() == 0:
            return torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)

        drone_xy = self.base_pos[:, :2].to(dtype=torch.float32)
        collision = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        drone_radius = float(self.static_collision_drone_radius)

        active_positions = self._obstacle_positions_env[active_idx, :, :2].permute(1, 0, 2)
        active_kinds = self.static_obs_kind_tensor[active_idx]

        cyl_mask = active_kinds == self.STATIC_KIND_CYLINDER
        if torch.any(cyl_mask):
            cyl_pos = active_positions[:, cyl_mask, :]
            cyl_r = self.static_obs_radius_tensor[active_idx[cyl_mask]] + drone_radius
            delta = drone_xy.unsqueeze(1) - cyl_pos
            dist_sq = (delta[:, :, 0] ** 2) + (delta[:, :, 1] ** 2)
            collision |= torch.any(dist_sq <= (cyl_r.unsqueeze(0) ** 2), dim=1)

        box_mask = active_kinds == self.STATIC_KIND_BOX
        if torch.any(box_mask):
            box_pos = active_positions[:, box_mask, :]
            box_half = (
                self.static_obs_box_half_width_tensor[active_idx[box_mask]] + drone_radius
            )
            delta = torch.abs(drone_xy.unsqueeze(1) - box_pos)
            inside = (delta[:, :, 0] <= box_half.unsqueeze(0)) & (
                delta[:, :, 1] <= box_half.unsqueeze(0)
            )
            collision |= torch.any(inside, dim=1)

        return collision

    def _add_static_obstacles(self):
        self.static_obs_entities = []
        self.obstacle_sizes = torch.zeros((0, 3), device=self.device, dtype=gs.tc_float)
        self._obstacle_positions_env = torch.zeros(
            (0, self.num_envs, 3), device=self.device, dtype=gs.tc_float
        )

        self.static_obs_kind_tensor = torch.zeros((0,), device=self.device, dtype=torch.long)
        self.static_obs_radius_tensor = torch.zeros((0,), device=self.device, dtype=gs.tc_float)
        self.static_obs_box_half_width_tensor = torch.zeros((0,), device=self.device, dtype=gs.tc_float)
        self.static_obs_height_tensor = torch.zeros((0,), device=self.device, dtype=gs.tc_float)
        self.static_obs_footprint_radius = torch.zeros((0,), device=self.device, dtype=gs.tc_float)

        if not self.enable_static_obstacles or self.num_static_obstacles <= 0:
            self.static_num_cylinders_total = 0
            self._update_active_static_indices()
            return

        colors = ((0.55, 0.55, 0.55), (0.62, 0.62, 0.62), (0.68, 0.68, 0.68), (0.74, 0.74, 0.74))

        sizes = []
        kinds = []
        radii = []
        box_half = []
        heights = []
        footprints = []

        n_total = int(self.num_static_obstacles)
        n_cyl = int(round(n_total * self.static_cylinder_ratio)) if self.static_shape_mix_enabled else 0
        n_cyl = max(0, min(n_cyl, n_total))
        self.static_num_cylinders_total = n_cyl

        for obstacle_idx in range(n_total):
            is_cylinder = self.static_shape_mix_enabled and (obstacle_idx < n_cyl)
            h = float(self.static_shape_height) if self.static_shape_mix_enabled else float(
                np.random.uniform(self.obstacle_size_min[2], self.obstacle_size_max[2])
            )

            if is_cylinder:
                radius = float(
                    np.random.uniform(
                        self.static_cylinder_radius_min, self.static_cylinder_radius_max
                    )
                )
                width = radius * 2.0
                size = np.array([width, width, h], dtype=np.float32)
                entity = self.scene.add_entity(
                    morph=gs.morphs.Cylinder(
                        radius=radius,
                        height=h,
                        pos=(0.0, 0.0, h * 0.5),
                        fixed=True,
                        collision=True,
                    ),
                    surface=gs.surfaces.Rough(
                        diffuse_texture=gs.textures.ColorTexture(
                            color=colors[obstacle_idx % len(colors)]
                        ),
                    ),
                )
                kinds.append(self.STATIC_KIND_CYLINDER)
                radii.append(radius)
                box_half.append(0.0)
                heights.append(h)
                footprints.append(radius)
            else:
                if self.static_shape_mix_enabled:
                    width = float(
                        np.random.uniform(
                            self.static_box_width_min,
                            self.static_box_width_max,
                        )
                    )
                    size = np.array([width, width, h], dtype=np.float32)
                else:
                    size = np.random.uniform(self.obstacle_size_min, self.obstacle_size_max).astype(np.float32)
                    width = float(max(size[0], size[1]))

                entity = self.scene.add_entity(
                    morph=gs.morphs.Box(
                        size=tuple(size.tolist()),
                        pos=(0.0, 0.0, float(size[2] * 0.5)),
                        fixed=True,
                        collision=True,
                    ),
                    surface=gs.surfaces.Rough(
                        diffuse_texture=gs.textures.ColorTexture(
                            color=colors[obstacle_idx % len(colors)]
                        ),
                    ),
                )
                kinds.append(self.STATIC_KIND_BOX)
                radii.append(0.0)
                box_half.append(width * 0.5)
                heights.append(float(size[2]))
                footprints.append(math.sqrt(2.0) * width * 0.5)

            sizes.append(size)
            self.static_obs_entities.append(entity)

        self.obstacle_sizes = torch.tensor(np.asarray(sizes), device=self.device, dtype=gs.tc_float)
        self._obstacle_positions_env = torch.zeros(
            (self.num_static_obstacles, self.num_envs, 3),
            device=self.device,
            dtype=gs.tc_float,
        )

        self.static_obs_kind_tensor = torch.tensor(kinds, device=self.device, dtype=torch.long)
        self.static_obs_radius_tensor = torch.tensor(radii, device=self.device, dtype=gs.tc_float)
        self.static_obs_box_half_width_tensor = torch.tensor(box_half, device=self.device, dtype=gs.tc_float)
        self.static_obs_height_tensor = torch.tensor(heights, device=self.device, dtype=gs.tc_float)
        self.static_obs_footprint_radius = torch.tensor(footprints, device=self.device, dtype=gs.tc_float)

        self._update_active_static_indices()

    def _sample_static_map_xy(self, active_indices: torch.Tensor) -> torch.Tensor:
        n = int(active_indices.numel())
        if n <= 0:
            return torch.zeros((0, 2), device=self.device, dtype=gs.tc_float)

        x_low = float(self.obstacle_x_range[0])
        x_high = float(self.obstacle_x_range[1])
        y_low = float(self.obstacle_y_range[0])
        y_high = float(self.obstacle_y_range[1])

        footprints = self.static_obs_footprint_radius[active_indices]
        keepout_base = float(self.obstacle_clear_radius + self.obstacle_clear_margin)
        inter_margin = float(self.static_inter_obstacle_margin)
        start_xy = self.base_init_pos[:2].to(dtype=torch.float32)
        goal_keepout_margin = float(self.goal_sample_cfg.get("safety_margin", 0.3))
        reserve_goal_region = bool(self.goal_sample_cfg.get("avoid_static_obstacles", False))
        gx_lo = float(self.command_cfg["pos_x_range"][0]) - goal_keepout_margin
        gx_hi = float(self.command_cfg["pos_x_range"][1]) + goal_keepout_margin
        gy_lo = float(self.command_cfg["pos_y_range"][0]) - goal_keepout_margin
        gy_hi = float(self.command_cfg["pos_y_range"][1]) + goal_keepout_margin
        gx_mid = 0.5 * (gx_lo + gx_hi)
        gy_mid = 0.5 * (gy_lo + gy_hi)
        gx_half = 0.5 * (gx_hi - gx_lo)
        gy_half = 0.5 * (gy_hi - gy_lo)

        per_obs_attempts = max(32, int(self.static_obs_cfg.get("spawn_max_attempts", 64)))
        map_attempts = max(1, int(self.static_obs_cfg.get("map_spawn_max_attempts", 300)))

        def _sample_scalar(lo: float, hi: float) -> float:
            return float(torch.rand(1, device=self.device).item() * (hi - lo) + lo)

        for _ in range(map_attempts):
            xy = torch.zeros((n, 2), device=self.device, dtype=gs.tc_float)
            placed = True

            for i in range(n):
                fp = float(footprints[i].item())
                xi_min = x_low + fp
                xi_max = x_high - fp
                yi_min = y_low + fp
                yi_max = y_high - fp
                if xi_min >= xi_max or yi_min >= yi_max:
                    placed = False
                    break

                accepted = False
                for _ in range(per_obs_attempts):
                    px = _sample_scalar(xi_min, xi_max)
                    py = _sample_scalar(yi_min, yi_max)

                    dx0 = px - float(start_xy[0].item())
                    dy0 = py - float(start_xy[1].item())
                    min_start = keepout_base + fp
                    if (dx0 * dx0 + dy0 * dy0) < (min_start * min_start):
                        continue

                    if reserve_goal_region:
                        # Keep the goal strip clear from static obstacles.
                        if abs(px - gx_mid) <= (gx_half + fp) and abs(py - gy_mid) <= (gy_half + fp):
                            continue

                    if i > 0:
                        dxy = xy[:i] - torch.tensor([px, py], device=self.device, dtype=gs.tc_float)
                        dist_sq = dxy[:, 0] * dxy[:, 0] + dxy[:, 1] * dxy[:, 1]
                        min_sep = footprints[:i] + fp + inter_margin
                        if bool(torch.any(dist_sq < (min_sep * min_sep))):
                            continue

                    xy[i, 0] = px
                    xy[i, 1] = py
                    accepted = True
                    break

                if not accepted:
                    placed = False
                    break

            if placed:
                return xy

        # Best-effort fallback to avoid deadlock.
        xy = torch.zeros((n, 2), device=self.device, dtype=gs.tc_float)
        cand_num = 128
        for i in range(n):
            fp = float(footprints[i].item())
            xi_min = x_low + fp
            xi_max = x_high - fp
            yi_min = y_low + fp
            yi_max = y_high - fp
            cx = torch.rand(cand_num, device=self.device) * (xi_max - xi_min) + xi_min
            cy = torch.rand(cand_num, device=self.device) * (yi_max - yi_min) + yi_min
            cand = torch.stack([cx, cy], dim=1)

            dx0 = cand[:, 0] - start_xy[0]
            dy0 = cand[:, 1] - start_xy[1]
            start_score = dx0 * dx0 + dy0 * dy0
            min_start_sq = (keepout_base + fp) ** 2
            score = torch.where(start_score >= min_start_sq, start_score, torch.full_like(start_score, -1e9))

            if reserve_goal_region:
                in_goal = (torch.abs(cand[:, 0] - gx_mid) <= (gx_half + fp)) & (
                    torch.abs(cand[:, 1] - gy_mid) <= (gy_half + fp)
                )
                score = torch.where(in_goal, torch.full_like(score, -1e9), score)

            if i > 0:
                dxy = cand.unsqueeze(1) - xy[:i].unsqueeze(0)
                dist_sq = dxy[:, :, 0] * dxy[:, :, 0] + dxy[:, :, 1] * dxy[:, :, 1]
                min_sep = footprints[:i] + fp + inter_margin
                clearance = dist_sq - (min_sep.unsqueeze(0) ** 2)
                score += clearance.min(dim=1).values

            best = int(torch.argmax(score).item())
            xy[i] = cand[best]

        return xy

    def _compose_static_positions(self, active_indices: torch.Tensor, active_xy: torch.Tensor) -> torch.Tensor:
        pos_all = self.static_parking_pos.view(1, 3).repeat(self.num_static_obstacles, 1)
        if active_indices.numel() == 0:
            return pos_all

        heights = self.static_obs_height_tensor[active_indices]
        pos_all[active_indices, 0] = active_xy[:, 0]
        pos_all[active_indices, 1] = active_xy[:, 1]
        pos_all[active_indices, 2] = heights * 0.5
        return pos_all

    def _apply_static_positions(self, pos_all: torch.Tensor, env_ids: torch.Tensor):
        for obstacle_idx, obstacle in enumerate(self.static_obs_entities):
            pos = pos_all[obstacle_idx].view(1, 3).expand(len(env_ids), -1)
            obstacle.set_pos(pos, envs_idx=env_ids, zero_velocity=True)
            self._obstacle_positions_env[obstacle_idx, env_ids, :] = pos

    def _reset_static_obstacles(self, envs_idx):
        if len(self.static_obs_entities) == 0 or len(envs_idx) == 0:
            return

        env_ids = (
            envs_idx
            if isinstance(envs_idx, torch.Tensor)
            else torch.tensor(envs_idx, device=self.device, dtype=gs.tc_int)
        )

        self._update_active_static_indices()

        if self.enable_shared_map and len(env_ids) > 0:
            should_resample_shared = self._shared_obstacle_positions is None
            if self.resample_shared_map_on_reset and env_ids_include_zero(env_ids):
                should_resample_shared = True

            if should_resample_shared:
                active_idx = self.active_static_obstacle_indices
                active_xy = self._sample_static_map_xy(active_idx)
                pos_all = self._compose_static_positions(active_idx, active_xy)
                self._shared_obstacle_positions = pos_all
                self._shared_obstacle_active_indices = active_idx.clone()

                print(
                    "[static_map] "
                    f"stage={self.static_curriculum_stage_idx + 1}/{len(self.static_curriculum_stages)} "
                    f"active={self.current_static_obstacle_count} "
                    f"cyl={self.current_static_cylinder_count} box={self.current_static_box_count}"
                )

            if self._shared_obstacle_active_indices is not None:
                self.active_static_obstacle_indices = self._shared_obstacle_active_indices.clone()
            self._apply_static_positions(self._shared_obstacle_positions, env_ids)
            return

        # Non-shared map fallback: sample independently per env id.
        for env_id in env_ids.tolist():
            active_idx = self.active_static_obstacle_indices
            active_xy = self._sample_static_map_xy(active_idx)
            pos_all = self._compose_static_positions(active_idx, active_xy)
            env_id_tensor = torch.tensor([env_id], device=self.device, dtype=gs.tc_int)
            self._apply_static_positions(pos_all, env_id_tensor)
