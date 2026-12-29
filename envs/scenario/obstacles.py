import math
from . import navigation_map as space
from collections import deque

import numpy as np
import torch
import genesis as gs

from envs.scenario.utils import gs_rand_float


class ObstacleMixin:
    STATIC_KIND_BOX = 0
    STATIC_KIND_CYLINDER = 1

    def _setup_shared_map_strategy(self):
        self.enable_shared_map = bool(self.static_obs_cfg.get("enable_shared_map", True))
        self.resample_shared_map_on_reset = bool(self.static_obs_cfg.get("resample_shared_map_on_reset", True))

        if not self.enable_shared_map or self.resample_shared_map_on_reset:
            raise ValueError('3D navigation requires one shared map per rollout')

        self.static_inter_obstacle_margin = float(self.static_obs_cfg.get("inter_obstacle_margin", 0.05))

        collision_cfg = dict(self.static_obs_cfg.get("collision", {}))
        self.static_collision_drone_radius = float(collision_cfg.get("drone_radius", 0.2))

        curriculum_cfg = dict(self.static_obs_cfg.get("curriculum", {}))
        self.static_curriculum_enabled = bool(curriculum_cfg.get("enabled", False))
        self.static_curriculum_mode = str(curriculum_cfg.get("mode", "density_only")).lower()
        self.curriculum_reset_success_on_promote = bool(
            curriculum_cfg.get("reset_success_on_promote", False)
        )

        respawn_x_range = self.episode_cfg.get("respawn_pos_x_range", None)
        if isinstance(respawn_x_range, (list, tuple)) and len(respawn_x_range) >= 1:
            default_goal_anchor_x = float(respawn_x_range[0])
        else:
            default_goal_anchor_x = float(self.base_init_pos[0].item())
        self.goal_anchor_x = float(curriculum_cfg.get("goal_anchor_x", default_goal_anchor_x))
        self.goal_band_width_m = max(0.1, float(curriculum_cfg.get("goal_band_width_m", 1.5)))

        if self.static_curriculum_enabled:
            raw_density_stages = curriculum_cfg.get(
                "density_stages",
                curriculum_cfg.get("stages", [self.num_static_obstacles]),
            )
            parsed_density = []
            for val in raw_density_stages:
                try:
                    iv = int(val)
                except Exception:
                    continue
                if iv > 0:
                    parsed_density.append(iv)
            if not parsed_density:
                parsed_density = [self.num_static_obstacles]
            self.static_curriculum_stages = sorted(set(parsed_density))
            self.static_curriculum_stage_idx = 0
            self.num_static_obstacles = int(max(self.static_curriculum_stages))
            self.curriculum_success_window_episodes = int(
                curriculum_cfg.get("success_window_episodes", 200)
            )
            self.curriculum_promote_threshold = float(
                curriculum_cfg.get("promote_threshold", 0.7)
            )
            self._curriculum_success_history = deque(
                maxlen=max(1, self.curriculum_success_window_episodes)
            )

            self.goal_distance_stage_idx = 0
            if self.static_curriculum_mode == "goal_distance_then_density":
                raw_goal_distance_stages = curriculum_cfg.get(
                    "goal_distance_stages_m",
                    [40.0],
                )
                parsed_goal_distance = []
                for val in raw_goal_distance_stages:
                    try:
                        fv = float(val)
                    except Exception:
                        continue
                    if fv > 0.0:
                        parsed_goal_distance.append(fv)
                if not parsed_goal_distance:
                    parsed_goal_distance = [40.0]

                self.goal_distance_stages_m = sorted(set(parsed_goal_distance))
                self.current_goal_distance_m = float(self.goal_distance_stages_m[0])
                # Stage A keeps density fixed to the first density stage.
                self.current_static_obstacle_count = int(self.static_curriculum_stages[0])
            else:
                cmd_x_range = self.command_cfg.get("pos_x_range", [self.goal_anchor_x, self.goal_anchor_x])
                default_goal_distance = max(0.0, float(cmd_x_range[1]) - float(self.goal_anchor_x))
                self.goal_distance_stages_m = [float(default_goal_distance)]
                self.current_goal_distance_m = float(default_goal_distance)
                self.current_static_obstacle_count = int(self.static_curriculum_stages[0])
        else:
            self.static_curriculum_stages = [int(self.num_static_obstacles)]
            self.static_curriculum_stage_idx = 0
            self.current_static_obstacle_count = int(self.num_static_obstacles)
            self.curriculum_success_window_episodes = 0
            self.curriculum_promote_threshold = 1.0
            self._curriculum_success_history = deque(maxlen=1)
            self.goal_distance_stages_m = [40.0]
            self.goal_distance_stage_idx = 0
            self.current_goal_distance_m = float(self.goal_distance_stages_m[0])
            self.static_curriculum_mode = "disabled"
            self.curriculum_reset_success_on_promote = False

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

    def _get_curriculum_phase(self) -> str:
        if not self.static_curriculum_enabled:
            return "disabled"
        if self.static_curriculum_mode == "goal_distance_then_density":
            if self.goal_distance_stage_idx < len(self.goal_distance_stages_m) - 1:
                return "goal_distance"
        return "density"

    def _get_curriculum_goal_distance_m(self) -> float:
        return float(getattr(self, "current_goal_distance_m", 0.0))

    def _get_curriculum_goal_x_range(self):
        default_x_range = self.command_cfg.get("pos_x_range", [self.goal_anchor_x, self.goal_anchor_x])
        default_x_low = float(default_x_range[0])
        default_x_high = float(default_x_range[1])
        if (
            (not self.static_curriculum_enabled)
            or self.static_curriculum_mode != "goal_distance_then_density"
        ):
            return default_x_low, default_x_high

        x_min_bound = float(self.obstacle_x_range[0])
        x_max_bound = float(self.obstacle_x_range[1])
        world_boundary_cfg = dict(self.termination_cfg.get("world_boundary", {}))
        if bool(world_boundary_cfg.get("enable", False)):
            x_min_bound = max(x_min_bound, float(world_boundary_cfg.get("x_min", x_min_bound)))
            x_max_bound = min(x_max_bound, float(world_boundary_cfg.get("x_max", x_max_bound)))
            if x_max_bound < x_min_bound:
                x_min_bound = float(self.obstacle_x_range[0])
                x_max_bound = float(self.obstacle_x_range[1])

        x_hi = float(self.goal_anchor_x + self.current_goal_distance_m)
        x_hi = max(x_min_bound, min(x_hi, x_max_bound))
        band = max(0.1, float(self.goal_band_width_m))
        x_lo = max(x_min_bound, x_hi - band)
        if x_lo > x_hi:
            x_lo = x_hi
        return x_lo, x_hi

    def _maybe_promote_curriculum_stage(self) -> bool:
        if not self.static_curriculum_enabled:
            return False
        if len(self._curriculum_success_history) < self.curriculum_success_window_episodes:
            return False

        success_rate = self._get_curriculum_success_rate()
        if success_rate < self.curriculum_promote_threshold:
            return False

        promoted = False
        if self.static_curriculum_mode == "goal_distance_then_density":
            if self.goal_distance_stage_idx < len(self.goal_distance_stages_m) - 1:
                self.goal_distance_stage_idx += 1
                self.current_goal_distance_m = float(
                    self.goal_distance_stages_m[self.goal_distance_stage_idx]
                )
                promoted = True
            elif self.static_curriculum_stage_idx < len(self.static_curriculum_stages) - 1:
                self.static_curriculum_stage_idx += 1
                self.current_static_obstacle_count = int(
                    self.static_curriculum_stages[self.static_curriculum_stage_idx]
                )
                promoted = True
        else:
            if self.static_curriculum_stage_idx < len(self.static_curriculum_stages) - 1:
                self.static_curriculum_stage_idx += 1
                self.current_static_obstacle_count = int(
                    self.static_curriculum_stages[self.static_curriculum_stage_idx]
                )
                promoted = True

        if not promoted:
            return False

        if self.curriculum_reset_success_on_promote:
            self._curriculum_success_history.clear()

        print(
            "[curriculum] promoted to stage "
            f"{self.static_curriculum_stage_idx + 1}/{len(self.static_curriculum_stages)} "
            f"(phase={self._get_curriculum_phase()}, "
            f"goal_distance_m={self._get_curriculum_goal_distance_m():.2f}, "
            f"active_obstacles={self.current_static_obstacle_count}, "
            f"success_rate={success_rate:.3f})"
        )
        return True

    def _update_active_static_indices(self):
        n = self.current_static_obstacle_count
        self.gate_count = space.gate_count(self.static_obs_cfg, n)
        indices = list(range(n-self.gate_count))
        indices.extend(range(self.num_static_obstacles, self.num_static_obstacles+self.gate_count))
        self.active_static_obstacle_indices = torch.tensor(indices, device=self.device, dtype=torch.long)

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

    def _static_distances(self):
        idx = self.active_static_obstacle_indices
        delta = self.base_pos[:, None] - self._obstacle_positions_env[idx].transpose(0, 1)
        return space.distances(delta, self.obstacle_sizes[idx], self.static_obs_kind_tensor[idx])

    def _check_static_obs_collision(self):
        return (self._static_distances() <= self.static_collision_drone_radius).any(dim=1)

    def _add_static_obstacles(self):
        kinds, sizes = space.geometry(np.random, self.env_cfg)
        self.static_obs_kind_tensor = torch.as_tensor(kinds, device=self.device)
        self.obstacle_sizes = torch.as_tensor(sizes, device=self.device)
        self.static_obs_radius_tensor = self.obstacle_sizes[:, 0] / 2
        self.static_obs_box_half_width_tensor = self.static_obs_radius_tensor
        self.static_obs_height_tensor = self.obstacle_sizes[:, 2]
        self._obstacle_positions_env = self.obstacle_sizes.new_zeros((len(kinds), self.num_envs, 3))
        colors = [(0.44, .54, .70), (.16, .64, .64), (.9, .5, .18), (.68, .42, .8)]
        for kind, size in zip(kinds, sizes):
            width, depth, height = map(float, size)
            radius = width / 2
            if kind == space.BOX:
                morph = gs.morphs.Box(size=(width, depth, height), fixed=True)
            elif kind == space.SPHERE:
                morph = gs.morphs.Sphere(radius=radius, fixed=True)
            elif kind == space.CYLINDER:
                morph = gs.morphs.Cylinder(radius=radius, height=height, fixed=True)
            else:
                morph = gs.morphs.Mesh(file='assets/unit_cone.obj', fixed=True,
                                       scale=(radius, radius, height))
            surface = gs.surfaces.Rough(diffuse_texture=gs.textures.ColorTexture(color=colors[kind]))
            self.static_obs_entities.append(self.scene.add_entity(morph=morph, surface=surface))
        self._update_active_static_indices()

    def _apply_static_positions(self, pos_all: torch.Tensor, env_ids: torch.Tensor):
        for obstacle_idx, obstacle in enumerate(self.static_obs_entities):
            pos = pos_all[obstacle_idx].view(1, 3).expand(len(env_ids), -1)
            obstacle.set_pos(pos, envs_idx=env_ids, zero_velocity=True)
            self._obstacle_positions_env[obstacle_idx, env_ids, :] = pos

    def _reset_static_obstacles(self, envs_idx):
        self._update_active_static_indices()
        idx = self.active_static_obstacle_indices
        points, _ = space.sample_map(np.random, self.env_cfg, self.obstacle_sizes[idx].cpu().numpy(),
                                     self._get_curriculum_goal_x_range(), self.gate_count)
        positions = self.static_parking_pos.repeat(len(self.static_obs_entities), 1)
        positions[idx] = torch.as_tensor(points, device=self.device)
        self._apply_static_positions(positions, envs_idx)
        print(f'[static_map] distance={self.current_goal_distance_m} active={len(idx)} gates={self.gate_count}')
