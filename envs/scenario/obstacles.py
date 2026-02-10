import numpy as np
import torch
import genesis as gs
import math

from envs.scenario.core import gs_rand_float


class ObstacleMixin:
    # ==================== Shared Map Strategy ====================

    def _setup_shared_map_strategy(self):
        """初始化共享地图策略配置。

        navrl_rl 要求高并行训练时使用共享静态障碍物地图，
        以确保 lidar 射线检测的一致性。
        """
        self.enable_shared_map = bool(self.env_cfg.get("enable_shared_map", True))

    # ==================== Dynamic Obstacle Methods ====================

    def _compute_box_local_vertices(self, width: float, depth: float, height: float) -> np.ndarray:
        """Compute local vertices for a box (8 vertices)."""
        hw, hd, hh = width / 2, depth / 2, height / 2
        vertices = np.array([
            [-hw, -hd, -hh], [hw, -hd, -hh], [hw, hd, -hh], [-hw, hd, -hh],
            [-hw, -hd, hh],  [hw, -hd, hh],  [hw, hd, hh],  [-hw, hd, hh],
        ], dtype=np.float32)
        return vertices

    def _setup_dynamic_obstacles(self):
        """Initialize dynamic obstacles.

        Note: Must be called BEFORE scene.build().
        """
        self.dyn_obs_cfg = self.obs_cfg.get("dyn_obs_cfg", {})
        self.enable_dynamic_obstacles = self.dyn_obs_cfg.get("enable", False)
        
        if not self.enable_dynamic_obstacles:
            self.num_obstacles = 0
            return

        self.num_obstacles = self.dyn_obs_cfg.get("num_obstacles", 40)
        self.obs_sizes = self.dyn_obs_cfg.get("obs_size_categories", [0.25, 0.50, 0.75, 1.00])
        self.obs_height_3d = self.dyn_obs_cfg.get("obs_height_3d", 1.0)
        self.obs_height_2d = self.dyn_obs_cfg.get("obs_height_2d", 5.0)
        self.obs_z_2d = self.dyn_obs_cfg.get("obs_z_2d", 2.5)

        self.dyn_obs_entities = []
        self.dyn_obs_sizes = []        # (width, width, height)
        self.dyn_obs_is_2d = []        # Whether obstacle is 2D type
        self.dyn_obs_local_verts = []  # Local mesh vertices for each obstacle
        self.dyn_obs_local_verts_torch = []  # Local vertices on device for fast updates
        self.dyn_obs_init_pos = []     # Initial positions for state tensor

        # Configuration for spawn position sampling
        # Use same clear radius as static obstacles, or default to 2.0m
        dyn_obs_clear_radius = getattr(self, 'obstacle_clear_radius', 1.0)
        dyn_obs_clear_margin = getattr(self, 'obstacle_clear_margin', 0.5)
        # Add extra margin for dynamic obstacles since they move
        dyn_obs_clear_total = dyn_obs_clear_radius + dyn_obs_clear_margin + 0.5
        
        # Spawn range for dynamic obstacles
        spawn_x_range = getattr(self, 'obstacle_x_range', [-2.7, 2.7])
        spawn_y_range = getattr(self, 'obstacle_y_range', [-2.7, 2.7])

        for i in range(self.num_obstacles):
            # Determine category
            category_idx = i // 5         # 5 obstacles per category
            size_idx = category_idx % 4   # 0-3 width categories
            is_2d = category_idx >= 4    # Categories 4-7 are 2D

            width = self.obs_sizes[size_idx]
            height = self.obs_height_2d if is_2d else self.obs_height_3d

            # Sample position avoiding spawn point (birth place)
            x, y = self._sample_dyn_obs_position(
                spawn_x_range, spawn_y_range, 
                width * 0.5, dyn_obs_clear_total
            )
            z = self.obs_z_2d if is_2d else (torch.rand(1) * 1.5 + 0.5).item()

            # Store initial position for state tensor
            self.dyn_obs_init_pos.append([x, y, z])

            # Create Genesis Box entity
            entity = self.scene.add_entity(
                morph=gs.morphs.Box(
                    pos=(x, y, z),
                    size=(width, width, height),
                ),
                material=gs.materials.Rigid(),
                surface=gs.surfaces.Default(color=(0.8, 0.2, 0.2)),
            )

            # Store local mesh vertices
            local_verts = self._compute_box_local_vertices(width, width, height)

            self.dyn_obs_entities.append(entity)
            self.dyn_obs_sizes.append((width, width, height))
            self.dyn_obs_is_2d.append(is_2d)
            self.dyn_obs_local_verts.append(local_verts)
            self.dyn_obs_local_verts_torch.append(
                torch.tensor(local_verts, device=self.device, dtype=torch.float32)
            )

        # Initialize state tensors
        self.dyn_obs_state = torch.zeros(self.num_obstacles, 13, device=self.device)
        self.dyn_obs_goal = torch.zeros(self.num_obstacles, 3, device=self.device)
        self.dyn_obs_vel = torch.zeros(self.num_obstacles, 3, device=self.device)
        self.dyn_obs_step_count = 0

        # Fill state tensor with initial positions
        for i, pos in enumerate(self.dyn_obs_init_pos):
            self.dyn_obs_state[i, :3] = torch.tensor(pos, device=self.device)
            self.dyn_obs_goal[i] = self.dyn_obs_state[i, :3]

        if self.dyn_obs_local_verts_torch:
            self.dyn_obs_local_verts_torch = torch.stack(self.dyn_obs_local_verts_torch, dim=0)

        print(f"Initialized {self.num_obstacles} dynamic obstacles")

    def _sample_dyn_obs_position(self, x_range, y_range, half_size_xy, clear_radius):
        """Sample a dynamic obstacle position avoiding the spawn point.
        
        Args:
            x_range: [min, max] for x coordinate
            y_range: [min, max] for y coordinate  
            half_size_xy: half width of the obstacle (for collision checking)
            clear_radius: minimum distance from spawn point
            
        Returns:
            (x, y): sampled position tuple
        """
        keepout_radius = clear_radius + half_size_xy
        keepout_sq = keepout_radius * keepout_radius
        
        max_attempts = 50
        for _ in range(max_attempts):
            x = torch.rand(1).item() * (x_range[1] - x_range[0]) + x_range[0]
            y = torch.rand(1).item() * (y_range[1] - y_range[0]) + y_range[0]
            
            # Check distance from spawn point
            dx = x - self.base_init_pos[0].item()
            dy = y - self.base_init_pos[1].item()
            dist_sq = dx * dx + dy * dy
            
            if dist_sq >= keepout_sq:
                return x, y
        
        # If all attempts failed, push to the edge of keepout circle
        # Sample random angle
        angle = torch.rand(1).item() * 2 * 3.14159
        x = self.base_init_pos[0].item() + keepout_radius * math.cos(angle)
        y = self.base_init_pos[1].item() + keepout_radius * math.sin(angle)
        
        # Clamp to valid range
        x = max(x_range[0], min(x_range[1], x))
        y = max(y_range[0], min(y_range[1], y))
        
        return x, y

    def move_dynamic_obstacle(self):
        """Goal-directed random movement (physics synchronized)."""
        if not getattr(self, 'enable_dynamic_obstacles', False) or self.num_obstacles == 0:
            return

        # Step 1: Check if obstacles need new goals
        goal_dist = torch.norm(self.dyn_obs_state[:, :3] - self.dyn_obs_goal, dim=1)
        need_new_goal = goal_dist < self.dyn_obs_cfg.get("goal_change_threshold", 0.5)

        if need_new_goal.sum() > 0:
            local_range = self.dyn_obs_cfg.get("local_range", [3.0, 3.0, 1.5])
            new_goals = torch.zeros(need_new_goal.sum(), 3, device=self.device)

            new_goals[:, 0] = torch.rand(need_new_goal.sum(), device=self.device) * 2 * local_range[0] - local_range[0]
            new_goals[:, 1] = torch.rand(need_new_goal.sum(), device=self.device) * 2 * local_range[1] - local_range[1]

            for j, idx in enumerate(torch.where(need_new_goal)[0]):
                if self.dyn_obs_is_2d[idx]:
                    new_goals[j, 2] = self.obs_z_2d
                else:
                    new_goals[j, 2] = torch.rand(1, device=self.device) * local_range[2] + 0.5

            self.dyn_obs_goal[need_new_goal] = new_goals

        # Step 2: Update velocity every N seconds
        interval_steps = int(self.dyn_obs_cfg.get("vel_update_interval", 2.0) / self.dt)
        if self.dyn_obs_step_count % interval_steps == 0:
            vel_range = self.dyn_obs_cfg.get("vel_range", [0.5, 1.0])
            vel_norms = torch.rand(self.num_obstacles, 1, device=self.device)
            vel_norms = vel_norms * (vel_range[1] - vel_range[0]) + vel_range[0]

            direction = (self.dyn_obs_goal - self.dyn_obs_state[:, :3])
            norm = torch.norm(direction, dim=1, keepdim=True).clamp(min=1e-6)
            self.dyn_obs_vel = vel_norms * (direction / norm)

        # Step 3: Update positions
        self.dyn_obs_state[:, :3] += self.dyn_obs_vel * self.dt

        # 2D obstacles have fixed Z
        for i in range(self.num_obstacles):
            if self.dyn_obs_is_2d[i]:
                self.dyn_obs_state[i, 2] = self.obs_z_2d

        # Step 4: Sync to Genesis entities
        for i, entity in enumerate(self.dyn_obs_entities):
            x, y, z = self.dyn_obs_state[i, :3].cpu().numpy()
            entity.set_pos([x, y, z])

        self.dyn_obs_step_count += 1

    def _reset_dynamic_obstacles(self):
        """Reset all dynamic obstacles to new random positions, avoiding spawn point.
        
        Called during reset_idx to prevent obstacles from staying near the spawn point.
        """
        if not getattr(self, 'enable_dynamic_obstacles', False) or self.num_obstacles == 0:
            return
        
        # Configuration for spawn position sampling
        dyn_obs_clear_radius = getattr(self, 'obstacle_clear_radius', 1.0)
        dyn_obs_clear_margin = getattr(self, 'obstacle_clear_margin', 0.5)
        dyn_obs_clear_total = dyn_obs_clear_radius + dyn_obs_clear_margin + 0.5
        
        spawn_x_range = getattr(self, 'obstacle_x_range', [-2.7, 2.7])
        spawn_y_range = getattr(self, 'obstacle_y_range', [-2.7, 2.7])
        
        # Reset each obstacle's position
        for i in range(self.num_obstacles):
            # Determine category
            category_idx = i // 5
            size_idx = category_idx % 4
            is_2d = category_idx >= 4
            
            width = self.obs_sizes[size_idx]
            
            # Sample new position avoiding spawn point
            x, y = self._sample_dyn_obs_position(
                spawn_x_range, spawn_y_range,
                width * 0.5, dyn_obs_clear_total
            )
            z = self.obs_z_2d if is_2d else (torch.rand(1) * 1.5 + 0.5).item()
            
            # Update state tensor
            self.dyn_obs_state[i, :3] = torch.tensor([x, y, z], device=self.device)
            
            # Reset velocity
            self.dyn_obs_vel[i] = 0.0
            
            # Set new goal (nearby to avoid immediate large movement)
            local_range = self.dyn_obs_cfg.get("local_range", [3.0, 3.0, 1.5])
            self.dyn_obs_goal[i, 0] = torch.rand(1, device=self.device) * 2 * local_range[0] - local_range[0]
            self.dyn_obs_goal[i, 1] = torch.rand(1, device=self.device) * 2 * local_range[1] - local_range[1]
            if is_2d:
                self.dyn_obs_goal[i, 2] = self.obs_z_2d
            else:
                self.dyn_obs_goal[i, 2] = torch.rand(1, device=self.device) * local_range[2] + 0.5

            # Immediately set random velocity for obstacle to resume movement after reset
            vel_range = self.dyn_obs_cfg.get("vel_range", [0.5, 1.0])
            vel_norm = torch.rand(1, device=self.device) * (vel_range[1] - vel_range[0]) + vel_range[0]

            direction = (self.dyn_obs_goal[i, :3] - self.dyn_obs_state[i, :3])
            norm = torch.norm(direction, dim=-1, keepdim=True).clamp(min=1e-6)
            self.dyn_obs_vel[i] = vel_norm * (direction / norm)

            # Sync to Genesis entity
            self.dyn_obs_entities[i].set_pos([x, y, z])

    def _check_dyn_obs_collision(self) -> torch.Tensor:
        """Check collision between drone and dynamic obstacles.

        Returns:
            collision_mask: bool tensor of shape (num_envs,)
        """
        if not getattr(self, 'enable_dynamic_obstacles', False) or self.num_obstacles == 0:
            return torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)

        # Drone positions: (num_envs, 3)
        drone_pos = self.base_pos  # Use base position

        # Obstacle positions: (num_obstacles, 3)
        obs_pos = self.dyn_obs_state[:, :3]  # (num_obstacles, 3)

        # Compute distances: for each env, find min distance to any obstacle
        # Shape: (num_envs, num_obstacles)
        distances = torch.cdist(drone_pos, obs_pos)

        # Get minimum distance for each environment
        min_distances, _ = distances.min(dim=1)

        # Collision threshold: obstacle half-diagonal + drone radius
        avg_obs_half_size = 0.3  # Approximate average
        drone_radius = 0.2  # Approximate drone radius

        collision_threshold = avg_obs_half_size + drone_radius
        collision_mask = min_distances < collision_threshold

        return collision_mask

    # ==================== Static Obstacle Methods ====================
    def _add_random_obstacles(self):
        if not self.enable_random_obstacles or self.num_random_obstacles <= 0:
            return

        colors = (
            (0.55, 0.55, 0.55),
            (0.62, 0.62, 0.62),
            (0.68, 0.68, 0.68),
            (0.74, 0.74, 0.74),
        )
        sizes = []
        for obstacle_idx in range(self.num_random_obstacles):
            size = np.random.uniform(self.obstacle_size_min, self.obstacle_size_max).astype(np.float32)
            sizes.append(size)
            self.obstacle_entities.append(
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
            (self.num_random_obstacles, self.num_envs, 3),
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

        max_resample = 24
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

    def _randomize_obstacles(self, envs_idx):
        """随机化静态障碍物位置。

        支持两种策略：
        - 共享地图 (enable_shared_map=True): 所有环境使用相同的障碍物布局
          确保 lidar 射线检测在高并行训练时的一致性
        - 独立地图: 每个环境有独立的障碍物布局
        """
        if len(self.obstacle_entities) == 0 or len(envs_idx) == 0:
            return

        # 检查是否启用共享地图策略
        use_shared_map = getattr(self, 'enable_shared_map', True)

        env_ids = envs_idx if isinstance(envs_idx, torch.Tensor) else torch.tensor(envs_idx, device=self.device, dtype=gs.tc_int)

        if use_shared_map and len(env_ids) > 0:
            # ===== 共享地图策略：只为 env 0 生成随机位置，然后复制到所有环境 =====
            # 首先检查是否已经为 env 0 生成过位置
            if not hasattr(self, '_shared_obstacle_positions') or self._shared_obstacle_positions is None:
                # 为 env 0 生成随机位置
                env_0_id = torch.tensor([0], device=self.device, dtype=gs.tc_int)
                self._shared_obstacle_positions = []

                for obstacle_idx, obstacle in enumerate(self.obstacle_entities):
                    size = self.obstacle_sizes[obstacle_idx]
                    half_size_xy = torch.maximum(size[0], size[1]) * 0.5
                    px, py = self._sample_obstacle_positions(env_0_id, half_size_xy)
                    pz = torch.full((1,), size[2] * 0.5, device=self.device, dtype=gs.tc_float)
                    pos = torch.stack((px, py, pz), dim=1)
                    self._shared_obstacle_positions.append(pos)

            # 将共享位置应用到所有环境
            for obstacle_idx, obstacle in enumerate(self.obstacle_entities):
                pos = self._shared_obstacle_positions[obstacle_idx]
                # 复制到所有环境
                pos_expanded = pos.expand(len(env_ids), -1)
                obstacle.set_pos(pos_expanded, envs_idx=env_ids, zero_velocity=True)
                self._obstacle_positions_env[obstacle_idx, env_ids, :] = pos_expanded
        else:
            # ===== 独立地图策略：每个环境有独立的障碍物布局 =====
            for obstacle_idx, obstacle in enumerate(self.obstacle_entities):
                size = self.obstacle_sizes[obstacle_idx]
                half_size_xy = torch.maximum(size[0], size[1]) * 0.5
                px, py = self._sample_obstacle_positions(env_ids, half_size_xy)
                pz = torch.full((len(env_ids),), size[2] * 0.5, device=self.device, dtype=gs.tc_float)
                pos = torch.stack((px, py, pz), dim=1)
                obstacle.set_pos(pos, envs_idx=env_ids, zero_velocity=True)
                self._obstacle_positions_env[obstacle_idx, env_ids, :] = pos
