import numpy as np
import torch
from genesis.utils.geom import quat_to_R

try:
    import warp as wp
    from LidarSensor.LidarSensor.lidar_sensor import LidarSensor
    from LidarSensor.LidarSensor.sensor_config.lidar_sensor_config import LidarConfig, LidarType

    LIDAR_AVAILABLE = True
except Exception:
    LIDAR_AVAILABLE = False


class LidarMixin:
    @staticmethod
    def _quat_genesis_to_warp(genesis_quat: torch.Tensor) -> torch.Tensor:
        if len(genesis_quat.shape) == 1:
            return torch.stack([genesis_quat[1], genesis_quat[2], genesis_quat[3], genesis_quat[0]])
        return torch.stack(
            [genesis_quat[:, 1], genesis_quat[:, 2], genesis_quat[:, 3], genesis_quat[:, 0]],
            dim=1,
        )

    def _ensure_lidar_available(self):
        if not LIDAR_AVAILABLE:
            raise RuntimeError(
                "Lidar dependencies (warp, LidarSensor) are required for navrl_rl training. "
                "Please install warp and LidarSensor package.\n"
                "Install with: pip install warp LidarSensor"
            )

    @staticmethod
    def _build_ground_mesh(half_extent):
        extent = float(half_extent)
        vertices = np.array(
            [
                [-extent, -extent, 0.0],
                [extent, -extent, 0.0],
                [extent, extent, 0.0],
                [-extent, extent, 0.0],
            ],
            dtype=np.float32,
        )
        faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
        return vertices, faces

    @staticmethod
    def _build_box_mesh(center_xyz, size_xyz):
        cx, cy, cz = center_xyz
        sx, sy, sz = size_xyz
        hx = 0.5 * float(sx)
        hy = 0.5 * float(sy)
        hz = 0.5 * float(sz)

        vertices = np.array(
            [
                [cx - hx, cy - hy, cz - hz],
                [cx + hx, cy - hy, cz - hz],
                [cx + hx, cy + hy, cz - hz],
                [cx - hx, cy + hy, cz - hz],
                [cx - hx, cy - hy, cz + hz],
                [cx + hx, cy - hy, cz + hz],
                [cx + hx, cy + hy, cz + hz],
                [cx - hx, cy + hy, cz + hz],
            ],
            dtype=np.float32,
        )

        faces = np.array(
            [
                [0, 1, 2],
                [0, 2, 3],
                [4, 6, 5],
                [4, 7, 6],
                [0, 4, 5],
                [0, 5, 1],
                [1, 5, 6],
                [1, 6, 2],
                [2, 6, 7],
                [2, 7, 3],
                [3, 7, 4],
                [3, 4, 0],
            ],
            dtype=np.int32,
        )
        return vertices, faces

    def _build_lidar_vertices_faces_env0(self):
        vertices_parts = []
        faces_parts = []
        vertex_offset = 0

        ground_vertices, ground_faces = self._build_ground_mesh(self.lidar_ground_half_extent)
        vertices_parts.append(ground_vertices)
        faces_parts.append(ground_faces)
        vertex_offset += ground_vertices.shape[0]

        num_obstacles = int(self.obstacle_sizes.shape[0])
        if num_obstacles > 0:
            obstacle_sizes = self.obstacle_sizes.detach().cpu().numpy()
            obstacle_positions = self._obstacle_positions_env[:, 0, :].detach().cpu().numpy()
            for obstacle_idx in range(num_obstacles):
                box_vertices, box_faces = self._build_box_mesh(
                    center_xyz=obstacle_positions[obstacle_idx],
                    size_xyz=obstacle_sizes[obstacle_idx],
                )
                vertices_parts.append(box_vertices)
                faces_parts.append(box_faces + vertex_offset)
                vertex_offset += box_vertices.shape[0]

        if getattr(self, "enable_dynamic_obstacles", False) and getattr(self, "num_obstacles", 0) > 0:
            for i in range(self.num_obstacles):
                pos = self.dyn_obs_state[i, :3].cpu().numpy()
                size = self.dyn_obs_sizes[i]
                box_vertices, box_faces = self._build_box_mesh(center_xyz=pos, size_xyz=size)
                vertices_parts.append(box_vertices)
                faces_parts.append(box_faces + vertex_offset)
                vertex_offset += box_vertices.shape[0]

        vertices = np.concatenate(vertices_parts, axis=0).astype(np.float32, copy=False)
        faces = np.concatenate(faces_parts, axis=0).astype(np.int32, copy=False)

        self._lidar_vertices_cache = vertices
        self._lidar_faces_cache = faces
        return vertices, faces

    def _create_warp_mesh_from_vertices_faces(self, vertices, faces):
        vertex_tensor = torch.tensor(vertices, device=self.device, requires_grad=False, dtype=torch.float32)
        self._lidar_vertex_tensor = vertex_tensor

        vertex_vec3_array = wp.from_torch(vertex_tensor, dtype=wp.vec3)
        face_indices = wp.from_numpy(faces.flatten(), dtype=wp.int32, device=self.wp_device)
        mesh = wp.Mesh(points=vertex_vec3_array, indices=face_indices)
        mesh_ids = wp.array([mesh.id], dtype=wp.uint64)
        return mesh, mesh_ids

    @staticmethod
    def _env_ids_include_zero(env_ids):
        if isinstance(env_ids, torch.Tensor):
            return bool((env_ids == 0).any().item())
        if isinstance(env_ids, (list, tuple)):
            return 0 in env_ids
        return int(env_ids) == 0

    def _create_lidar_env_data(self):
        vertices, faces = self._build_lidar_vertices_faces_env0()
        self.lidar_wp_mesh, mesh_ids = self._create_warp_mesh_from_vertices_faces(vertices, faces)

        sensor_pos_tensor = self.base_init_pos.view(1, 3).repeat(self.num_envs, 1) + self.lidar_sensor_translation.view(1, 3)
        sensor_quat_tensor = self._quat_genesis_to_warp(self.base_init_quat.view(1, 4)).repeat(self.num_envs, 1)

        return {
            "num_envs": self.num_envs,
            "sensor_pos_tensor": sensor_pos_tensor,
            "sensor_quat_tensor": sensor_quat_tensor,
            "vertices": vertices,
            "faces": faces,
            "mesh_ids": mesh_ids,
        }

    def _setup_lidar_sensor(self):
        self._ensure_lidar_available()

        try:
            wp.init()
            env_data = self._create_lidar_env_data()

            sensor_type = LidarType(self.lidar_cfg["type"])
            cfg_kwargs = dict(
                sensor_type=sensor_type,
                dt=self.dt,
                update_frequency=1.0 / self.dt,
                max_range=self.lidar_max_range,
                return_pointcloud=True,
                pointcloud_in_world_frame=True,
                enable_sensor_noise=False,
            )
            # When using simple_grid, explicitly pass beam counts/FOV so ray
            # generation matches the env observation shape expectation.
            if sensor_type == LidarType.SIMPLE_GRID:
                cfg_kwargs.update(
                    horizontal_line_num=int(self.lidar_cfg.get("horizontal_line_num", self.lidar_hbeams)),
                    vertical_line_num=int(self.lidar_cfg.get("vertical_line_num", self.lidar_vbeams)),
                    horizontal_fov_deg_min=float(self.lidar_cfg.get("horizontal_fov_deg_min", -180.0)),
                    horizontal_fov_deg_max=float(self.lidar_cfg.get("horizontal_fov_deg_max", 180.0)),
                    vertical_fov_deg_min=float(self.lidar_cfg.get("vertical_fov_deg_min", -2.0)),
                    vertical_fov_deg_max=float(self.lidar_cfg.get("vertical_fov_deg_max", 57.0)),
                )
            sensor_cfg = LidarConfig(**cfg_kwargs)
            self.lidar_sensor = LidarSensor(
                env=env_data,
                env_cfg={"sensor_noise": False},
                sensor_config=sensor_cfg,
                num_sensors=1,
                device=self.wp_device,
            )
        except Exception as exc:
            raise RuntimeError(f"[HoverEnv] failed to initialize lidar sensor: {exc}") from exc

    def _rebuild_lidar_mesh_if_needed(self, env_ids):
        if self.lidar_sensor is None:
            return
        if not self._env_ids_include_zero(env_ids):
            return

        vertices, faces = self._build_lidar_vertices_faces_env0()
        self.lidar_wp_mesh, mesh_ids = self._create_warp_mesh_from_vertices_faces(vertices, faces)

        self.lidar_sensor.mesh_ids = mesh_ids
        self.lidar_sensor.env["mesh_ids"] = mesh_ids
        self.lidar_sensor.graph = None
        self.lidar_sensor.capture()
        self._invalidate_lidar_scan_cache()

    def _update_lidar_mesh(self):
        if self.lidar_sensor is None or self.lidar_wp_mesh is None:
            return
        if not getattr(self, "enable_dynamic_obstacles", False) or self.num_obstacles == 0:
            return
        if not hasattr(self, "_lidar_vertex_tensor") or self._lidar_vertex_tensor is None:
            return

        num_static_verts = 4 + int(self.obstacle_sizes.shape[0]) * 8

        for i in range(self.num_obstacles):
            pos = self.dyn_obs_state[i, :3]
            local_verts = self.dyn_obs_local_verts_torch[i]
            world_verts = local_verts + pos.unsqueeze(0)
            vert_offset = num_static_verts + i * 8
            self._lidar_vertex_tensor[vert_offset : vert_offset + 8] = world_verts

        self.lidar_wp_mesh.refit()

    def _compute_lidar_sensor_pose(self):
        base_rot = quat_to_R(self.base_quat)
        sensor_offset = self.lidar_sensor_translation.view(1, 3, 1).expand(self.num_envs, -1, -1)
        sensor_pos = self.base_pos + torch.bmm(base_rot, sensor_offset).squeeze(-1)
        sensor_quat = self._quat_genesis_to_warp(self.base_quat)
        return sensor_pos, sensor_quat

    def _invalidate_lidar_scan_cache(self):
        self._lidar_cache_valid = False
        self._lidar_points_cache = None
        self._lidar_distances_cache = None

    def _has_lidar_scan_cache(self):
        return bool(getattr(self, "_lidar_cache_valid", False))

    def _refresh_lidar_scan(self, update_mesh=True):
        if self.lidar_sensor is None:
            return None, None

        if update_mesh:
            self._update_lidar_mesh()

        sensor_pos, sensor_quat = self._compute_lidar_sensor_pose()
        self.lidar_sensor.lidar_positions_tensor[:] = sensor_pos
        self.lidar_sensor.lidar_quat_tensor[:] = sensor_quat

        point_cloud, distances = self.lidar_sensor.update()

        dist_tensor = distances
        if dist_tensor.dim() == 4:
            dist_tensor = dist_tensor[:, 0, :, :]
        elif dist_tensor.dim() == 3 and dist_tensor.shape[1] == 1:
            dist_tensor = dist_tensor[:, 0, :]
        elif dist_tensor.dim() == 1:
            dist_tensor = dist_tensor.reshape(self.num_envs, -1)
        elif dist_tensor.dim() > 3:
            dist_tensor = dist_tensor.reshape(self.num_envs, -1)

        self._lidar_points_cache = point_cloud
        self._lidar_distances_cache = dist_tensor
        self._lidar_cache_valid = True
        return point_cloud, dist_tensor

    def _get_lidar_distances(self) -> torch.Tensor:
        if self.lidar_sensor is None:
            raise RuntimeError(
                "Lidar sensor is required but not initialized. "
                "navrl_rl training requires strict real lidar data."
            )

        if not self._has_lidar_scan_cache():
            self._refresh_lidar_scan(update_mesh=True)

        total_rays = self.lidar_hbeams * self.lidar_vbeams
        dist = self._lidar_distances_cache
        dist = torch.nan_to_num(dist, nan=self.lidar_range, posinf=self.lidar_range, neginf=0.0)
        dist = dist.clamp(0.0, self.lidar_range)

        # Preferred path: preserve real 2D scan grid when available.
        if dist.dim() == 3:
            if dist.shape[1] == self.lidar_vbeams and dist.shape[2] == self.lidar_hbeams:
                lidar_obs = (dist.permute(0, 2, 1) / self.lidar_range).contiguous().clamp(0.0, 1.0)
                return lidar_obs.unsqueeze(1)
            if dist.shape[1] == self.lidar_hbeams and dist.shape[2] == self.lidar_vbeams:
                lidar_obs = (dist / self.lidar_range).contiguous().clamp(0.0, 1.0)
                return lidar_obs.unsqueeze(1)
            dist = dist.reshape(self.num_envs, -1)
        elif dist.dim() != 2:
            dist = dist.reshape(self.num_envs, -1)

        if dist.shape[1] < total_rays:
            pad = torch.full(
                (self.num_envs, total_rays - dist.shape[1]),
                fill_value=self.lidar_range,
                device=self.device,
                dtype=dist.dtype,
            )
            dist = torch.cat([dist, pad], dim=1)
        else:
            dist = dist[:, :total_rays]

        lidar_obs = (dist / self.lidar_range).reshape(self.num_envs, self.lidar_hbeams, self.lidar_vbeams).clamp(0.0, 1.0)
        return lidar_obs.unsqueeze(1)

    def _visualize_lidar_from_cache(self):
        if not self.enable_lidar_vis:
            return
        if not self._has_lidar_scan_cache() or self._lidar_points_cache is None:
            return

        episode_step = int(self.episode_length_buf[0].item())
        if episode_step % self.lidar_vis_stride != 0:
            return

        points_tensor = self._lidar_points_cache
        if points_tensor.dim() == 5:
            points = points_tensor[0, 0].reshape(-1, 3)
        elif points_tensor.dim() == 4:
            points = points_tensor[0].reshape(-1, 3)
        else:
            points = points_tensor.reshape(-1, 3)

        dists = self._lidar_distances_cache[0].reshape(-1)
        valid_mask = (dists > 3.0) & (dists < self.lidar_max_range)
        if valid_mask.sum() == 0:
            return

        points = points[valid_mask]
        if points.shape[0] > self.lidar_max_points:
            sample_idx = torch.randperm(points.shape[0], device=points.device)[: self.lidar_max_points]
            points = points[sample_idx]

        self.scene.clear_debug_objects()
        self.scene.draw_debug_spheres(
            poss=points,
            radius=self.lidar_point_radius,
            color=(0.1, 0.9, 0.3, 0.7),
        )

    def _update_and_visualize_lidar(self):
        if self.lidar_sensor is None:
            return

        if not self._has_lidar_scan_cache():
            self._refresh_lidar_scan(update_mesh=True)
        self._visualize_lidar_from_cache()
