import numpy as np
import torch
import genesis as gs
from genesis.utils.geom import quat_to_R
from envs.scenario.utils import env_ids_include_zero

try:
    import warp as wp
    from LidarSensor.LidarSensor.lidar_sensor import LidarSensor
    from LidarSensor.LidarSensor.sensor_config.lidar_sensor_config import LidarConfig, LidarType

    LIDAR_AVAILABLE = True
except Exception:
    LIDAR_AVAILABLE = False


class LidarMixin:
    def _init_lidar_state(self):
        self.lidar_sensor = None
        self.lidar_wp_mesh = None
        self._lidar_vertices_cache = None
        self._lidar_faces_cache = None
        self._lidar_vertex_tensor = None
        self._lidar_points_cache = None
        self._lidar_distances_cache = None
        self._lidar_cache_valid = False
        self._ray_dirs_sensor_frame = None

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

        if getattr(self, "enable_dynamic_obstacles", False) and getattr(self, "num_dynamic_obstacles", 0) > 0:
            for i in range(self.num_dynamic_obstacles):
                pos = self.dyn_obs_state[i].cpu().numpy()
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
            update_frequency_hz = float(self.lidar_cfg.get("update_frequency_hz", 10.0))
            cfg_kwargs = dict(
                sensor_type=sensor_type,
                dt=self.dt,
                update_frequency=update_frequency_hz,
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
        if not env_ids_include_zero(env_ids):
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
        if not getattr(self, "enable_dynamic_obstacles", False) or self.num_dynamic_obstacles == 0:
            return
        if not hasattr(self, "_lidar_vertex_tensor") or self._lidar_vertex_tensor is None:
            return

        num_static_verts = 4 + int(self.obstacle_sizes.shape[0]) * 8

        for i in range(self.num_dynamic_obstacles):
            pos = self.dyn_obs_state[i]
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

    def _reshape_lidar_distances_to_flat(self, dist: torch.Tensor) -> torch.Tensor:
        if dist.dim() == 4:
            dist = dist[:, 0, :, :]
        if dist.dim() == 3:
            dist = dist.reshape(self.num_envs, -1)
        elif dist.dim() != 2:
            dist = dist.reshape(self.num_envs, -1)
        return dist

    def _build_ray_dirs_sensor_frame(self):
        hbeams = int(self.lidar_hbeams)
        vbeams = int(self.lidar_vbeams)

        hmin = torch.deg2rad(
            torch.tensor(float(self.lidar_cfg.get("horizontal_fov_deg_min", -180.0)), device=self.device, dtype=torch.float32)
        )
        hmax = torch.deg2rad(
            torch.tensor(float(self.lidar_cfg.get("horizontal_fov_deg_max", 180.0)), device=self.device, dtype=torch.float32)
        )
        vmin = torch.deg2rad(
            torch.tensor(float(self.lidar_cfg.get("vertical_fov_deg_min", -10.0)), device=self.device, dtype=torch.float32)
        )
        vmax = torch.deg2rad(
            torch.tensor(float(self.lidar_cfg.get("vertical_fov_deg_max", 20.0)), device=self.device, dtype=torch.float32)
        )

        if hbeams > 1:
            h_ratio = torch.linspace(0.0, 1.0, hbeams, device=self.device, dtype=torch.float32)
        else:
            h_ratio = torch.zeros(1, device=self.device, dtype=torch.float32)
        if vbeams > 1:
            v_ratio = torch.linspace(0.0, 1.0, vbeams, device=self.device, dtype=torch.float32)
        else:
            v_ratio = torch.zeros(1, device=self.device, dtype=torch.float32)

        az = hmax - (hmax - hmin) * h_ratio
        el = vmax - (vmax - vmin) * v_ratio
        az_grid = az.unsqueeze(0).expand(vbeams, hbeams)
        el_grid = el.unsqueeze(1).expand(vbeams, hbeams)

        dirs = torch.stack(
            (
                torch.cos(az_grid) * torch.cos(el_grid),
                torch.sin(az_grid) * torch.cos(el_grid),
                torch.sin(el_grid),
            ),
            dim=-1,
        ).reshape(vbeams * hbeams, 3)
        return dirs / torch.norm(dirs, dim=1, keepdim=True).clamp(min=1e-6)

    def _get_ray_dirs_sensor_frame_from_sensor(self) -> torch.Tensor | None:
        if self.lidar_sensor is None or not hasattr(self.lidar_sensor, "ray_vectors"):
            return None
        ray_vectors = wp.to_torch(self.lidar_sensor.ray_vectors)
        if ray_vectors.dim() < 2:
            return None
        dirs = ray_vectors.reshape(-1, 3).to(device=self.device, dtype=torch.float32)
        return dirs / torch.norm(dirs, dim=1, keepdim=True).clamp(min=1e-6)

    def _align_ray_dirs_to_num_rays(self, ray_dirs: torch.Tensor, num_rays: int) -> torch.Tensor:
        if ray_dirs.shape[0] == num_rays:
            return ray_dirs
        if ray_dirs.shape[0] > num_rays:
            return ray_dirs[:num_rays]

        pad_count = num_rays - ray_dirs.shape[0]
        fallback = self._build_ray_dirs_sensor_frame()
        if fallback.shape[0] >= pad_count:
            pad_dirs = fallback[:pad_count]
        else:
            repeat = int(np.ceil(pad_count / max(1, fallback.shape[0])))
            pad_dirs = fallback.repeat(repeat, 1)[:pad_count]
        return torch.cat([ray_dirs, pad_dirs], dim=0)

    def _allocate_lidar_history_buffers(self, num_rays: int):
        self.lidar_num_rays = max(1, int(num_rays))
        self._lidar_hist_ranges = torch.zeros(
            self.num_envs,
            self.history_k,
            self.lidar_num_rays,
            device=self.device,
            dtype=gs.tc_float,
        )
        self._lidar_hist_sensor_pos = torch.zeros(
            self.num_envs,
            self.history_k,
            3,
            device=self.device,
            dtype=gs.tc_float,
        )
        self._lidar_hist_sensor_quat = torch.zeros(
            self.num_envs,
            self.history_k,
            4,
            device=self.device,
            dtype=gs.tc_float,
        )
        self._lidar_hist_valid = torch.zeros(
            self.num_envs,
            self.history_k,
            device=self.device,
            dtype=torch.bool,
        )
        self._lidar_hist_head = torch.zeros(self.num_envs, device=self.device, dtype=gs.tc_int)
        # Ray pattern is shared across envs for each sampled history slot.
        self._lidar_hist_ray_dirs = torch.zeros(
            self.history_k,
            self.lidar_num_rays,
            3,
            device=self.device,
            dtype=torch.float32,
        )
        self._lidar_hist_ray_valid = torch.zeros(self.history_k, device=self.device, dtype=torch.bool)
        self._lidar_hist_ray_ref = torch.zeros(
            self.num_envs,
            self.history_k,
            device=self.device,
            dtype=gs.tc_int,
        )
        self._lidar_hist_ray_head = torch.tensor(0, device=self.device, dtype=gs.tc_int)

    def _initialize_lidar_runtime_buffers(self):
        if self.lidar_sensor is None:
            return
        if not self._has_lidar_scan_cache():
            self._refresh_lidar_scan(update_mesh=True)

        dist_flat = self._reshape_lidar_distances_to_flat(self._lidar_distances_cache)
        ray_dirs = self._get_ray_dirs_sensor_frame_from_sensor()
        if ray_dirs is None:
            ray_dirs = self._build_ray_dirs_sensor_frame()

        num_rays = int(dist_flat.shape[1])
        ray_dirs = self._align_ray_dirs_to_num_rays(ray_dirs, num_rays)
        self._ray_dirs_sensor_frame = ray_dirs
        self._allocate_lidar_history_buffers(num_rays)

    def _ensure_lidar_runtime_buffers(self):
        if getattr(self, "_lidar_hist_ranges", None) is None or int(getattr(self, "lidar_num_rays", 0)) <= 0:
            self._initialize_lidar_runtime_buffers()

    def _get_lidar_distances(self) -> torch.Tensor:
        if self.lidar_sensor is None:
            raise RuntimeError(
                "Lidar sensor is required but not initialized. "
                "navrl_rl training requires strict real lidar data."
            )

        if not self._has_lidar_scan_cache():
            self._refresh_lidar_scan(update_mesh=True)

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

        total_rays = int(getattr(self, "lidar_num_rays", self.lidar_hbeams * self.lidar_vbeams))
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

        if total_rays != self.lidar_hbeams * self.lidar_vbeams:
            return (dist / self.lidar_range).unsqueeze(1).clamp(0.0, 1.0)
        lidar_obs = (dist / self.lidar_range).reshape(self.num_envs, self.lidar_hbeams, self.lidar_vbeams).clamp(0.0, 1.0)
        return lidar_obs.unsqueeze(1)

    def _get_lidar_min_distance_m(self) -> torch.Tensor:
        if self.lidar_sensor is None:
            return torch.full((self.num_envs,), float("inf"), device=self.device, dtype=gs.tc_float)
        if not self._has_lidar_scan_cache():
            self._refresh_lidar_scan(update_mesh=True)
        dist = self._reshape_lidar_distances_to_flat(self._lidar_distances_cache)
        dist = torch.nan_to_num(dist, nan=self.lidar_max_range, posinf=self.lidar_max_range, neginf=0.0)
        dist = dist.clamp(0.0, self.lidar_max_range)
        return dist.amin(dim=1)

    @staticmethod
    def _quat_xyzw_to_rotmat(quat_xyzw: torch.Tensor) -> torch.Tensor:
        quat_xyzw = quat_xyzw / torch.norm(quat_xyzw, dim=-1, keepdim=True).clamp(min=1e-6)
        x, y, z, w = quat_xyzw.unbind(dim=-1)
        xx, yy, zz = x * x, y * y, z * z
        xy, xz, yz = x * y, x * z, y * z
        wx, wy, wz = w * x, w * y, w * z
        rot = torch.stack(
            (
                1.0 - 2.0 * (yy + zz),
                2.0 * (xy - wz),
                2.0 * (xz + wy),
                2.0 * (xy + wz),
                1.0 - 2.0 * (xx + zz),
                2.0 * (yz - wx),
                2.0 * (xz - wy),
                2.0 * (yz + wx),
                1.0 - 2.0 * (xx + yy),
            ),
            dim=-1,
        )
        return rot.reshape(*quat_xyzw.shape[:-1], 3, 3)

    def _vectors_to_sector_idx_body(self, vectors_body: torch.Tensor) -> torch.Tensor:
        x = vectors_body[:, 0]
        y = vectors_body[:, 1]
        z = vectors_body[:, 2]
        az = torch.atan2(y, x)
        el = torch.atan2(z, torch.sqrt(x * x + y * y).clamp(min=1e-6))

        az_idx = torch.floor((az + torch.pi) / (2.0 * torch.pi) * self.sector_az_bins).long()
        az_idx = torch.remainder(az_idx, self.sector_az_bins)
        el_idx = torch.floor((el + torch.pi * 0.5) / torch.pi * self.sector_el_bins).long()
        el_idx = torch.clamp(el_idx, 0, self.sector_el_bins - 1)
        return az_idx * self.sector_el_bins + el_idx

    def _push_lidar_history_if_sample_tick(self):
        if not bool(getattr(self, "use_sector_representation", False)):
            return
        if self.lidar_sensor is None:
            return
        if (self.global_step_counter % self.history_sample_interval) != 0:
            return

        if not self._has_lidar_scan_cache():
            self._refresh_lidar_scan(update_mesh=True)

        self._ensure_lidar_runtime_buffers()
        dist = self._reshape_lidar_distances_to_flat(self._lidar_distances_cache)
        ray_dirs = self._get_ray_dirs_sensor_frame_from_sensor()
        if ray_dirs is None:
            ray_dirs = getattr(self, "_ray_dirs_sensor_frame", None)
            if ray_dirs is None:
                ray_dirs = self._build_ray_dirs_sensor_frame()

        total_rays = int(getattr(self, "lidar_num_rays", dist.shape[1]))
        if dist.shape[1] != total_rays:
            self._allocate_lidar_history_buffers(dist.shape[1])
            total_rays = int(self.lidar_num_rays)
            self._lidar_hist_valid[:] = False
            self._lidar_hist_ray_valid[:] = False
            self._lidar_hist_head[:] = 0
            self._lidar_hist_ray_head.fill_(0)

        ray_dirs = self._align_ray_dirs_to_num_rays(ray_dirs, total_rays)
        self._ray_dirs_sensor_frame = ray_dirs
        dist = torch.nan_to_num(
            dist,
            nan=self.no_hit_threshold,
            posinf=self.no_hit_threshold,
            neginf=0.0,
        ).clamp(0.0, self.no_hit_threshold)
        if dist.shape[1] < total_rays:
            pad = torch.full(
                (self.num_envs, total_rays - dist.shape[1]),
                fill_value=self.no_hit_threshold,
                device=self.device,
                dtype=dist.dtype,
            )
            dist = torch.cat([dist, pad], dim=1)
        else:
            dist = dist[:, :total_rays]

        sensor_pos, sensor_quat = self._compute_lidar_sensor_pose()
        env_ids = torch.arange(self.num_envs, device=self.device)
        head = self._lidar_hist_head.to(torch.long)
        ray_slot = int(self._lidar_hist_ray_head.item())
        self._lidar_hist_ray_dirs[ray_slot] = ray_dirs
        self._lidar_hist_ray_valid[ray_slot] = True
        self._lidar_hist_ranges[env_ids, head] = dist
        self._lidar_hist_sensor_pos[env_ids, head] = sensor_pos
        self._lidar_hist_sensor_quat[env_ids, head] = sensor_quat
        self._lidar_hist_ray_ref[env_ids, head] = ray_slot
        self._lidar_hist_valid[env_ids, head] = True
        self._lidar_hist_head = torch.remainder(head + 1, self.history_k).to(self._lidar_hist_head.dtype)
        self._lidar_hist_ray_head = torch.remainder(self._lidar_hist_ray_head + 1, self.history_k)

    def _get_lidar_sector_features(self) -> torch.Tensor:
        if not bool(getattr(self, "use_sector_representation", False)):
            # Fallback path for A/B comparison
            return self._get_lidar_distances()
        if self.lidar_sensor is None:
            raise RuntimeError("Lidar sensor is required for sector representation.")
        self._ensure_lidar_runtime_buffers()
        if not self._has_lidar_scan_cache():
            self._refresh_lidar_scan(update_mesh=True)
        self._push_lidar_history_if_sample_tick()

        num_sectors = self.sector_az_bins * self.sector_el_bins
        sector_obs = torch.full(
            (self.num_envs, num_sectors),
            fill_value=float(self.unknown_base),
            device=self.device,
            dtype=torch.float32,
        )
        inf_val = float("inf")
        total_rays = int(getattr(self, "lidar_num_rays", 0))
        curr_pos = self.base_pos.to(torch.float32)
        curr_rot = quat_to_R(self.base_quat).to(torch.float32)
        curr_rot_t = curr_rot.transpose(1, 2)

        for env_idx in range(self.num_envs):
            valid_hist = torch.nonzero(self._lidar_hist_valid[env_idx], as_tuple=False).flatten()
            if valid_hist.numel() == 0:
                continue

            d_near = torch.full((num_sectors,), inf_val, device=self.device, dtype=torch.float32)
            d_unknown = torch.zeros((num_sectors,), device=self.device, dtype=torch.float32)

            curr_pos_e = curr_pos[env_idx]
            curr_rot_t_e = curr_rot_t[env_idx]

            for hist_idx in valid_hist.tolist():
                hist_ranges = self._lidar_hist_ranges[env_idx, hist_idx, :total_rays].to(torch.float32)
                hist_ranges = torch.nan_to_num(
                    hist_ranges,
                    nan=self.no_hit_threshold,
                    posinf=self.no_hit_threshold,
                    neginf=0.0,
                ).clamp(0.0, self.no_hit_threshold)
                hist_pos = self._lidar_hist_sensor_pos[env_idx, hist_idx].to(torch.float32)
                hist_quat = self._lidar_hist_sensor_quat[env_idx, hist_idx].to(torch.float32).unsqueeze(0)
                hist_rot = self._quat_xyzw_to_rotmat(hist_quat).squeeze(0)
                ray_slot = int(self._lidar_hist_ray_ref[env_idx, hist_idx].item())
                if not bool(self._lidar_hist_ray_valid[ray_slot]):
                    continue
                hist_ray_dirs = self._lidar_hist_ray_dirs[ray_slot]

                ray_world = (hist_rot @ hist_ray_dirs.T).T
                ray_body = (curr_rot_t_e @ ray_world.T).T
                offset_body = curr_rot_t_e @ (hist_pos - curr_pos_e)

                hit_mask = hist_ranges < self.no_hit_threshold
                obs_depth = torch.where(
                    hit_mask,
                    torch.clamp(hist_ranges, 0.0, self.distance_cap_m),
                    torch.full_like(hist_ranges, self.distance_cap_m),
                )
                endpoint_body = offset_body.unsqueeze(0) + ray_body * obs_depth.unsqueeze(1)
                endpoint_dist = torch.norm(endpoint_body, dim=1).clamp(0.0, self.distance_cap_m)
                idx_all = self._vectors_to_sector_idx_body(endpoint_body)
                d_unknown.scatter_reduce_(0, idx_all, endpoint_dist, reduce="amax", include_self=True)

                if hit_mask.any():
                    hit_ranges = torch.clamp(hist_ranges[hit_mask], 0.0, self.distance_cap_m)
                    hit_points_body = offset_body.unsqueeze(0) + ray_body[hit_mask] * hit_ranges.unsqueeze(1)
                    hit_dist = torch.norm(hit_points_body, dim=1).clamp(0.0, self.distance_cap_m)
                    idx_hit = self._vectors_to_sector_idx_body(hit_points_body)
                    d_near.scatter_reduce_(0, idx_hit, hit_dist, reduce="amin", include_self=True)

            has_hit = torch.isfinite(d_near)
            values = torch.where(
                has_hit,
                d_near.clamp(0.0, self.distance_cap_m),
                self.unknown_base - d_unknown.clamp(0.0, self.distance_cap_m),
            )
            sector_obs[env_idx] = values.clamp(0.0, self.unknown_base)

        return sector_obs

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
        valid_mask = (dists > 0.1) & (dists < self.lidar_max_range)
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
