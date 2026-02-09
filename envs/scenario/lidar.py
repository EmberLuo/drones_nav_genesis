import numpy as np
import torch
import genesis as gs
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
    def _quat_genesis_to_warp(genesis_quat):
        if len(genesis_quat.shape) == 1:
            return torch.stack(
                [genesis_quat[1], genesis_quat[2], genesis_quat[3], genesis_quat[0]]
            )
        return torch.stack(
            [genesis_quat[:, 1], genesis_quat[:, 2], genesis_quat[:, 3], genesis_quat[:, 0]],
            dim=1,
        )

    def _ensure_lidar_available(self):
        """确保 lidar 依赖可用，否则抛出明确错误。navrl_rl 要求严格真实 lidar 数据。"""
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
        faces = np.array(
            [
                [0, 1, 2],
                [0, 2, 3],
            ],
            dtype=np.int32,
        )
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

        # Static obstacles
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

        # Dynamic obstacles
        if getattr(self, 'enable_dynamic_obstacles', False) and getattr(self, 'num_obstacles', 0) > 0:
            for i in range(self.num_obstacles):
                pos = self.dyn_obs_state[i, :3].cpu().numpy()
                size = self.dyn_obs_sizes[i]
                box_vertices, box_faces = self._build_box_mesh(
                    center_xyz=pos,
                    size_xyz=size,
                )
                vertices_parts.append(box_vertices)
                faces_parts.append(box_faces + vertex_offset)
                vertex_offset += box_vertices.shape[0]

        vertices = np.concatenate(vertices_parts, axis=0).astype(np.float32, copy=False)
        faces = np.concatenate(faces_parts, axis=0).astype(np.int32, copy=False)

        self._lidar_vertices_cache = vertices
        self._lidar_faces_cache = faces
        return vertices, faces

    def _create_warp_mesh_from_vertices_faces(self, vertices, faces):
        vertex_tensor = torch.tensor(
            vertices,
            device=self.device,
            requires_grad=False,
            dtype=torch.float32,
        )
        # Save vertex tensor for dynamic updates
        self._lidar_vertex_tensor = vertex_tensor
        vertex_vec3_array = wp.from_torch(vertex_tensor, dtype=wp.vec3)
        face_indices = wp.from_numpy(
            faces.flatten(),
            dtype=wp.int32,
            device=self.wp_device,
        )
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

    def _setup_lidar_sensor(self):
        """初始化 lidar sensor。navrl_rl 要求严格真实 lidar，必须成功初始化。"""
        # navrl_rl 要求严格真实 lidar，不可静默跳过
        if not LIDAR_AVAILABLE:
            raise RuntimeError(
                "Lidar dependencies (warp, LidarSensor) are required for navrl_rl training. "
                "Please install warp and LidarSensor package.\n"
                "Install with: pip install warp LidarSensor"
            )

        try:
            wp.init()
            env_data = self._create_lidar_env_data()
            sensor_type = LidarType(self.env_cfg.get("lidar_type", "mid360"))
            sensor_cfg = LidarConfig(
                sensor_type=sensor_type,
                dt=self.dt,
                update_frequency=1.0 / self.dt,
                max_range=self.lidar_max_range,
                return_pointcloud=True,
                pointcloud_in_world_frame=True,
                enable_sensor_noise=False,
            )
            self.lidar_sensor = LidarSensor(
                env=env_data,
                env_cfg={"sensor_noise": False},
                sensor_config=sensor_cfg,
                num_sensors=1,
                device=self.wp_device,
            )
        except Exception as exc:
            raise RuntimeError(f"[HoverEnv] failed to initialize lidar sensor: {exc}")

    def _create_lidar_env_data(self):
        vertices, faces = self._build_lidar_vertices_faces_env0()
        self.lidar_wp_mesh, mesh_ids = self._create_warp_mesh_from_vertices_faces(vertices, faces)

        sensor_pos_tensor = self.base_init_pos.view(1, 3) + self.lidar_sensor_translation.view(1, 3)
        sensor_quat_tensor = self._quat_genesis_to_warp(self.base_init_quat.view(1, 4))
        return {
            "num_envs": 1,
            "sensor_pos_tensor": sensor_pos_tensor,
            "sensor_quat_tensor": sensor_quat_tensor,
            "vertices": vertices,
            "faces": faces,
            "mesh_ids": mesh_ids,
        }

    def _rebuild_lidar_mesh_if_needed(self, env_ids):
        if self.lidar_sensor is None:
            return
        if not self._env_ids_include_zero(env_ids):
            return

        # Rebuild with current dynamic obstacle positions
        vertices, faces = self._build_lidar_vertices_faces_env0()
        self.lidar_wp_mesh, mesh_ids = self._create_warp_mesh_from_vertices_faces(vertices, faces)

        self.lidar_sensor.mesh_ids = mesh_ids
        self.lidar_sensor.env["mesh_ids"] = mesh_ids
        self.lidar_sensor.graph = None
        self.lidar_sensor.capture()

    def _update_lidar_mesh(self):
        """Update Warp mesh vertices with current dynamic obstacle positions.

        This updates the mesh to reflect current dynamic obstacle positions
        and refits the BVH for accurate ray casting.
        """
        if self.lidar_sensor is None or self.lidar_wp_mesh is None:
            return

        if not getattr(self, 'enable_dynamic_obstacles', False) or self.num_obstacles == 0:
            return

        if not hasattr(self, '_lidar_vertex_tensor') or self._lidar_vertex_tensor is None:
            return

        # Update dynamic obstacle vertices
        # Vertex offset: ground (4 vertices) + static obstacles
        num_static_verts = 4
        num_static_obstacles = int(self.obstacle_sizes.shape[0])
        num_static_verts += num_static_obstacles * 8

        for i in range(self.num_obstacles):
            pos = self.dyn_obs_state[i, :3]
            local_verts = self.dyn_obs_local_verts_torch[i]
            world_verts = local_verts + pos.unsqueeze(0)

            # Vertex indices for dynamic obstacle i
            vert_offset = num_static_verts + i * 8
            self._lidar_vertex_tensor[vert_offset:vert_offset + 8] = world_verts

        # Refit BVH to updated vertices
        self.lidar_wp_mesh.refit()

    def _update_and_visualize_lidar(self):
        if self.lidar_sensor is None:
            return

        # Update dynamic obstacle mesh positions first
        self._update_lidar_mesh()

        base_pos = self.base_pos[0:1]
        base_quat = self.base_quat[0:1]
        base_rot = quat_to_R(base_quat)
        sensor_offset = self.lidar_sensor_translation.view(1, 3, 1)
        sensor_pos = base_pos + torch.bmm(base_rot, sensor_offset).squeeze(-1)
        sensor_quat_warp = self._quat_genesis_to_warp(base_quat)

        self.lidar_sensor.lidar_positions_tensor[:] = sensor_pos
        self.lidar_sensor.lidar_quat_tensor[:] = sensor_quat_warp
        point_cloud, distances = self.lidar_sensor.update()

        if not self.enable_lidar_vis:
            return

        episode_step = int(self.episode_length_buf[0].item())
        if episode_step % self.lidar_vis_stride != 0:
            return

        points = point_cloud[0].reshape(-1, 3)
        dists = distances[0].reshape(-1)
        valid_mask = (dists > 0.05) & (dists < self.lidar_max_range)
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
