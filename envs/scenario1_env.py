import torch
import math
import numpy as np
import genesis as gs
from genesis.utils.geom import quat_to_xyz, inv_quat, transform_quat_by_quat, quat_to_R, xyz_to_quat
import utils.mixer as mixer

try:
    import warp as wp
    from LidarSensor.LidarSensor.lidar_sensor import LidarSensor
    from LidarSensor.LidarSensor.sensor_config.lidar_sensor_config import LidarConfig, LidarType

    LIDAR_AVAILABLE = True
except Exception:
    LIDAR_AVAILABLE = False


def gs_rand_float(lower, upper, shape, device):
    return (upper - lower) * torch.rand(size=shape, device=device) + lower


class HoverEnv:
    def __init__(self, num_envs, env_cfg, obs_cfg, reward_cfg, command_cfg, show_viewer=False, device="cuda"):
        self.device = torch.device(device)
        self.wp_device = str(self.device)

        self.num_envs = num_envs
        self.num_obs = obs_cfg["num_obs"]
        self.num_privileged_obs = None
        self.num_actions = env_cfg["num_actions"]
        self.num_commands = command_cfg["num_commands"]

        self.simulate_action_latency = env_cfg["simulate_action_latency"]
        self.dt = 0.01  # run in 100hz
        self.max_episode_length = math.ceil(env_cfg["episode_length_s"] / self.dt)

        self.env_cfg = env_cfg
        self.obs_cfg = obs_cfg
        self.reward_cfg = reward_cfg
        self.command_cfg = command_cfg

        self.obs_scales = obs_cfg["obs_scales"]
        self.reward_scales = reward_cfg["reward_scales"]

        self.base_init_pos = torch.tensor(self.env_cfg["base_init_pos"], device=self.device)
        self.base_init_quat = torch.tensor(self.env_cfg["base_init_quat"], device=self.device)
        self.inv_base_init_quat = inv_quat(self.base_init_quat)

        self.enable_random_obstacles = bool(self.env_cfg.get("enable_random_obstacles", True))
        self.num_random_obstacles = int(self.env_cfg.get("num_random_obstacles", 10))
        self.obstacle_clear_radius = float(self.env_cfg.get("obstacle_clear_radius", 1.0))
        self.obstacle_clear_margin = float(self.env_cfg.get("obstacle_clear_margin", 0.2))
        default_xy_bound = min(
            float(self.env_cfg["termination_if_x_greater_than"]),
            float(self.env_cfg["termination_if_y_greater_than"]),
        ) - 0.3
        default_xy_bound = max(default_xy_bound, self.obstacle_clear_radius + self.obstacle_clear_margin + 0.5)
        self.obstacle_x_range = self.env_cfg.get("obstacle_x_range", [-default_xy_bound, default_xy_bound])
        self.obstacle_y_range = self.env_cfg.get("obstacle_y_range", [-default_xy_bound, default_xy_bound])
        self.obstacle_size_min = np.array(self.env_cfg.get("obstacle_size_min", [0.2, 0.2, 0.4]), dtype=np.float32)
        self.obstacle_size_max = np.array(self.env_cfg.get("obstacle_size_max", [0.8, 0.8, 1.8]), dtype=np.float32)
        termination_xy = max(
            abs(float(self.env_cfg["termination_if_x_greater_than"])),
            abs(float(self.env_cfg["termination_if_y_greater_than"])),
        )
        obstacle_xy_extent = max(
            abs(float(self.obstacle_x_range[0])),
            abs(float(self.obstacle_x_range[1])),
            abs(float(self.obstacle_y_range[0])),
            abs(float(self.obstacle_y_range[1])),
        )
        self.lidar_ground_half_extent = float(
            self.env_cfg.get("lidar_ground_half_extent", max(termination_xy, obstacle_xy_extent))
        )
        self.obstacle_entities = []
        self.obstacle_sizes = torch.zeros((0, 3), device=self.device, dtype=gs.tc_float)
        self._obstacle_positions_env = torch.zeros((0, self.num_envs, 3), device=self.device, dtype=gs.tc_float)

        # create scene
        self.scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=self.dt, substeps=2),
            viewer_options=gs.options.ViewerOptions(
                max_FPS=env_cfg["max_visualize_FPS"],
                camera_pos=(0.0, 7.0, 3.0),
                camera_lookat=(0.0, 0.0, 2.0),
                camera_fov=40,
            ),
            vis_options=gs.options.VisOptions(rendered_envs_idx=list(range(1)),
                                              background_color=(0.9, 0.9, 0.9)),
            rigid_options=gs.options.RigidOptions(
                dt=self.dt,
                constraint_solver=gs.constraint_solver.Newton,
                enable_collision=False,
                enable_joint_limit=False,
            ),
            show_viewer=show_viewer,
        )

        self.scene.add_entity(
            morph=gs.morphs.Plane(),
            surface=gs.surfaces.Default(
                diffuse_texture=gs.textures.ColorTexture(
                    color=(0.7, 0.7, 0.7),
                ),
            ),
        )

        self._add_random_obstacles()

        # add target
        if self.env_cfg["visualize_target"]:
            self.target = self.scene.add_entity(
                morph=gs.morphs.Mesh(
                    file="meshes/sphere.obj",
                    scale=0.07,
                    fixed=False,
                    collision=False,
                ),
                surface=gs.surfaces.Rough(
                    diffuse_texture=gs.textures.ColorTexture(
                        color=(0.3, 0.3, 0.9),
                    ),
                ),
            )
        else:
            self.target = None

        if self.env_cfg["visualize_camera"]:
            self.cam = self.scene.add_camera(
                res=(1920, 1080),
                pos=(0.0, 10.0, 3.0),
                lookat=(0.0, 0.0, 1.5),
                fov=30,
                GUI=True,
            )

        self.drone = self.scene.add_entity(
            morph=gs.morphs.Drone(file="assets/drone_ex1/drone_ex1.urdf"),
            surface=gs.surfaces.Rough(
                diffuse_texture=gs.textures.ColorTexture(
                    color=(1.0, 0.2, 0.2),
                ),
            ),
        )

        # build scene
        self.scene.build(n_envs=num_envs)
        self._randomize_obstacles(torch.arange(self.num_envs, device=self.device, dtype=gs.tc_int))

        # prepare reward functions and multiply reward scales by dt
        self.reward_functions, self.episode_sums = dict(), dict()
        for name in self.reward_scales.keys():
            self.reward_scales[name] *= self.dt
            self.reward_functions[name] = getattr(self, "_reward_" + name)
            self.episode_sums[name] = torch.zeros((self.num_envs,), device=self.device, dtype=gs.tc_float)

        # initialize buffers
        self.obs_buf = torch.zeros((self.num_envs, self.num_obs), device=self.device, dtype=gs.tc_float)
        self.rew_buf = torch.zeros((self.num_envs,), device=self.device, dtype=gs.tc_float)
        self.reset_buf = torch.ones((self.num_envs,), device=self.device, dtype=gs.tc_int)
        self.episode_length_buf = torch.zeros((self.num_envs,), device=self.device, dtype=gs.tc_int)
        self.commands = torch.zeros((self.num_envs, self.num_commands), device=self.device, dtype=gs.tc_float)
        self.next_commands = torch.zeros((self.num_envs, self.num_commands), device=self.device, dtype=gs.tc_float)

        self.actions = torch.zeros((self.num_envs, self.num_actions), device=self.device, dtype=gs.tc_float)
        self.last_actions = torch.zeros_like(self.actions)

        # quadrotor related states
        self.base_pos = torch.zeros((self.num_envs, 3), device=self.device, dtype=gs.tc_float)
        self.base_quat = torch.zeros((self.num_envs, 4), device=self.device, dtype=gs.tc_float)
        self.base_lin_vel = torch.zeros((self.num_envs, 3), device=self.device, dtype=gs.tc_float)
        self.base_ang_vel = torch.zeros((self.num_envs, 3), device=self.device, dtype=gs.tc_float)
        self.last_base_pos = torch.zeros_like(self.base_pos)

        self.extras = dict()

        self.enable_lidar_vis = show_viewer and self.env_cfg.get("visualize_lidar", True)
        self.lidar_vis_stride = max(1, int(self.env_cfg.get("lidar_vis_stride", 2)))
        self.lidar_max_points = int(self.env_cfg.get("lidar_max_points", 3000))
        self.lidar_max_range = float(self.env_cfg.get("lidar_max_range", 20.0))
        self.lidar_point_radius = float(self.env_cfg.get("lidar_point_radius", 0.015))
        self.lidar_sensor_translation = torch.tensor(
            self.env_cfg.get("lidar_sensor_translation", [0.10, 0.0, 0.03]),
            device=self.device,
            dtype=gs.tc_float,
        )
        self.lidar_sensor = None
        self.lidar_wp_mesh = None
        self._lidar_vertices_cache = None
        self._lidar_faces_cache = None
        if self.enable_lidar_vis:
            self._setup_lidar_sensor()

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
        if not LIDAR_AVAILABLE:
            print("[HoverEnv] lidar dependencies are unavailable, skipping lidar visualization")
            return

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
            print(f"[HoverEnv] failed to initialize lidar sensor: {exc}")
            self.lidar_sensor = None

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

        vertices, faces = self._build_lidar_vertices_faces_env0()
        self.lidar_wp_mesh, mesh_ids = self._create_warp_mesh_from_vertices_faces(vertices, faces)

        self.lidar_sensor.mesh_ids = mesh_ids
        self.lidar_sensor.env["mesh_ids"] = mesh_ids
        self.lidar_sensor.graph = None
        self.lidar_sensor.capture()

    def _update_and_visualize_lidar(self):
        if self.lidar_sensor is None:
            return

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
        if len(self.obstacle_entities) == 0 or len(envs_idx) == 0:
            return

        env_ids = envs_idx if isinstance(envs_idx, torch.Tensor) else torch.tensor(envs_idx, device=self.device, dtype=gs.tc_int)

        for obstacle_idx, obstacle in enumerate(self.obstacle_entities):
            size = self.obstacle_sizes[obstacle_idx]
            half_size_xy = torch.maximum(size[0], size[1]) * 0.5
            px, py = self._sample_obstacle_positions(env_ids, half_size_xy)
            pz = torch.full((len(env_ids),), size[2] * 0.5, device=self.device, dtype=gs.tc_float)
            pos = torch.stack((px, py, pz), dim=1)
            obstacle.set_pos(pos, envs_idx=env_ids, zero_velocity=True)
            self._obstacle_positions_env[obstacle_idx, env_ids, :] = pos

    def _resample_commands(self, envs_idx):
        self.commands[envs_idx] = self.next_commands[envs_idx]

        self.next_commands[envs_idx, 0] = gs_rand_float(*self.command_cfg["pos_x_range"], (len(envs_idx),), self.device)
        self.next_commands[envs_idx, 1] = gs_rand_float(*self.command_cfg["pos_y_range"], (len(envs_idx),), self.device)
        self.next_commands[envs_idx, 2] = gs_rand_float(*self.command_cfg["pos_z_range"], (len(envs_idx),), self.device)

    def _at_target(self):
        at_target = (
            (torch.norm(self.rel_pos, dim=1) < self.env_cfg["at_target_threshold"]).nonzero(as_tuple=False).flatten()
        )
        return at_target

    def step(self, actions):
        self.actions = torch.clip(actions, -self.env_cfg["clip_actions"], self.env_cfg["clip_actions"])
        exec_actions = self.actions

        # transform action range to respective ranges
        self.throttle_cmd = torch.sqrt(exec_actions[:, 0] * 0.5 + 0.5)
        self.roll_rate_cmd = exec_actions[:, 1] * self.env_cfg["max_roll_rate"]
        self.pitch_rate_cmd = exec_actions[:, 2] * self.env_cfg["max_pitch_rate"]
        self.yaw_rate_cmd = exec_actions[:, 3] * self.env_cfg["max_yaw_rate"]

        # mixer computes motor RPM
        ang_vel = self.drone.get_ang()
        quad_mixer = mixer.QuadXMixer(
            roll_p=0.1, roll_i=0.05, roll_d=0.0001,
            pitch_p=0.1, pitch_i=0.05, pitch_d=0.0001,
            yaw_p=0.1, yaw_i=0.05, yaw_d=0.0001
        )
        roll_pid, pitch_pid, yaw_pid = quad_mixer.pid_attitude_command_for_mix(
            roll_vel_r=ang_vel[:, 0], pitch_vel_r=ang_vel[:, 1], yaw_vel_r=ang_vel[:, 2],
            roll_vel_d=self.roll_rate_cmd, pitch_vel_d=self.pitch_rate_cmd, yaw_vel_d=self.yaw_rate_cmd,
            dt=0.01
        )
        motor_outputs = quad_mixer.mix(
            throttle=self.throttle_cmd,
            roll_pid=roll_pid,
            pitch_pid=pitch_pid,
            yaw_pid=yaw_pid
        )
        self.drone.set_propellels_rpm(motor_outputs * torch.sqrt(torch.tensor(self.env_cfg["TWR_max"])) * 14468.429183500699 * 4.71)

        # update target pos
        if self.target is not None:
            self.target.set_pos(self.commands, zero_velocity=True, envs_idx=list(range(self.num_envs)))
        self.scene.step()

        # update buffers
        self.episode_length_buf += 1
        self.last_base_pos[:] = self.base_pos[:]
        self.base_pos[:] = self.drone.get_pos()
        self.rel_pos = self.commands - self.base_pos
        self.next_rel_pos = self.next_commands - self.base_pos
        self.last_rel_pos = self.commands - self.last_base_pos
        self.base_quat[:] = self.drone.get_quat()
        self.base_euler = quat_to_xyz(
            transform_quat_by_quat(torch.ones_like(self.base_quat) * self.inv_base_init_quat, self.base_quat)
        )
        self.base_lin_vel[:] = self.drone.get_vel()
        self.base_ang_vel[:] = self.drone.get_ang()
        # resample commands
        envs_idx = self._at_target()
        self._resample_commands(envs_idx)

        # check termination and reset
        self.crash_condition = (
            (torch.abs(self.base_euler[:, 1]) > self.env_cfg["termination_if_pitch_greater_than"])
            | (torch.abs(self.base_euler[:, 0]) > self.env_cfg["termination_if_roll_greater_than"])
            | (torch.abs(self.rel_pos[:, 0]) > self.env_cfg["termination_if_x_greater_than"])
            | (torch.abs(self.rel_pos[:, 1]) > self.env_cfg["termination_if_y_greater_than"])
            | (torch.abs(self.rel_pos[:, 2]) > self.env_cfg["termination_if_z_greater_than"])
            | (self.base_pos[:, 2] < self.env_cfg["termination_if_close_to_ground"])
        )
        self.reset_buf = (self.episode_length_buf > self.max_episode_length) | self.crash_condition

        time_out_idx = (self.episode_length_buf > self.max_episode_length).nonzero(as_tuple=False).flatten()
        self.extras["time_outs"] = torch.zeros_like(self.reset_buf, device=self.device, dtype=gs.tc_float)
        self.extras["time_outs"][time_out_idx] = 1.0

        self.reset_idx(self.reset_buf.nonzero(as_tuple=False).flatten())

        # compute reward
        self.rew_buf[:] = 0.0
        for name, reward_func in self.reward_functions.items():
            rew = reward_func() * self.reward_scales[name]
            self.rew_buf += rew
            self.episode_sums[name] += rew

        # compute observations
        rotmat = quat_to_R(self.base_quat)
        rotmat_flat = rotmat.reshape(self.num_envs, 9)
        self.obs_buf = torch.cat(
            [
                torch.clip(self.rel_pos[:, 0:2] * self.obs_scales["rel_pos_xy"], -1, 1),
                torch.clip(self.rel_pos[:, 2:3] * self.obs_scales["rel_pos_z"], -1, 1),
                torch.clip(self.next_rel_pos[:, 0:2] * self.obs_scales["rel_pos_xy"], -1, 1),
                torch.clip(self.next_rel_pos[:, 2:3] * self.obs_scales["rel_pos_z"], -1, 1),
                torch.clip(self.base_lin_vel[:, 0:2] * self.obs_scales["lin_vel_xy"], -1, 1),
                torch.clip(self.base_lin_vel[:, 2:3] * self.obs_scales["lin_vel_z"], -1, 1),
                rotmat_flat,
                self.last_actions,
            ],
            axis=-1,
        )

        self.last_actions[:] = self.actions[:]

        self._update_and_visualize_lidar()

        return self.obs_buf, None, self.rew_buf, self.reset_buf, self.extras

    def get_observations(self):
        return self.obs_buf

    def get_privileged_observations(self):
        return None

    def reset_idx(self, envs_idx):
        if len(envs_idx) == 0:
            return

        # reset base
        self.base_pos[envs_idx] = self.base_init_pos
        self.last_base_pos[envs_idx] = self.base_init_pos
        self.rel_pos = self.commands - self.base_pos
        self.last_rel_pos = self.commands - self.last_base_pos
        self.base_quat[envs_idx] = self.base_init_quat.reshape(1, -1)
        self.drone.set_pos(self.base_pos[envs_idx], zero_velocity=True, envs_idx=envs_idx)
        self.drone.set_quat(self.base_quat[envs_idx], zero_velocity=True, envs_idx=envs_idx)
        self.base_lin_vel[envs_idx] = 0
        self.base_ang_vel[envs_idx] = 0
        self.drone.zero_all_dofs_velocity(envs_idx)

        # reset buffers
        self.last_actions[envs_idx] = 0.0
        self.episode_length_buf[envs_idx] = 0
        self.reset_buf[envs_idx] = True

        # fill extras
        self.extras["episode"] = {}
        for key in self.episode_sums.keys():
            self.extras["episode"]["rew_" + key] = (
                torch.mean(self.episode_sums[key][envs_idx]).item() / self.env_cfg["episode_length_s"]
            )
            self.episode_sums[key][envs_idx] = 0.0

        self._randomize_obstacles(envs_idx)
        self._rebuild_lidar_mesh_if_needed(envs_idx)
        self._resample_commands(envs_idx)

    def reset(self):
        self.reset_buf[:] = True
        self.reset_idx(torch.arange(self.num_envs, device=self.device))
        return self.obs_buf, None

    # ------------ reward functions ----------------
    def _reward_target(self):
        target_rew = torch.square(self.last_rel_pos) - torch.square(self.rel_pos)
        target_rew = torch.sum(target_rew, dim=1)
        return target_rew

    def _reward_smooth(self):
        smooth_rew = torch.sum(torch.square(self.actions - self.last_actions), dim=1)
        return smooth_rew

    def _reward_yaw(self):
        yaw = self.base_euler[:, 2]
        yaw = torch.where(yaw > 180, yaw - 360, yaw) / 180 * 3.14159
        yaw_rew = torch.exp(self.reward_cfg["yaw_lambda"] * torch.abs(yaw))
        return yaw_rew

    def _reward_angular(self):
        angular_rew = torch.norm(self.base_ang_vel / 3.14159, dim=1)
        return angular_rew

    def _reward_crash(self):
        crash_rew = torch.zeros((self.num_envs,), device=self.device, dtype=gs.tc_float)
        crash_rew[self.crash_condition] = 1
        return crash_rew

    def _reward_upright(self):
        # Remove yaw to make the reward insensitive to heading.
        yaw = quat_to_xyz(self.base_quat)[..., 2:3]
        zeros = torch.zeros_like(yaw)
        yaw_quat = xyz_to_quat(torch.cat([zeros, zeros, yaw], dim=-1))
        root_quat_local = transform_quat_by_quat(self.base_quat, inv_quat(yaw_quat))
        rotmat_local = quat_to_R(root_quat_local)
        norm_vec = rotmat_local[:, :, 2]
        return norm_vec[:, 2]
