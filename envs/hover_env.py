import math
import numpy as np
import torch
import genesis as gs
from genesis.utils.geom import quat_to_xyz, inv_quat, transform_quat_by_quat, quat_to_R
from tensordict import TensorDict
import utils.mixer as mixer

from envs.scenario import CoreMixin, ObstacleMixin, LidarMixin, RewardMixin


class _ObsSpec:
    """简单的观察规格类，兼容 navrl_rl 的 .zero() 接口。"""
    def __init__(self, num_envs: int, lidar_hbeams: int, lidar_vbeams: int, dyn_obs_num: int, device: str = 'cpu'):
        self.num_envs = num_envs
        self.lidar_hbeams = lidar_hbeams
        self.lidar_vbeams = lidar_vbeams
        self.dyn_obs_num = dyn_obs_num
        self.device = device

    def zero(self, device: str = None) -> TensorDict:
        """返回一个全零的观察 TensorDict。

        Args:
            device: 可选设备参数，navrl_rl PPO 初始化时会传递此参数
        """
        target_device = device if device is not None else self.device
        return TensorDict({
            ("agents", "observation", "state"): torch.zeros(self.num_envs, 8, dtype=torch.float32, device=target_device),
            ("agents", "observation", "lidar"): torch.zeros(self.num_envs, 1, self.lidar_hbeams, self.lidar_vbeams, dtype=torch.float32, device=target_device),
            ("agents", "observation", "dynamic_obstacle"): torch.zeros(self.num_envs, 1, self.dyn_obs_num, 10, dtype=torch.float32, device=target_device),
        }, batch_size=self.num_envs)


class _ActionSpec:
    """简单的动作规格类，兼容 navrl_rl 的索引接口。"""
    def __init__(self, num_envs: int, action_dim: int = 4):
        self.num_envs = num_envs
        self.action_dim = action_dim

    def __getitem__(self, key):
        """支持 action_spec[("agents", "action")] 索引。"""
        if key == ("agents", "action") or key == ("agents", "action_normalized"):
            class _Spec:
                shape = (self.action_dim,)
            return _Spec()
        raise KeyError(key)

    @property
    def shape(self):
        return (self.num_envs, self.action_dim)


class HoverEnv(CoreMixin, ObstacleMixin, LidarMixin, RewardMixin):
    def __init__(self, num_envs, env_cfg, obs_cfg, reward_cfg, command_cfg, show_viewer=False, device="cuda"):
        self.device = torch.device(device)
        self.wp_device = str(self.device)

        self.num_envs = num_envs
        self.num_obs = obs_cfg["num_obs"]
        self.num_privileged_obs = None
        self.num_actions = env_cfg["num_actions"]
        self.num_commands = command_cfg["num_commands"]

        self.simulate_action_latency = env_cfg["simulate_action_latency"]
        self.dt = 0.01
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

        # ===== Initialize dynamic obstacles BEFORE building scene =====
        self._setup_dynamic_obstacles()
        # ========================================================

        self.scene.build(n_envs=num_envs)
        self._randomize_obstacles(torch.arange(self.num_envs, device=self.device, dtype=gs.tc_int))

        self.reward_functions, self.episode_sums = dict(), dict()
        for name in self.reward_scales.keys():
            self.reward_scales[name] *= self.dt
            self.reward_functions[name] = getattr(self, "_reward_" + name)
            self.episode_sums[name] = torch.zeros((self.num_envs,), device=self.device, dtype=gs.tc_float)

        self.obs_buf = torch.zeros((self.num_envs, self.num_obs), device=self.device, dtype=gs.tc_float)
        self.rew_buf = torch.zeros((self.num_envs,), device=self.device, dtype=gs.tc_float)
        self.reset_buf = torch.ones((self.num_envs,), device=self.device, dtype=gs.tc_int)
        self.episode_length_buf = torch.zeros((self.num_envs,), device=self.device, dtype=gs.tc_int)
        self.commands = torch.zeros((self.num_envs, self.num_commands), device=self.device, dtype=gs.tc_float)
        self.next_commands = torch.zeros((self.num_envs, self.num_commands), device=self.device, dtype=gs.tc_float)

        self.actions = torch.zeros((self.num_envs, self.num_actions), device=self.device, dtype=gs.tc_float)
        self.last_actions = torch.zeros_like(self.actions)

        self.base_pos = torch.zeros((self.num_envs, 3), device=self.device, dtype=gs.tc_float)
        self.base_quat = torch.zeros((self.num_envs, 4), device=self.device, dtype=gs.tc_float)
        self.base_lin_vel = torch.zeros((self.num_envs, 3), device=self.device, dtype=gs.tc_float)
        self.base_ang_vel = torch.zeros((self.num_envs, 3), device=self.device, dtype=gs.tc_float)
        self.last_base_pos = torch.zeros_like(self.base_pos)

        self.extras = dict()

        self.enable_lidar_vis = show_viewer and self.env_cfg.get("visualize_lidar", True)
        self.lidar_vis_stride = max(1, int(self.env_cfg.get("lidar_vis_stride", 2)))
        self.lidar_max_points = int(self.env_cfg.get("lidar_max_points", 200))
        self.lidar_max_range = float(self.env_cfg.get("lidar_max_range", 30.0))
        self.lidar_point_radius = float(self.env_cfg.get("lidar_point_radius", 0.015))
        self.lidar_sensor_translation = torch.tensor(
            self.env_cfg.get("lidar_sensor_translation", [0.0, 0.0, 0.05]),
            device=self.device,
            dtype=gs.tc_float,
        )
        self.lidar_sensor = None
        self.lidar_wp_mesh = None
        self._lidar_vertices_cache = None
        self._lidar_faces_cache = None

        # Lidar 配置参数（用于 navrl_rl TensorDict 接口）
        self.lidar_hres = float(self.env_cfg.get("lidar_hres", 10.0))  # 水平分辨率 10° -> 36
        self.lidar_vbeams = int(self.env_cfg.get("lidar_vbeams", 4))    # 垂直光束数
        self.lidar_hbeams = int(360 / self.lidar_hres)                   # 水平光束数 (36)
        self.lidar_range = float(self.env_cfg.get("lidar_range", 4.0))

        # 必须初始化 lidar sensor（navrl_rl 要求严格真实 lidar）
        self._setup_lidar_sensor()

        # 动态障碍物数量（用于 TensorDict spec）
        self.dyn_obs_num = getattr(self, 'num_obstacles', 0)

        # ===== TensorDict Specs for navrl_rl =====
        self.observation_spec = _ObsSpec(
            num_envs=self.num_envs,
            lidar_hbeams=self.lidar_hbeams,
            lidar_vbeams=self.lidar_vbeams,
            dyn_obs_num=self.dyn_obs_num,
            device=str(self.device),
        )

        self.action_spec = _ActionSpec(
            num_envs=self.num_envs,
            action_dim=self.num_actions,
        )
        # ========================================

    # ===== TensorDict 观察构建方法 =====
    def _get_lidar_distances(self) -> torch.Tensor:
        """获取真实 lidar 距离张量用于观察构建。

        Returns:
            distances: Tensor[num_envs, lidar_hbeams, lidar_vbeams] 或 [1, 36, 4]
            - lidar_hbeams: 水平方向数量 (360° / 10° = 36)
            - lidar_vbeams: 垂直光束数量 (如 4)
        """
        if self.lidar_sensor is None:
            raise RuntimeError(
                "Lidar sensor is required but not initialized. "
                "navrl_rl training requires strict real lidar data."
            )

        # 更新 lidar sensor pose
        base_pos = self.base_pos[0:1]  # [1, 3]
        base_quat = self.base_quat[0:1]  # [1, 4]
        base_rot = quat_to_R(base_quat)  # [1, 3, 3]
        sensor_offset = self.lidar_sensor_translation.view(1, 3, 1)  # [1, 3, 1]
        sensor_pos = base_pos + torch.bmm(base_rot, sensor_offset).squeeze(-1)  # [1, 3]

        # 更新 sensor
        self.lidar_sensor.lidar_positions_tensor[:] = sensor_pos
        self.lidar_sensor.lidar_quat_tensor[:] = self._quat_genesis_to_warp(base_quat)

        _, distances = self.lidar_sensor.update()
        # distances shape: [num_sensors, num_rays] 或 [1, total_rays]

        # 重塑为 [1, hbeams, vbeams]
        total_rays = self.lidar_hbeams * self.lidar_vbeams
        dist = distances[0].reshape(-1)[:total_rays]  # 展平到射线数

        # 归一化到 [0, 1] 范围
        dist = dist / self.lidar_range

        # 重塑为 [1, hbeams, vbeams]
        lidar_obs = dist.reshape(1, self.lidar_hbeams, self.lidar_vbeams)  # [1, 36, 4]

        # 复制到所有环境
        lidar_obs = lidar_obs.expand(self.num_envs, -1, -1)  # [N, 36, 4]

        return lidar_obs.unsqueeze(1)  # [N, 1, 36, 4]

    def _build_goal_frame_basis(self) -> torch.Tensor:
        """构建目标方向帧（X 轴对齐目标方向）。

        Returns:
            basis_rotmat: Tensor[num_envs, 3, 3] - 目标方向帧的旋转矩阵
        """
        # rel_pos: [num_envs, 3] - 目标相对位置 (command - base_pos)
        rel_pos = self.rel_pos  # [N, 3]

        # 计算目标方向单位向量
        norm = torch.norm(rel_pos, dim=1, keepdim=True).clamp(min=1e-6)
        goal_dir = rel_pos / norm  # [N, 3]

        # 构建目标方向帧
        # X 轴: goal_dir (指向目标)
        # Z 轴: 水平面上的向上方向 (0, 0, 1)
        # Y 轴: X × Z 的归一化

        x_axis = goal_dir  # [N, 3]

        # Z 轴（水平面上的向上）
        z_axis = torch.tensor([0.0, 0.0, 1.0], device=self.device).expand(self.num_envs, -1)
        z_axis = z_axis - (x_axis * z_axis).sum(dim=1, keepdim=True) * x_axis
        z_axis = z_axis / torch.norm(z_axis, dim=1, keepdim=True).clamp(min=1e-6)

        # Y 轴 = Z × X
        y_axis = torch.cross(z_axis, x_axis, dim=1)
        y_axis = y_axis / torch.norm(y_axis, dim=1, keepdim=True).clamp(min=1e-6)

        # 组装旋转矩阵 [N, 3, 3]
        basis_rotmat = torch.stack([x_axis, y_axis, z_axis], dim=2)

        return basis_rotmat

    def _build_state_obs_8(self) -> torch.Tensor:
        """构建 8 维状态观察（目标方向帧）。

        Returns:
            state_obs: Tensor[num_envs, 8]
            [0:3] rel_pos_unit_g  - 相对位置单位向量（目标方向帧）
            [3]   rel_dist_2d_g   - XY 平面相对距离（归一化）
            [4]   rel_dist_z_g    - Z 轴相对距离（归一化）
            [5:8] vel_g           - 速度（目标方向帧）
        """
        basis = self._build_goal_frame_basis()  # [N, 3, 3]

        # 相对位置（目标方向帧）
        rel_pos = self.rel_pos  # [N, 3]
        rel_pos_norm = torch.norm(rel_pos, dim=1, keepdim=True).clamp(min=1e-6)
        rel_pos_unit = rel_pos / rel_pos_norm  # [N, 3]
        # 使用矩阵乘法: [N, 3] @ [N, 3, 3] -> [N, 3]
        rel_pos_g = torch.bmm(rel_pos.unsqueeze(1), basis).squeeze(1)  # [N, 3]

        # 相对距离（归一化到 [0, 1]）
        rel_dist_xy = torch.norm(rel_pos[:, :2], dim=1, keepdim=True) / 3.0  # XY 平面距离
        rel_dist_z = rel_pos[:, 2:3] / 2.0  # Z 轴距离

        # 速度（目标方向帧）
        vel_g = torch.bmm(self.base_lin_vel.unsqueeze(1), basis).squeeze(1)  # [N, 3]

        # 组合 8 维观察
        state_obs = torch.cat([
            rel_pos_g,           # 3
            rel_dist_xy.clamp(0, 1),  # 1
            rel_dist_z.clamp(-1, 1),  # 1
            vel_g * 0.1,          # 3 (缩放速度)
        ], dim=1)  # [N, 8]

        return state_obs

    def _build_dynamic_obstacle_obs_10(self) -> torch.Tensor:
        """构建 10 维动态障碍物观察。

        Returns:
            dyn_obs: Tensor[num_envs, 1, dyn_obs_num, 10]
            [0:3] rel_pos_unit  - 相对位置单位向量
            [3]   rel_dist_2d   - XY 平面相对距离（归一化）
            [4]   rel_dist_z    - Z 轴相对距离（归一化）
            [5:8] rel_vel       - 相对速度
            [8]   width_or_radius
            [9]   height_or_is2d  # 2D 障碍物用 0
        """
        if self.dyn_obs_num == 0 or not getattr(self, 'enable_dynamic_obstacles', False):
            # 返回空 tensor
            return torch.zeros(
                self.num_envs, 1, 0, 10,
                device=self.device, dtype=torch.float32
            )

        # 障碍物状态
        obs_pos = self.dyn_obs_state[:, :3]  # [num_obstacles, 3]
        obs_vel = self.dyn_obs_vel  # [num_obstacles, 3]
        obs_sizes = torch.tensor(self.dyn_obs_sizes, device=self.device)  # [num_obstacles, 3]
        obs_is_2d = torch.tensor(self.dyn_obs_is_2d, device=self.device, dtype=torch.float32)  # [num_obstacles]

        # 扩展到所有环境
        obs_pos = obs_pos.unsqueeze(0).expand(self.num_envs, -1, -1)  # [N, num_obs, 3]
        obs_vel = obs_vel.unsqueeze(0).expand(self.num_envs, -1, -1)  # [N, num_obs, 3]
        obs_sizes = obs_sizes.unsqueeze(0).expand(self.num_envs, -1, -1)  # [N, num_obs, 3]
        obs_is_2d = obs_is_2d.unsqueeze(0).expand(self.num_envs, -1)  # [N, num_obs]

        # 无人机位置
        drone_pos = self.base_pos.unsqueeze(1)  # [N, 1, 3]

        # 相对位置
        rel_pos = obs_pos - drone_pos  # [N, num_obs, 3]
        rel_pos_norm = torch.norm(rel_pos, dim=2, keepdim=True).clamp(min=1e-6)
        rel_pos_unit = rel_pos / rel_pos_norm  # [N, num_obs, 3]

        # XY 和 Z 距离（归一化）
        rel_dist_xy = torch.norm(rel_pos[:, :, :2], dim=2, keepdim=True) / 3.0  # [N, num_obs, 1]
        rel_dist_z = rel_pos[:, :, 2:3] / 2.0  # [N, num_obs, 1]

        # 相对速度
        drone_vel = self.base_lin_vel.unsqueeze(1)  # [N, 1, 3]
        rel_vel = obs_vel - drone_vel  # [N, num_obs, 3]

        # 障碍物尺寸
        width_or_radius = obs_sizes[:, :, 0]  # [N, num_obs]
        height_or_is_2d = obs_is_2d  # [N, num_obs]

        # 组合 10 维观察
        dyn_obs = torch.cat([
            rel_pos_unit,                    # 3
            rel_dist_xy.clamp(0, 1),         # 1
            rel_dist_z.clamp(-1, 1),        # 1
            rel_vel * 0.1,                   # 3
            width_or_radius.unsqueeze(-1),   # 1
            height_or_is_2d.unsqueeze(-1),   # 1
        ], dim=-1)  # [N, num_obs, 10]

        # 添加 batch 维度 (1)
        dyn_obs = dyn_obs.unsqueeze(1)  # [N, 1, num_obs, 10]

        return dyn_obs

    def _build_obs_tensordict(self) -> TensorDict:
        """构建完整的观察 TensorDict。"""
        lidar_obs = self._get_lidar_distances()  # [N, 1, 36, 4]
        state_obs = self._build_state_obs_8()    # [N, 8]
        dyn_obs = self._build_dynamic_obstacle_obs_10()  # [N, 1, num_obs, 10]

        return TensorDict({
            ("agents", "observation", "state"): state_obs,
            ("agents", "observation", "lidar"): lidar_obs,
            ("agents", "observation", "dynamic_obstacle"): dyn_obs,
        }, batch_size=self.num_envs)

    def _validate_step_tensordict(self, td: TensorDict, N: int):
        """校验 step 返回的 TensorDict 的 key 和 shape。"""
        required_keys = {
            ("next", "agents", "observation", "state"): (N, 8),
            ("next", "agents", "observation", "lidar"): (N, 1, self.lidar_hbeams, self.lidar_vbeams),
            ("next", "agents", "observation", "dynamic_obstacle"): (N, 1, self.dyn_obs_num, 10),
            ("next", "agents", "reward"): (N, 1),
            ("next", "done"): (N, 1),
            ("next", "terminated"): (N, 1),
            ("next", "truncated"): (N, 1),
        }

        for key, expected_shape in required_keys.items():
            try:
                actual = td.get(key)
            except Exception:
                raise RuntimeError(f"[step] Missing required key: {'.'.join(key)}")

            actual_shape = actual.shape
            if actual_shape != expected_shape:
                raise RuntimeError(
                    f"[step] Shape mismatch for {'.'.join(key)}: "
                    f"expected {expected_shape}, got {actual_shape}"
                )
    # ==========================================

    def step(self, action_td: TensorDict) -> TensorDict:
        """TensorDict-native step method for navrl_rl.

        Args:
            action_td: TensorDict containing ("agents", "action") with shape [N, 4]
                Action values are in [0, 1] range (Beta distribution output)

        Returns:
            TensorDict containing full transition with "next" subtree:
                ("next", "agents", "observation", "state"): [N, 8]
                ("next", "agents", "observation", "lidar"): [N, 1, 36, 4]
                ("next", "agents", "observation", "dynamic_obstacle"): [N, 1, dyn_obs_num, 10]
                ("next", "agents", "reward"): [N, 1]
                ("next", "done"): [N, 1]
                ("next", "terminated"): [N, 1]
                ("next", "truncated"): [N, 1]
        """
        # ===== 1. 从 TensorDict 读取动作 =====
        raw_actions = action_td["agents", "action"]  # [N, 4], [0, 1]

        # ===== 2. [0, 1] -> [-1, 1] 映射 =====
        exec_actions = raw_actions * 2.0 - 1.0

        # ===== 3. 动作裁剪 =====
        self.actions = torch.clip(exec_actions, -self.env_cfg["clip_actions"], self.env_cfg["clip_actions"])

        # ===== 4. 执行控制逻辑（保持原样） =====
        self.throttle_cmd = torch.sqrt(self.actions[:, 0] * 0.5 + 0.5)
        self.roll_rate_cmd = self.actions[:, 1] * self.env_cfg["max_roll_rate"]
        self.pitch_rate_cmd = self.actions[:, 2] * self.env_cfg["max_pitch_rate"]
        self.yaw_rate_cmd = self.actions[:, 3] * self.env_cfg["max_yaw_rate"]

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

        if self.target is not None:
            self.target.set_pos(self.commands, zero_velocity=True, envs_idx=list(range(self.num_envs)))
        self.scene.step()

        # ===== Dynamic obstacle update (physics synchronized) =====
        if hasattr(self, 'dyn_obs_entities') and getattr(self, 'enable_dynamic_obstacles', False):
            self.move_dynamic_obstacle()
        # ========================================================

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
        envs_idx = self._at_target()
        self._resample_commands(envs_idx)

        # ===== 5. 检查动态障碍物碰撞 =====
        dyn_obs_collision = self._check_dyn_obs_collision()
        
        # If any drone collides with dynamic obstacles, reset obstacle positions
        if dyn_obs_collision.any():
            self._reset_dynamic_obstacles()

        # ===== 6. 计算 crash_condition（兼容奖励函数） =====
        self.crash_condition = (
            (torch.abs(self.base_euler[:, 1]) > self.env_cfg["termination_if_pitch_greater_than"])
            | (torch.abs(self.base_euler[:, 0]) > self.env_cfg["termination_if_roll_greater_than"])
            | (torch.abs(self.rel_pos[:, 0]) > self.env_cfg["termination_if_x_greater_than"])
            | (torch.abs(self.rel_pos[:, 1]) > self.env_cfg["termination_if_y_greater_than"])
            | (torch.abs(self.rel_pos[:, 2]) > self.env_cfg["termination_if_z_greater_than"])
            | (self.base_pos[:, 2] < self.env_cfg["termination_if_close_to_ground"])
            | dyn_obs_collision  # Collision with dynamic obstacles
        )

        # ===== 7. 计算 terminated（任务终止条件） =====
        self.terminated = self.crash_condition.clone()

        # ===== 7. 计算 truncated（仅超时条件） =====
        self.truncated = (self.episode_length_buf > self.max_episode_length)

        # ===== 8. done = terminated | truncated =====
        self.done = self.terminated | self.truncated

        # ===== 9. 重置终止/截断的环境 =====
        reset_idx = self.done.nonzero(as_tuple=False).flatten()
        if len(reset_idx) > 0:
            self.reset_idx(reset_idx)

        # ===== 10. 计算奖励 =====
        self.rew_buf[:] = 0.0
        for name, reward_func in self.reward_functions.items():
            rew = reward_func() * self.reward_scales[name]
            self.rew_buf += rew
            self.episode_sums[name] += rew

        self.last_actions[:] = self.actions[:]

        # ===== 11. 更新 lidar（可视化） =====
        self._update_and_visualize_lidar()

        # ===== 12. 构建 next TensorDict =====
        lidar_obs = self._get_lidar_distances()  # [N, 1, 36, 4]
        state_obs = self._build_state_obs_8()    # [N, 8]
        dyn_obs = self._build_dynamic_obstacle_obs_10()  # [N, 1, dyn_obs_num, 10]

        next_td = TensorDict({
            ("agents", "observation", "state"): state_obs,
            ("agents", "observation", "lidar"): lidar_obs,
            ("agents", "observation", "dynamic_obstacle"): dyn_obs,
            ("agents", "reward"): self.rew_buf.unsqueeze(-1),
            ("done"): self.done.unsqueeze(-1),
            ("terminated"): self.terminated.unsqueeze(-1),
            ("truncated"): self.truncated.unsqueeze(-1),
        }, batch_size=self.num_envs)

        # 包装在 "next" key 下
        transition = TensorDict({"next": next_td}, batch_size=self.num_envs)

        # ===== 13. 立即校验 key + shape =====
        self._validate_step_tensordict(transition, self.num_envs)

        return transition

    def reset_idx(self, envs_idx):
        if len(envs_idx) == 0:
            return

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

        self.last_actions[envs_idx] = 0.0
        self.episode_length_buf[envs_idx] = 0
        self.reset_buf[envs_idx] = True

        self.extras["episode"] = {}
        for key in self.episode_sums.keys():
            self.extras["episode"]["rew_" + key] = (
                torch.mean(self.episode_sums[key][envs_idx]).item() / self.env_cfg["episode_length_s"]
            )
            self.episode_sums[key][envs_idx] = 0.0

        self._randomize_obstacles(envs_idx)
        self._rebuild_lidar_mesh_if_needed(envs_idx)
        self._resample_commands(envs_idx)

    def reset(self) -> TensorDict:
        """Reset environment and return observation TensorDict for navrl_rl.

        Returns:
            TensorDict with observation keys:
                ("agents", "observation", "state"): [N, 8]
                ("agents", "observation", "lidar"): [N, 1, 36, 4]
                ("agents", "observation", "dynamic_obstacle"): [N, 1, dyn_obs_num, 10]
        """
        self.reset_buf[:] = True
        self.reset_idx(torch.arange(self.num_envs, device=self.device))

        # 构建并返回 TensorDict
        return self._build_obs_tensordict()
