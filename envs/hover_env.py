import math
import numpy as np
import torch
import genesis as gs
from genesis.utils.geom import inv_quat
from tensordict import TensorDict

import utils.mixer as mixer
from envs.scenario import (
    GoalRespawnMixin,
    ObstacleMixin,
    LidarMixin,
    RewardMixin,
    ObservationMixin,
    TerminationMixin,
    StepPipelineMixin,
    ObsSpec,
    ActionSpec,
)


class HoverEnv(
    GoalRespawnMixin,
    ObstacleMixin,
    LidarMixin,
    RewardMixin,
    ObservationMixin,
    TerminationMixin,
    StepPipelineMixin,
):
    def __init__(
        self,
        num_envs,  # 环境数量
        env_cfg,  # 环境配置
        obs_cfg,  # 观测配置
        reward_cfg,  # 奖励配置
        command_cfg,  # 指令配置
        show_viewer=False,  # 是否显示可视化界面
        device="cuda",  # 计算设备
    ):
        # 初始化设备和设备类型
        self.device = torch.device(device)
        self.wp_device = str(self.device)

        # 存储基本配置参数
        self.num_envs = int(num_envs)
        self.env_cfg = env_cfg
        self.obs_cfg = obs_cfg
        self.reward_cfg = reward_cfg
        self.command_cfg = command_cfg

        # 解析环境配置中的各个子配置
        self.sim_cfg = env_cfg["sim"]  # 仿真配置
        self.episode_cfg = env_cfg["episode"]  # 剧集配置
        self.action_cfg = env_cfg["action"]  # 动作配置
        self.scene_cfg = env_cfg["scene"]  # 场景配置
        self.termination_cfg = env_cfg["termination"]  # 终止条件配置
        self.init_state_cfg = env_cfg["init_state"]  # 初始状态配置
        self.random_attitude_cfg = self.init_state_cfg.get("random_attitude", {})
        self.obstacle_cfg = env_cfg["obstacles"]  # 障碍物配置
        self.static_obs_cfg = self.obstacle_cfg["static"]  # 静态障碍物配置
        self.dynamic_obs_cfg = self.obstacle_cfg["dynamic"]  # 动态障碍物配置
        self.lidar_cfg = env_cfg["lidar"]  # 激光雷达配置

        # 解析观测配置中的目标采样和归一化参数
        self.goal_sample_cfg = obs_cfg.get("goal_sampling", {})
        self.obs_norm_cfg = obs_cfg.get("normalization", {})

        # 设置状态和障碍物的归一化参数
        self.state_xy_norm = float(self.obs_norm_cfg.get("state_xy_norm", 3.0))
        self.state_z_norm = float(self.obs_norm_cfg.get("state_z_norm", 2.0))
        self.state_vel_scale = float(self.obs_norm_cfg.get("state_vel_scale", 0.1))
        # 设置动作和指令的维度
        self.num_actions = int(self.action_cfg["num_actions"])
        self.num_commands = int(self.command_cfg["num_commands"])

        # 设置控制参数
        self.dt = float(self.sim_cfg["dt"])  # 时间步长
        self.control_hz = float(self.action_cfg.get("control_hz", 50.0))  # 控制频率
        self.hold_steps = max(1, int(self.action_cfg.get("hold_steps", 20)))  # 保持步数
        self.policy_dt = self.hold_steps * self.dt  # 策略时间步长
        self.effective_control_hz = 1.0 / self.policy_dt  # 有效控制频率
        # 检查控制时序一致性
        target_policy_dt = 1.0 / self.control_hz
        if abs(self.policy_dt - target_policy_dt) > 1e-8:
            raise ValueError(
                "Inconsistent control timing: hold_steps * dt must equal 1 / control_hz. "
                f"got hold_steps={self.hold_steps}, dt={self.dt}, control_hz={self.control_hz}."
            )
        # 设置最大剧集长度
        self.max_episode_length = math.ceil(
            float(self.episode_cfg["length_s"]) / self.dt
        )
        self.global_step_counter = 0

        # 设置奖励缩放因子
        self.reward_scales = dict(reward_cfg["reward_scales"])

        # 初始化无人机的基础位置和姿态
        self.base_init_pos = torch.tensor(
            self.init_state_cfg["base_pos"], device=self.device, dtype=gs.tc_float
        )
        self.base_init_quat = torch.tensor(
            self.init_state_cfg["base_quat"], device=self.device, dtype=gs.tc_float
        )
        self.inv_base_init_quat = inv_quat(self.base_init_quat)
        self.enable_random_attitude = bool(self.random_attitude_cfg.get("enable", False))

        # 设置静态障碍物参数
        self.enable_static_obstacles = bool(self.static_obs_cfg.get("enable", True))
        self.num_static_obstacles = int(self.static_obs_cfg.get("num_obstacles", 10))
        self.obstacle_clear_radius = float(self.static_obs_cfg.get("clear_radius", 1.0))
        self.obstacle_clear_margin = float(self.static_obs_cfg.get("clear_margin", 0.2))

        # 计算终止条件和障碍物范围
        termination_xy = max(
            abs(float(self.termination_cfg["max_rel_x"])),
            abs(float(self.termination_cfg["max_rel_y"])),
        )
        default_xy_bound = max(
            termination_xy - 0.3,
            self.obstacle_clear_radius + self.obstacle_clear_margin + 0.5,
        )
        self.obstacle_x_range = self.static_obs_cfg.get(
            "x_range", [-default_xy_bound, default_xy_bound]
        )
        self.obstacle_y_range = self.static_obs_cfg.get(
            "y_range", [-default_xy_bound, default_xy_bound]
        )

        # 计算激光雷达地面范围
        obstacle_xy_extent = max(
            abs(float(self.obstacle_x_range[0])),
            abs(float(self.obstacle_x_range[1])),
            abs(float(self.obstacle_y_range[0])),
            abs(float(self.obstacle_y_range[1])),
        )
        self.lidar_ground_half_extent = float(
            self.lidar_cfg.get(
                "ground_half_extent", max(termination_xy, obstacle_xy_extent)
            )
        )

        # 初始化静态障碍物实体和位置
        self.static_obs_entities = []
        self.obstacle_sizes = torch.zeros((0, 3), device=self.device, dtype=gs.tc_float)
        self._obstacle_positions_env = torch.zeros(
            (0, self.num_envs, 3), device=self.device, dtype=gs.tc_float
        )

        # 设置约束求解器
        solver_name = str(self.sim_cfg.get("constraint_solver", "newton")).lower()
        if solver_name == "newton":
            solver = gs.constraint_solver.Newton
        else:
            raise ValueError(f"Unsupported constraint solver: {solver_name}")

        # 配置可视化参数
        viewer_cfg = self.scene_cfg.get("viewer", {})
        cam_cfg = self.scene_cfg.get("camera", {})
        requested_rendered_envs = int(self.scene_cfg.get("rendered_envs", 1))
        rendered_envs = max(1, min(self.num_envs, requested_rendered_envs))

        # 创建场景
        self.scene = gs.Scene(
            sim_options=gs.options.SimOptions(
                dt=self.dt, substeps=int(self.sim_cfg.get("substeps", 2))
            ),
            viewer_options=gs.options.ViewerOptions(
                refresh_rate=int(self.scene_cfg.get("max_visualize_fps", 60)),
                camera_pos=tuple(viewer_cfg.get("camera_pos", [0.0, 7.0, 3.0])),
                camera_lookat=tuple(viewer_cfg.get("camera_lookat", [0.0, 0.0, 2.0])),
                camera_fov=float(viewer_cfg.get("camera_fov", 40)),
            ),
            vis_options=gs.options.VisOptions(
                rendered_envs_idx=list(range(rendered_envs)),
                background_color=tuple(
                    self.scene_cfg.get("background_color", [0.9, 0.9, 0.9])
                ),
            ),
            rigid_options=gs.options.RigidOptions(
                constraint_solver=solver,
                enable_collision=bool(self.sim_cfg.get("enable_collision", False)),
                enable_joint_limit=bool(self.sim_cfg.get("enable_joint_limit", False)),
            ),
            show_viewer=show_viewer,
        )

        # 添加地面平面
        self.scene.add_entity(
            morph=gs.morphs.Plane(),
            surface=gs.surfaces.Default(
                diffuse_texture=gs.textures.ColorTexture(
                    color=tuple(self.scene_cfg.get("plane_color", [0.7, 0.7, 0.7]))
                ),
            ),
        )

        # 设置共享地图策略并添加静态障碍物
        self._setup_shared_map_strategy()
        self._add_static_obstacles()

        # 可选地添加目标点可视化
        if bool(self.scene_cfg.get("show_target", False)):
            self.target = self.scene.add_entity(
                morph=gs.morphs.Mesh(
                    file="meshes/sphere.obj", scale=0.07, fixed=False, collision=False
                ),
                surface=gs.surfaces.Rough(
                    diffuse_texture=gs.textures.ColorTexture(
                        color=tuple(self.scene_cfg.get("target_color", [0.3, 0.3, 0.9]))
                    ),
                ),
            )
        else:
            self.target = None

        # 可选地添加相机
        if bool(self.scene_cfg.get("show_camera", False)):
            self.cam = self.scene.add_camera(
                res=tuple(cam_cfg.get("res", [1920, 1080])),
                pos=tuple(cam_cfg.get("pos", [0.0, 10.0, 3.0])),
                lookat=tuple(cam_cfg.get("lookat", [0.0, 0.0, 1.5])),
                fov=float(cam_cfg.get("fov", 30)),
                GUI=show_viewer,
            )
        else:
            self.cam = None

        # 添加无人机实体
        self.drone = self.scene.add_entity(
            morph=gs.morphs.Drone(file="assets/drone_ex1/drone_ex1.urdf"),
            surface=gs.surfaces.Rough(
                diffuse_texture=gs.textures.ColorTexture(
                    color=tuple(self.scene_cfg.get("drone_color", [1.0, 0.2, 0.2]))
                ),
            ),
        )

        # 设置动态障碍物
        self._setup_dynamic_obstacles()

        # 构建场景
        self.scene.build(n_envs=self.num_envs)
        self._all_env_ids = list(range(self.num_envs))
        self._all_env_ids_tensor = torch.arange(
            self.num_envs, device=self.device, dtype=gs.tc_int
        )
        self._reset_static_obstacles(
            torch.arange(self.num_envs, device=self.device, dtype=gs.tc_int)
        )
        # 设置PID控制器
        pid_cfg = self.action_cfg["pid"]
        self.quad_mixer = mixer.QuadXMixer(
            roll_p=pid_cfg["roll"]["p"],
            roll_i=pid_cfg["roll"]["i"],
            roll_d=pid_cfg["roll"]["d"],
            pitch_p=pid_cfg["pitch"]["p"],
            pitch_i=pid_cfg["pitch"]["i"],
            pitch_d=pid_cfg["pitch"]["d"],
            yaw_p=pid_cfg["yaw"]["p"],
            yaw_i=pid_cfg["yaw"]["i"],
            yaw_d=pid_cfg["yaw"]["d"],
            num_envs=self.num_envs,
            device=self.device,
        )
        # 设置电机RPM因子
        if self.action_cfg.get("calibrate_hover", False):
            hover_rpm = torch.sqrt(self.drone.get_mass().reshape(-1, 1) * 9.81 / (self.drone.n_propellers * self.drone.KF))
        else:
            # Preserve the actuation model saved with older checkpoints.
            hover_rpm = float(self.action_cfg.get("rpm_scale", 14468.429183500699)) * float(
                self.action_cfg.get("rpm_gain", 4.71))
        self.motor_rpm_factor = math.sqrt(float(self.action_cfg["twr_max"])) * hover_rpm

        # 初始化奖励函数和剧集总和（过滤掉零权重奖励项）
        reward_scale_eps = 1e-12
        raw_reward_scales = dict(self.reward_scales)
        self.reward_scales, self.reward_functions, self.episode_sums = {}, {}, {}
        for name, scale in raw_reward_scales.items():
            scaled = float(scale) if name in reward_cfg.get("discrete_terms", []) else float(scale) * self.dt
            if abs(scaled) <= reward_scale_eps:
                continue
            self.reward_scales[name] = scaled
            self.reward_functions[name] = getattr(self, "_reward_" + name)
            self.episode_sums[name] = torch.zeros(
                (self.num_envs,), device=self.device, dtype=gs.tc_float
            )

        # 初始化各种缓冲区
        self.rew_buf = torch.zeros(
            (self.num_envs,), device=self.device, dtype=gs.tc_float
        )
        self.episode_length_buf = torch.zeros(
            (self.num_envs,), device=self.device, dtype=gs.tc_int
        )
        self.commands = torch.zeros(
            (self.num_envs, self.num_commands), device=self.device, dtype=gs.tc_float
        )

        # 初始化动作相关变量
        self.actions = torch.zeros(
            (self.num_envs, self.num_actions), device=self.device, dtype=gs.tc_float
        )
        self.last_actions = torch.zeros_like(self.actions)

        # 初始化无人机状态变量
        self.base_pos = torch.zeros(
            (self.num_envs, 3), device=self.device, dtype=gs.tc_float
        )
        self.base_quat = torch.zeros(
            (self.num_envs, 4), device=self.device, dtype=gs.tc_float
        )
        self.base_lin_vel = torch.zeros(
            (self.num_envs, 3), device=self.device, dtype=gs.tc_float
        )
        self.base_ang_vel = torch.zeros(
            (self.num_envs, 3), device=self.device, dtype=gs.tc_float
        )
        self.last_base_pos = torch.zeros_like(self.base_pos)
        self.episode_start_pos = (
            self.base_init_pos.view(1, 3).repeat(self.num_envs, 1).clone()
        )

        # 初始化相对位置变量
        self.rel_pos = torch.zeros(
            (self.num_envs, 3), device=self.device, dtype=gs.tc_float
        )
        self.last_rel_pos = torch.zeros_like(self.rel_pos)
        self.base_euler = torch.zeros(
            (self.num_envs, 3), device=self.device, dtype=gs.tc_float
        )

        # 初始化其他变量
        self.extras = {}
        self.nonfinite_control_count = torch.zeros(
            (self.num_envs,), device=self.device, dtype=gs.tc_float
        )
        self.nonfinite_control_total = 0
        self._nonfinite_control_mask = torch.zeros(
            (self.num_envs,), device=self.device, dtype=torch.bool
        )

        # 配置激光雷达可视化参数
        self.enable_lidar_vis = show_viewer and bool(
            self.lidar_cfg.get("visualize", True)
        )
        self.lidar_vis_stride = max(1, int(self.lidar_cfg.get("vis_stride", 2)))
        self.lidar_max_points = int(self.lidar_cfg.get("max_points", 200))
        self.lidar_sensor_max_range_m = float(self.lidar_cfg.get("max_range", 30.0))
        self.lidar_point_radius = float(self.lidar_cfg.get("point_radius", 0.015))
        self.lidar_sensor_translation = torch.tensor(
            self.lidar_cfg.get("sensor_translation", [0.0, 0.0, 0.05]),
            device=self.device,
            dtype=gs.tc_float,
        )

        # 初始化激光雷达状态
        self._init_lidar_state()

        # 配置激光雷达参数
        self.lidar_task_range_m = float(self.lidar_cfg.get("range", 4.0))
        self.lidar_update_frequency_hz = float(
            self.lidar_cfg.get("update_frequency_hz", 10.0)
        )
        self.lidar_vertical_fov_deg_min = float(
            self.lidar_cfg.get("vertical_fov_deg_min", -10.0)
        )
        self.lidar_vertical_fov_deg_max = float(
            self.lidar_cfg.get("vertical_fov_deg_max", 20.0)
        )

        # 配置激光雷达表示参数
        lidar_rep_cfg = env_cfg.get("lidar_representation", {})
        self.sector_az_bins = int(lidar_rep_cfg.get("sector_az_bins", 80))
        self.sector_el_bins = int(lidar_rep_cfg.get("sector_el_bins", 40))
        self.lidar_sector_dim = self.sector_az_bins * self.sector_el_bins
        self.history_hz = max(1e-6, float(lidar_rep_cfg.get("history_hz", 10.0)))
        self.history_k = max(1, int(lidar_rep_cfg.get("history_k", 5)))
        self.distance_cap_m = float(lidar_rep_cfg.get("distance_cap_m", 10.0))
        self.unknown_base = float(lidar_rep_cfg.get("unknown_base", 20.0))
        self.no_hit_threshold = float(lidar_rep_cfg.get("no_hit_threshold", 999.0))
        self.lidar_env_chunk_size = max(1, int(lidar_rep_cfg.get("env_chunk_size", 256)))
        self.history_sample_interval = max(
            1, int(round((1.0 / self.history_hz) / self.dt))
        )
        self.lidar_num_rays = 0
        # 初始化激光雷达历史变量
        self._lidar_hist_ranges = None
        self._lidar_hist_sensor_pos = None
        self._lidar_hist_sensor_quat = None
        self._lidar_hist_valid = None
        self._lidar_hist_head = None
        self._lidar_hist_ray_dirs = None
        self._lidar_hist_ray_valid = None
        self._lidar_hist_ray_ref = None

        # 设置激光雷达传感器
        self._setup_lidar_sensor()
        self._initialize_lidar_runtime_buffers()

        # 获取动态障碍物数量
        self.num_dynamic_obstacles = getattr(self, "num_dynamic_obstacles", 0)

        # 设置观测和动作规格
        if (self.sector_az_bins, self.sector_el_bins) != (80, 40):
            raise ValueError('CNN requires 80 azimuth by 40 elevation bins')
        stride = round(.1 / self.policy_dt)
        if stride < 1 or abs(stride * self.policy_dt - .1) > 1e-6:
            raise ValueError('Policy timing must support 100 ms history spacing')
        self._policy_lags = torch.arange(5, 0, -1, device=self.device) * stride
        self._policy_frames = torch.zeros(self.num_envs, 5*stride+1, 3218, device=self.device)
        self.observation_spec = ObsSpec(
            num_envs=self.num_envs,
            lidar_sector_dim=self.lidar_sector_dim,
            device=str(self.device),
        )
        self.action_spec = ActionSpec(
            num_envs=self.num_envs, action_dim=self.num_actions
        )

    def step(self, action_td: TensorDict) -> TensorDict:
        return self._step_pipeline(action_td)

    def _sample_initial_quat(self, n: int) -> torch.Tensor:
        if n <= 0:
            return torch.zeros((0, 4), device=self.device, dtype=gs.tc_float)

        if not self.enable_random_attitude:
            return self.base_init_quat.view(1, 4).repeat(n, 1)

        def _range_deg(name: str, default):
            rng = self.random_attitude_cfg.get(name, default)
            if not isinstance(rng, (list, tuple)) or len(rng) != 2:
                raise ValueError(
                    f"init_state.random_attitude.{name} must be [min,max], got {rng!r}"
                )
            lo, hi = float(rng[0]), float(rng[1])
            if lo > hi:
                raise ValueError(
                    f"init_state.random_attitude.{name} requires min<=max, got {rng!r}"
                )
            return lo, hi

        roll_lo, roll_hi = _range_deg("roll_deg_range", [-20.0, 20.0])
        pitch_lo, pitch_hi = _range_deg("pitch_deg_range", [-20.0, 20.0])
        yaw_lo, yaw_hi = _range_deg("yaw_deg_range", [-180.0, 180.0])

        roll = torch.empty((n,), device=self.device, dtype=gs.tc_float).uniform_(roll_lo, roll_hi)
        pitch = torch.empty((n,), device=self.device, dtype=gs.tc_float).uniform_(pitch_lo, pitch_hi)
        yaw = torch.empty((n,), device=self.device, dtype=gs.tc_float).uniform_(yaw_lo, yaw_hi)

        half = 0.5 * (torch.pi / 180.0)
        roll = roll * half
        pitch = pitch * half
        yaw = yaw * half

        cr = torch.cos(roll)
        sr = torch.sin(roll)
        cp = torch.cos(pitch)
        sp = torch.sin(pitch)
        cy = torch.cos(yaw)
        sy = torch.sin(yaw)

        # Quaternion order: [w, x, y, z].
        quat = torch.stack(
            [
                cr * cp * cy + sr * sp * sy,
                sr * cp * cy - cr * sp * sy,
                cr * sp * cy + sr * cp * sy,
                cr * cp * sy - sr * sp * cy,
            ],
            dim=1,
        )
        quat = quat / quat.norm(dim=1, keepdim=True).clamp(min=1e-8)
        return quat.to(dtype=gs.tc_float)

    def reset_idx(self, envs_idx, success_mask: torch.Tensor | None = None):
        # 如果传入的环境索引列表为空，则直接返回
        if len(envs_idx) == 0:
            return

        if success_mask is not None:
            self._record_episode_success(success_mask[envs_idx])

        # 采样在障碍物区域外的重生位置
        respawn_pos = self._sample_respawn_outside_obstacle_region(envs_idx)
        # 更新多个位置相关状态：当前位置、上一个位置和回合开始位置
        self.base_pos[envs_idx] = respawn_pos
        self.last_base_pos[envs_idx] = respawn_pos
        self.episode_start_pos[envs_idx] = respawn_pos
        # 更新四元数状态：默认初始姿态；可选随机初始姿态
        reset_quat = self._sample_initial_quat(len(envs_idx))
        self.base_quat[envs_idx] = reset_quat

        # 设置无人机位置和姿态，并将速度置零
        self.drone.set_pos(
            self.base_pos[envs_idx], zero_velocity=True, envs_idx=envs_idx
        )
        self.drone.set_quat(
            self.base_quat[envs_idx], zero_velocity=True, envs_idx=envs_idx
        )

        # 重置线速度和角速度为零
        self.base_lin_vel[envs_idx] = 0
        self.base_ang_vel[envs_idx] = 0
        # 将所有自由度的速度置零
        self.drone.zero_all_dofs_velocity(envs_idx)

        # 重置动作相关状态
        self.actions[envs_idx] = 0.0
        self.last_actions[envs_idx] = 0.0
        self.episode_length_buf[envs_idx] = 0
        self._policy_frames[envs_idx] = 0
        # 重置四轴混频器
        self.quad_mixer.reset(envs_idx)

        # 处理回合奖励统计
        self.extras["episode"] = {}
        if success_mask is not None:
            for name in ('target_reached','static_collision','crash','world_boundary_violation','timeout'):
                self.extras['episode'][name + '_rate'] = self.termination_reasons[name][envs_idx].float().mean().item()
        for key in self.episode_sums:
            # 计算并存储平均奖励，单位为每秒奖励值
            self.extras["episode"]["rew_" + key] = torch.mean(
                self.episode_sums[key][envs_idx]
            ).item() / float(self.episode_cfg["length_s"])
            # 将回合奖励总和重置为零
            self.episode_sums[key][envs_idx] = 0.0
        # 处理非有限控制计数
        self.extras["episode"]["nonfinite_control"] = torch.mean(
            self.nonfinite_control_count[envs_idx]
        ).item()
        self.nonfinite_control_count[envs_idx] = 0.0
        if hasattr(self, "_get_curriculum_success_rate"):
            self.extras["episode"]["curriculum_stage"] = float(
                int(getattr(self, "static_curriculum_stage_idx", 0)) + 1
            )
            self.extras["episode"]["curriculum_active_obstacles"] = float(
                int(getattr(self, "current_static_obstacle_count", 0))
            )
            self.extras["episode"]["curriculum_success_rate"] = float(
                self._get_curriculum_success_rate()
            )
            if hasattr(self, "_get_curriculum_phase"):
                phase_name = str(self._get_curriculum_phase())
                phase_to_id = {
                    "goal_distance": 0.0,
                    "density": 1.0,
                    "disabled": -1.0,
                }
                self.extras["episode"]["curriculum_phase"] = float(
                    phase_to_id.get(phase_name, -2.0)
                )
            if hasattr(self, "_get_curriculum_goal_distance_m"):
                self.extras["episode"]["curriculum_goal_distance_m"] = float(
                    self._get_curriculum_goal_distance_m()
                )
            if hasattr(self, "_get_curriculum_goal_x_range"):
                x_lo, x_hi = self._get_curriculum_goal_x_range()
                self.extras["episode"]["curriculum_goal_x_range"] = float(x_hi - x_lo)
                self.extras["episode"]["curriculum_goal_x_range_min"] = float(x_lo)
                self.extras["episode"]["curriculum_goal_x_range_max"] = float(x_hi)

        self._reset_command_targets(envs_idx)

        # 更新相对位置状态
        self.rel_pos = self.commands - self.base_pos
        self.last_rel_pos = self.commands - self.last_base_pos

        # 重置激光雷达扫描缓存
        self._invalidate_lidar_scan_cache()
        # 重置激光雷达历史有效标志和头部索引
        self._lidar_hist_valid[envs_idx] = False
        self._lidar_hist_head[envs_idx] = 0

    def on_iteration_end(self, iteration):
        period = self.static_obs_cfg['map_iterations']
        if not self._maybe_promote_curriculum_stage() and not (period and iteration % period == 0):
            return False
        self.refresh_map()
        return True

    def curriculum_state(self):
        return dict(distances=self.goal_distance_stages_m, counts=self.static_curriculum_stages,
                    distance=self.goal_distance_stage_idx, density=self.static_curriculum_stage_idx,
                    history=list(self._curriculum_success_history))

    def restore_curriculum(self, state):
        d, n = state['distance'], state['density']
        if (state['distances'] != self.goal_distance_stages_m or state['counts'] != self.static_curriculum_stages
                or not 0 <= d < len(self.goal_distance_stages_m) or not 0 <= n < len(self.static_curriculum_stages)
                or (n and d != len(self.goal_distance_stages_m)-1)):
            raise ValueError('Incompatible navigation curriculum')
        self.goal_distance_stage_idx, self.static_curriculum_stage_idx = d, n
        self.current_goal_distance_m = self.goal_distance_stages_m[d]
        self.current_static_obstacle_count = self.static_curriculum_stages[n]
        self._curriculum_success_history.clear()
        self._curriculum_success_history.extend(state['history'])
        self.refresh_map()

    def refresh_map(self):
        self._reset_static_obstacles(self._all_env_ids_tensor)
        self._rebuild_lidar_mesh_if_needed(self._all_env_ids_tensor)
        self._invalidate_lidar_scan_cache()

    def reset(self) -> TensorDict:
        self.reset_idx(torch.arange(self.num_envs, device=self.device, dtype=gs.tc_int))
        return self._build_obs_tensordict()
