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
        num_envs,
        env_cfg,
        obs_cfg,
        reward_cfg,
        command_cfg,
        show_viewer=False,
        device="cuda",
    ):
        self.device = torch.device(device)
        self.wp_device = str(self.device)

        self.num_envs = int(num_envs)
        self.env_cfg = env_cfg
        self.obs_cfg = obs_cfg
        self.reward_cfg = reward_cfg
        self.command_cfg = command_cfg

        self.sim_cfg = env_cfg["sim"]
        self.episode_cfg = env_cfg["episode"]
        self.action_cfg = env_cfg["action"]
        self.scene_cfg = env_cfg["scene"]
        self.termination_cfg = env_cfg["termination"]
        self.init_state_cfg = env_cfg["init_state"]
        self.obstacle_cfg = env_cfg["obstacles"]
        self.static_obs_cfg = self.obstacle_cfg["static"]
        self.dynamic_obs_cfg = self.obstacle_cfg["dynamic"]
        self.lidar_cfg = env_cfg["lidar"]

        self.goal_sample_cfg = obs_cfg.get("goal_sampling", {})
        self.obs_norm_cfg = obs_cfg.get("normalization", {})

        self.state_xy_norm = float(self.obs_norm_cfg.get("state_xy_norm", 3.0))
        self.state_z_norm = float(self.obs_norm_cfg.get("state_z_norm", 2.0))
        self.state_vel_scale = float(self.obs_norm_cfg.get("state_vel_scale", 0.1))
        self.dyn_obs_xy_norm = float(self.obs_norm_cfg.get("dyn_obs_xy_norm", 3.0))
        self.dyn_obs_z_norm = float(self.obs_norm_cfg.get("dyn_obs_z_norm", 2.0))
        self.dyn_obs_vel_scale = float(self.obs_norm_cfg.get("dyn_obs_vel_scale", 0.1))

        self.num_actions = int(self.action_cfg["num_actions"])
        self.num_commands = int(self.command_cfg["num_commands"])

        self.simulate_action_latency = bool(self.action_cfg.get("simulate_action_latency", False))
        self.dt = float(self.sim_cfg["dt"])
        self.control_hz = float(self.action_cfg.get("control_hz", 50.0))
        self.hold_steps = max(1, int(self.action_cfg.get("hold_steps", 20)))
        self.policy_dt = self.hold_steps * self.dt
        self.effective_control_hz = 1.0 / self.policy_dt
        target_policy_dt = 1.0 / self.control_hz
        if abs(self.policy_dt - target_policy_dt) > 1e-8:
            raise ValueError(
                "Inconsistent control timing: hold_steps * dt must equal 1 / control_hz. "
                f"got hold_steps={self.hold_steps}, dt={self.dt}, control_hz={self.control_hz}."
            )
        self.max_episode_length = math.ceil(float(self.episode_cfg["length_s"]) / self.dt)
        self.global_step_counter = 0

        self.obs_scales = obs_cfg.get("obs_scales", {})
        self.reward_scales = dict(reward_cfg["reward_scales"])
        self.domain_randomization_cfg = env_cfg.get("domain_randomization", {})
        self.domain_randomization_enabled = bool(self.domain_randomization_cfg.get("enabled", False))

        self.base_init_pos = torch.tensor(self.init_state_cfg["base_pos"], device=self.device, dtype=gs.tc_float)
        self.base_init_quat = torch.tensor(self.init_state_cfg["base_quat"], device=self.device, dtype=gs.tc_float)
        self.inv_base_init_quat = inv_quat(self.base_init_quat)

        self.enable_static_obstacles = bool(self.static_obs_cfg.get("enable", True))
        self.num_static_obstacles = int(self.static_obs_cfg.get("num_obstacles", 10))
        self.obstacle_clear_radius = float(self.static_obs_cfg.get("clear_radius", 1.0))
        self.obstacle_clear_margin = float(self.static_obs_cfg.get("clear_margin", 0.2))

        termination_xy = max(abs(float(self.termination_cfg["max_rel_x"])), abs(float(self.termination_cfg["max_rel_y"])))
        default_xy_bound = max(termination_xy - 0.3, self.obstacle_clear_radius + self.obstacle_clear_margin + 0.5)
        self.obstacle_x_range = self.static_obs_cfg.get("x_range", [-default_xy_bound, default_xy_bound])
        self.obstacle_y_range = self.static_obs_cfg.get("y_range", [-default_xy_bound, default_xy_bound])

        self.obstacle_size_min = np.array(self.static_obs_cfg.get("size_min", [0.2, 0.2, 0.4]), dtype=np.float32)
        self.obstacle_size_max = np.array(self.static_obs_cfg.get("size_max", [0.8, 0.8, 1.8]), dtype=np.float32)

        obstacle_xy_extent = max(
            abs(float(self.obstacle_x_range[0])),
            abs(float(self.obstacle_x_range[1])),
            abs(float(self.obstacle_y_range[0])),
            abs(float(self.obstacle_y_range[1])),
        )
        self.lidar_ground_half_extent = float(self.lidar_cfg.get("ground_half_extent", max(termination_xy, obstacle_xy_extent)))

        self.static_obs_entities = []
        self.obstacle_sizes = torch.zeros((0, 3), device=self.device, dtype=gs.tc_float)
        self._obstacle_positions_env = torch.zeros((0, self.num_envs, 3), device=self.device, dtype=gs.tc_float)

        solver_name = str(self.sim_cfg.get("constraint_solver", "newton")).lower()
        if solver_name == "newton":
            solver = gs.constraint_solver.Newton
        else:
            raise ValueError(f"Unsupported constraint solver: {solver_name}")

        viewer_cfg = self.scene_cfg.get("viewer", {})
        cam_cfg = self.scene_cfg.get("camera", {})
        requested_rendered_envs = int(self.scene_cfg.get("rendered_envs", 1))
        rendered_envs = max(1, min(self.num_envs, requested_rendered_envs))

        self.scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=self.dt, substeps=int(self.sim_cfg.get("substeps", 2))),
            viewer_options=gs.options.ViewerOptions(
                max_FPS=int(self.scene_cfg.get("max_visualize_fps", 60)),
                camera_pos=tuple(viewer_cfg.get("camera_pos", [0.0, 7.0, 3.0])),
                camera_lookat=tuple(viewer_cfg.get("camera_lookat", [0.0, 0.0, 2.0])),
                camera_fov=float(viewer_cfg.get("camera_fov", 40)),
            ),
            vis_options=gs.options.VisOptions(
                rendered_envs_idx=list(range(rendered_envs)),
                background_color=tuple(self.scene_cfg.get("background_color", [0.9, 0.9, 0.9])),
            ),
            rigid_options=gs.options.RigidOptions(
                dt=self.dt,
                constraint_solver=solver,
                enable_collision=bool(self.sim_cfg.get("enable_collision", False)),
                enable_joint_limit=bool(self.sim_cfg.get("enable_joint_limit", False)),
            ),
            show_viewer=show_viewer,
        )

        self.scene.add_entity(
            morph=gs.morphs.Plane(),
            surface=gs.surfaces.Default(
                diffuse_texture=gs.textures.ColorTexture(color=tuple(self.scene_cfg.get("plane_color", [0.7, 0.7, 0.7]))),
            ),
        )

        self._setup_shared_map_strategy()
        self._add_static_obstacles()

        if bool(self.scene_cfg.get("show_target", False)):
            self.target = self.scene.add_entity(
                morph=gs.morphs.Mesh(file="meshes/sphere.obj", scale=0.07, fixed=False, collision=False),
                surface=gs.surfaces.Rough(
                    diffuse_texture=gs.textures.ColorTexture(color=tuple(self.scene_cfg.get("target_color", [0.3, 0.3, 0.9]))),
                ),
            )
        else:
            self.target = None

        if bool(self.scene_cfg.get("show_camera", False)):
            self.cam = self.scene.add_camera(
                res=tuple(cam_cfg.get("res", [1920, 1080])),
                pos=tuple(cam_cfg.get("pos", [0.0, 10.0, 3.0])),
                lookat=tuple(cam_cfg.get("lookat", [0.0, 0.0, 1.5])),
                fov=float(cam_cfg.get("fov", 30)),
                GUI=True,
            )
        else:
            self.cam = None

        self.drone = self.scene.add_entity(
            morph=gs.morphs.Drone(file="assets/drone_ex1/drone_ex1.urdf"),
            surface=gs.surfaces.Rough(
                diffuse_texture=gs.textures.ColorTexture(color=tuple(self.scene_cfg.get("drone_color", [1.0, 0.2, 0.2]))),
            ),
        )

        self._setup_dynamic_obstacles()

        self.scene.build(n_envs=self.num_envs)
        self._all_env_ids = list(range(self.num_envs))
        self._all_env_ids_tensor = torch.arange(self.num_envs, device=self.device, dtype=gs.tc_int)
        self._reset_static_obstacles(torch.arange(self.num_envs, device=self.device, dtype=gs.tc_int))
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
        self.motor_rpm_factor = (
            math.sqrt(float(self.action_cfg["twr_max"]))
            * float(self.action_cfg.get("rpm_scale", 14468.429183500699))
            * float(self.action_cfg.get("rpm_gain", 4.71))
        )

        self.reward_functions, self.episode_sums = {}, {}
        for name in self.reward_scales:
            self.reward_scales[name] *= self.dt
            self.reward_functions[name] = getattr(self, "_reward_" + name)
            self.episode_sums[name] = torch.zeros((self.num_envs,), device=self.device, dtype=gs.tc_float)

        self.rew_buf = torch.zeros((self.num_envs,), device=self.device, dtype=gs.tc_float)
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

        self.rel_pos = torch.zeros((self.num_envs, 3), device=self.device, dtype=gs.tc_float)
        self.next_rel_pos = torch.zeros_like(self.rel_pos)
        self.last_rel_pos = torch.zeros_like(self.rel_pos)
        self.base_euler = torch.zeros((self.num_envs, 3), device=self.device, dtype=gs.tc_float)

        self.extras = {}
        self.nonfinite_control_count = torch.zeros((self.num_envs,), device=self.device, dtype=gs.tc_float)
        self.nonfinite_control_total = 0
        self._nonfinite_control_mask = torch.zeros((self.num_envs,), device=self.device, dtype=torch.bool)

        self.enable_lidar_vis = show_viewer and bool(self.lidar_cfg.get("visualize", True))
        self.lidar_vis_stride = max(1, int(self.lidar_cfg.get("vis_stride", 2)))
        self.lidar_max_points = int(self.lidar_cfg.get("max_points", 200))
        self.lidar_max_range = float(self.lidar_cfg.get("max_range", 30.0))
        self.lidar_point_radius = float(self.lidar_cfg.get("point_radius", 0.015))
        self.lidar_sensor_translation = torch.tensor(
            self.lidar_cfg.get("sensor_translation", [0.0, 0.0, 0.05]),
            device=self.device,
            dtype=gs.tc_float,
        )

        self.lidar_sensor = None
        self.lidar_wp_mesh = None
        self._lidar_vertices_cache = None
        self._lidar_faces_cache = None
        self._lidar_vertex_tensor = None
        self._lidar_points_cache = None
        self._lidar_distances_cache = None
        self._lidar_cache_valid = False

        self.lidar_hres = float(self.lidar_cfg.get("hres", 10.0))
        self.lidar_vbeams = int(self.lidar_cfg.get("vbeams", 4))
        self.lidar_hbeams = int(360 / self.lidar_hres)
        self.lidar_range = float(self.lidar_cfg.get("range", 4.0))
        self.lidar_vertical_fov_deg_min = float(self.lidar_cfg.get("vertical_fov_deg_min", -10.0))
        self.lidar_vertical_fov_deg_max = float(self.lidar_cfg.get("vertical_fov_deg_max", 20.0))

        lidar_rep_cfg = env_cfg.get("lidar_representation", {})
        self.use_sector_representation = bool(lidar_rep_cfg.get("use_sector_representation", True))
        self.sector_az_bins = int(lidar_rep_cfg.get("sector_az_bins", 80))
        self.sector_el_bins = int(lidar_rep_cfg.get("sector_el_bins", 40))
        self.lidar_sector_dim = self.sector_az_bins * self.sector_el_bins
        self.history_hz = max(1e-6, float(lidar_rep_cfg.get("history_hz", 10.0)))
        self.history_k = max(1, int(lidar_rep_cfg.get("history_k", 5)))
        self.distance_cap_m = float(lidar_rep_cfg.get("distance_cap_m", 10.0))
        self.unknown_base = float(lidar_rep_cfg.get("unknown_base", 20.0))
        self.no_hit_threshold = float(lidar_rep_cfg.get("no_hit_threshold", 999.0))
        self.history_sample_interval = max(1, int(round((1.0 / self.history_hz) / self.dt)))

        total_rays = self.lidar_hbeams * self.lidar_vbeams
        self._lidar_hist_ranges = torch.zeros(
            self.num_envs,
            self.history_k,
            total_rays,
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

        self._setup_lidar_sensor()
        self._build_ray_dirs_sensor_frame()

        self.num_dynamic_obstacles = getattr(self, "num_dynamic_obstacles", 0)

        if self.use_sector_representation:            self.observation_spec = ObsSpec(
                num_envs=self.num_envs,
                lidar_sector_dim=self.lidar_sector_dim,
                num_dynamic_obstacles=self.num_dynamic_obstacles,
                device=str(self.device),
            )
        else:
            self.observation_spec = ObsSpec(
                num_envs=self.num_envs,
                lidar_hbeams=self.lidar_hbeams,
                lidar_vbeams=self.lidar_vbeams,
                num_dynamic_obstacles=self.num_dynamic_obstacles,
                device=str(self.device),
            )
        self.action_spec = ActionSpec(num_envs=self.num_envs, action_dim=self.num_actions)

    def step(self, action_td: TensorDict) -> TensorDict:
        return self._step_pipeline(action_td)

    def reset_idx(self, envs_idx):
        if len(envs_idx) == 0:
            return

        respawn_pos = self._sample_respawn_outside_obstacle_region(envs_idx)
        self.base_pos[envs_idx] = respawn_pos
        self.last_base_pos[envs_idx] = respawn_pos
        self.base_quat[envs_idx] = self.base_init_quat.reshape(1, -1)

        self.drone.set_pos(self.base_pos[envs_idx], zero_velocity=True, envs_idx=envs_idx)
        self.drone.set_quat(self.base_quat[envs_idx], zero_velocity=True, envs_idx=envs_idx)

        self.base_lin_vel[envs_idx] = 0
        self.base_ang_vel[envs_idx] = 0
        self.drone.zero_all_dofs_velocity(envs_idx)

        self.actions[envs_idx] = 0.0
        self.last_actions[envs_idx] = 0.0
        self.episode_length_buf[envs_idx] = 0
        self.quad_mixer.reset(envs_idx)

        self.extras["episode"] = {}
        for key in self.episode_sums:
            self.extras["episode"]["rew_" + key] = (
                torch.mean(self.episode_sums[key][envs_idx]).item() / float(self.episode_cfg["length_s"])
            )
            self.episode_sums[key][envs_idx] = 0.0
        self.extras["episode"]["nonfinite_control"] = torch.mean(self.nonfinite_control_count[envs_idx]).item()
        self.nonfinite_control_count[envs_idx] = 0.0

        self._resample_commands(envs_idx)

        self.rel_pos = self.commands - self.base_pos
        self.next_rel_pos = self.next_commands - self.base_pos
        self.last_rel_pos = self.commands - self.last_base_pos

        self._invalidate_lidar_scan_cache()
        self._lidar_hist_valid[envs_idx] = False
        self._lidar_hist_head[envs_idx] = 0

    def on_iteration_end(self):
        if bool(self.static_obs_cfg.get("reset_each_iteration", True)):
            self._shared_obstacle_positions = None
            self._reset_static_obstacles(self._all_env_ids_tensor)

        if bool(self.dynamic_obs_cfg.get("reset_each_iteration", True)) and getattr(
            self, "enable_dynamic_obstacles", False
        ):
            self._reset_dynamic_obstacles()

        self._rebuild_lidar_mesh_if_needed(self._all_env_ids_tensor)
        self._invalidate_lidar_scan_cache()

    def reset(self) -> TensorDict:
        self.reset_idx(torch.arange(self.num_envs, device=self.device, dtype=gs.tc_int))
        return self._build_obs_tensordict()
