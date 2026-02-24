import torch
from tensordict import TensorDict
from genesis.utils.geom import quat_to_R


class ObsSpec:
    """Observation spec with a `.zero()` API compatible with navrl_rl."""

    def __init__(
        self,
        num_envs: int,
        lidar_hbeams: int | None = None,
        lidar_vbeams: int | None = None,
        lidar_sector_dim: int | None = None,
        dyn_obs_max_count: int = 0,
        device: str = "cpu",
    ):
        self.num_envs = num_envs
        self.lidar_hbeams = lidar_hbeams
        self.lidar_vbeams = lidar_vbeams
        self.lidar_sector_dim = lidar_sector_dim
        self.dyn_obs_max_count = dyn_obs_max_count
        self.device = device

    def zero(self, device: str = None) -> TensorDict:
        target_device = device if device is not None else self.device
        if self.lidar_sector_dim is not None:
            lidar_zeros = torch.zeros(
                self.num_envs,
                self.lidar_sector_dim,
                dtype=torch.float32,
                device=target_device,
            )
        else:
            lidar_zeros = torch.zeros(
                self.num_envs,
                1,
                self.lidar_hbeams,
                self.lidar_vbeams,
                dtype=torch.float32,
                device=target_device,
            )
        return TensorDict(
            {
                ("agents", "observation", "state"): torch.zeros(
                    self.num_envs, 14, dtype=torch.float32, device=target_device
                ),
                ("agents", "observation", "lidar"): lidar_zeros,
                ("agents", "observation", "dynamic_obstacle"): torch.zeros(
                    self.num_envs,
                    self.dyn_obs_max_count,
                    9,
                    dtype=torch.float32,
                    device=target_device,
                ),
            },
            batch_size=self.num_envs,
        )


class ActionSpec:
    """Action spec with minimal indexing API needed by navrl_rl."""

    def __init__(self, num_envs: int, action_dim: int = 4):
        self.num_envs = num_envs
        self.action_dim = action_dim

    def __getitem__(self, key):
        if key == ("agents", "action") or key == ("agents", "action_normalized"):

            class _Spec:
                shape = (self.action_dim,)

            return _Spec()
        raise KeyError(key)

    @property
    def shape(self):
        return (self.num_envs, self.action_dim)


class ObservationMixin:
    def _build_goal_frame_rot_world_to_goal(self) -> torch.Tensor:
        origin = self.episode_start_pos.to(torch.float32)
        goal_world = self.commands.to(torch.float32)
        to_goal = goal_world - origin

        x_axis = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)
        x_axis[:, :2] = to_goal[:, :2]
        xy_norm = torch.norm(x_axis[:, :2], dim=1, keepdim=True)
        default_x = torch.tensor([1.0, 0.0, 0.0], device=self.device, dtype=torch.float32).view(1, 3)
        valid_x = (xy_norm > 1e-6).expand(-1, 3)
        x_axis = torch.where(valid_x, x_axis / xy_norm.clamp(min=1e-6), default_x.expand(self.num_envs, -1))

        y_axis = torch.stack(
            [-x_axis[:, 1], x_axis[:, 0], torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)],
            dim=1,
        )
        y_axis = y_axis / torch.norm(y_axis[:, :2], dim=1, keepdim=True).clamp(min=1e-6)

        z_axis = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)
        z_axis[:, 2] = 1.0

        # Rows are goal-frame basis vectors represented in world frame.
        return torch.stack([x_axis, y_axis, z_axis], dim=1)

    def _build_state_obs_14(self) -> torch.Tensor:
        """14-D proprioceptive state matching the paper's observation space.

        Components (total 14):
          goal_dir_xy (2): normalised XY direction to goal
          vel_body    (3): ego-centric velocity in body frame, scaled
          quat        (4): body attitude quaternion
          z_norm      (1): height normalised by state_z_norm
          last_act    (4): last taken action (throttle + bodyrates), in [-1,1]
        """
        # 1. Normalised XY direction to goal (2D)
        rel_pos_xy = self.rel_pos[:, :2]
        rel_xy_norm = torch.norm(rel_pos_xy, dim=1, keepdim=True).clamp(min=1e-6)
        goal_dir_xy = rel_pos_xy / rel_xy_norm                         # [N, 2]

        # 2. Ego-centric velocity in body frame (3D)
        rotmat = quat_to_R(self.base_quat)                             # [N, 3, 3]
        rotmat_t = rotmat.transpose(1, 2)                              # [N, 3, 3]
        vel_body = torch.bmm(rotmat_t, self.base_lin_vel.unsqueeze(-1)).squeeze(-1)  # [N, 3]
        vel_body_scaled = vel_body * self.state_vel_scale              # [N, 3]

        # 3. Body attitude quaternion (4D)
        quat = self.base_quat                                           # [N, 4]

        # 4. Normalised height (1D)
        z_norm = self.base_pos[:, 2:3] / self.state_z_norm            # [N, 1]

        # 5. Last taken action (4D, in [-1, 1])
        last_act = self.last_actions                                   # [N, 4]

        state_obs = torch.cat(
            [goal_dir_xy, vel_body_scaled, quat, z_norm, last_act],
            dim=1,
        )  # [N, 14]
        return state_obs

    def _build_dynobs_obs(self) -> torch.Tensor:
        n_d = int(getattr(self, "dyn_obs_max_count", 0))
        dyn_obs = torch.zeros((self.num_envs, n_d, 9), device=self.device, dtype=torch.float32)
        if n_d <= 0:
            return dyn_obs
        if self.num_dynamic_obstacles == 0 or not getattr(self, "enable_dynamic_obstacles", False):
            return dyn_obs

        k = min(n_d, int(self.num_dynamic_obstacles))
        if k <= 0:
            return dyn_obs

        obs_pos_all = self.dyn_obs_state.to(torch.float32).unsqueeze(0).expand(self.num_envs, -1, -1)
        obs_vel_all = self.dyn_obs_vel.to(torch.float32).unsqueeze(0).expand(self.num_envs, -1, -1)
        obs_size_all = self.dyn_obs_sizes_tensor.to(torch.float32).unsqueeze(0).expand(self.num_envs, -1, -1)

        distances = torch.cdist(self.base_pos.to(torch.float32), self.dyn_obs_state.to(torch.float32))
        distances = torch.nan_to_num(distances, nan=float("inf"), posinf=float("inf"), neginf=0.0)
        _, topk_idx = torch.topk(distances, k=k, dim=1, largest=False, sorted=True)

        gather_idx = topk_idx.unsqueeze(-1).expand(-1, -1, 3)
        obs_pos = torch.gather(obs_pos_all, dim=1, index=gather_idx)
        obs_vel = torch.gather(obs_vel_all, dim=1, index=gather_idx)
        obs_size = torch.gather(obs_size_all, dim=1, index=gather_idx)

        rel_pos_world = obs_pos - self.base_pos.to(torch.float32).unsqueeze(1)
        rel_vel_world = obs_vel - self.base_lin_vel.to(torch.float32).unsqueeze(1)
        rot_world_to_goal = self._build_goal_frame_rot_world_to_goal()
        rel_pos_goal = torch.einsum("nij,nkj->nki", rot_world_to_goal, rel_pos_world)
        rel_vel_goal = torch.einsum("nij,nkj->nki", rot_world_to_goal, rel_vel_world)

        dist = torch.norm(rel_pos_goal, dim=2, keepdim=True).clamp(min=1e-6)
        dir_vec = rel_pos_goal / dist
        dist_scaled = (dist / float(self.dyn_obs_xy_norm)).clamp(0.0, 1.0)
        vel_scaled = rel_vel_goal * float(self.dyn_obs_vel_scale)

        height = obs_size[:, :, 2:3]
        width = obs_size[:, :, 0:1]
        features = torch.cat([dir_vec, dist_scaled, vel_scaled, height, width], dim=-1)
        features = torch.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
        dyn_obs[:, :k, :] = features
        return dyn_obs

    def _build_obs_tensordict(self) -> TensorDict:
        if bool(getattr(self, "use_sector_representation", False)):
            lidar_obs = self._get_lidar_sector_features()
        else:
            lidar_obs = self._get_lidar_distances()
        state_obs = self._build_state_obs_14()
        dyn_obs = self._build_dynobs_obs()

        return TensorDict(
            {
                ("agents", "observation", "state"): state_obs,
                ("agents", "observation", "lidar"): lidar_obs,
                ("agents", "observation", "dynamic_obstacle"): dyn_obs,
            },
            batch_size=self.num_envs,
        )

    def _validate_step_tensordict(self, td: TensorDict, n_envs: int):
        if bool(getattr(self, "use_sector_representation", False)):
            lidar_shape = (n_envs, self.lidar_sector_dim)
        else:
            lidar_shape = (n_envs, 1, self.lidar_hbeams, self.lidar_vbeams)
        required_keys = {
            ("next", "agents", "observation", "state"): (n_envs, 14),
            ("next", "agents", "observation", "lidar"): lidar_shape,
            ("next", "agents", "observation", "dynamic_obstacle"): (n_envs, self.dyn_obs_max_count, 9),
            ("next", "agents", "reward"): (n_envs, 1),
            ("next", "done"): (n_envs, 1),
            ("next", "terminated"): (n_envs, 1),
            ("next", "truncated"): (n_envs, 1),
        }

        for key, expected_shape in required_keys.items():
            try:
                actual = td.get(key)
            except Exception as exc:
                raise RuntimeError(f"[step] Missing required key: {'.'.join(key)}") from exc

            if actual.shape != expected_shape:
                raise RuntimeError(
                    f"[step] Shape mismatch for {'.'.join(key)}: expected {expected_shape}, got {actual.shape}"
                )
