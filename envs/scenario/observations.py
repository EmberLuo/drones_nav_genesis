import torch
from tensordict import TensorDict


class ObsSpec:
    """Observation spec with a `.zero()` API compatible with navrl_rl."""

    def __init__(self, num_envs: int, lidar_hbeams: int, lidar_vbeams: int, dyn_obs_num: int, device: str = "cpu"):
        self.num_envs = num_envs
        self.lidar_hbeams = lidar_hbeams
        self.lidar_vbeams = lidar_vbeams
        self.dyn_obs_num = dyn_obs_num
        self.device = device

    def zero(self, device: str = None) -> TensorDict:
        target_device = device if device is not None else self.device
        return TensorDict(
            {
                ("agents", "observation", "state"): torch.zeros(
                    self.num_envs, 8, dtype=torch.float32, device=target_device
                ),
                ("agents", "observation", "lidar"): torch.zeros(
                    self.num_envs,
                    1,
                    self.lidar_hbeams,
                    self.lidar_vbeams,
                    dtype=torch.float32,
                    device=target_device,
                ),
                ("agents", "observation", "dynamic_obstacle"): torch.zeros(
                    self.num_envs,
                    1,
                    self.dyn_obs_num,
                    10,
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
    def _build_goal_frame_basis(self) -> torch.Tensor:
        rel_pos = self.rel_pos
        norm = torch.norm(rel_pos, dim=1, keepdim=True).clamp(min=1e-6)
        goal_dir = rel_pos / norm

        x_axis = goal_dir

        z_axis = torch.tensor([0.0, 0.0, 1.0], device=self.device).expand(self.num_envs, -1)
        z_axis = z_axis - (x_axis * z_axis).sum(dim=1, keepdim=True) * x_axis
        z_axis = z_axis / torch.norm(z_axis, dim=1, keepdim=True).clamp(min=1e-6)

        y_axis = torch.cross(z_axis, x_axis, dim=1)
        y_axis = y_axis / torch.norm(y_axis, dim=1, keepdim=True).clamp(min=1e-6)

        basis_rotmat = torch.stack([x_axis, y_axis, z_axis], dim=2)
        return basis_rotmat

    def _build_state_obs_8(self) -> torch.Tensor:
        basis = self._build_goal_frame_basis()

        rel_pos = self.rel_pos
        rel_pos_g = torch.bmm(rel_pos.unsqueeze(1), basis).squeeze(1)

        rel_dist_xy = torch.norm(rel_pos[:, :2], dim=1, keepdim=True) / self.state_xy_norm
        rel_dist_z = rel_pos[:, 2:3] / self.state_z_norm

        vel_g = torch.bmm(self.base_lin_vel.unsqueeze(1), basis).squeeze(1)

        state_obs = torch.cat(
            [
                rel_pos_g,
                rel_dist_xy.clamp(0, 1),
                rel_dist_z.clamp(-1, 1),
                vel_g * self.state_vel_scale,
            ],
            dim=1,
        )
        return state_obs

    def _build_dynamic_obstacle_obs_10(self) -> torch.Tensor:
        if self.dyn_obs_num == 0 or not getattr(self, "enable_dynamic_obstacles", False):
            return torch.zeros(self.num_envs, 1, 0, 10, device=self.device, dtype=torch.float32)

        obs_pos = self.dyn_obs_state[:, :3]
        obs_vel = self.dyn_obs_vel
        obs_sizes = self.dyn_obs_sizes_tensor
        obs_is_2d = self.dyn_obs_is_2d_tensor

        obs_pos = obs_pos.unsqueeze(0).expand(self.num_envs, -1, -1)
        obs_vel = obs_vel.unsqueeze(0).expand(self.num_envs, -1, -1)
        obs_sizes = obs_sizes.unsqueeze(0).expand(self.num_envs, -1, -1)
        obs_is_2d = obs_is_2d.unsqueeze(0).expand(self.num_envs, -1)

        drone_pos = self.base_pos.unsqueeze(1)
        rel_pos = obs_pos - drone_pos
        rel_pos_norm = torch.norm(rel_pos, dim=2, keepdim=True).clamp(min=1e-6)
        rel_pos_unit = rel_pos / rel_pos_norm

        rel_dist_xy = torch.norm(rel_pos[:, :, :2], dim=2, keepdim=True) / self.dyn_obs_xy_norm
        rel_dist_z = rel_pos[:, :, 2:3] / self.dyn_obs_z_norm

        drone_vel = self.base_lin_vel.unsqueeze(1)
        rel_vel = obs_vel - drone_vel

        width_or_radius = obs_sizes[:, :, 0]
        height_or_is_2d = obs_is_2d

        dyn_obs = torch.cat(
            [
                rel_pos_unit,
                rel_dist_xy.clamp(0, 1),
                rel_dist_z.clamp(-1, 1),
                rel_vel * self.dyn_obs_vel_scale,
                width_or_radius.unsqueeze(-1),
                height_or_is_2d.unsqueeze(-1),
            ],
            dim=-1,
        )

        return dyn_obs.unsqueeze(1)

    def _build_obs_tensordict(self) -> TensorDict:
        lidar_obs = self._get_lidar_distances()
        state_obs = self._build_state_obs_8()
        dyn_obs = self._build_dynamic_obstacle_obs_10()

        return TensorDict(
            {
                ("agents", "observation", "state"): state_obs,
                ("agents", "observation", "lidar"): lidar_obs,
                ("agents", "observation", "dynamic_obstacle"): dyn_obs,
            },
            batch_size=self.num_envs,
        )

    def _validate_step_tensordict(self, td: TensorDict, n_envs: int):
        required_keys = {
            ("next", "agents", "observation", "state"): (n_envs, 8),
            ("next", "agents", "observation", "lidar"): (n_envs, 1, self.lidar_hbeams, self.lidar_vbeams),
            ("next", "agents", "observation", "dynamic_obstacle"): (n_envs, 1, self.dyn_obs_num, 10),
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
