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
        num_dynamic_obstacles: int = 0,
        device: str = "cpu",
    ):
        self.num_envs = num_envs
        self.lidar_hbeams = lidar_hbeams
        self.lidar_vbeams = lidar_vbeams
        self.lidar_sector_dim = lidar_sector_dim
        self.num_dynamic_obstacles = num_dynamic_obstacles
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
                    self.num_envs, 12, dtype=torch.float32, device=target_device
                ),
                ("agents", "observation", "lidar"): lidar_zeros,
                ("agents", "observation", "dynamic_obstacle"): torch.zeros(
                    self.num_envs,
                    1,
                    self.num_dynamic_obstacles,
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
    def _build_state_obs_12(self) -> torch.Tensor:
        """12-D proprioceptive state matching the paper's observation space.

        Components (total 12):
          goal_dir_xy (2): normalised XY direction to goal
          vel_body    (3): ego-centric velocity in body frame, scaled
          roll_rad    (1): roll angle in radians
          pitch_rad   (1): pitch angle in radians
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

        # 3. Roll and pitch in radians (2D); base_euler is in degrees
        roll_rad  = self.base_euler[:, 0:1] / 180.0 * 3.14159         # [N, 1]
        pitch_rad = self.base_euler[:, 1:2] / 180.0 * 3.14159         # [N, 1]

        # 4. Normalised height (1D)
        z_norm = self.base_pos[:, 2:3] / self.state_z_norm            # [N, 1]

        # 5. Last taken action (4D, in [-1, 1])
        last_act = self.last_actions                                   # [N, 4]

        state_obs = torch.cat(
            [goal_dir_xy, vel_body_scaled, roll_rad, pitch_rad, z_norm, last_act],
            dim=1,
        )  # [N, 12]
        return state_obs

    def _build_dynobs_obs(self) -> torch.Tensor:
        if self.num_dynamic_obstacles == 0 or not getattr(self, "enable_dynamic_obstacles", False):
            return torch.zeros(self.num_envs, 1, 0, 10, device=self.device, dtype=torch.float32)

        obs_pos = self.dyn_obs_state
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
        if bool(getattr(self, "use_sector_representation", False)):
            lidar_obs = self._get_lidar_sector_features()
        else:
            lidar_obs = self._get_lidar_distances()
        state_obs = self._build_state_obs_12()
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
            ("next", "agents", "observation", "state"): (n_envs, 12),
            ("next", "agents", "observation", "lidar"): lidar_shape,
            ("next", "agents", "observation", "dynamic_obstacle"): (n_envs, 1, self.num_dynamic_obstacles, 10),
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
