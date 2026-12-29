import torch
from tensordict import TensorDict
from genesis.utils.geom import quat_to_R


class ObsSpec:
    """Observation spec with a `.zero()` API compatible with point_rl."""

    def __init__(
        self,
        num_envs: int,
        lidar_sector_dim: int = 3200,
        device: str = "cpu",
    ):
        self.num_envs = num_envs
        self.lidar_sector_dim = lidar_sector_dim
        self.device = device

    def zero(self, device: str = None) -> TensorDict:
        target_device = device if device is not None else self.device
        lidar_zeros = torch.zeros(
            self.num_envs,
            self.lidar_sector_dim,
            dtype=torch.float32,
            device=target_device,
        )
        return TensorDict(
            {
                ("observation", "state"): torch.zeros(
                    self.num_envs, 17, dtype=torch.float32, device=target_device
                ),
                ("observation", "lidar"): lidar_zeros,
                ("observation", "history"): torch.zeros(
                    self.num_envs, 5, self.lidar_sector_dim + 18, device=target_device
                ),
            },
            batch_size=self.num_envs,
        )


class ActionSpec:
    """Action spec with minimal indexing API needed by point_rl."""

    def __init__(self, num_envs: int, action_dim: int = 4):
        self.num_envs = num_envs
        self.action_dim = action_dim

    def __getitem__(self, key):
        if key == "action" or key == "action_normalized":

            class _Spec:
                shape = (self.action_dim,)

            return _Spec()
        raise KeyError(key)

    @property
    def shape(self):
        return (self.num_envs, self.action_dim)


class ObservationMixin:
    def _build_state_obs(self) -> torch.Tensor:
        """17-D state observation.

        Components (total 17):
          goal_dir_xy (2): normalised XY direction to goal
          vel_body    (3): ego-centric velocity in body frame, scaled
          quat        (4): body attitude quaternion
          z_norm      (1): height normalised by state_z_norm
          last_act    (4): last taken action (throttle + bodyrates), in [-1,1]
          rel_pos     (3): clipped relative position to current goal in world frame
        """
        # 1. Normalised XY direction to goal (2D)
        rel_pos_obs = self.rel_pos.to(torch.float32)
        rel_pos_xy = rel_pos_obs[:, :2]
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

        state_obs_14 = torch.cat(
            [goal_dir_xy, vel_body_scaled, quat, z_norm, last_act],
            dim=1,
        )  # [N, 14]

        rel_xy_scale = 1.0 / max(float(self.state_xy_norm), 1e-6)
        rel_pos_ext = torch.cat(
            [
                rel_pos_obs[:, 0:2] * rel_xy_scale,
                rel_pos_obs[:, 2:3] / self.state_z_norm,
            ],
            dim=1,
        )  # [N, 3]
        rel_pos_ext = torch.clamp(rel_pos_ext, -1.0, 1.0)

        return torch.cat([state_obs_14, rel_pos_ext], dim=1)  # [N, 17]

    def _policy_history(self, state, lidar):
        # Five strictly previous observations, separated by 100 ms. Keep all
        # 50 Hz ticks so offsets stay exact even between sensor updates.
        bank = self._policy_frames
        tick = self.global_step_counter // self.hold_steps
        slot = tick % bank.size(1)
        bank[:, slot, :17] = state
        bank[:, slot, 17:-1] = lidar
        bank[:, slot, -1] = 1
        indices = (slot - self._policy_lags) % bank.size(1)
        return bank.index_select(1, indices)

    def _build_obs_tensordict(self) -> TensorDict:
        lidar_obs = self._get_lidar_sector_features()
        if self.obs_cfg.get("scale_lidar", False):
            lidar_obs = lidar_obs / self.unknown_base
        state_obs = self._build_state_obs()
        history = self._policy_history(state_obs, lidar_obs)

        return TensorDict(
            {
                ("observation", "state"): state_obs,
                ("observation", "lidar"): lidar_obs,
                ("observation", "history"): history,
            },
            batch_size=self.num_envs,
        )

    def _validate_step_tensordict(self, td: TensorDict, n_envs: int):
        lidar_shape = (n_envs, self.lidar_sector_dim)
        required_keys = {
            ("next", "observation", "state"): (n_envs, 17),
            ("next", "observation", "lidar"): lidar_shape,
            ("next", "observation", "history"): (n_envs, 5, self.lidar_sector_dim + 18),
            ("next", "reward"): (n_envs, 1),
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
