import torch
import genesis as gs
from genesis.utils.geom import quat_to_xyz, inv_quat, transform_quat_by_quat, quat_to_R, xyz_to_quat


class RewardMixin:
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
        yaw = quat_to_xyz(self.base_quat)[..., 2:3]
        zeros = torch.zeros_like(yaw)
        yaw_quat = xyz_to_quat(torch.cat([zeros, zeros, yaw], dim=-1))
        root_quat_local = transform_quat_by_quat(self.base_quat, inv_quat(yaw_quat))
        rotmat_local = quat_to_R(root_quat_local)
        norm_vec = rotmat_local[:, :, 2]
        return norm_vec[:, 2]
