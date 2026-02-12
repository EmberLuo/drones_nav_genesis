import torch


class TerminationMixin:
    def _compute_done(self, dyn_obs_collision: torch.Tensor):
        term = self.termination_cfg

        pitch_over = torch.abs(self.base_euler[:, 1]) > term["pitch_deg"]
        roll_over = torch.abs(self.base_euler[:, 0]) > term["roll_deg"]
        rel_x_over = torch.abs(self.rel_pos[:, 0]) > term["max_rel_x"]
        rel_y_over = torch.abs(self.rel_pos[:, 1]) > term["max_rel_y"]
        rel_z_over = torch.abs(self.rel_pos[:, 2]) > term["max_rel_z"]
        close_to_ground = self.base_pos[:, 2] < term["min_height"]

        self.termination_reasons = {
            "pitch_over": pitch_over,
            "roll_over": roll_over,
            "rel_x_over": rel_x_over,
            "rel_y_over": rel_y_over,
            "rel_z_over": rel_z_over,
            "close_to_ground": close_to_ground,
            "dynamic_collision": dyn_obs_collision,
        }

        self.crash_condition = (
            pitch_over
            | roll_over
            | rel_x_over
            | rel_y_over
            | rel_z_over
            | close_to_ground
            | dyn_obs_collision
        )

        self.terminated = self.crash_condition.clone()
        self.truncated = self.episode_length_buf >= self.max_episode_length
        self.done = self.terminated | self.truncated
        return self.done, self.terminated, self.truncated
