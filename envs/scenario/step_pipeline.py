import torch
from tensordict import TensorDict
from genesis.utils.geom import quat_to_R, quat_to_xyz, transform_quat_by_quat


class StepPipelineMixin:
    def _feedback_rates(self):
        omega = self.drone.get_ang()
        if self.action_cfg.get("body_rate_feedback", False):
            rotation = quat_to_R(self.drone.get_quat())
            omega = torch.bmm(omega[:, None, :], rotation).squeeze(1)
        return omega

    def _mark_nonfinite_control(self, nonfinite_mask: torch.Tensor):
        self._nonfinite_control_mask = nonfinite_mask.clone()
        num_nonfinite = int(nonfinite_mask.sum().item())
        if num_nonfinite > 0:
            self.nonfinite_control_count[nonfinite_mask] += 1.0
            self.nonfinite_control_total += num_nonfinite

    def _apply_action(self, action_td: TensorDict, frozen_mask: torch.Tensor | None = None):
        raw_actions = action_td["action"]
        nonfinite_mask = ~torch.isfinite(raw_actions).all(dim=1)
        raw_actions = torch.nan_to_num(raw_actions, nan=0.5, posinf=1.0, neginf=0.0)
        raw_actions = torch.clamp(raw_actions, 0.0, 1.0)
        exec_actions = raw_actions * 2.0 - 1.0
        self.actions = torch.clip(exec_actions, -self.action_cfg["clip_actions"], self.action_cfg["clip_actions"])


        self.throttle_cmd = torch.sqrt(self.actions[:, 0] * 0.5 + 0.5)
        self.roll_rate_cmd = self.actions[:, 1] * self.action_cfg["max_roll_rate"]
        self.pitch_rate_cmd = self.actions[:, 2] * self.action_cfg["max_pitch_rate"]
        self.yaw_rate_cmd = self.actions[:, 3] * self.action_cfg["max_yaw_rate"]

        ang_vel = self._feedback_rates()
        roll_pid, pitch_pid, yaw_pid = self.quad_mixer.pid_attitude_command_for_mix(
            roll_vel_r=ang_vel[:, 0],
            pitch_vel_r=ang_vel[:, 1],
            yaw_vel_r=ang_vel[:, 2],
            roll_vel_d=self.roll_rate_cmd,
            pitch_vel_d=self.pitch_rate_cmd,
            yaw_vel_d=self.yaw_rate_cmd,
            dt=self.dt,
        )
        pid_components = torch.stack([roll_pid, pitch_pid, yaw_pid], dim=1)
        nonfinite_mask |= ~torch.isfinite(pid_components).all(dim=1)

        if nonfinite_mask.any():
            self.actions[nonfinite_mask] = 0.0
            self.throttle_cmd[nonfinite_mask] = 0.0
            self.roll_rate_cmd[nonfinite_mask] = 0.0
            self.pitch_rate_cmd[nonfinite_mask] = 0.0
            self.yaw_rate_cmd[nonfinite_mask] = 0.0
            roll_pid[nonfinite_mask] = 0.0
            pitch_pid[nonfinite_mask] = 0.0
            yaw_pid[nonfinite_mask] = 0.0
            self.quad_mixer.reset(nonfinite_mask.nonzero(as_tuple=False).flatten())

        motor_outputs = self.quad_mixer.mix(
            throttle=self.throttle_cmd,
            roll_pid=roll_pid,
            pitch_pid=pitch_pid,
            yaw_pid=yaw_pid,
        )
        nonfinite_mask |= ~torch.isfinite(motor_outputs).all(dim=1)

        motor_outputs = torch.nan_to_num(motor_outputs, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
        rpm = motor_outputs * self.motor_rpm_factor
        nonfinite_mask |= ~torch.isfinite(rpm).all(dim=1)
        rpm = torch.nan_to_num(rpm, nan=0.0, posinf=0.0, neginf=0.0)
        if nonfinite_mask.any():
            rpm[nonfinite_mask] = 0.0

        if frozen_mask is not None and frozen_mask.any():
            self.actions[frozen_mask] = 0.0
            self.throttle_cmd[frozen_mask] = 0.0
            self.roll_rate_cmd[frozen_mask] = 0.0
            self.pitch_rate_cmd[frozen_mask] = 0.0
            self.yaw_rate_cmd[frozen_mask] = 0.0
            rpm[frozen_mask] = 0.0
            nonfinite_mask[frozen_mask] = False

        self._mark_nonfinite_control(nonfinite_mask)
        self.drone.set_propellers_rpm(rpm)

    def _physics_step(self):
        if self.target is not None:
            self.target.set_pos(self.commands, zero_velocity=True, envs_idx=self._all_env_ids)

        self.scene.step()

        if getattr(self, "enable_dynamic_obstacles", False) and hasattr(self, "dyn_obs_entities"):
            self.move_dynamic_obstacle()

    def _post_physics_update(self):
        self.episode_length_buf += 1
        if hasattr(self, "global_step_counter"):
            self.global_step_counter += 1

        self.last_base_pos[:] = self.base_pos
        self.base_pos[:] = self.drone.get_pos()
        self.base_quat[:] = self.drone.get_quat()
        self.base_lin_vel[:] = self.drone.get_vel()
        self.base_ang_vel[:] = self._feedback_rates()

        self.rel_pos = self.commands - self.base_pos
        self.last_rel_pos = self.commands - self.last_base_pos

        self.base_euler = quat_to_xyz(
            transform_quat_by_quat(
                torch.ones_like(self.base_quat) * self.inv_base_init_quat,
                self.base_quat,
            ),
            rpy=True,
            degrees=True,
        )

    def _compute_rewards(self, active_mask: torch.Tensor | None = None):
        self.rew_buf[:] = 0.0
        for name, reward_func in self.reward_functions.items():
            rew = reward_func() * self.reward_scales[name]
            self.rew_buf += rew
            if active_mask is None:
                self.episode_sums[name] += rew
            else:
                self.episode_sums[name][active_mask] += rew[active_mask]

        return self.rew_buf

    def _auto_reset_done_envs(
        self,
        done_mask: torch.Tensor,
        success_mask: torch.Tensor | None = None,
    ):
        reset_idx = done_mask.nonzero(as_tuple=False).flatten()
        if len(reset_idx) > 0:
            self.reset_idx(reset_idx, success_mask=success_mask)

    def _build_transition(
        self,
        rew_buf: torch.Tensor,
        done_mask: torch.Tensor,
        terminated_mask: torch.Tensor,
        truncated_mask: torch.Tensor,
    ) -> TensorDict:
        next_obs = self._build_obs_tensordict()
        next_obs.set("reward", rew_buf.unsqueeze(-1))
        next_obs.set("done", done_mask.unsqueeze(-1))
        next_obs.set("terminated", terminated_mask.unsqueeze(-1))
        next_obs.set("truncated", truncated_mask.unsqueeze(-1))

        transition = TensorDict({"next": next_obs}, batch_size=self.num_envs)
        return transition

    def _step_pipeline(self, action_td: TensorDict) -> TensorDict:
        rew_out = torch.zeros((self.num_envs,), device=self.device, dtype=self.rew_buf.dtype)
        done_out = torch.zeros((self.num_envs,), device=self.device, dtype=torch.bool)
        terminated_out = torch.zeros((self.num_envs,), device=self.device, dtype=torch.bool)
        truncated_out = torch.zeros((self.num_envs,), device=self.device, dtype=torch.bool)
        target_reached_out = torch.zeros((self.num_envs,), device=self.device, dtype=torch.bool)

        first_reasons = {}
        for _ in range(int(getattr(self, "hold_steps", 1))):
            active_mask = ~done_out
            if not active_mask.any():
                break

            self._invalidate_lidar_scan_cache()
            self._apply_action(action_td, frozen_mask=done_out)
            self._physics_step()
            self._post_physics_update()
            self._invalidate_lidar_scan_cache()

            dyn_obs_collision = self._check_dyn_obs_collision()
            static_obs_collision = (
                self._check_static_obs_collision()
                if hasattr(self, "_check_static_obs_collision")
                else torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
            )
            done, terminated, truncated = self._compute_done(
                dyn_obs_collision, static_obs_collision
            )
            nonfinite_control = getattr(self, "_nonfinite_control_mask", None)
            if nonfinite_control is not None and nonfinite_control.any():
                terminated = terminated | nonfinite_control
                done = done | nonfinite_control
                if hasattr(self, "termination_reasons") and isinstance(self.termination_reasons, dict):
                    self.termination_reasons["nonfinite_control"] = nonfinite_control

                self.crash_condition |= nonfinite_control
                self.termination_reasons['crash'] |= nonfinite_control

            # A crash or timeout on this tick takes precedence over arrival.
            target_reached = active_mask & ~done & (
                self.rel_pos.norm(dim=1) < self.episode_cfg["at_target_threshold"]
            )
            done = done | target_reached
            terminated = terminated | target_reached
            target_reached_out |= target_reached
            if hasattr(self, "termination_reasons") and isinstance(self.termination_reasons, dict):
                self.termination_reasons["target_reached"] = target_reached

            self._compute_rewards(active_mask=active_mask)
            rew_out[active_mask] += self.rew_buf[active_mask]
            self.last_actions[active_mask] = self.actions[active_mask]

            new_done = active_mask & done
            for key, flag in self.termination_reasons.items():
                first_reasons[key] = first_reasons.get(key, False) | (flag & new_done)
            done_out |= new_done
            terminated_out |= active_mask & terminated
            truncated_out |= active_mask & truncated & ~terminated

        if hasattr(self, "termination_reasons") and isinstance(self.termination_reasons, dict):
            self.termination_reasons.update(first_reasons)
            self.termination_reasons["target_reached"] = target_reached_out

        self.termination_reasons["timeout"] = truncated_out
        if done_out.any():
            self._auto_reset_done_envs(done_out, success_mask=target_reached_out)
            self._invalidate_lidar_scan_cache()

        if not self._has_lidar_scan_cache():
            self._refresh_lidar_scan(update_mesh=True)

        self._visualize_lidar_from_cache()

        return self._build_transition(rew_out, done_out, terminated_out, truncated_out)
