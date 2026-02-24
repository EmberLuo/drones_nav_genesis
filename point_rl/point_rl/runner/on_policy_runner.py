import os
import time
from collections import deque

import torch

from ..config import RunnerConfig
from ..storage.rollout_storage import RolloutStorage


class OnPolicyRunner:
    REQUIRED_NEXT_KEYS = (
        ("next", "agents", "observation", "state"),
        ("next", "agents", "observation", "lidar"),
        ("next", "agents", "observation", "dynamic_obstacle"),
        ("next", "agents", "reward"),
        ("next", "done"),
        ("next", "terminated"),
        ("next", "truncated"),
    )

    def __init__(self, env_adapter, policy, cfg: RunnerConfig):
        self.env = env_adapter
        self.policy = policy
        self.cfg = cfg
        self.storage = RolloutStorage()
        self._iter = 0
        self._last_obs = self.env.reset()

        # Logging stats
        self._num_envs = getattr(self.env, "num_envs", 1)
        self._max_episode_length = getattr(self.env, "max_episode_length", float("inf"))
        self._rewbuffer = deque(maxlen=100)
        self._lenbuffer = deque(maxlen=100)
        self._cur_reward_sum = torch.zeros(self._num_envs, dtype=torch.float, device=self.cfg.device)
        self._cur_episode_length = torch.zeros(self._num_envs, dtype=torch.float, device=self.cfg.device)

        self._tot_timesteps = 0
        self._tot_time = 0
        self._episode_metric_buffers = {}
        self._last_collect_stats = {}
        self.strict_finite_monitor = True

        self._tb_writer = None
        try:
            from torch.utils.tensorboard import SummaryWriter

            if self.cfg.log_dir:
                self._tb_writer = SummaryWriter(log_dir=self.cfg.log_dir)
        except Exception:
            self._tb_writer = None

    @staticmethod
    def _tensor_stats(tensor):
        if tensor is None:
            return {}
        if not isinstance(tensor, torch.Tensor):
            try:
                tensor = torch.as_tensor(tensor)
            except Exception:
                return {}
        if tensor.numel() == 0:
            return {"numel": 0}
        tensor = tensor.detach().float()
        return {
            "min": float(torch.nan_to_num(tensor, nan=0.0, posinf=0.0, neginf=0.0).min().item()),
            "max": float(torch.nan_to_num(tensor, nan=0.0, posinf=0.0, neginf=0.0).max().item()),
            "mean": float(torch.nan_to_num(tensor, nan=0.0, posinf=0.0, neginf=0.0).mean().item()),
            "finite_ratio": float(torch.isfinite(tensor).float().mean().item()),
        }

    @staticmethod
    def _episode_metric_tag(key: str) -> str:
        if key.startswith("rew_"):
            return f"Episode/Reward/{key[4:]}"
        if key == "nonfinite_control":
            return "Episode/Diagnostics/nonfinite_control"
        return f"Episode/Metrics/{key}"

    def _update_collect_stats(self, action_td, next_td):
        action = action_td.get(("agents", "action"), None)
        reward = next_td.get(("agents", "reward"), None)
        done = next_td.get(("done"), None)

        stats = {
            "action": self._tensor_stats(action),
            "reward": self._tensor_stats(reward),
            "done": self._tensor_stats(done),
        }
        self._last_collect_stats = stats

    def _assert_finite_train_info(self, info):
        if not self.strict_finite_monitor:
            return
        critical_keys = ("actor_loss", "critic_loss", "entropy")
        nonfinite = []
        for key in critical_keys:
            value = info.get(key, None)
            if value is None:
                continue
            value_tensor = torch.as_tensor(value, dtype=torch.float32)
            if not torch.isfinite(value_tensor).all():
                nonfinite.append((key, float(value_tensor.flatten()[0].item())))
        if nonfinite:
            print("[OnPolicyRunner] Non-finite training metrics detected:", nonfinite)
            print("[OnPolicyRunner] Last rollout stats:", self._last_collect_stats)
            raise RuntimeError(
                "Training produced non-finite metrics. "
                "Aborting before next collect() to prevent physics-side NaN escalation."
            )

    def _process_env_step(self, tensordict):
        """Process environment step info for logging."""
        rewards = tensordict.get(("agents", "reward"), torch.tensor(0.0))
        dones = tensordict.get(("done"), torch.tensor(False))

        # Handle scalar rewards
        if not isinstance(rewards, torch.Tensor):
            rewards = torch.tensor([rewards], dtype=torch.float)
        if rewards.dim() == 0:
            rewards = rewards.unsqueeze(-1)
        rewards = rewards.view(-1)

        self._cur_reward_sum += rewards.to(self.cfg.device)
        self._cur_episode_length += 1

        # Handle episode completion
        done_mask = (dones > 0).view(-1).nonzero(as_tuple=False).flatten()
        if len(done_mask) > 0:
            for idx in done_mask.tolist():
                if idx < len(self._cur_reward_sum):
                    self._rewbuffer.append(self._cur_reward_sum[idx].item())
                    self._lenbuffer.append(self._cur_episode_length[idx].item())
                    self._cur_reward_sum[idx] = 0
                    self._cur_episode_length[idx] = 0

            # Pull per-episode reward components if env exposes them.
            raw_env_getter = getattr(self.env, "raw_env", None)
            raw_env = raw_env_getter() if callable(raw_env_getter) else None
            extras = getattr(raw_env, "extras", {}) if raw_env is not None else {}
            episode_extras = extras.get("episode", {}) if isinstance(extras, dict) else {}
            if isinstance(episode_extras, dict):
                for key, value in episode_extras.items():
                    if key not in self._episode_metric_buffers:
                        self._episode_metric_buffers[key] = deque(maxlen=100)
                    try:
                        self._episode_metric_buffers[key].append(float(value))
                    except Exception:
                        pass

    def collect(self):
        self.storage.clear()
        obs = self._last_obs
        for _ in range(self.cfg.num_steps_per_env):
            with torch.no_grad():
                td = self.policy(obs.clone())
                env_out = self.env.step(td)

            transition = td.detach().clone()
            next_td = env_out["next"].detach().clone()
            transition.set("next", next_td)
            self._update_collect_stats(td, next_td)

            # Process step for logging
            self._process_env_step(next_td)

            missing = []
            for key in self.REQUIRED_NEXT_KEYS:
                try:
                    transition.get(key)
                except Exception:
                    missing.append(".".join(key))
            if missing:
                raise RuntimeError(f"OnPolicyRunner.collect missing required keys: {', '.join(missing)}")

            self.storage.add(transition)
            obs = transition["next"].clone()
        self._last_obs = obs
        return self.storage.as_tensordict()

    def learn(self):
        start = time.time()
        batch = self.collect()
        collection_time = time.time() - start

        start = time.time()
        info = self.policy.train(batch)
        learn_time = time.time() - start
        self._assert_finite_train_info(info)

        self._iter += 1
        self._tot_timesteps += self.cfg.num_steps_per_env * self._num_envs
        self._tot_time += collection_time + learn_time

        # Log info
        self.log(info, collection_time, learn_time)

        return info

    def log(self, info, collection_time=0.0, learn_time=0.0, width=80, pad=35):
        fps = int(self.cfg.num_steps_per_env * self._num_envs / (collection_time + learn_time)) if (collection_time + learn_time) > 0 else 0

        # Build info string
        str_header = f" \033[1m Learning iteration {self._iter}/{self.cfg.max_iterations} \033[0m "

        # Build main log string
        log_parts = []
        log_parts.append(f"{'#' * width}")
        log_parts.append(f"{str_header.center(width, ' ')}")
        log_parts.append("")
        log_parts.append(f"{'Computation:':>{pad}} {fps:.0f} steps/s (collection: {collection_time:.3f}s, learning: {learn_time:.3f}s)")

        # Policy info
        actor_loss = info.get("actor_loss", 0.0)
        critic_loss = info.get("critic_loss", 0.0)
        entropy = info.get("entropy", 0.0)
        feature_grad_norm = info.get("feature_grad_norm", 0.0)
        actor_grad_norm = info.get("actor_grad_norm", 0.0)
        critic_grad_norm = info.get("critic_grad_norm", 0.0)
        skipped_update = info.get("skipped_update", 0.0)

        log_parts.append(f"{'Policy loss:':>{pad}} {actor_loss:.4f}")
        log_parts.append(f"{'Value function loss:':>{pad}} {critic_loss:.4f}")
        log_parts.append(f"{'Entropy:':>{pad}} {entropy:.4f}")
        log_parts.append(f"{'Feature grad norm:':>{pad}} {feature_grad_norm:.4f}")
        log_parts.append(f"{'Actor grad norm:':>{pad}} {actor_grad_norm:.4f}")
        log_parts.append(f"{'Critic grad norm:':>{pad}} {critic_grad_norm:.4f}")
        log_parts.append(f"{'Skipped updates:':>{pad}} {skipped_update:.4f}")

        # Episode stats
        if len(self._rewbuffer) > 0:
            mean_reward = sum(self._rewbuffer) / len(self._rewbuffer)
            mean_ep_len = sum(self._lenbuffer) / len(self._lenbuffer)
            log_parts.append(f"{'Mean reward:':>{pad}} {mean_reward:.2f}")
            log_parts.append(f"{'Mean episode length:':>{pad}} {mean_ep_len:.2f}")

            for key in sorted(self._episode_metric_buffers.keys()):
                values = self._episode_metric_buffers[key]
                if len(values) > 0:
                    log_parts.append(f"{key + ':':>{pad}} {sum(values) / len(values):.4f}")

        log_parts.append(f"{'-' * width}")
        log_parts.append(f"{'Total timesteps:':>{pad}} {self._tot_timesteps}")

        iteration_time = collection_time + learn_time
        log_parts.append(f"{'Iteration time:':>{pad}} {iteration_time:.2f}s")
        log_parts.append(f"{'Total time:':>{pad}} {self._tot_time:.2f}s")

        # ETA
        if self._iter > 0:
            eta = self._tot_time / self._iter * (self.cfg.max_iterations - self._iter)
            log_parts.append(f"{'ETA:':>{pad}} {eta:.1f}s")

        log_parts.append(f"{'#' * width}")

        print("\n".join(log_parts))

        if self._tb_writer is not None:
            step = self._iter
            self._tb_writer.add_scalar("Loss/actor", float(actor_loss), step)
            self._tb_writer.add_scalar("Loss/critic", float(critic_loss), step)
            self._tb_writer.add_scalar("Loss/entropy", float(entropy), step)
            self._tb_writer.add_scalar("Loss/skipped_update", float(skipped_update), step)
            self._tb_writer.add_scalar("Policy/feature_grad_norm", float(feature_grad_norm), step)
            self._tb_writer.add_scalar("Policy/actor_grad_norm", float(actor_grad_norm), step)
            self._tb_writer.add_scalar("Policy/critic_grad_norm", float(critic_grad_norm), step)
            self._tb_writer.add_scalar("Perf/fps", float(fps), step)
            self._tb_writer.add_scalar("Perf/collection_time_s", float(collection_time), step)
            self._tb_writer.add_scalar("Perf/learn_time_s", float(learn_time), step)
            if len(self._rewbuffer) > 0:
                self._tb_writer.add_scalar("Train/mean_reward", float(mean_reward), step)
                self._tb_writer.add_scalar("Train/mean_episode_length", float(mean_ep_len), step)
                for key, values in self._episode_metric_buffers.items():
                    if len(values) > 0:
                        tag = self._episode_metric_tag(key)
                        self._tb_writer.add_scalar(tag, float(sum(values) / len(values)), step)
            self._tb_writer.flush()

    def save(self, path: str):
        dirpath = os.path.dirname(path)
        if dirpath:
            os.makedirs(dirpath, exist_ok=True)
        ckpt = {
            "policy_state_dict": self.policy.state_dict(),
            "iteration": self._iter,
        }
        if hasattr(self.policy, "arch_version"):
            ckpt["arch_version"] = self.policy.arch_version
        # Backward-compatible optimizer checkpointing.
        if hasattr(self.policy, "feature_extractor_optim"):
            ckpt["feature_extractor_optim_state_dict"] = self.policy.feature_extractor_optim.state_dict()
        if hasattr(self.policy, "actor_optim"):
            ckpt["actor_optim_state_dict"] = self.policy.actor_optim.state_dict()
        if hasattr(self.policy, "critic_optim"):
            ckpt["critic_optim_state_dict"] = self.policy.critic_optim.state_dict()
        torch.save(
            ckpt,
            path,
        )

    def load(self, path: str):
        ckpt = torch.load(path, map_location=self.cfg.device)
        expected_arch = getattr(self.policy, "arch_version", None)
        ckpt_arch = ckpt.get("arch_version", None)
        if expected_arch is not None and ckpt_arch != expected_arch:
            raise RuntimeError(
                f"Checkpoint arch_version mismatch: expected {expected_arch}, got {ckpt_arch}. "
                "Legacy checkpoints are not supported by the current network; retraining is required."
            )
        self.policy.load_state_dict(ckpt["policy_state_dict"])
        if "feature_extractor_optim_state_dict" in ckpt and hasattr(self.policy, "feature_extractor_optim"):
            self.policy.feature_extractor_optim.load_state_dict(ckpt["feature_extractor_optim_state_dict"])
        if "actor_optim_state_dict" in ckpt and hasattr(self.policy, "actor_optim"):
            self.policy.actor_optim.load_state_dict(ckpt["actor_optim_state_dict"])
        if "critic_optim_state_dict" in ckpt and hasattr(self.policy, "critic_optim"):
            self.policy.critic_optim.load_state_dict(ckpt["critic_optim_state_dict"])
        self._iter = ckpt.get("iteration", 0)

    def close(self):
        if self._tb_writer is not None:
            self._tb_writer.close()
