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

    def _process_env_step(self, tensordict):
        """Process environment step info for logging."""
        rewards = tensordict.get(("next", "agents", "reward"), torch.tensor(0.0))
        dones = tensordict.get(("next", "done"), torch.tensor(False))
        terminated = tensordict.get(("next", "terminated"), torch.tensor(False))

        # Handle scalar rewards
        if not isinstance(rewards, torch.Tensor):
            rewards = torch.tensor([rewards], dtype=torch.float)
        if rewards.dim() == 0:
            rewards = rewards.unsqueeze(-1)

        self._cur_reward_sum += rewards.to(self.cfg.device)
        self._cur_episode_length += 1

        # Handle episode completion
        done_mask = (terminated > 0).nonzero(as_tuple=False)
        if len(done_mask) > 0:
            for idx in done_mask:
                if idx.item() < len(self._cur_reward_sum):
                    self._rewbuffer.append(self._cur_reward_sum[idx.item()].item())
                    self._lenbuffer.append(self._cur_episode_length[idx.item()].item())
                    self._cur_reward_sum[idx.item()] = 0
                    self._cur_episode_length[idx.item()] = 0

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

        log_parts.append(f"{'Policy loss:':>{pad}} {actor_loss:.4f}")
        log_parts.append(f"{'Value function loss:':>{pad}} {critic_loss:.4f}")
        log_parts.append(f"{'Entropy:':>{pad}} {entropy:.4f}")

        # Episode stats
        if len(self._rewbuffer) > 0:
            mean_reward = sum(self._rewbuffer) / len(self._rewbuffer)
            mean_ep_len = sum(self._lenbuffer) / len(self._lenbuffer)
            log_parts.append(f"{'Mean reward:':>{pad}} {mean_reward:.2f}")
            log_parts.append(f"{'Mean episode length:':>{pad}} {mean_ep_len:.2f}")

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

    def save(self, path: str):
        dirpath = os.path.dirname(path)
        if dirpath:
            os.makedirs(dirpath, exist_ok=True)
        torch.save(
            {
                "policy_state_dict": self.policy.state_dict(),
                "iteration": self._iter,
            },
            path,
        )

    def load(self, path: str):
        ckpt = torch.load(path, map_location=self.cfg.device)
        self.policy.load_state_dict(ckpt["policy_state_dict"])
        self._iter = ckpt.get("iteration", 0)
