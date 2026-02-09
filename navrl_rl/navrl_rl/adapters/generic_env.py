from __future__ import annotations

from typing import Any, Callable

import torch
from tensordict.tensordict import TensorDictBase

from .base import BaseEnvAdapter


class GenericEnvAdapter(BaseEnvAdapter):
    REQUIRED_NEXT_KEYS = (
        ("next", "agents", "observation", "state"),
        ("next", "agents", "observation", "lidar"),
        ("next", "agents", "observation", "dynamic_obstacle"),
        ("next", "agents", "reward"),
        ("next", "done"),
        ("next", "terminated"),
        ("next", "truncated"),
    )

    def __init__(
        self,
        env,
        num_envs: int,
        observation_spec,
        action_spec,
        device,
        obs_to_tensordict: Callable[[Any, torch.device], TensorDictBase],
        action_from_tensordict: Callable[[TensorDictBase], Any],
        step_to_tensordict: Callable[[Any, Any, Any, Any, Any, torch.device], TensorDictBase],
    ):
        self.env = env
        self._num_envs = num_envs
        self._observation_spec = observation_spec
        self._action_spec = action_spec
        self._device = device
        self.obs_to_tensordict = obs_to_tensordict
        self.action_from_tensordict = action_from_tensordict
        self.step_to_tensordict = step_to_tensordict

    @property
    def num_envs(self) -> int:
        return self._num_envs

    @property
    def device(self):
        return self._device

    @property
    def observation_spec(self):
        return self._observation_spec

    @property
    def action_spec(self):
        return self._action_spec

    def reset(self) -> TensorDictBase:
        obs = self.env.reset()
        if isinstance(obs, tuple):
            obs = obs[0]
        return self.obs_to_tensordict(obs, self._device)

    def step(self, action_td: TensorDictBase) -> TensorDictBase:
        action = self.action_from_tensordict(action_td)
        step_out = self.env.step(action)
        if len(step_out) == 5:
            next_obs, reward, terminated, truncated, info = step_out
        elif len(step_out) == 4:
            next_obs, reward, terminated, info = step_out
            truncated = None
        else:
            raise RuntimeError("Unsupported step() return format.")

        transition = self.step_to_tensordict(next_obs, reward, terminated, truncated, info, self._device)
        missing = []
        for key in self.REQUIRED_NEXT_KEYS:
            try:
                transition.get(key)
            except Exception:
                missing.append(".".join(key))
        if missing:
            raise RuntimeError(f"GenericEnvAdapter.step missing required keys: {', '.join(missing)}")
        return transition

    def raw_env(self):
        return self.env
