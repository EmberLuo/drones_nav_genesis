import torch
from tensordict.tensordict import TensorDict
from torchrl.data import CompositeSpec, UnboundedContinuousTensorSpec

from point_rl import OnPolicyRunner, PPO, PPOConfig, RunnerConfig
from point_rl.adapters import TorchRLEnvAdapter


class DummyEnv:
    """Minimal TensorDict-native environment for point_rl smoke testing."""

    def __init__(self, num_envs=2, device="cpu"):
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        self._state_dim = 14
        self._lidar_dim = PPO.LIDAR_VECTOR_DIM
        self._dyn_shape = (8, 9)

        self.observation_spec = CompositeSpec(
            {
                "agents": CompositeSpec(
                    {
                        "observation": CompositeSpec(
                            {
                                "state": UnboundedContinuousTensorSpec((self._state_dim,), device=device),
                                "lidar": UnboundedContinuousTensorSpec((self._lidar_dim,), device=device),
                                "dynamic_obstacle": UnboundedContinuousTensorSpec(self._dyn_shape, device=device),
                            }
                        )
                    }
                ).expand(self.num_envs)
            },
            shape=[self.num_envs],
            device=device,
        )
        self.action_spec = CompositeSpec(
            {
                "agents": CompositeSpec({"action": UnboundedContinuousTensorSpec((1, 4), device=device)})
            }
        ).expand(self.num_envs)

    def _obs(self) -> TensorDict:
        return TensorDict(
            {
                ("agents", "observation", "state"): torch.zeros(self.num_envs, self._state_dim, device=self.device),
                ("agents", "observation", "lidar"): torch.zeros(self.num_envs, self._lidar_dim, device=self.device),
                ("agents", "observation", "dynamic_obstacle"): torch.zeros(
                    self.num_envs, *self._dyn_shape, device=self.device
                ),
            },
            batch_size=[self.num_envs],
            device=self.device,
        )

    def reset(self) -> TensorDict:
        return self._obs()

    def step(self, action_td: TensorDict) -> TensorDict:
        _ = action_td
        next_obs = self._obs()
        next_obs.set(("agents", "reward"), torch.rand(self.num_envs, 1, device=self.device))
        terminated = torch.zeros(self.num_envs, 1, dtype=torch.bool, device=self.device)
        truncated = torch.zeros(self.num_envs, 1, dtype=torch.bool, device=self.device)
        next_obs.set(("terminated"), terminated)
        next_obs.set(("truncated"), truncated)
        next_obs.set(("done"), terminated | truncated)
        return TensorDict({"next": next_obs}, batch_size=[self.num_envs], device=self.device)


def main():
    device = "cpu"
    env = DummyEnv(num_envs=2, device=device)
    adapter = TorchRLEnvAdapter(env)

    ppo_cfg = PPOConfig()
    runner_cfg = RunnerConfig(num_steps_per_env=32, max_iterations=1, device=device)
    policy = PPO(ppo_cfg, adapter.observation_spec, adapter.action_spec, device=device)
    runner = OnPolicyRunner(adapter, policy, runner_cfg)

    # Inference API
    with torch.no_grad():
        obs = adapter.reset()
        policy.eval()
        _ = policy.act(obs, deterministic=False)

    # Training API
    policy.train()
    batch = runner.collect()
    info = policy.update(batch)
    print("update() metrics:", info)


if __name__ == "__main__":
    main()
