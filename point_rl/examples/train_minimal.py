import torch
from tensordict.tensordict import TensorDict
from torchrl.data import CompositeSpec, UnboundedContinuousTensorSpec

from point_rl import OnPolicyRunner, PPO, PPOConfig, RunnerConfig
from point_rl.adapters import TorchRLEnvAdapter
from point_rl.spec import ACTION_DIM, HISTORY_DIM, HISTORY_LEN, LIDAR_DIM, STATE_DIM


class DummyEnv:
    """Minimal TensorDict-native environment for point_rl smoke testing."""

    def __init__(self, num_envs=2, device="cpu"):
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        self._state_dim = STATE_DIM
        self._lidar_dim = LIDAR_DIM
        self._history_shape = (HISTORY_LEN, HISTORY_DIM)
        self.hold_steps = 10
        self.global_step_counter = 0
        self.history_stride = 5
        self._policy_lags = torch.arange(HISTORY_LEN, 0, -1, device=device) * self.history_stride
        self._policy_frames = torch.zeros(
            num_envs, HISTORY_LEN * self.history_stride + 1, HISTORY_DIM, device=device
        )
        self.timeout_observation = None
        self.extras = {}
        self.termination_reasons = {}

        self.observation_spec = CompositeSpec(
            {
                "observation": CompositeSpec(
                    {
                        "state": UnboundedContinuousTensorSpec(
                            (self.num_envs, self._state_dim), device=device
                        ),
                        "lidar": UnboundedContinuousTensorSpec(
                            (self.num_envs, self._lidar_dim), device=device
                        ),
                        "history": UnboundedContinuousTensorSpec(
                            (self.num_envs, *self._history_shape), device=device
                        ),
                    },
                    shape=[self.num_envs],
                    device=device,
                )
            },
            shape=[self.num_envs],
            device=device,
        )
        self.action_spec = CompositeSpec(
            {
                "action": UnboundedContinuousTensorSpec(
                    (self.num_envs, ACTION_DIM), device=device
                ),
            },
            shape=[self.num_envs],
            device=device,
        )

    def _obs(self) -> TensorDict:
        return TensorDict(
            {
                ("observation", "state"): torch.zeros(self.num_envs, self._state_dim, device=self.device),
                ("observation", "lidar"): torch.zeros(self.num_envs, self._lidar_dim, device=self.device),
                ("observation", "history"): torch.zeros(
                    self.num_envs, *self._history_shape, device=self.device
                ),
            },
            batch_size=[self.num_envs],
            device=self.device,
        )

    def reset(self) -> TensorDict:
        return self._obs()

    def step(self, action_td: TensorDict) -> TensorDict:
        self.global_step_counter += self.hold_steps
        next_obs = self._obs()
        next_obs.set("reward", torch.rand(self.num_envs, 1, device=self.device))
        terminated = torch.zeros(self.num_envs, 1, dtype=torch.bool, device=self.device)
        truncated = torch.zeros(self.num_envs, 1, dtype=torch.bool, device=self.device)
        next_obs.set("terminated", terminated)
        next_obs.set("truncated", truncated)
        next_obs.set("done", terminated | truncated)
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
