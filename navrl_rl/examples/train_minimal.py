import torch
from navrl_rl import OnPolicyRunner, PPO, PPOConfig, RunnerConfig
from navrl_rl.adapters import GenericEnvAdapter
from tensordict.tensordict import TensorDict
from torchrl.data import CompositeSpec, UnboundedContinuousTensorSpec


class DummyEnv:
    """Dummy environment for testing navrl_rl PPO training."""

    def __init__(self, num_envs=2, device="cpu"):
        self.num_envs = num_envs
        self.device = torch.device(device)
        self._obs_dim = 8
        self._lidar_shape = (1, 36, 4)
        self._dyn_shape = (1, 5, 10)

    def reset(self):
        return {
            "state": torch.zeros(self.num_envs, self._obs_dim, device=self.device),
            "lidar": torch.zeros(self.num_envs, *self._lidar_shape, device=self.device),
            "dynamic_obstacle": torch.zeros(self.num_envs, *self._dyn_shape, device=self.device),
        }

    def step(self, action):
        _ = action
        obs = self.reset()
        reward = torch.rand(self.num_envs, 1, device=self.device)
        terminated = torch.zeros(self.num_envs, 1, dtype=torch.bool, device=self.device)
        truncated = torch.zeros(self.num_envs, 1, dtype=torch.bool, device=self.device)
        info = {}
        return obs, reward, terminated, truncated, info


def build_specs(num_envs=2, device="cpu"):
    obs_spec = CompositeSpec(
        {
            "agents": CompositeSpec(
                {
                    "observation": CompositeSpec(
                        {
                            "state": UnboundedContinuousTensorSpec((8,), device=device),
                            "lidar": UnboundedContinuousTensorSpec((1, 36, 4), device=device),
                            "dynamic_obstacle": UnboundedContinuousTensorSpec((1, 5, 10), device=device),
                        }
                    )
                }
            ).expand(num_envs)
        },
        shape=[num_envs],
        device=device,
    )
    action_spec = CompositeSpec(
        {
            "agents": CompositeSpec({"action": UnboundedContinuousTensorSpec((1, 4), device=device)})
        }
    ).expand(num_envs)
    return obs_spec, action_spec


def obs_to_tensordict(obs, device):
    num_envs = obs["state"].shape[0]
    return TensorDict(
        {
            "agents": TensorDict(
                {
                    "observation": {
                        "state": obs["state"].to(device),
                        "lidar": obs["lidar"].to(device),
                        "dynamic_obstacle": obs["dynamic_obstacle"].to(device),
                    }
                },
                [num_envs],
                device=device,
            )
        },
        [num_envs],
        device=device,
    )


def action_from_tensordict(action_td):
    return action_td["agents", "action"]


def step_to_tensordict(next_obs, reward, terminated, truncated, info, device):
    _ = info
    num_envs = reward.shape[0]
    td = TensorDict({}, [num_envs], device=device)
    td.set(("next", "agents", "observation", "state"), next_obs["state"].to(device))
    td.set(("next", "agents", "observation", "lidar"), next_obs["lidar"].to(device))
    td.set(("next", "agents", "observation", "dynamic_obstacle"), next_obs["dynamic_obstacle"].to(device))
    td.set(("next", "agents", "reward"), reward.to(device))
    td.set(("next", "terminated"), terminated.to(device))
    td.set(("next", "truncated"), truncated.to(device))
    td.set(("next", "done"), (terminated | truncated).to(device))
    return td


def main():
    device = "cpu"
    env = DummyEnv(num_envs=2, device=device)
    obs_spec, action_spec = build_specs(num_envs=2, device=device)

    adapter = GenericEnvAdapter(
        env=env,
        num_envs=2,
        observation_spec=obs_spec,
        action_spec=action_spec,
        device=device,
        obs_to_tensordict=obs_to_tensordict,
        action_from_tensordict=action_from_tensordict,
        step_to_tensordict=step_to_tensordict,
    )

    ppo_cfg = PPOConfig()
    runner_cfg = RunnerConfig(num_steps_per_env=32, max_iterations=1, device=device)
    policy = PPO(ppo_cfg, adapter.observation_spec, adapter.action_spec, device=device)
    runner = OnPolicyRunner(adapter, policy, runner_cfg)

    info = runner.learn()
    print("learn() metrics:", info)


if __name__ == "__main__":
    main()
