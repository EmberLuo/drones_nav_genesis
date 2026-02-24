# Environment Adapters

`point_rl` keeps PPO environment-agnostic. Simulator/framework details are isolated in adapters.

## Hard data contract (`isaac-training` aligned)

`BaseEnvAdapter.step(action_td)` must return a transition `TensorDict` that always contains a complete `next` subtree.

Required keys:

- `("next", "agents", "observation", "state")`
- `("next", "agents", "observation", "lidar")`
- `("next", "agents", "observation", "dynamic_obstacle")`
- `("next", "agents", "reward")`
- `("next", "done")`
- `("next", "terminated")`
- `("next", "truncated")`

Missing keys raise `RuntimeError` immediately.

## TorchRLEnvAdapter

Use this for `torchrl`-compatible environments (including Isaac/OmniDrones transformed environments).

```python
from point_rl.adapters import TorchRLEnvAdapter

adapter = TorchRLEnvAdapter(env)
```

Requirements:

- `env.reset()` and `env.step()` return `TensorDict`-compatible outputs.
- `env.step()` output must already satisfy the complete `next` contract above.
- `env` provides `observation_spec`, `action_spec`, `num_envs`, and `device`.

## Custom adapters

If your simulator is not TensorDict-native, implement an adapter by subclassing `BaseEnvAdapter`.

Required methods/properties:

- `reset() -> TensorDict`
- `step(action_td) -> TensorDict` (must satisfy the complete `next` contract)
- `observation_spec`
- `action_spec`
- `num_envs`
- `device`
