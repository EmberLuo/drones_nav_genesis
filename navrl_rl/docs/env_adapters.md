# Environment Adapters

`navrl_rl` keeps PPO environment-agnostic. Simulator/framework details are isolated in adapters.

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
from navrl_rl.adapters import TorchRLEnvAdapter

adapter = TorchRLEnvAdapter(env)
```

Requirements:

- `env.reset()` and `env.step()` return `TensorDict`-compatible outputs.
- `env.step()` output must already satisfy the complete `next` contract above.
- `env` provides `observation_spec`, `action_spec`, `num_envs`, and `device`.

## GenericEnvAdapter

Use this for any environment with `reset()/step()` where observation/action are not TensorDict-native.

```python
from navrl_rl.adapters import GenericEnvAdapter

adapter = GenericEnvAdapter(
    env=env,
    num_envs=num_envs,
    observation_spec=observation_spec,
    action_spec=action_spec,
    device=device,
    obs_to_tensordict=obs_to_tensordict,
    action_from_tensordict=action_from_tensordict,
    step_to_tensordict=step_to_tensordict,
)
```

Required mapping functions:

- `obs_to_tensordict(obs, device) -> TensorDict`
- `action_from_tensordict(td_action) -> env_action`
- `step_to_tensordict(next_obs, reward, terminated, truncated, info, device) -> TensorDict`

`step_to_tensordict(...)` must return a transition TensorDict that satisfies the complete `next` contract.
The adapter does not merge or infer `done/terminated/truncated` semantics.

## Genesis-world integration (minimal mapping template)

For `genesis-world`, keep simulator code outside `navrl_rl` and only implement three mappings:

1. Convert genesis observation into:
   - `("next", "agents", "observation", "state")`
   - `("next", "agents", "observation", "lidar")`
   - `("next", "agents", "observation", "dynamic_obstacle")`
2. Convert policy output `("agents", "action")` into simulator action format.
3. Convert `(next_obs, reward, terminated, truncated, info)` into:
   - `("next", "agents", "reward")`
   - `("next", "done")`
   - `("next", "terminated")`
   - `("next", "truncated")`
