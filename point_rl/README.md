# point_rl

`point_rl` packages NavRL's PPO implementation into an environment-agnostic.

## Features

- NavRL PPO core with TensorDict/TorchRL interfaces.
- `OnPolicyRunner` for collect + learn loops.
- `TorchRLEnvAdapter` for environment integration.
- `RolloutStorage` for on-policy trajectories.
- Vendored `tensordict` and `torchrl` support under `vendor/`.
- `isaac-training`-style strict batch contract: training data must always include full `next` subtree.
- Explicit policy API:
  - `forward(td)` for one-pass inference on a TensorDict.
  - `act(obs_td, deterministic=False)` for rollout/eval action generation.
  - `update(batch_td)` for PPO parameter updates.

## Install

From the repository root:

```bash
cd <repo-root>

# recommended: one-click build+install (vendor tensordict -> vendor torchrl -> point_rl)
bash point_rl/scripts/install_point_rl.sh
```

Manual install (same recommended order):

```bash
cd <repo-root>

# 1) build and install tensordict C++ extension
pip install --no-deps --force-reinstall point_rl/vendor/tensordict

# 2) build and install torchrl C++ extension
pip install --no-deps --force-reinstall point_rl/vendor/rl

# 3) install point_rl itself
pip install -e point_rl
```

Minimal validation:

```bash
python -c "import tensordict, torchrl; import tensordict._tensordict; import torchrl._torchrl; print('OK')"
python -m point_rl.examples.train_minimal
```

## Minimal usage

```python
from point_rl import PPO, PPOConfig, OnPolicyRunner, RunnerConfig
```

See `examples/train_minimal.py` for a runnable `act()` + `update()` loop without simulator dependencies.

### PPOConfig highlights

- `action_distribution`: `"beta"` (default) or `"gaussian"` (bounded to `[0,1]`).
- `obs_normalization`: online observation normalization (default `True`).
- `clip_param`, `learning_rate`, `value_loss_coef`, `entropy_coef`
- `num_learning_epochs`, `num_mini_batches`
- `use_clipped_value_loss`, `normalize_advantage_per_mini_batch`

## Public API

- `point_rl.PPO`
- `point_rl.OnPolicyRunner`
- `point_rl.PPOConfig`
- `point_rl.RunnerConfig`
