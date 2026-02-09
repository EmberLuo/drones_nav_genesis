# navrl_rl

`navrl_rl` packages NavRL's PPO implementation into an environment-agnostic.

## Features

- NavRL PPO core with TensorDict/TorchRL interfaces.
- `OnPolicyRunner` for collect + learn loops.
- `TorchRLEnvAdapter` and `GenericEnvAdapter` for environment integration.
- `RolloutStorage` for on-policy trajectories.
- Vendored `tensordict` and `torchrl` support under `vendor/`.
- `isaac-training`-style strict batch contract: training data must always include full `next` subtree.

## Install

From the repository root:

```bash
cd <repo-root>

# recommended: one-click build+install (vendor tensordict -> vendor torchrl -> navrl_rl)
bash navrl_rl/scripts/install_navrl_rl.sh
```

Manual install (same recommended order):

```bash
cd <repo-root>

# 1) build and install tensordict C++ extension
pip install --no-deps --force-reinstall navrl_rl/vendor/tensordict

# 2) build and install torchrl C++ extension
pip install --no-deps --force-reinstall navrl_rl/vendor/rl

# 3) install navrl_rl itself
pip install -e navrl_rl
```

Minimal validation:

```bash
python -c "import tensordict, torchrl; import tensordict._tensordict; import torchrl._torchrl; print('OK')"
python -m navrl_rl.examples.train_minimal
```

## Minimal usage

```python
from navrl_rl import PPO, PPOConfig, OnPolicyRunner, RunnerConfig
```

See `examples/train_minimal.py` for a fully runnable example without simulator dependencies.

## Public API

- `navrl_rl.PPO`
- `navrl_rl.OnPolicyRunner`
- `navrl_rl.PPOConfig`
- `navrl_rl.RunnerConfig`
