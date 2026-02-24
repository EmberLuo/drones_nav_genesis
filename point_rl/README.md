# point_rl

`point_rl` packages NavRL's PPO implementation into an environment-agnostic.

## Features

- NavRL PPO core with TensorDict/TorchRL interfaces.
- `OnPolicyRunner` for collect + learn loops.
- `TorchRLEnvAdapter` for environment integration.
- `RolloutStorage` for on-policy trajectories.
- Vendored `tensordict` and `torchrl` support under `vendor/`.
- `isaac-training`-style strict batch contract: training data must always include full `next` subtree.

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

See `examples/train_minimal.py` for a fully runnable example without simulator dependencies.

## Public API

- `point_rl.PPO`
- `point_rl.OnPolicyRunner`
- `point_rl.PPOConfig`
- `point_rl.RunnerConfig`
