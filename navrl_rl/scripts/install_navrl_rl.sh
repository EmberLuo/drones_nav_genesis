#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

echo "[navrl_rl] Step 1/2: build vendor extensions"
bash "${ROOT_DIR}/scripts/build_vendor_extensions.sh"

echo "[navrl_rl] Step 2/2: install navrl_rl"
python -m pip uninstall -y navrl-rl >/dev/null 2>&1 || true
python -m pip install -e "${ROOT_DIR}"

echo "[navrl_rl] Final sanity check"
NAVRL_RL_ROOT="${ROOT_DIR}" python - <<'PY'
import os
import sys

root_dir = os.environ["NAVRL_RL_ROOT"]
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from navrl_rl import PPO, OnPolicyRunner, PPOConfig, RunnerConfig
import tensordict._tensordict
import torchrl._torchrl

print("[navrl_rl] imports OK")
print(PPO.__name__, OnPolicyRunner.__name__, PPOConfig.__name__, RunnerConfig.__name__)
PY

echo "[navrl_rl] Installation completed successfully."
