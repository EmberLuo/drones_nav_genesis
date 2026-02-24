#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

echo "[point_rl] Step 1/2: build vendor extensions"
bash "${ROOT_DIR}/scripts/build_vendor_extensions.sh"

echo "[point_rl] Step 2/2: install point_rl"
python -m pip uninstall -y point-rl >/dev/null 2>&1 || true
python -m pip uninstall -y navrl-rl >/dev/null 2>&1 || true
python -m pip install -e "${ROOT_DIR}"

echo "[point_rl] Final sanity check"
POINT_RL_ROOT="${ROOT_DIR}" python - <<'PY'
import os
import sys

root_dir = os.environ["POINT_RL_ROOT"]
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from point_rl import PPO, OnPolicyRunner, PPOConfig, RunnerConfig
import tensordict._tensordict
import torchrl._torchrl

print("[point_rl] imports OK")
print(PPO.__name__, OnPolicyRunner.__name__, PPOConfig.__name__, RunnerConfig.__name__)
PY

echo "[point_rl] Installation completed successfully."
