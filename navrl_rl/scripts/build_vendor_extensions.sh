#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENDOR_DIR="${ROOT_DIR}/vendor"

echo "[navrl_rl] Python: $(python -V 2>&1)"
echo "[navrl_rl] pip: $(python -m pip --version)"

if [[ ! -d "${VENDOR_DIR}/tensordict" || ! -d "${VENDOR_DIR}/rl" ]]; then
  echo "[navrl_rl] ERROR: expected vendor/tensordict and vendor/rl to exist."
  exit 1
fi

if [[ -n "${MAX_JOBS:-}" ]]; then
  export MAX_JOBS
  echo "[navrl_rl] MAX_JOBS=${MAX_JOBS}"
fi

echo "[navrl_rl] Installing tensordict with C++ extension..."
python -m pip uninstall -y tensordict >/dev/null 2>&1 || true
python -m pip install --no-deps --force-reinstall "${VENDOR_DIR}/tensordict"

echo "[navrl_rl] Installing torchrl with C++ extension..."
python -m pip uninstall -y torchrl >/dev/null 2>&1 || true
python -m pip install --no-deps --force-reinstall "${VENDOR_DIR}/rl"

echo "[navrl_rl] Verifying compiled extensions..."
python - <<'PY'
import tensordict
import torchrl
import tensordict._tensordict
import torchrl._torchrl

print("[navrl_rl] tensordict:", getattr(tensordict, "__file__", "<unknown>"))
print("[navrl_rl] torchrl:", getattr(torchrl, "__file__", "<unknown>"))
print("[navrl_rl] vendor extensions loaded OK")
PY
