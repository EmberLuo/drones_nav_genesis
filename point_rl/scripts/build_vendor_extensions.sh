#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENDOR_DIR="${ROOT_DIR}/vendor"

echo "[point_rl] Python: $(python -V 2>&1)"
echo "[point_rl] pip: $(python -m pip --version)"

if [[ ! -d "${VENDOR_DIR}/tensordict" || ! -d "${VENDOR_DIR}/rl" ]]; then
  echo "[point_rl] ERROR: expected vendor/tensordict and vendor/rl to exist."
  exit 1
fi

if [[ -n "${MAX_JOBS:-}" ]]; then
  export MAX_JOBS
  echo "[point_rl] MAX_JOBS=${MAX_JOBS}"
fi

echo "[point_rl] Installing tensordict with C++ extension..."
python -m pip uninstall -y tensordict >/dev/null 2>&1 || true
python -m pip install --no-build-isolation --no-deps --force-reinstall "${VENDOR_DIR}/tensordict"

echo "[point_rl] Installing torchrl with C++ extension..."
python -m pip uninstall -y torchrl >/dev/null 2>&1 || true
python -m pip install --no-build-isolation --no-deps --force-reinstall "${VENDOR_DIR}/rl"

echo "[point_rl] Verifying compiled extensions..."
python - <<'PY'
import tensordict
import torchrl
import tensordict._tensordict
import torchrl._torchrl

print("[point_rl] tensordict:", getattr(tensordict, "__file__", "<unknown>"))
print("[point_rl] torchrl:", getattr(torchrl, "__file__", "<unknown>"))
print("[point_rl] vendor extensions loaded OK")
PY
