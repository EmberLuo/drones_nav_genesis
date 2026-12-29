#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_NAME="drones_nav_genesis"
PYTHON_VERSION="3.11"
RECREATE=false
SKIP_CHECK=false
CURRENT_STAGE="startup"

usage() {
  cat <<'EOF'
Usage: bash scripts/start_env.sh [options]

Options:
  -n, --env-name <name>   Conda environment name (default: drones_nav_genesis)
  -p, --python <version>  Python version for conda env (default: 3.11)
      --recreate          Remove existing env with same name and recreate
      --skip-check        Skip post-install smoke checks
  -h, --help              Show this help message
EOF
}

log_stage() {
  CURRENT_STAGE="$1"
  printf "\n========== [%s] ==========\n" "${CURRENT_STAGE}"
}

die() {
  echo "[start_env] ERROR: $1" >&2
  exit "${2:-1}"
}

on_error() {
  local rc=$?
  echo "[start_env] Failed at stage: ${CURRENT_STAGE}" >&2
  if [[ "${CURRENT_STAGE}" == "install dependencies" || "${CURRENT_STAGE}" == "install point_rl" ]]; then
    echo "[start_env] Hint: extension build failures often require gcc/g++ and matching CUDA toolkit/runtime." >&2
  fi
  exit "${rc}"
}

trap on_error ERR

while [[ $# -gt 0 ]]; do
  case "$1" in
    -n|--env-name)
      [[ $# -ge 2 ]] || die "Missing value for $1."
      ENV_NAME="$2"
      shift 2
      ;;
    -p|--python)
      [[ $# -ge 2 ]] || die "Missing value for $1."
      PYTHON_VERSION="$2"
      shift 2
      ;;
    --recreate)
      RECREATE=true
      shift
      ;;
    --skip-check)
      SKIP_CHECK=true
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      die "Unknown argument: $1. Use --help to see options."
      ;;
  esac
done

if ! command -v conda >/dev/null 2>&1; then
  die "conda is not available in PATH. Install conda and run 'conda init bash' first."
fi

if [[ ! -d "${ROOT_DIR}/LidarSensor" ]]; then
  die "Missing required path: ${ROOT_DIR}/LidarSensor"
fi
if [[ ! -f "${ROOT_DIR}/point_rl/scripts/install_point_rl.sh" ]]; then
  die "Missing required script: ${ROOT_DIR}/point_rl/scripts/install_point_rl.sh"
fi

cd "${ROOT_DIR}"

log_stage "initialize conda"
eval "$(conda shell.bash hook)"

ENV_EXISTS=false
if conda env list | awk 'NR > 2 && $1 !~ /^#/ {print $1}' | grep -Fxq "${ENV_NAME}"; then
  ENV_EXISTS=true
fi

if [[ "${ENV_EXISTS}" == "true" && "${RECREATE}" != "true" ]]; then
  die "Conda env '${ENV_NAME}' already exists. Use --recreate to remove and recreate it."
fi

if [[ "${ENV_EXISTS}" == "true" && "${RECREATE}" == "true" ]]; then
  log_stage "remove existing env"
  conda env remove -y -n "${ENV_NAME}"
fi

log_stage "create conda env"
conda create -y -n "${ENV_NAME}" "python=${PYTHON_VERSION}"

log_stage "activate conda env"
conda activate "${ENV_NAME}"
python -V
python -m pip --version

log_stage "install dependencies"
python -m pip install --upgrade pip setuptools wheel ninja
python -m pip install genesis-world==1.4.5
python -m pip install "warp-lang[extras]" taichi yourdfpy pyyaml
python -m pip install -e "${ROOT_DIR}/LidarSensor"

log_stage "install point_rl"
bash "${ROOT_DIR}/point_rl/scripts/install_point_rl.sh"

if [[ "${SKIP_CHECK}" != "true" ]]; then
  log_stage "smoke check"
  python - <<'PY'
import importlib

modules = [
    "torch",
    "genesis",
    "warp",
    "yaml",
    "LidarSensor",
    "tensordict",
    "torchrl",
    "tensordict._tensordict",
    "torchrl._torchrl",
]

for module_name in modules:
    importlib.import_module(module_name)
    print(f"[smoke] import OK: {module_name}")

import torch
print(f"[smoke] torch version: {torch.__version__}")
print(f"[smoke] cuda available: {torch.cuda.is_available()}")
PY
else
  log_stage "smoke check skipped"
fi

log_stage "done"
cat <<EOF
[start_env] Environment setup completed.

Next:
  conda activate ${ENV_NAME}
  python drones_train.py -e navigation -B 64 --max_iterations 10
EOF
