# DRONES_NAV_GENESIS

A drone navigation project using Genesis simulator and reinforcement learning.

## Environment Setup

### Option A: One-click Bootstrap (Recommended)

```bash
# Default: env=drones_nav, python=3.11
bash scripts/start_env.sh
```

Useful flags:

```bash
# Create with custom env name/python version
bash scripts/start_env.sh -n drones_nav_py311 -p 3.11

# If env exists, remove and recreate
bash scripts/start_env.sh --recreate

# Skip smoke check imports
bash scripts/start_env.sh --skip-check
```

### Option B: Manual Setup

#### 1. Create Conda Environment

```bash
# Create a new conda environment with Python 3.11
conda create -n drones_nav python=3.11
conda activate drones_nav
```

#### 2. Install Genesis

```bash
pip install genesis-world==0.3.13
```

#### 3. Install LidarSensor

LidarSensor provides the LiDAR sensor implementation for obstacle detection.

```bash
# Install required dependencies
pip install warp-lang[extras] taichi yourdfpy

# Install LidarSensor in editable mode
cd LidarSensor
pip install -e .
```

#### 4. Install point_rl

point_rl is a TensorDict/TorchRL-based PPO implementation for reinforcement learning training.

#### Option A: One-click Install (Recommended)

```bash
bash point_rl/scripts/install_point_rl.sh
```

#### Option B: Manual Install

```bash
# 1. Build and install tensordict C++ extension
pip install --no-deps --force-reinstall point_rl/vendor/tensordict

# 2. Build and install torchrl C++ extension
pip install --no-deps --force-reinstall point_rl/vendor/rl

# 3. Install point_rl itself
pip install -e point_rl
```

#### 5. Verify Installation

```bash
# Verify tensordict and torchrl installation
python -c "import tensordict, torchrl; import tensordict._tensordict; import torchrl._torchrl; print('OK')"

# Run minimal training example
python -m point_rl.examples.train_minimal
```

## Project Structure

```text
drones_nav_genesis/
├── drones_train.py      # Main training script
├── drones_eval.py       # Evaluation script
├── envs/                # Environment definitions
├── point_rl/            # RL training library
│   ├── point_rl/        # Core library
│   ├── examples/        # Usage examples
│   └── scripts/        # Installation scripts
├── LidarSensor/         # LiDAR sensor implementation
└── logs/                # Training logs and checkpoints
```

## Quick Start

### Training

```bash
python drones_train.py -e experiment_name -B 1024 --max_iterations 800
```

### Evaluation

```bash
python drones_eval.py -e experiment_name --ckpt 800
```

### Evaluation Debug (History / Sector-Nearest)

Policy-step frequency is controlled by the environment timing (`dt=0.001`, `hold_steps=20`), so policy/debug update is typically `50 Hz`.

```bash
# Draw 3200-sector history nearest points in Genesis viewer
python drones_eval.py -e experiment_name --ckpt 800 \
  --genesis_draw_sector_nearest

# Live matplotlib debug (history cloud + sector-nearest cloud), update every policy step
python drones_eval.py -e experiment_name --ckpt 800 \
  --plot_enable --plot_start_step 1 --plot_stride_policy 1 --plot_frame both

# Save synchronized debug arrays to NPZ
python drones_eval.py -e experiment_name --ckpt 800 \
  --plot_enable --plot_save_npz --plot_start_step 1 --plot_stride_policy 1
```

NPZ default output directory:

```text
logs/<experiment_timestamp>/eval_debug_npz/
```
