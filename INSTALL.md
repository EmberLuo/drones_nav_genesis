# Installation and training

[README](README.md) · [中文文档](INSTALL_zh.md)

## Setup

On Linux, install Git, Bash, Conda and a C++ compiler. The setup script creates an isolated environment, installs Genesis and the local LidarSensor package, and builds the bundled TensorDict and TorchRL extensions. For GPU training, check compatibility between your driver, CUDA toolkit and PyTorch build.

~~~bash
git clone https://github.com/EmberLuo/drones_nav_genesis.git
cd drones_nav_genesis
bash scripts/start_env.sh
conda activate drones_nav_genesis
python -m pip check
~~~

Run all commands from the repository root. If the environment already exists, activate it or create a separate one with `bash scripts/start_env.sh -n drone_nav_test` and `conda activate drone_nav_test`. The tested setup used Python 3.11.14, Genesis 1.4.5, PyTorch 2.10.0 and Warp 1.11.1. Some dependencies are unpinned.

## CPU checks

Check map connectivity, simulation resets and history gradients, then train and reload a small checkpoint.

~~~bash
python tests/navigation_maps.py
PYTHONPATH=. python tests/navigation_cpu.py
PYTHONPATH=. python tests/network_history.py
python drones_train.py --device cpu -e smoke -B 4 --max_iterations 5 --seed 42
python drones_eval.py --device cpu -e smoke --ckpt 5 --headless --num_episodes 2
~~~

Keep `cfgs.pkl` and `model_5.pt` together under `logs/smoke_<timestamp>/`. Load configurations and weights only from trusted sources.

## GPU training and evaluation

Use `-B` to set the number of parallel environments. Reduce it if GPU memory runs low.

~~~bash
python drones_train.py --device cuda:0 -e navigation3d -B 64 --max_iterations 3000 --seed 42
~~~

Replace `RUN` with the directory name printed during training. Evaluation uses the highest numbered checkpoint and its saved curriculum stage by default. Select an iteration with `--ckpt 100` or test the hardest stage with `--final_stage`.

~~~bash
RUN=navigation3d_YYYY-MM-DD_HH-MM-SS-ffffff
python drones_eval.py -e "$RUN" --headless --seed 10042 --num_episodes 100
python drones_eval.py -e "$RUN" --headless --seed 10042 --num_episodes 100 --final_stage
~~~

Obstacle positions change each episode. Dimensions are sampled when the scene is created. The JSON count for `crash` already includes causes such as `static_collision`. Omit `--headless` to open the viewer. Add `--record` to save video.

## Resume training

Continue from iteration 3,000 to 4,000 using the same `RUN`. The runner restores the model, optimizer, iteration, curriculum stage and recent success history, then generates a new map. The v5 CNN + GRU policy cannot load legacy MLP checkpoints.

~~~bash
python drones_train.py --device cuda:0 -B 64 --resume_ckpt "logs/$RUN/model_3000.pt" --max_iterations 4000
~~~

## Contributing

Include the command, seed, dependency versions, hardware and error output in bug reports. When changing the observation format, update the [observation builder](envs/scenario/observations.py), [PPO encoder](point_rl/point_rl/algorithms/ppo.py) and [history tests](tests/network_history.py). Run the CPU checks above.
