# Installation and training

[README](README.md) · [中文](INSTALL_zh.md)

Run commands from the project root. On Linux, the setup script uses Conda and a C++ compiler to create an environment and build the bundled TensorDict and TorchRL extensions. Skip the first command if the environment already exists. The tested environment uses Python 3.11, Genesis 1.4.5, PyTorch 2.10.0 and Warp 1.11.1.

~~~bash
bash scripts/start_env.sh
conda activate drones_nav_genesis
python tests/run.py
~~~

The CPU suite includes a one-iteration training run in a temporary directory. The first run compiles simulation and sensor kernels. GPU training requires a compatible NVIDIA driver and CUDA-enabled PyTorch.

## Training

~~~bash
python drones_train.py --device cuda:0 -B 1024 --max_iterations 600 --seed 42 --terrain-seed 0
~~~

Use a smaller batch with `-B 16 --vis` to watch drone 0. Each run writes `config.yaml` and a checkpoint every 10 iterations under `logs/`. Keep the config next to the model. Replace `RUN` with the training directory name below.

~~~bash
python drones_train.py --resume_ckpt logs/RUN/model_300.pt --max_iterations 600 --terrain-seed 0
~~~

Resuming restores weights, optimizer and counters in a new run. Episodes restart. Use the same training settings. Only v3 velocity checkpoints with the matching network architecture are supported.

## Evaluation

~~~bash
python drones_eval.py logs/RUN/model_600.pt --view --count 1 --batches 1 --terrain-seed 57
for map in 57 101 202 303; do
  python drones_eval.py logs/RUN/model_600.pt --terrain-seed "$map" --seed 9100 --count 256 --batches 1 --output "logs/RUN/map_$map.json"
done
~~~

Actions are deterministic. Each batch counts only the first episode of each parallel environment. The terrain seed selects the geometry and the task seed selects the start and goal samples. The JSON report includes direct-line blockage, arrivals and failure causes. Crash counts include collisions.
