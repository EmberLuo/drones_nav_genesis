# drones_nav_genesis

[中文](README_zh.md) · [Installation and evaluation](INSTALL.md)

Train a quadrotor to reach a goal in a cluttered 3D scene. A PPO policy chooses three velocity components from LiDAR, vehicle state and the relative goal. A velocity controller and a PID mixer send four motor speeds to the [drone_ex1](assets/drone_ex1/drone_ex1.urdf) model in Genesis. The controller has no access to obstacles or routes.

## Train and watch

After [setup](INSTALL.md), run these commands from the project root.

~~~bash
conda activate drones_nav_genesis
python drones_train.py
~~~

The default run uses 1,024 parallel environments, 600 iterations, 32 policy steps per environment per iteration, training seed 42 and terrain seed 0. Checkpoints and their configuration go in `logs/`. To watch one episode, replace `RUN` with the run directory printed by training.

~~~bash
python drones_eval.py logs/RUN/model_600.pt --terrain-seed 57 --count 1 --batches 1 --view
~~~

## What the policy sees

The [sensor](envs/lidar/) casts 20,000 procedural rays at 10 Hz. Five scans are reprojected into an 80 × 40 range image. The policy uses 21 state values, the current image and five past observations spaced 100 ms apart. Actor and critic share the scan encoder and use separate GRUs. The 50 Hz policy outputs velocities up to ±4 m/s per axis in a level frame aligned to the initial goal. Genesis advances at 500 Hz.

## Tasks

Each [40 × 40 m map](envs/scenario/terrain.py) contains 280 tall posts, 32 horizontal beams, 35 spheres and 35 cones. Each environment independently samples a start and goal from 16,384 connected pairs and adds jitter. A tall post blocks the direct line. Connectivity is used only to generate tasks. No route or waypoint is passed to the policy.

At each physics step the simulator checks a 0.2 m vehicle sphere against the shared obstacle geometry. A flight succeeds within 0.5 m of the goal and times out after 35.2 seconds. Change the terrain seed to measure generalization. See the [environment](config/envs/navigation.yaml) and [PPO](config/train/navigation.yaml) settings.

The v3 policy requires a three-action checkpoint. Older four-action models require retraining. Flight tests here cover simulation only.

## License

Original code and documentation use the [MIT License](LICENSE). Third-party code and assets retain their licenses, including [TensorDict](point_rl/vendor/tensordict/LICENSE) and [TorchRL](point_rl/vendor/rl/LICENSE). See the [drone model credits and licenses](assets/drone_ex1/NOTICE.md). The simulator uses [Genesis](https://github.com/Genesis-Embodied-AI/genesis-world), [Warp](https://github.com/NVIDIA/warp) and [PyTorch](https://pytorch.org/).
