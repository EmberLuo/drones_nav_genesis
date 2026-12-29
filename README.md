# drones_nav_genesis

[中文文档](README_zh.md)

## 3D quadrotor navigation

Train a quadrotor with PPO in Genesis to reach a single goal among obstacles at different heights. On harder maps, the drone must climb over a wall and then dive under a beam. The policy uses local Mid360 LiDAR scans, vehicle state and the relative goal. Training and evaluation require no global map, A* planner or intermediate waypoints.

Follow the [installation guide](INSTALL.md), then run a short CPU training and evaluation from the repository root.

~~~bashpython drones_train.py --device cpu -e smoke -B 4 --max_iterations 5 --seed 42
python drones_eval.py --device cpu -e smoke --ckpt 5 --headless --num_episodes 2
~~~

The run is saved under `logs/smoke_<timestamp>/`. These commands check simulation, training and checkpoint loading. No pretrained weights are included. Policy convergence and real-world flight have yet to be validated.

- [Installation, GPU training, checkpoint recovery and evaluation](INSTALL.md)
- [Environment settings](config/envs/navigation.yaml) and [PPO settings](config/train/navigation.yaml)

## CNN + GRU policy

At 50 Hz, the policy commands collective thrust and three body rates. It reads the current observation and five past observations sampled at 100 ms intervals, from 500 ms ago to 100 ms ago. Each past observation contains 17 state values, 3,200 LiDAR bins and a validity flag. Resetting one drone clears only its history. The GRU skips invalid frames and starts from zero for each window, so PPO can shuffle windows while preserving frame order.

The actor and critic each have their own CNN, GRU and fusion layers. Within each branch, all frames share the same CNN with circular padding along the azimuth axis. The GRU combines past scan features with projected states. Its 128 outputs join the current 128 CNN features and 17 state values to form a 273-dimensional input. The actor predicts four Beta distributions and the critic estimates a scalar value.

## Map and curriculum

Parallel environments share a 40 × 10 × 4.5 m map with independent start and goal samples. Boxes, cylinders, spheres and cones sit on the ground or hang in the air. The simulator checks a 0.2 m body sphere against obstacle surfaces at 500 Hz. Episodes time out after 15 seconds. The goal tolerance is 0.5 m.

1. With four obstacles, the longitudinal goal distance increases from 3 to 38.5 m across six stages. The target altitude range expands from 0.8–1.2 m to 0.8–3.6 m.
2. The obstacle count rises to 12, 24, 40, 64 and 88. A wall appears at 12 obstacles and a beam at 24. The drone center must rise above 2.35 m and then descend below 1.65 m.
3. A success rate of at least 80% over 512 completed episodes advances the curriculum. The map changes on promotion or every 100 iterations. Interrupted episodes do not count.

The [map generator](envs/scenario/navigation_map.py) checks a route between the start and goal regions against inflated obstacle bounds, reserving 0.2 m of extra clearance. The policy never sees this route. Geometric connectivity alone cannot guarantee that the drone will finish within the time limit.

## LiDAR observations

The simulated Mid360 samples 20,000 rays per scan at 10 Hz. Each 80 × 40 range image combines up to five scans in the current body frame. Consecutive images in the GRU window therefore share raw scans. The first scan is available at reset. See [scan processing](envs/scenario/lidar.py) and [observation history](envs/scenario/observations.py) for details. The recording camera provides no policy input.

## Credits

- [Genesis](https://github.com/Genesis-Embodied-AI/genesis-world)
- [LidarSensor](LidarSensor/)
- [point_rl](point_rl/) (NavRL PPO)
- [TorchRL](point_rl/vendor/rl/LICENSE) and [TensorDict](point_rl/vendor/tensordict/LICENSE)

## License

Original code and documentation are released under the [MIT License](LICENSE). Third-party code and assets retain their respective licenses.
