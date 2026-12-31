# point_rl

PPO training for the v3 navigation policy. The actor and critic share a circular CNN for LiDAR and use separate GRUs. The [specification](point_rl/spec.py) defines the dimensions for one vehicle.

| Input or output | Shape |
| --- | --- |
| State | 21 |
| LiDAR | 3200 |
| History with validity mask | 5 × 3222 |
| Velocity action | 3 |

Run `python -m point_rl.examples.train_minimal` from the repository root for one synthetic update. See the [adapter contract](docs/env_adapters.md) before connecting another environment.
