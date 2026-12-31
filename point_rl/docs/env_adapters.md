# Environment adapter

`TorchRLEnvAdapter` wraps an environment with `num_envs`, `device`, `observation_spec` and `action_spec`. The v3 TensorDict contains a batch of `observation` records with `state[21]`, `lidar[3200]` and `history[5, 3222]`. Each history row ends with a validity flag. The policy sends `action[3]`. A step returns `next` with a new observation, reward, done, terminated and truncated.

[RolloutStorage](../point_rl/storage/rollout_storage.py) stores each frame once. It reads the raw environment’s circular `_policy_frames` buffer and `_policy_lags` at the start of a rollout. The policy tick is `global_step_counter // hold_steps`. The five lags use multiples of `history_stride`. Clear only the rows that reset. On timeout, expose the final observation and its row indices in `timeout_observation` before returning the reset observation. See [the step pipeline](../../envs/scenario/step_pipeline.py).
