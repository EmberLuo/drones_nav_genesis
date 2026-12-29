"""Run with PYTHONPATH=. python tests/navigation_cpu.py from the repository root."""
from pathlib import Path
import genesis as gs
import torch
import yaml
from tensordict import TensorDict
from envs.hover_env import HoverEnv


def step(actions):
    return env.step(TensorDict({'action': actions}, batch_size=[5]))['next']


gs.init(backend=gs.cpu, seed=5, logging_level='error')
cfg = yaml.safe_load(Path('config/envs/navigation.yaml').read_text())['env_cfg']
env = HoverEnv(5, cfg, cfg['observation'], cfg['reward'], cfg['command'],
               show_viewer=False, device='cpu')
neutral = torch.full((5, 4), 0.5)
for sign in (1, -1):
    first = env.reset()["observation"]
    assert not first["history"].any()
    assert env._lidar_hist_valid.sum().item() == 5
    initial_pattern = env._get_ray_dirs_sensor_frame_from_sensor().clone()
    address = env.lidar_sensor.ray_vectors.ptr
    # Rays near the same x coordinate stay inside the empty start strip.
    z = env._compute_lidar_sensor_pose()[0][0, 2]
    ground = -z / initial_pattern[:, 2]
    mask = (ground > 0) & (ground < 12) & ((ground * initial_pattern[:, 0]).abs() < .35)
    measured = env._lidar_distances_cache[0].flatten()
    assert mask.any() and torch.allclose(measured[mask], ground[mask], atol=.001)
    controls = neutral.clone()
    controls[1:4, 1:] += sign * torch.eye(3) * .05
    controls[4, 0] = .6
    for _ in range(50 if sign == 1 else 25):
        result = step(controls)
        assert not result['done'].any()
        if _ == 24:
            frames = result['observation', 'history']
            assert frames[..., -1].all()
            assert torch.equal(frames[:, 0, :17], first['state'])
            assert torch.equal(frames[:, 0, 17:-1], first['lidar'])
    assert address == env.lidar_sensor.ray_vectors.ptr
    assert not torch.equal(initial_pattern, env._get_ray_dirs_sensor_frame_from_sensor())
    assert env.base_lin_vel[0].norm() < .001
    assert abs(env.base_lin_vel[4, 2] - (1.962 if sign == 1 else .981)) < .01
    assert torch.allclose(env.base_ang_vel[1:4].diag(), sign * torch.tensor([.5,.5,.3]), atol=.02)
    assert env._lidar_hist_valid.all()
    assert not env._curriculum_success_history

env.reset()
for _ in range(5):
    step(neutral)
old = env._lidar_hist_ray_dirs[env._lidar_hist_ray_ref[1].long()].clone()
env.commands[0] = env.base_pos[0]
partial = step(neutral)
assert partial['done'].sum() == 1
hist = partial['observation', 'history']
assert not hist[0].any() and hist[1, -1, -1] == 1
assert env.termination_reasons['target_reached'][0]
assert env._lidar_hist_valid[0].sum() == 1 and env._lidar_hist_valid[1].sum() == 2
assert torch.equal(old[:2], env._lidar_hist_ray_dirs[env._lidar_hist_ray_ref[1, :2].long()])
assert env.curriculum_state()['history'] == [1.0]
env._record_episode_success(torch.ones(510))
assert not env.on_iteration_end(1)
env._record_episode_success(torch.ones(1))
assert env.on_iteration_end(2) and env.current_goal_distance_m == 6
assert not env._curriculum_success_history
state = dict(env.curriculum_state(), distance=5, density=5, history=[1., 0.])
env.restore_curriculum(state)
env.reset()
assert env.curriculum_state() == state and len(env.active_static_obstacle_indices) == 88
assert torch.allclose(env.static_obs_entities[0].get_pos(), env._obstacle_positions_env[0])
assert not env._check_static_obs_collision().any()
state_obs = env._build_state_obs()
assert state_obs.shape == (5, 17)
scale = env.commands.new_tensor([env.state_xy_norm, env.state_xy_norm, env.state_z_norm])
assert torch.allclose(state_obs[:, -3:], ((env.commands - env.base_pos) / scale).clamp(-1, 1))
assert not env._build_obs_tensordict()["observation", "history"].any()
goals = env.commands.clone()
assert not step(neutral)['done'].any()
assert torch.equal(goals, env.commands)
# Check local solids at the wall and beam with identical horizontal positions.
original = env.base_pos.clone()
for i, blocked, clear in [(-2, 1., 3.), (-1, 3., 1.)]:
    env.base_pos[:] = env._obstacle_positions_env[i]
    env.base_pos[:, 2] = blocked
    assert env._check_static_obs_collision().all()
    env.base_pos[:, 2] = clear
    assert not env._check_static_obs_collision().any()
    assert (env._min_static_obstacle_distance() > .2).all()
env.base_pos[:] = original
for i in [0, 1, 2, 3, -1, -2]:
    assert torch.allclose(env.static_obs_entities[i].get_pos(), env._obstacle_positions_env[i], atol=1e-5)
    bounds = env.static_obs_entities[i].get_AABB()
    assert torch.allclose(bounds[...,1,:]-bounds[...,0,:], env.obstacle_sizes[i], atol=.01), (i, bounds, env.obstacle_sizes[i])
# Force one collision and one invalid control on the same tick as timeout.
pos = env.base_pos.clone()
pos[0] = env._obstacle_positions_env[0, 0]
env.drone.set_pos(pos, zero_velocity=True)
env.episode_length_buf[:] = env.max_episode_length - 1
controls = neutral.clone()
controls[1, 1] = float('nan')
out = step(controls)
assert env.termination_reasons['static_collision'][0]
assert out['terminated'].flatten().tolist() == [True, True, False, False, False]
assert torch.equal(out['terminated'], ~out['truncated']) and out['done'].all()
assert env._lidar_hist_valid.sum() == 5
for _ in range(5):
    step(neutral)
assert env._lidar_hist_valid.sum() == 10
assert env.on_iteration_end(100)
env.reset()
assert env._lidar_hist_valid.sum() == 5
print('Navigation CPU checks passed')
