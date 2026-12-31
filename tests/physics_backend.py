"""Verify motor calibration, two seconds of hover and isolated resets."""

import os
from pathlib import Path

import torch
import yaml

from envs.hover_env import HoverEnv


device = os.getenv("PHYSICS_TEST_DEVICE", "cpu")
count = 4 if device == "cpu" else 8
cfg = yaml.safe_load(Path("config/envs/navigation.yaml").read_text())["env_cfg"]
env = HoverEnv(count, cfg, cfg["observation"], cfg["reward"], cfg["command"], device=device)
env.reset()
start = env.base_pos.clone()
neutral = torch.full_like(start, 0.5)
for _ in range(100):
    assert not env.step({"action": neutral})["next", "done"].any()
drift = (env.base_pos - start).norm(dim=1).max().item()
assert drift < 0.1, drift
assert env.drone.n_propellers == 4 and abs(env.drone.KF - 3.16e-10) < 1e-16
for sign in (1, -1):
    env.reset()
    action = neutral.clone()
    action[1:4] += sign * torch.eye(3, device=device) * 0.075
    for _ in range(20):
        assert not env.step({"action": action})["next", "done"].any()
    vel = (env.local_to_world.mT @ env.base_lin_vel.unsqueeze(-1)).squeeze(-1)
    assert (sign * vel[1:4].diag() > 0.25).all(), vel
    print("Local XYZ response", vel[1:4].diag().tolist())
    before = env.drone.get_vel().clone()
    env.reset_idx(torch.tensor([1], device=device))
    before[1].zero_()
    torch.testing.assert_close(env.drone.get_vel(), before)
    torch.testing.assert_close(env.drone.get_pos(), env.base_pos)
print(f"Genesis {device}: hover drift {drift:.6f} m, reset passed")
