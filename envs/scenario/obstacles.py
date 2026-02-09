import numpy as np
import torch
import genesis as gs

from envs.scenario.core import gs_rand_float


class ObstacleMixin:
    def _add_random_obstacles(self):
        if not self.enable_random_obstacles or self.num_random_obstacles <= 0:
            return

        colors = (
            (0.55, 0.55, 0.55),
            (0.62, 0.62, 0.62),
            (0.68, 0.68, 0.68),
            (0.74, 0.74, 0.74),
        )
        sizes = []
        for obstacle_idx in range(self.num_random_obstacles):
            size = np.random.uniform(self.obstacle_size_min, self.obstacle_size_max).astype(np.float32)
            sizes.append(size)
            self.obstacle_entities.append(
                self.scene.add_entity(
                    morph=gs.morphs.Box(
                        size=tuple(size.tolist()),
                        pos=(0.0, 0.0, float(size[2] * 0.5)),
                        fixed=True,
                        collision=True,
                    ),
                    surface=gs.surfaces.Rough(
                        diffuse_texture=gs.textures.ColorTexture(color=colors[obstacle_idx % len(colors)]),
                    ),
                )
            )

        self.obstacle_sizes = torch.tensor(np.asarray(sizes), device=self.device, dtype=gs.tc_float)
        self._obstacle_positions_env = torch.zeros(
            (self.num_random_obstacles, self.num_envs, 3),
            device=self.device,
            dtype=gs.tc_float,
        )

    def _sample_obstacle_positions(self, env_ids, half_size_xy):
        n_envs = len(env_ids)
        x_low = float(self.obstacle_x_range[0])
        x_high = float(self.obstacle_x_range[1])
        y_low = float(self.obstacle_y_range[0])
        y_high = float(self.obstacle_y_range[1])

        px = gs_rand_float(x_low, x_high, (n_envs,), self.device)
        py = gs_rand_float(y_low, y_high, (n_envs,), self.device)

        keepout_radius = self.obstacle_clear_radius + self.obstacle_clear_margin + half_size_xy
        keepout_sq = keepout_radius * keepout_radius

        max_resample = 24
        for _ in range(max_resample):
            dx = px - self.base_init_pos[0]
            dy = py - self.base_init_pos[1]
            inside = (dx * dx + dy * dy) < keepout_sq
            if not torch.any(inside):
                break
            resample_num = int(inside.sum().item())
            px[inside] = gs_rand_float(x_low, x_high, (resample_num,), self.device)
            py[inside] = gs_rand_float(y_low, y_high, (resample_num,), self.device)

        dx = px - self.base_init_pos[0]
        dy = py - self.base_init_pos[1]
        inside = (dx * dx + dy * dy) < keepout_sq
        if torch.any(inside):
            eps = 1e-5
            norm = torch.sqrt(dx[inside] * dx[inside] + dy[inside] * dy[inside] + eps)
            px[inside] = self.base_init_pos[0] + dx[inside] / norm * keepout_radius
            py[inside] = self.base_init_pos[1] + dy[inside] / norm * keepout_radius
            px[inside] = torch.clamp(px[inside], x_low, x_high)
            py[inside] = torch.clamp(py[inside], y_low, y_high)

        return px, py

    def _randomize_obstacles(self, envs_idx):
        if len(self.obstacle_entities) == 0 or len(envs_idx) == 0:
            return

        env_ids = envs_idx if isinstance(envs_idx, torch.Tensor) else torch.tensor(envs_idx, device=self.device, dtype=gs.tc_int)

        for obstacle_idx, obstacle in enumerate(self.obstacle_entities):
            size = self.obstacle_sizes[obstacle_idx]
            half_size_xy = torch.maximum(size[0], size[1]) * 0.5
            px, py = self._sample_obstacle_positions(env_ids, half_size_xy)
            pz = torch.full((len(env_ids),), size[2] * 0.5, device=self.device, dtype=gs.tc_float)
            pos = torch.stack((px, py, pz), dim=1)
            obstacle.set_pos(pos, envs_idx=env_ids, zero_velocity=True)
            self._obstacle_positions_env[obstacle_idx, env_ids, :] = pos
