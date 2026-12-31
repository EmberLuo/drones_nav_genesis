"""Genesis dynamics for the motor-driven drone. Geometry queries live in Terrain."""

from pathlib import Path

import genesis as gs
import torch

from envs.geom import quat_to_R

URDF = Path(__file__).resolve().parents[1] / "assets/drone_ex1/drone_ex1.urdf"


def init_genesis(device, seed=None):
    device = torch.device(device)
    if not gs._initialized:
        if device.type == "cuda":
            torch.cuda.set_device(device.index or 0)
        gs.init(seed=seed, backend=gs.cpu if device.type == "cpu" else gs.gpu, logging_level="error")
    if gs.device.type != device.type or (device.index is not None and gs.device.index != device.index):
        raise ValueError(f"Genesis is on {gs.device}, requested {device}")


class Quadrotor:
    def __init__(self, count, dt, device, env_cfg, terrain=None, show_viewer=False):
        init_genesis(device)
        view = env_cfg.get("scene", {})
        self.show_viewer = show_viewer
        self.render_stride = env_cfg["action"]["hold_steps"]
        self.ticks = 0
        self.target = None
        self.scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=dt, substeps=env_cfg["sim"]["substeps"]),
            rigid_options=gs.options.RigidOptions(
                constraint_solver=gs.constraint_solver.Newton,
                enable_collision=False,
                enable_joint_limit=False,
            ),
            viewer_options=gs.options.ViewerOptions(
                camera_pos=tuple(view.get("camera_pos", [-2.6, -2.6, 4.5])),
                camera_lookat=(0.0, 0.0, 0.0),
                camera_fov=view.get("camera_fov", 55),
                refresh_rate=view.get("refresh_rate", 50),
            ),
            vis_options=gs.options.VisOptions(rendered_envs_idx=[0]),
            show_viewer=show_viewer,
        )
        self.scene.add_entity(gs.morphs.Plane())
        self.entity = self.scene.add_entity(
            gs.morphs.Drone(file=str(URDF)), surface=gs.surfaces.Rough(color=(1.0, 0.18, 0.05))
        )
        self.scene.build(n_envs=count)
        self.KF = self.entity.KF
        self.n_propellers = self.entity.n_propellers
        if show_viewer:
            self._draw_terrain(terrain)
            self.scene.viewer.follow_entity(self.entity)

    def _draw_terrain(self, terrain):
        # One persistent visual mesh. No per-environment obstacle bodies.
        import trimesh
        from envs.scenario.terrain import BALL, BOX, cone_mesh

        meshes = []
        colors = [(110, 138, 155, 255), (234, 160, 56, 255), (53, 156, 157, 255)]
        for kind, center, size in zip(*terrain.geometry):
            if kind == BOX:
                mesh = trimesh.creation.box(extents=size)
            elif kind == BALL:
                mesh = trimesh.creation.icosphere(subdivisions=3, radius=size[0] / 2)
            else:
                mesh = cone_mesh(size)
            mesh.visual.face_colors = colors[kind]
            meshes.append(mesh.apply_translation(center))
        self.scene.draw_debug_mesh(trimesh.util.concatenate(meshes))

    def show_goal(self, ids, goals):
        if not self.show_viewer or not (ids == 0).any():
            return
        if self.target is not None:
            self.scene.clear_debug_object(self.target)
        self.target = self.scene.draw_debug_sphere(
            goals[0].cpu().numpy(), radius=0.25, color=(0.1, 1.0, 0.15, 1.0)
        )

    def reset(self, ids, pos, quat):
        ids = ids.to(dtype=gs.tc_int)
        self.entity.set_pos(pos, zero_velocity=False, envs_idx=ids)
        self.entity.set_quat(quat, zero_velocity=False, envs_idx=ids)
        self.entity.zero_all_dofs_velocity(envs_idx=ids)

    def get_mass(self):
        return self.entity.get_mass()

    def set_propellers_rpm(self, rpm):
        self.entity.set_propellers_rpm(rpm)

    def step(self):
        self.ticks += 1
        self.scene.step(update_visualizer=self.show_viewer and self.ticks % self.render_stride == 0)

    def get_pos(self):
        return self.entity.get_pos()

    def get_quat(self):
        return self.entity.get_quat()

    def get_vel(self):
        return self.entity.get_vel()

    def get_ang(self):
        return self.entity.get_ang()

    def get_body_rates(self):
        # Genesis reports angular velocity in world coordinates. The PID uses body axes.
        return torch.bmm(self.get_ang()[:, None, :], quat_to_R(self.get_quat())).squeeze(1)
