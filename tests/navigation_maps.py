"""Independent 3-D route, placement and primitive distance checks."""
from pathlib import Path
import runpy
import numpy as np
import torch
import yaml

space = runpy.run_path('envs/scenario/navigation_map.py')
env = yaml.safe_load(Path('config/envs/navigation.yaml').read_text())['env_cfg']
static = env['obstacles']['static']
c = static['curriculum']
margin = static['collision']['drone_radius'] + static['route_margin']
start = env['episode']['respawn_pos_x_range']
distances = c['goal_distance_stages_m']
counts = c['density_stages']
stages = [(d, counts[0]) for d in distances] + [(distances[-1], n) for n in counts[1:]]
for seed in range(100):
    rng = np.random.default_rng(seed)
    kinds, sizes = space['geometry'](rng, env)
    for distance, n in stages:
        end = c['goal_anchor_x'] + distance
        goal = [end - c['goal_band_width_m'], end]
        g = space['gate_count'](static, n)
        idx = list(range(n-g)) + list(range(len(sizes)-2, len(sizes)-2+g))
        pts, path = space['sample_map'](rng, env, sizes[idx], goal, g)
        pts = pts.astype(float)
        half = sizes[idx].astype(float)/2
        if n == 88:
            floating = pts[:-g,2] - half[:-g,2] > .01
            assert floating.mean() > .4 and (~floating).any()
        assert set(kinds[idx]) == {0, 1, 2, 3}
        assert (np.abs(pts[:,:2])+half[:,:2] <= [20,5]).all()
        assert (pts[:,2] >= half[:,2]-1e-6).all() and (pts[:,2]+half[:,2] <= 4.500001).all()
        assert path[0,0] == start[1] and path[-1,0] == goal[0]
        assert (np.abs(path[:,1]) < 5-margin).all()
        assert (path[:,2] > margin).all() and (path[:,2] < 4.5-margin).all()
        for lo, hi in (start, goal):
            assert (np.maximum(lo-pts[:,0], pts[:,0]-hi) > half[:,0] + margin).all()
        i,j = np.triu_indices(n, 1)
        assert (np.abs(pts[i]-pts[j]) > half[i]+half[j]+static['inter_obstacle_margin']).any(-1).all()
        # Separating axis test for line segments and inflated boxes.
        for a, b in zip(path, path[1:]):
            d = (b-a)/2
            t = (a+b)/2-pts
            h = half+margin
            separate = (abs(t) > h+abs(d)).any(-1)
            cross = np.abs(np.cross(t,d))
            radius = np.roll(h,1,1)*np.roll(abs(d),-1) + np.roll(h,-1,1)*np.roll(abs(d),1)
            assert (separate | (cross > radius).any(-1)).all()
        if g == 2:
            assert (half[-2:,1] == 5).all() and (pts[-2:,1] == 0).all()
            assert pts[-2,2]+half[-2,2] > pts[-1,2]-half[-1,2]
            assert np.allclose([pts[-2,2]-half[-2,2],pts[-1,2]+half[-1,2]], [0,4.5])

# Unit radii and half heights. Finite solids allow passing above and below.
size = torch.full((4,3), 2.)
for point, expected in [([0,0,1.5],[.5]*4), ([0,0,-1.5],[.5]*4),
                        ([1,0,0],[0,0,0,1/np.sqrt(5)]),
                        ([1,0,1],[0,0,np.sqrt(2)-1,2/np.sqrt(5)]),
                        ([1,1,0],[0,np.sqrt(2)-1,np.sqrt(2)-1,(2*np.sqrt(2)-1)/np.sqrt(5)])]:
    actual = space['distances'](torch.tensor([point],dtype=torch.float32), size, torch.arange(4))
    assert np.allclose(actual.numpy(), expected, atol=1e-6), actual
print(f'{100*len(stages)} 3D maps and all primitive checks passed')
