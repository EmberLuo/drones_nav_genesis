"""Shared 3-D geometry. The certified polyline is never an observation."""
import numpy as np
import torch

BOX, CYLINDER, SPHERE, CONE = range(4)


def distances(delta, sizes, kinds):
    """Euclidean distance to closed solids. Cones point along +Z."""
    half = sizes * .5
    r, h = half[..., 0], half[..., 2]
    z = delta[..., 2]
    rho = delta[..., :2].norm(dim=-1)
    box = (delta.abs() - half).clamp_min(0).norm(dim=-1)
    cylinder = torch.hypot((rho-r).relu(), (z.abs()-h).relu())
    sphere = (delta.norm(dim=-1)-r).relu()
    # Project (rho,z) onto the sloping edge from (r,-h) to (0,h).
    t = ((r*(r-rho) + 2*h*(z+h)) / (r*r + 4*h*h)).clamp(0, 1)
    side = torch.hypot(rho-r*(1-t), z+h-2*h*t)
    base = torch.hypot((rho-r).relu(), z+h)
    inside = (z >= -h) & (2*h*rho <= r*(h-z))
    cone = torch.where(inside, 0., torch.minimum(side, base))
    return torch.where(kinds == BOX, box, torch.where(kinds == CYLINDER, cylinder,
                       torch.where(kinds == SPHERE, sphere, cone)))


def geometry(rng, cfg):
    static = cfg['obstacles']['static']
    mix = static['shape_mix']
    count = max(static['curriculum']['density_stages'])
    kinds = np.arange(count+2) % 4
    kinds[-2:] = BOX
    sizes = np.empty((count+2, 3), dtype=np.float32)
    for i, kind in enumerate(kinds[:-2]):
        width = 2*rng.uniform(*mix['radius_range'])
        height = width if kind == SPHERE else rng.uniform(*mix['height_range'])
        sizes[i] = width, width, height
    b = cfg['termination']['world_boundary']
    gate = static['gates']
    sizes[-2] = gate['thickness'], b['y_max']-b['y_min'], gate['wall_top']
    sizes[-1] = gate['thickness'], b['y_max']-b['y_min'], b['z_max']-gate['beam_bottom']
    return kinds, sizes


def gate_count(static, count):
    return sum(count >= threshold for threshold in static['gates']['activate_at'])


def intersects(points, half, route):
    """Segment/slab intersection with inflated AABBs, including endpoints."""
    d = np.diff(route, axis=0)
    offset = points[:, None] - route[:-1]
    parallel = d == 0
    inv = 1 / np.where(parallel, 1., d)
    a, b = (offset-half)*inv, (offset+half)*inv
    lo = np.where(parallel, -np.inf, np.minimum(a, b)).max(-1)
    hi = np.where(parallel, np.inf, np.maximum(a, b)).min(-1)
    miss = (parallel & (np.abs(offset) > half)).any(-1)
    return ((np.maximum(lo, 0) <= np.minimum(hi, 1)) & ~miss).any(1)


def sample_map(rng, cfg, sizes, goal_band, n_gates):
    """Sizes ordered as free primitives followed by zero, one or two gates."""
    static = cfg['obstacles']['static']
    b = cfg['termination']['world_boundary']
    gates = static['gates']
    start = cfg['episode']['respawn_pos_x_range']
    clearance = static['collision']['drone_radius'] + static['route_margin']
    spacing = static['inter_obstacle_margin']
    x0, x1 = start[1], goal_band[0]
    top = b['z_max']
    if not b['x_min'] + clearance < start[0] <= x0 < x1 <= goal_band[1] < b['x_max'] - clearance:
        raise ValueError('Invalid start or goal band')
    half = sizes.astype(float)/2
    n = len(sizes)-n_gates
    points = np.empty_like(sizes, dtype=np.float32)
    middle = (b['y_min']+b['y_max'])/2
    knots = [(x0, 1.)]
    for j in range(n_gates):
        x = x0 + (x1-x0)*((j+1)/(n_gates+1) + rng.uniform(-.05, .05))
        z = half[n+j, 2] if j == 0 else top-half[n+j, 2]
        points[n+j] = x, middle, z
        flight = gates['wall_top']+.85 if j == 0 else gates['beam_bottom']-.8
        knots.extend([(x-1., flight), (x+1., flight)])
    if not n_gates and x1-x0 > 5:
        knots.append(((x0+x1)/2, rng.uniform(.9, 3.3)))
    knots.append((x1, 1.))
    route = np.array([(x, rng.uniform(b['y_min']+1, b['y_max']-1), z) for x,z in knots])
    if (np.diff(route[:,0]) <= 0).any() or not ((route[:,2] > clearance) & (route[:,2] < top-clearance)).all():
        raise ValueError('Insufficient room for vertical gates')
    placed = list(range(n, len(sizes)))
    for i in np.argsort(-half[:n].prod(axis=1)):
        h = half[i]
        low = np.array([x0+clearance, b['y_min'], 0.]) + h
        high = np.array([x1-clearance, b['y_max'], top]) - h
        # Short introductory stages may use the rest of the map too.
        if x1-x0 < 10:
            high[0] = b['x_max']-h[0]
        for _ in range(32):
            q = rng.uniform(low, high, (64, 3)).astype(np.float32)
            q[:16, 2] = h[2]
            valid = (q[:,0] < x1-clearance-h[0]) | (q[:,0] > goal_band[1]+clearance+h[0])
            valid &= ~intersects(q, h+clearance, route)
            q = q[valid]
            if placed:
                separated = np.abs(q[:,None]-points[placed]) > h+half[placed]+spacing
                q = q[separated.any(-1).all(-1)]
            if len(q):
                points[i] = q[rng.choice(len(q))]
                placed.append(i)
                break
        else:
            raise ValueError('Cannot place 3D geometry with required clearance')
    if intersects(points, half[:,None]+clearance, route).any():
        raise ValueError('Blocked 3D route')
    for lo, hi in (start, goal_band):
        if (np.maximum(lo-points[:,0], points[:,0]-hi) <= half[:,0]+clearance).any():
            raise ValueError('Blocked endpoint strip')
    return points, route
