import torch


def gs_rand_float(lower, upper, shape, device):
    """Sample uniformly in [lower, upper) with the given shape on device."""
    return (upper - lower) * torch.rand(size=shape, device=device) + lower
