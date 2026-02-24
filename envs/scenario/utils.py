import torch


def gs_rand_float(lower, upper, shape, device):
    """Sample uniformly in [lower, upper) with the given shape on device."""
    return (upper - lower) * torch.rand(size=shape, device=device) + lower


def env_ids_include_zero(env_ids) -> bool:
    if isinstance(env_ids, torch.Tensor):
        return bool((env_ids == 0).any().item())
    if isinstance(env_ids, (list, tuple)):
        return 0 in env_ids
    return int(env_ids) == 0
