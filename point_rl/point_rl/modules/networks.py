import torch
import torch.nn as nn
from einops.layers.torch import Rearrange


class BetaActor(nn.Module):
    def __init__(self, action_dim: int) -> None:
        super().__init__()
        self.alpha_layer = nn.LazyLinear(action_dim)
        self.beta_layer = nn.LazyLinear(action_dim)
        self.alpha_softplus = nn.Softplus()
        self.beta_softplus = nn.Softplus()

    def forward(self, features: torch.Tensor):
        alpha = 1.0 + self.alpha_softplus(self.alpha_layer(features)) + 1e-6
        beta = 1.0 + self.beta_softplus(self.beta_layer(features)) + 1e-6
        return alpha, beta


class GaussianActor(nn.Module):
    def __init__(self, action_dim: int, init_std: float = 1.0) -> None:
        super().__init__()
        self.mean_layer = nn.LazyLinear(action_dim)
        self.log_std_layer = nn.LazyLinear(action_dim)
        self._init_log_std = float(torch.log(torch.tensor(init_std)).item())

    def forward(self, features: torch.Tensor):
        mean = self.mean_layer(features)
        log_std = self.log_std_layer(features) + self._init_log_std
        log_std = torch.clamp(log_std, min=-5.0, max=2.0)
        std = torch.exp(log_std)
        return mean, std


def make_lidar_vector_encoder() -> nn.Module:
    # Exteroceptive lidar vector encoder: 3200 -> 128 -> 64 -> 64
    return nn.Sequential(
        nn.LazyLinear(128),
        nn.ELU(),
        nn.LayerNorm(128),
        nn.LazyLinear(64),
        nn.ELU(),
        nn.LayerNorm(64),
        nn.LazyLinear(64),
        nn.ELU(),
        nn.LayerNorm(64),
    )


def make_dynamic_obstacle_vector_encoder() -> nn.Module:
    return nn.Sequential(
        Rearrange("n k m -> n (k m)"),
        nn.LazyLinear(128),
        nn.ELU(),
        nn.LayerNorm(128),
        nn.LazyLinear(64),
        nn.ELU(),
        nn.LayerNorm(64),
    )


def make_feature_fusion_mlp() -> nn.Module:
    # Fusion trunk: input -> 128 -> 256 -> 256 -> 128
    return nn.Sequential(
        nn.LazyLinear(128),
        nn.ELU(),
        nn.LayerNorm(128),
        nn.LazyLinear(256),
        nn.ELU(),
        nn.LayerNorm(256),
        nn.LazyLinear(256),
        nn.ELU(),
        nn.LayerNorm(256),
        nn.LazyLinear(128),
        nn.ELU(),
        nn.LayerNorm(128),
    )
