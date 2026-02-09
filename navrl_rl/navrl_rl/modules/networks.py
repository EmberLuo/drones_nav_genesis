import torch
import torch.nn as nn
from einops.layers.torch import Rearrange

from ..utils.rl_ops import make_mlp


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


def make_lidar_cnn() -> nn.Module:
    return nn.Sequential(
        nn.LazyConv2d(out_channels=4, kernel_size=[5, 3], padding=[2, 1]),
        nn.ELU(),
        nn.LazyConv2d(out_channels=16, kernel_size=[5, 3], stride=[2, 1], padding=[2, 1]),
        nn.ELU(),
        nn.LazyConv2d(out_channels=16, kernel_size=[5, 3], stride=[2, 2], padding=[2, 1]),
        nn.ELU(),
        Rearrange("n c w h -> n (c w h)"),
        nn.LazyLinear(128),
        nn.LayerNorm(128),
    )


def make_dynamic_obstacle_encoder() -> nn.Module:
    return nn.Sequential(
        Rearrange("n c w h -> n (c w h)"),
        make_mlp([128, 64]),
    )

