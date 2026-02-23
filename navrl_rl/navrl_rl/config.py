from dataclasses import dataclass, field
from typing import Optional


@dataclass
class FeatureExtractorConfig:
    learning_rate: float = 5e-4
    dyn_obs_num: int = 5


@dataclass
class ActorConfig:
    learning_rate: float = 5e-4
    clip_ratio: float = 0.1
    action_limit: float = 2.0


@dataclass
class CriticConfig:
    learning_rate: float = 5e-4
    clip_ratio: float = 0.1


@dataclass
class PPOConfig:
    feature_extractor: FeatureExtractorConfig = field(default_factory=FeatureExtractorConfig)
    actor: ActorConfig = field(default_factory=ActorConfig)
    critic: CriticConfig = field(default_factory=CriticConfig)
    # Shared MLP after lidar/dynamic encoders.
    # Use a list so it can be loaded directly from YAML arrays.
    mlp_hidden_dims: list[int] = field(default_factory=lambda: [256, 256, 128])
    entropy_loss_coefficient: float = 1e-3
    training_frame_num: int = 32
    training_epoch_num: int = 4
    num_minibatches: int = 16
    gamma: float = 0.99
    lam: float = 0.95
    max_grad_norm: float = 1.0
    log_ratio_clip: float = 20.0
    action_eps: float = 1e-4
    skip_nonfinite_update: bool = True


@dataclass
class RunnerConfig:
    num_steps_per_env: int = 32
    max_iterations: int = 10000
    save_interval: int = 1000
    eval_interval: int = 1000
    gamma: float = 0.99
    lam: float = 0.95
    device: str = "cpu"
    log_dir: Optional[str] = None
