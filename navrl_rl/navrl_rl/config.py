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
    entropy_loss_coefficient: float = 1e-3
    training_frame_num: int = 32
    training_epoch_num: int = 4
    num_minibatches: int = 16
    gamma: float = 0.99
    lam: float = 0.95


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
