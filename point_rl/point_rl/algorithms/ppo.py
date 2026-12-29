import itertools

import torch
import torch.nn as nn
import torch.nn.functional as F
from tensordict.tensordict import TensorDict

from ..config import PPOConfig
from ..modules.distributions import IndependentBeta, IndependentBoundedNormal
from ..modules.networks import (
    BetaActor,
    GaussianActor,
    HistoryEncoder,
    make_feature_fusion_mlp,
    SectorCNN,
)
from ..utils.rl_ops import EmpiricalNormalization, GAE, ValueNorm, make_batch

LIDAR_VECTOR_DIM = 3200


class PPO(nn.Module):
    ARCH_VERSION = "sector_cnn_gru5_state17_v5"
    POLICY_API_VERSION = "v2"
    LIDAR_VECTOR_DIM = LIDAR_VECTOR_DIM

    REQUIRED_OBS_KEYS = (
        ("observation", "state"),
        ("observation", "lidar"),
        ("observation", "history"),
    )

    REQUIRED_NEXT_KEYS = (
        ("next", "observation", "state"),
        ("next", "observation", "lidar"),
        ("next", "observation", "history"),
        ("next", "reward"),
        ("next", "done"),
        ("next", "terminated"),
        ("next", "truncated"),
    )

    @staticmethod
    def _require_keys(tensordict, keys, source: str):
        missing = []
        for key in keys:
            try:
                tensordict.get(key)
            except Exception:
                missing.append(".".join(key))
        if missing:
            raise RuntimeError(f"{source} missing required keys: {', '.join(missing)}")

    def __init__(self, cfg: PPOConfig, observation_spec, action_spec, device: str | torch.device = "cpu"):
        super().__init__()
        self.cfg = cfg
        self.device = torch.device(device)
        self.arch_version = self.ARCH_VERSION
        self.policy_api_version = self.POLICY_API_VERSION

        try:
            dummy_input = observation_spec.zero(device=str(self.device))
        except TypeError:
            dummy_input = observation_spec.zero()

        lidar_example = dummy_input.get(("observation", "lidar"))
        if lidar_example.dim() != 2 or int(lidar_example.shape[-1]) != self.LIDAR_VECTOR_DIM:
            raise RuntimeError(
                f"This network requires vectorized lidar with shape (N, {self.LIDAR_VECTOR_DIM}), "
                f"but got shape={tuple(lidar_example.shape)}."
            )

        state_example = dummy_input.get(("observation", "state"))
        self.state_dim = int(state_example.shape[-1])
        if self.state_dim != 17 or dummy_input['observation', 'history'].shape[-2:] != (5, 3218):
            raise ValueError('Expected state[17] and history[5, 3218]')

        action_shape = None
        try:
            action_shape = action_spec["action"].shape
        except Exception:
            action_shape = getattr(action_spec, "shape", None)

        if action_shape is None:
            raise ValueError("Unable to infer action shape from action_spec.")

        if len(action_shape) >= 1:
            self.action_dim = int(action_shape[-1])
        else:
            raise ValueError(f"Unsupported action shape: {action_shape}")

        # Separate actor/critic backbones (same architecture, independent params).
        self.actor_lidar_encoder = SectorCNN().to(self.device)
        self.actor_history_encoder = HistoryEncoder().to(self.device)
        self.actor_fusion = make_feature_fusion_mlp().to(self.device)

        self.critic_lidar_encoder = SectorCNN().to(self.device)
        self.critic_history_encoder = HistoryEncoder().to(self.device)
        self.critic_fusion = make_feature_fusion_mlp().to(self.device)

        action_dist = str(self.cfg.action_distribution).lower()
        if action_dist not in {"beta", "gaussian"}:
            raise ValueError(f"Unsupported action_distribution={self.cfg.action_distribution!r}.")
        self.action_distribution = action_dist

        if self.action_distribution == "beta":
            self.actor_head = BetaActor(self.action_dim).to(self.device)
        else:
            self.actor_head = GaussianActor(self.action_dim, init_std=self.cfg.gaussian_init_std).to(self.device)
        self.critic_head = nn.LazyLinear(1).to(self.device)

        if self.cfg.obs_normalization:
            self.actor_state_norm = EmpiricalNormalization(self.state_dim).to(self.device)
            self.actor_lidar_norm = EmpiricalNormalization(self.LIDAR_VECTOR_DIM).to(self.device)
            self.critic_state_norm = EmpiricalNormalization(self.state_dim).to(self.device)
            self.critic_lidar_norm = EmpiricalNormalization(self.LIDAR_VECTOR_DIM).to(self.device)
        else:
            self.actor_state_norm = nn.Identity()
            self.actor_lidar_norm = nn.Identity()
            self.critic_state_norm = nn.Identity()
            self.critic_lidar_norm = nn.Identity()

        self.value_norm = ValueNorm(1).to(self.device)
        self.gae = GAE(self.cfg.gamma, self.cfg.lam)

        # Materialize lazy layers before applying initialization.
        self.forward(dummy_input.clone(), deterministic=False, update_obs_stats=False)

        self.apply(self._init_linear)
        self.optimizer = torch.optim.Adam(self.parameters(), lr=self.cfg.learning_rate)

    @staticmethod
    def _init_linear(module):
        if isinstance(module, nn.Linear):
            nn.init.orthogonal_(module.weight)
            nn.init.constant_(module.bias, 0.0)

    def _extract_obs(self, tensordict, next_obs: bool = False):
        if next_obs:
            prefix = ("next", "observation")
        else:
            prefix = ("observation",)
        state = tensordict[prefix + ("state",)]
        lidar = tensordict[prefix + ("lidar",)]
        history = tensordict[prefix + ("history",)]
        return state, lidar, history

    @staticmethod
    def _flatten_obs_batch(state, lidar, history):
        batch_shape = state.shape[:-1]
        state_flat = state.reshape(-1, state.shape[-1])
        lidar_flat = lidar.reshape(-1, lidar.shape[-1])
        history_flat = history.reshape(-1, history.shape[-2], history.shape[-1])
        return batch_shape, state_flat, lidar_flat, history_flat

    def _encode(self, state, lidar, history, update, state_norm, lidar_norm, cnn, memory, fusion):
        if update and self.cfg.obs_normalization:
            state_norm.update(state)
            lidar_norm.update(lidar)
        valid = history[..., -1].bool()
        past = history[..., :-1].masked_fill(~valid.unsqueeze(-1), 0.)
        states = state_norm(torch.cat([past[..., :17], state[:, None]], dim=1))
        images = lidar_norm(torch.cat([past[..., 17:], lidar[:, None]], dim=1))
        features = cnn(images.flatten(0, 1)).reshape(state.size(0), 6, 128)
        latent = memory(features[:, :-1], states[:, :-1], valid)
        return fusion(torch.cat([features[:, -1], states[:, -1], latent], -1))

    def _encode_actor(self, state, lidar, history, update_obs_stats):
        return self._encode(state, lidar, history, update_obs_stats, self.actor_state_norm,
                            self.actor_lidar_norm, self.actor_lidar_encoder,
                            self.actor_history_encoder, self.actor_fusion)

    def _encode_critic(self, state, lidar, history, update_obs_stats):
        return self._encode(state, lidar, history, update_obs_stats, self.critic_state_norm,
                            self.critic_lidar_norm, self.critic_lidar_encoder,
                            self.critic_history_encoder, self.critic_fusion)

    def _build_action_distribution(self, actor_feature):
        if self.action_distribution == "beta":
            alpha, beta = self.actor_head(actor_feature)
            return IndependentBeta(alpha, beta)
        mean, std = self.actor_head(actor_feature)
        return IndependentBoundedNormal(mean, std)

    def _deterministic_action(self, action_dist, actor_feature):
        if self.action_distribution == "beta":
            alpha, beta = self.actor_head(actor_feature)
            action = alpha / (alpha + beta)
        else:
            action = action_dist.mode
        action = torch.nan_to_num(action, nan=0.5, posinf=1.0, neginf=0.0)
        action = action.clamp(self.cfg.action_eps, 1.0 - self.cfg.action_eps)
        return action

    def _sample_action(self, action_dist):
        action = action_dist.rsample()
        action = torch.nan_to_num(action, nan=0.5, posinf=1.0, neginf=0.0)
        action = action.clamp(self.cfg.action_eps, 1.0 - self.cfg.action_eps)
        return action

    def _entropy(self, action_dist):
        entropy = action_dist.entropy()
        entropy = torch.nan_to_num(entropy, nan=0.0, posinf=0.0, neginf=0.0)
        return entropy

    def _value_from_obs(self, state, lidar, history, update_obs_stats: bool):
        batch_shape, state_flat, lidar_flat, history_flat = self._flatten_obs_batch(state, lidar, history)
        critic_feature = self._encode_critic(state_flat, lidar_flat, history_flat, update_obs_stats=update_obs_stats)
        value_flat = self.critic_head(critic_feature)
        return value_flat.reshape(*batch_shape, 1)

    def forward(self, tensordict, deterministic: bool = False, update_obs_stats: bool | None = None):
        self._require_keys(tensordict, self.REQUIRED_OBS_KEYS, "PPO.forward")
        if update_obs_stats is None:
            update_obs_stats = bool(self.training and self.cfg.obs_normalization)

        state, lidar, history = self._extract_obs(tensordict, next_obs=False)
        actor_feature = self._encode_actor(state, lidar, history, update_obs_stats=update_obs_stats)
        action_dist = self._build_action_distribution(actor_feature)

        if deterministic:
            action = self._deterministic_action(action_dist, actor_feature)
        else:
            action = self._sample_action(action_dist)

        log_prob = action_dist.log_prob(action)
        log_prob = torch.nan_to_num(log_prob, nan=0.0, posinf=0.0, neginf=0.0)
        value = self._value_from_obs(state, lidar, history, update_obs_stats=update_obs_stats)

        tensordict["action_normalized"] = action
        tensordict["action"] = action
        tensordict["sample_log_prob"] = log_prob
        tensordict["state_value"] = value
        return tensordict

    def act(self, obs_td, deterministic: bool = False):
        return self.forward(obs_td, deterministic=deterministic, update_obs_stats=None)

    def update(self, tensordict):
        self._require_keys(tensordict, self.REQUIRED_NEXT_KEYS, "PPO.update")

        with torch.no_grad():
            next_state, next_lidar, next_history = self._extract_obs(tensordict, next_obs=True)
            next_values = self._value_from_obs(next_state, next_lidar, next_history, update_obs_stats=False)

        rewards = tensordict["next", "reward"]
        # Use done, not only terminated: this avoids cross-episode bootstrap with auto-reset envs.
        dones = tensordict["next", "done"]

        values = self.value_norm.denormalize(tensordict["state_value"])
        next_values = self.value_norm.denormalize(next_values)

        adv, ret = self.gae(rewards, dones, values, next_values)
        adv = torch.nan_to_num(adv, nan=0.0, posinf=0.0, neginf=0.0)
        ret = torch.nan_to_num(ret, nan=0.0, posinf=0.0, neginf=0.0)

        if not self.cfg.normalize_advantage_per_mini_batch:
            adv_std = adv.std(unbiased=False).clamp(min=1e-6)
            adv = (adv - adv.mean()) / adv_std

        self.value_norm.update(ret)
        ret = self.value_norm.normalize(ret)
        ret = torch.nan_to_num(ret, nan=0.0, posinf=0.0, neginf=0.0)

        tensordict.set("adv", adv)
        tensordict.set("ret", ret)

        infos = []
        for _ in range(self.cfg.num_learning_epochs):
            for minibatch in make_batch(tensordict, self.cfg.num_mini_batches):
                infos.append(self._update_minibatch(minibatch))

        infos = torch.stack(infos).to_tensordict().apply(torch.mean, batch_size=[])
        return {k: float(v.item()) for k, v in infos.items()}

    @staticmethod
    def _grad_norm(params, device):
        norms = [p.grad.detach().norm(2) for p in params if p.grad is not None]
        if not norms:
            return torch.zeros((), device=device)
        return torch.norm(torch.stack(norms), p=2)

    def _zero_info(self, skipped: bool):
        skipped_val = torch.ones((), device=self.device) if skipped else torch.zeros((), device=self.device)
        return TensorDict(
            {
                "actor_loss": torch.zeros((), device=self.device),
                "surrogate_loss": torch.zeros((), device=self.device),
                "critic_loss": torch.zeros((), device=self.device),
                "entropy": torch.zeros((), device=self.device),
                "feature_grad_norm": torch.zeros((), device=self.device),
                "actor_grad_norm": torch.zeros((), device=self.device),
                "critic_grad_norm": torch.zeros((), device=self.device),
                "explained_var": torch.zeros((), device=self.device),
                "skipped_update": skipped_val,
            },
            [],
        )

    def _update_minibatch(self, tensordict):
        state, lidar, history = self._extract_obs(tensordict, next_obs=False)

        actor_feature = self._encode_actor(state, lidar, history, update_obs_stats=False)
        action_dist = self._build_action_distribution(actor_feature)

        actions = tensordict["action_normalized"]
        actions = torch.nan_to_num(actions, nan=0.5, posinf=1.0, neginf=0.0)
        actions = actions.clamp(self.cfg.action_eps, 1.0 - self.cfg.action_eps)

        log_probs = action_dist.log_prob(actions)
        log_probs = torch.nan_to_num(log_probs, nan=0.0, posinf=0.0, neginf=0.0)

        entropy = self._entropy(action_dist)

        advantage = torch.nan_to_num(tensordict["adv"], nan=0.0, posinf=0.0, neginf=0.0)
        if self.cfg.normalize_advantage_per_mini_batch:
            advantage = (advantage - advantage.mean()) / advantage.std(unbiased=False).clamp(min=1e-6)
        advantage = torch.squeeze(advantage, dim=-1)

        old_log_probs = torch.nan_to_num(tensordict["sample_log_prob"], nan=0.0, posinf=0.0, neginf=0.0)

        log_ratio = (log_probs - old_log_probs).clamp(-self.cfg.log_ratio_clip, self.cfg.log_ratio_clip)
        log_ratio = torch.nan_to_num(
            log_ratio,
            nan=0.0,
            posinf=self.cfg.log_ratio_clip,
            neginf=-self.cfg.log_ratio_clip,
        )
        ratio = torch.exp(log_ratio)

        surrogate = -advantage * ratio
        surrogate_clipped = -advantage * torch.clamp(ratio, 1.0 - self.cfg.clip_param, 1.0 + self.cfg.clip_param)
        actor_loss = torch.max(surrogate, surrogate_clipped).mean()

        critic_feature = self._encode_critic(state, lidar, history, update_obs_stats=False)
        value = self.critic_head(critic_feature)
        value = torch.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0)

        b_value = torch.nan_to_num(tensordict["state_value"], nan=0.0, posinf=0.0, neginf=0.0)
        ret = torch.nan_to_num(tensordict["ret"], nan=0.0, posinf=0.0, neginf=0.0)

        if self.cfg.use_clipped_value_loss:
            value_clipped = b_value + (value - b_value).clamp(-self.cfg.clip_param, self.cfg.clip_param)
            value_losses = (value - ret).pow(2)
            value_losses_clipped = (value_clipped - ret).pow(2)
            critic_loss = torch.max(value_losses, value_losses_clipped).mean()
        else:
            critic_loss = (value - ret).pow(2).mean()

        loss = actor_loss + self.cfg.value_loss_coef * critic_loss - self.cfg.entropy_coef * entropy.mean()
        if not torch.isfinite(loss):
            return self._zero_info(skipped=True)

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()

        feature_params = list(
            itertools.chain(
                self.actor_lidar_encoder.parameters(),
                self.actor_history_encoder.parameters(),
                self.actor_fusion.parameters(),
                self.critic_lidar_encoder.parameters(),
                self.critic_history_encoder.parameters(),
                self.critic_fusion.parameters(),
            )
        )
        actor_params = list(self.actor_head.parameters())
        critic_params = list(self.critic_head.parameters())

        feature_grad_norm = self._grad_norm(feature_params, self.device)
        actor_grad_norm = self._grad_norm(actor_params, self.device)
        critic_grad_norm = self._grad_norm(critic_params, self.device)

        all_params = [p for p in self.parameters() if p.grad is not None]
        total_grad_norm = nn.utils.clip_grad.clip_grad_norm_(all_params, max_norm=self.cfg.max_grad_norm)

        grads_finite = torch.isfinite(torch.as_tensor(total_grad_norm, device=self.device)).all()
        if self.cfg.skip_nonfinite_update and (not bool(grads_finite.item())):
            self.optimizer.zero_grad(set_to_none=True)
            return self._zero_info(skipped=True)

        self.optimizer.step()

        explained_var = 1.0 - F.mse_loss(value, ret) / ret.var().clamp(min=1e-6)
        return TensorDict(
            {
                "actor_loss": torch.nan_to_num(actor_loss, nan=0.0, posinf=0.0, neginf=0.0),
                "surrogate_loss": torch.nan_to_num(actor_loss, nan=0.0, posinf=0.0, neginf=0.0),
                "critic_loss": torch.nan_to_num(critic_loss, nan=0.0, posinf=0.0, neginf=0.0),
                "entropy": torch.nan_to_num(entropy.mean(), nan=0.0, posinf=0.0, neginf=0.0),
                "feature_grad_norm": torch.nan_to_num(feature_grad_norm, nan=0.0, posinf=0.0, neginf=0.0),
                "actor_grad_norm": torch.nan_to_num(actor_grad_norm, nan=0.0, posinf=0.0, neginf=0.0),
                "critic_grad_norm": torch.nan_to_num(critic_grad_norm, nan=0.0, posinf=0.0, neginf=0.0),
                "explained_var": torch.nan_to_num(explained_var, nan=0.0, posinf=0.0, neginf=0.0),
                "skipped_update": torch.zeros((), device=self.device),
            },
            [],
        )
