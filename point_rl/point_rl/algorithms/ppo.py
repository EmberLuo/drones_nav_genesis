import torch
import torch.nn as nn
import torch.nn.functional as F
from tensordict.tensordict import TensorDict
from tensordict.nn import TensorDictModuleBase, TensorDictModule, TensorDictSequential
from torchrl.envs.transforms import CatTensors
from torchrl.modules import ProbabilisticActor

from ..config import PPOConfig
from ..modules.distributions import IndependentBeta
from ..modules.networks import (
    BetaActor,
    make_dynamic_obstacle_vector_encoder,
    make_feature_fusion_mlp,
    make_lidar_vector_encoder,
)
from ..utils.rl_ops import GAE, ValueNorm, make_batch

LIDAR_VECTOR_DIM = 3200


class PPO(TensorDictModuleBase):
    ARCH_VERSION = "lidar_vec_dynobs9_topk_goalframe_v2"
    LIDAR_VECTOR_DIM = LIDAR_VECTOR_DIM

    REQUIRED_OBS_KEYS = (
        ("agents", "observation", "state"),
        ("agents", "observation", "lidar"),
        ("agents", "observation", "dynamic_obstacle"),
    )

    REQUIRED_NEXT_KEYS = (
        ("next", "agents", "observation", "state"),
        ("next", "agents", "observation", "lidar"),
        ("next", "agents", "observation", "dynamic_obstacle"),
        ("next", "agents", "reward"),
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

        try:
            dummy_input = observation_spec.zero(device=str(self.device))
        except TypeError:
            dummy_input = observation_spec.zero()
        lidar_example = dummy_input.get(("agents", "observation", "lidar"))
        if lidar_example.dim() != 2 or int(lidar_example.shape[-1]) != self.LIDAR_VECTOR_DIM:
            raise RuntimeError(
                f"This network requires vectorized lidar with shape (N, {self.LIDAR_VECTOR_DIM}), "
                f"but got shape={tuple(lidar_example.shape)}."
            )
        self.actor_backbone = TensorDictSequential(
            TensorDictModule(make_lidar_vector_encoder(), [("agents", "observation", "lidar")], ["_actor_lidar_feature"]),
            TensorDictModule(
                make_dynamic_obstacle_vector_encoder(),
                [("agents", "observation", "dynamic_obstacle")],
                ["_actor_dynamic_obstacle_feature"],
            ),
            CatTensors(
                ["_actor_lidar_feature", ("agents", "observation", "state"), "_actor_dynamic_obstacle_feature"],
                "_actor_fusion_input",
                del_keys=False,
            ),
            TensorDictModule(make_feature_fusion_mlp(), ["_actor_fusion_input"], ["_actor_feature"]),
        ).to(self.device)
        self.critic_backbone = TensorDictSequential(
            TensorDictModule(make_lidar_vector_encoder(), [("agents", "observation", "lidar")], ["_critic_lidar_feature"]),
            TensorDictModule(
                make_dynamic_obstacle_vector_encoder(),
                [("agents", "observation", "dynamic_obstacle")],
                ["_critic_dynamic_obstacle_feature"],
            ),
            CatTensors(
                ["_critic_lidar_feature", ("agents", "observation", "state"), "_critic_dynamic_obstacle_feature"],
                "_critic_fusion_input",
                del_keys=False,
            ),
            TensorDictModule(make_feature_fusion_mlp(), ["_critic_fusion_input"], ["_critic_feature"]),
        ).to(self.device)

        action_shape = None
        try:
            action_shape = action_spec[("agents", "action")].shape
        except Exception:
            action_shape = getattr(action_spec, "shape", None)

        if action_shape is None:
            raise ValueError("Unable to infer action shape from action_spec.")

        if len(action_shape) >= 2:
            self.n_agents = int(action_shape[-2])
            self.action_dim = int(action_shape[-1])
        elif len(action_shape) == 1:
            self.n_agents = 1
            self.action_dim = int(action_shape[-1])
        else:
            raise ValueError(f"Unsupported action shape: {action_shape}")

        self.actor = ProbabilisticActor(
            TensorDictModule(BetaActor(self.action_dim), ["_actor_feature"], ["alpha", "beta"]),
            in_keys=["alpha", "beta"],
            out_keys=[("agents", "action_normalized")],
            distribution_class=IndependentBeta,
            return_log_prob=True,
        ).to(self.device)

        self.critic = TensorDictModule(nn.LazyLinear(1), ["_critic_feature"], ["state_value"]).to(self.device)
        self.value_norm = ValueNorm(1).to(self.device)
        self.gae = GAE(self.cfg.gamma, self.cfg.lam)
        self.critic_loss_fn = nn.HuberLoss(delta=10)

        self.actor_optim = torch.optim.Adam(
            list(self.actor_backbone.parameters()) + list(self.actor.parameters()),
            lr=self.cfg.actor.learning_rate,
        )
        self.critic_optim = torch.optim.Adam(
            list(self.critic_backbone.parameters()) + list(self.critic.parameters()),
            lr=self.cfg.critic.learning_rate,
        )

        self.__call__(dummy_input)

        def init_(module):
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, 0.01)
                nn.init.constant_(module.bias, 0.0)

        self.actor.apply(init_)
        self.critic.apply(init_)

    def __call__(self, tensordict):
        self._require_keys(tensordict, self.REQUIRED_OBS_KEYS, "PPO.__call__")
        self.actor_backbone(tensordict)
        self.critic_backbone(tensordict)
        self.actor(tensordict)
        self.critic(tensordict)

        action = tensordict["agents", "action_normalized"]
        action = torch.nan_to_num(action, nan=0.5, posinf=1.0, neginf=0.0)
        action = action.clamp(self.cfg.action_eps, 1.0 - self.cfg.action_eps)
        tensordict["agents", "action_normalized"] = action

        # Keep log_prob consistent with the clamped action used by the env.
        action_dist = self.actor.get_dist(tensordict)
        tensordict["sample_log_prob"] = action_dist.log_prob(action)
        tensordict["agents", "action"] = action
        return tensordict

    def train(self, tensordict):
        self._require_keys(tensordict, self.REQUIRED_NEXT_KEYS, "PPO.train")
        next_tensordict = tensordict["next"]
        with torch.no_grad():
            next_tensordict = torch.vmap(self.critic_backbone)(next_tensordict)
            next_values = self.critic(next_tensordict)["state_value"]
        rewards = tensordict["next", "agents", "reward"]
        dones = tensordict["next", "terminated"]
        values = tensordict["state_value"]
        values = self.value_norm.denormalize(values)
        next_values = self.value_norm.denormalize(next_values)

        adv, ret = self.gae(rewards, dones, values, next_values)
        adv = torch.nan_to_num(adv, nan=0.0, posinf=0.0, neginf=0.0)
        ret = torch.nan_to_num(ret, nan=0.0, posinf=0.0, neginf=0.0)
        adv_std = adv.std(unbiased=False).clamp(min=1e-6)
        adv = (adv - adv.mean()) / adv_std
        self.value_norm.update(ret)
        ret = self.value_norm.normalize(ret)
        ret = torch.nan_to_num(ret, nan=0.0, posinf=0.0, neginf=0.0)
        tensordict.set("adv", adv)
        tensordict.set("ret", ret)

        infos = []
        for _ in range(self.cfg.training_epoch_num):
            batch = make_batch(tensordict, self.cfg.num_minibatches)
            for minibatch in batch:
                infos.append(self._update(minibatch))
        infos = torch.stack(infos).to_tensordict()
        infos = infos.apply(torch.mean, batch_size=[])
        return {k: v.item() for k, v in infos.items()}

    def _update(self, tensordict):
        self.actor_backbone(tensordict)
        self.critic_backbone(tensordict)
        action_dist = self.actor.get_dist(tensordict)
        actions = tensordict[("agents", "action_normalized")]
        actions = torch.nan_to_num(actions, nan=0.5, posinf=1.0, neginf=0.0)
        actions = actions.clamp(self.cfg.action_eps, 1.0 - self.cfg.action_eps)
        log_probs = action_dist.log_prob(actions)
        log_probs = torch.nan_to_num(log_probs, nan=0.0, posinf=0.0, neginf=0.0)

        action_entropy = action_dist.entropy()
        action_entropy = torch.nan_to_num(action_entropy, nan=0.0, posinf=0.0, neginf=0.0)
        entropy_loss = -self.cfg.entropy_loss_coefficient * torch.mean(action_entropy)

        advantage = torch.nan_to_num(tensordict["adv"], nan=0.0, posinf=0.0, neginf=0.0)
        old_log_probs = torch.nan_to_num(tensordict["sample_log_prob"], nan=0.0, posinf=0.0, neginf=0.0)
        log_ratio = (log_probs - old_log_probs).clamp(-self.cfg.log_ratio_clip, self.cfg.log_ratio_clip)
        log_ratio = torch.nan_to_num(log_ratio, nan=0.0, posinf=self.cfg.log_ratio_clip, neginf=-self.cfg.log_ratio_clip)
        ratio = torch.exp(log_ratio).unsqueeze(-1)
        surr1 = advantage * ratio
        surr2 = advantage * ratio.clamp(1.0 - self.cfg.actor.clip_ratio, 1.0 + self.cfg.actor.clip_ratio)
        actor_loss = -torch.mean(torch.min(surr1, surr2))

        b_value = torch.nan_to_num(tensordict["state_value"], nan=0.0, posinf=0.0, neginf=0.0)
        ret = torch.nan_to_num(tensordict["ret"], nan=0.0, posinf=0.0, neginf=0.0)
        value = self.critic(tensordict)["state_value"]
        value = torch.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0)
        value_clipped = b_value + (value - b_value).clamp(-self.cfg.critic.clip_ratio, self.cfg.critic.clip_ratio)
        critic_loss_clipped = self.critic_loss_fn(ret, value_clipped)
        critic_loss_original = self.critic_loss_fn(ret, value)
        critic_loss = torch.max(critic_loss_clipped, critic_loss_original)

        loss = entropy_loss + actor_loss + critic_loss
        if not torch.isfinite(loss):
            return TensorDict(
                {
                    "actor_loss": torch.zeros((), device=self.device),
                    "critic_loss": torch.zeros((), device=self.device),
                    "entropy": torch.zeros((), device=self.device),
                    "feature_grad_norm": torch.zeros((), device=self.device),
                    "actor_grad_norm": torch.zeros((), device=self.device),
                    "critic_grad_norm": torch.zeros((), device=self.device),
                    "explained_var": torch.zeros((), device=self.device),
                    "skipped_update": torch.ones((), device=self.device),
                },
                [],
            )

        self.actor_optim.zero_grad()
        self.critic_optim.zero_grad()
        loss.backward()

        actor_backbone_grad_norm = nn.utils.clip_grad.clip_grad_norm_(
            self.actor_backbone.parameters(), max_norm=self.cfg.max_grad_norm
        )
        critic_backbone_grad_norm = nn.utils.clip_grad.clip_grad_norm_(
            self.critic_backbone.parameters(), max_norm=self.cfg.max_grad_norm
        )
        actor_grad_norm = nn.utils.clip_grad.clip_grad_norm_(self.actor.parameters(), max_norm=self.cfg.max_grad_norm)
        critic_grad_norm = nn.utils.clip_grad.clip_grad_norm_(self.critic.parameters(), max_norm=self.cfg.max_grad_norm)
        feature_grad_norm = 0.5 * (
            torch.as_tensor(actor_backbone_grad_norm, device=self.device, dtype=torch.float32)
            + torch.as_tensor(critic_backbone_grad_norm, device=self.device, dtype=torch.float32)
        )

        grads_finite = all(
            torch.isfinite(g).all()
            for g in [actor_backbone_grad_norm, critic_backbone_grad_norm, actor_grad_norm, critic_grad_norm]
        )
        if self.cfg.skip_nonfinite_update and (not grads_finite):
            self.actor_optim.zero_grad()
            self.critic_optim.zero_grad()
            return TensorDict(
                {
                    "actor_loss": torch.zeros((), device=self.device),
                    "critic_loss": torch.zeros((), device=self.device),
                    "entropy": torch.zeros((), device=self.device),
                    "feature_grad_norm": torch.zeros((), device=self.device),
                    "actor_grad_norm": torch.zeros((), device=self.device),
                    "critic_grad_norm": torch.zeros((), device=self.device),
                    "explained_var": torch.zeros((), device=self.device),
                    "skipped_update": torch.ones((), device=self.device),
                },
                [],
            )

        self.actor_optim.step()
        self.critic_optim.step()
        explained_var = 1 - F.mse_loss(value, ret) / ret.var().clamp(min=1e-6)

        return TensorDict(
            {
                "actor_loss": actor_loss,
                "critic_loss": critic_loss,
                "entropy": entropy_loss,
                "feature_grad_norm": torch.nan_to_num(feature_grad_norm, nan=0.0, posinf=0.0, neginf=0.0),
                "actor_grad_norm": torch.nan_to_num(actor_grad_norm, nan=0.0, posinf=0.0, neginf=0.0),
                "critic_grad_norm": torch.nan_to_num(critic_grad_norm, nan=0.0, posinf=0.0, neginf=0.0),
                "explained_var": torch.nan_to_num(explained_var, nan=0.0, posinf=0.0, neginf=0.0),
                "skipped_update": torch.zeros((), device=self.device),
            },
            [],
        )
