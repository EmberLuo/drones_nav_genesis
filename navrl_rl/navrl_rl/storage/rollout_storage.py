import torch
from tensordict.tensordict import TensorDict


class RolloutStorage:
    def __init__(self):
        self._steps = []

    def add(self, step_tensordict: TensorDict) -> None:
        self._steps.append(step_tensordict.clone())

    def clear(self) -> None:
        self._steps = []

    def as_tensordict(self) -> TensorDict:
        if not self._steps:
            raise RuntimeError("RolloutStorage is empty.")
        return torch.stack(self._steps, dim=1)

    def compute_returns(
        self,
        value_norm,
        gae_module,
        gamma: float,
        lam: float,
    ) -> TensorDict:
        batch = self.as_tensordict()
        _ = gamma
        _ = lam
        next_tensordict = batch["next"]
        with torch.no_grad():
            next_values = batch["state_value"]
            next_values[:, :-1] = batch["state_value"][:, 1:].clone()
            next_values[:, -1] = batch["state_value"][:, -1].clone()
        rewards = batch["next", "agents", "reward"]
        dones = batch["next", "terminated"]
        values = value_norm.denormalize(batch["state_value"])
        next_values = value_norm.denormalize(next_values)
        adv, ret = gae_module(rewards, dones, values, next_values)
        adv = (adv - adv.mean()) / adv.std().clip(1e-7)
        value_norm.update(ret)
        ret = value_norm.normalize(ret)
        batch.set("adv", adv)
        batch.set("ret", ret)
        return batch

