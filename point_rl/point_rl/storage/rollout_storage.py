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
