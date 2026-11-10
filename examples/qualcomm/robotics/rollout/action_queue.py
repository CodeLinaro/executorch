"""Client-side action chunk queue for synchronous rollout."""

from collections import deque

import torch
from torch import Tensor


class ActionQueue:
    """Store and consume one action chunk during synchronous rollout."""

    def __init__(self) -> None:
        self._actions: deque[Tensor] = deque()

    def __len__(self) -> int:
        return len(self._actions)

    @property
    def empty(self) -> bool:
        return not self._actions

    def replace(self, action_chunk: Tensor) -> None:
        if not isinstance(action_chunk, torch.Tensor):
            raise TypeError(
                "action_chunk must be a torch.Tensor, " f"got {type(action_chunk)!r}"
            )
        if action_chunk.ndim != 3:
            raise ValueError(
                "action_chunk must have shape "
                "[batch_size, action_steps, action_dimension], "
                f"got {tuple(action_chunk.shape)}"
            )
        if any(size <= 0 for size in action_chunk.shape):
            raise ValueError("action_chunk dimensions must be positive")
        self._actions.clear()
        self._actions.extend(
            action_chunk[:, step, :].detach().clone()
            for step in range(action_chunk.shape[1])
        )

    def pop(self) -> Tensor:
        if not self._actions:
            raise RuntimeError("Cannot pop an action from an empty ActionQueue")
        return self._actions.popleft()

    def clear(self) -> None:
        self._actions.clear()
