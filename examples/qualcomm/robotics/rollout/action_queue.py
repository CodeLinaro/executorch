"""
Client-side action chunk queue for synchronous rollout.

Responsibility boundary
-----------------------
ActionQueue owns:

- storing one action chunk returned by the remote policy server
- replacing the current queued actions with a new chunk
- returning one batched action at a time
- reporting whether the queue is empty
- reporting the number of remaining actions
- clearing queued actions when an episode is reset or terminated

ActionQueue does not own:

- policy inference
- remote communication
- TCP or MessagePack serialization
- observation preprocessing
- action postprocessing
- environment stepping
- episode termination or success evaluation
- action chunk generation
- RTC, alignment, blending, or asynchronous chunk replacement
- policy-specific action dtype, width, or semantic validation

Input and output shapes
-----------------------
replace() expects an action chunk with shape:

    [batch_size, action_steps, action_dimension]

pop() returns one action while preserving the batch dimension:

    [batch_size, action_dimension]

For the current LIBERO simulation workflow, batch_size is expected to be 1,
but ActionQueue itself does not enforce a specific batch size.
"""


from collections import deque

import torch
from torch import Tensor


class ActionQueue:
    """Store and consume one action chunk during synchronous rollout."""

    def __init__(self) -> None:
        self._actions: deque[Tensor] = deque()

    def __len__(self) -> int:
        """Return the number of actions remaining in the queue."""

        return len(self._actions)

    @property
    def empty(self) -> bool:
        """Return whether no action remains in the queue."""

        return not self._actions

    def replace(self, action_chunk: Tensor) -> None:
        """Replace all queued actions with a new action chunk.

        Args:
            action_chunk:
                Tensor with shape:

                    [batch_size, action_steps, action_dimension]

                Each action stored in the queue preserves the batch dimension
                and therefore has shape:

                    [batch_size, action_dimension]

        Raises:
            TypeError:
                If action_chunk is not a torch.Tensor.

            ValueError:
                If action_chunk is not rank 3 or contains no action steps.
        """

        if not isinstance(action_chunk, torch.Tensor):
            raise TypeError(
                "action_chunk must be a torch.Tensor, "
                f"got {type(action_chunk)!r}"
            )

        if action_chunk.ndim != 3:
            raise ValueError(
                "action_chunk must have shape "
                "[batch_size, action_steps, action_dimension], "
                f"got {tuple(action_chunk.shape)}"
            )

        if action_chunk.shape[0] <= 0:
            raise ValueError(
                "action_chunk batch size must be positive"
            )

        if action_chunk.shape[1] <= 0:
            raise ValueError(
                "action_chunk must contain at least one action step"
            )

        if action_chunk.shape[2] <= 0:
            raise ValueError(
                "action_chunk action dimension must be positive"
            )

        self._actions.clear()

        # Select along the action-step dimension while preserving the batch
        # dimension. Each queued action therefore has shape [B, D].
        #
        # clone() prevents each action from retaining a view into the complete
        # action chunk storage and isolates queued values from later mutation.
        for step in range(action_chunk.shape[1]):
            action = action_chunk[:, step, :].detach().clone()
            self._actions.append(action)

    def pop(self) -> Tensor:
        """Remove and return the next batched action.

        Returns:
            Tensor with shape:

                [batch_size, action_dimension]

        Raises:
            RuntimeError:
                If no action remains in the queue.
        """

        if not self._actions:
            raise RuntimeError(
                "Cannot pop an action from an empty ActionQueue"
            )

        return self._actions.popleft()

    def clear(self) -> None:
        """Discard all queued actions."""

        self._actions.clear()