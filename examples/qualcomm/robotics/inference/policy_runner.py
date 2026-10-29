"""
CPU-side Python policy inference.

Responsibility boundary
-----------------------
PolicyRunner owns:

- one CPU-side tensor-only policy model
- model evaluation mode
- named input validation and ordering
- inference-mode execution
- the predict_action_chunk public API

PolicyRunner does not own:

- TCP communication
- serialization
- remote request/response protocol
- observation preprocessing
- action postprocessing
- action chunk playback
- environment control
- quantization or export
- ExecuTorch C++ runtime execution

The policy model owns its policy-specific computation and output validation.
For SmolVLA, this includes vision encoding, prefix computation, flow matching,
Action Expert execution, and final action tensor validation.
"""

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import Tensor, nn


class PolicyRunner:
    """Run one CPU-side tensor-only policy."""


    def __init__(self, policy: nn.Module) -> None:
        """Initialize the CPU policy runner.

        Args:
            policy:
                Tensor-only policy model with a forward signature matching:

                policy(
                    pixel_values,
                    image_masks,
                    language_token_ids,
                    language_mask,
                    state,
                    noise,
                    self_attention_mask,
                    cross_attention_mask,
                    self_position_ids,
                )

                SmolVLAFlowMatching satisfies this contract.
        """

        if not isinstance(policy, nn.Module):
            raise TypeError(
                "policy must be a torch.nn.Module, "
                f"got {type(policy)!r}"
            )

        self._policy = policy
        predict = getattr(
            self._policy,
            "predict_action_chunk",
            None,
        )

        if not callable(predict):
            raise TypeError(
                "policy must expose a callable "
                "predict_action_chunk(inputs) method"
            )
        

    @torch.inference_mode()
    def predict_action_chunk(
        self,
        inputs: Mapping[str, Tensor],
    ) -> Tensor:
        """Predict one action chunk from prepared policy tensors.
        """

        if not isinstance(inputs, Mapping):
            raise TypeError(
                "inputs must be a Mapping[str, Tensor>, "
                f"got {type(inputs)!r}"
            )

        return self._policy.predict_action_chunk(inputs)
