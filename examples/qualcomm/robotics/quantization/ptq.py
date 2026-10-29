"""
Post-training quantization calibration.

Responsibility boundary
-----------------------
PTQ owns:

- one policy prepared with PTQ observers
- executing calibration forward passes
- ensuring calibration executes without gradient tracking

PTQ does not own:

- quantizer construction
- prepare_pt2e()
- convert_pt2e()
- model-specific input mapping
- dataset loading or sample selection
- benchmark, task, or task ID selection
- policy preprocessing
- TCP communication
- MessagePack serialization
- client or server lifecycle
- artifact export or backend lowering

Usage
-----
The caller prepares the model before constructing PTQ:

    prepared_policy = prepare_pt2e(
        exported_policy,
        quantizer,
    )

    ptq = PTQ(prepared_policy)

The caller is also responsible for converting named policy inputs into the
positional tensor arguments expected by the prepared policy:

    policy_inputs = SmolVLAInputs.from_tensor_mapping(values)

    ptq.calibrate(
        *policy_inputs.as_model_args()
    )

After all calibration inputs have been observed, the caller performs
conversion:

    converted_policy = convert_pt2e(
        prepared_policy
    )
"""

from __future__ import annotations

import torch
from torch import Tensor, nn


class PTQ:
    """Execute calibration forwards on a policy prepared with observers."""

    def __init__(
        self,
        prepared_policy: nn.Module,
    ) -> None:
        if not isinstance(prepared_policy, nn.Module):
            raise TypeError(
                "prepared_policy must be a torch.nn.Module, "
                f"got {type(prepared_policy)!r}"
            )

        self._prepared_policy = prepared_policy

    @torch.inference_mode()
    def calibrate(
        self,
        *policy_inputs: Tensor,
    ) -> None:
        """Run one calibration forward pass.

        Args:
            *policy_inputs:
                Positional tensors in the exact order expected by the prepared
                policy's forward() method.

        The returned policy output is intentionally discarded. Calibration
        relies only on observer updates produced as side effects of the forward
        pass.
        """

        if not policy_inputs:
            raise ValueError(
                "At least one policy input Tensor is required"
            )

        for index, value in enumerate(policy_inputs):
            if not isinstance(value, Tensor):
                raise TypeError(
                    f"policy_inputs[{index}] must be a torch.Tensor, "
                    f"got {type(value)!r}"
                )

        self._prepared_policy(
            *policy_inputs
        )
