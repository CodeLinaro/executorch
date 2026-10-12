"""Validate eager SmolVLA calibration inputs."""

from __future__ import annotations

import torch

from .module.smolvla_flow_matching import SmolVLAInputs


_EXPECTED_INPUTS = (
    ("pixel_values", torch.float32, (1, 2, 3, 512, 512)),
    ("image_masks", torch.bool, (1, 2)),
    ("language_token_ids", torch.int32, (1, 48)),
    ("language_mask", torch.bool, (1, 48)),
    ("state", torch.float32, (1, 32)),
    ("noise", torch.float32, (1, 50, 32)),
    ("self_attention_mask", torch.bool, (1, 50, 227)),
    ("cross_attention_mask", torch.bool, (1, 50, 177)),
    ("self_position_ids", torch.int64, (1, 50)),
)


def validate_calibration_records(
    records: list[SmolVLAInputs] | tuple[SmolVLAInputs, ...],
) -> tuple[SmolVLAInputs, ...]:
    """Validate calibration records and return as immutable tuple.

    Args:
        records: List or tuple of SmolVLAInputs to validate.

    Returns:
        Immutable tuple of validated SmolVLAInputs.

    Raises:
        TypeError: If records is not a list/tuple or contains non-SmolVLAInputs.
        ValueError: If records is empty or contains tensors with wrong dtype/shape.
    """
    if not isinstance(records, (tuple, list)):
        raise TypeError("calibration_records must be a tuple or list")
    if not records:
        raise ValueError("calibration_records must not be empty")
    for record in records:
        if not isinstance(record, SmolVLAInputs):
            raise TypeError("calibration_records must contain SmolVLAInputs")
        for name, dtype, shape in _EXPECTED_INPUTS:
            tensor = getattr(record, name)
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(f"calibration record {name} must be a torch.Tensor")
            if tensor.dtype is not dtype:
                raise ValueError(
                    f"calibration record {name} must have dtype {dtype}, got {tensor.dtype}"
                )
            if tuple(tensor.shape) != shape:
                raise ValueError(
                    f"calibration record {name} must have shape {shape}, "
                    f"got {tuple(tensor.shape)}"
                )
    return tuple(records)
