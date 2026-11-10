# Copyright (c) Qualcomm Innovation Center, Inc.
# All rights reserved
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""SmolVLA policy, mirroring lerobot SmolVLAPolicy.

The action queue lives with the rollout on Terminal B, as in lerobot remote
inference, so this policy exposes predict_action_chunk() but no select_action().
SmolVLAFlowMatching only exposes forward(); this policy owns the conversion
from a LeRobot batch to the forward() contract.
"""

from collections.abc import Mapping
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from executorch.examples.qualcomm.robotics.policies.smolvla.config import SmolVLAConfig
from torch import nn, Tensor


@dataclass(frozen=True)
class SmolVLAInputs:
    """Inputs of SmolVLAFlowMatching.forward(), in argument order."""

    pixel_values: Tensor  # [1, cameras, 3, H, W] float32 in [-1, 1]
    image_masks: Tensor  # [1, cameras] bool
    language_token_ids: Tensor  # [1, tokens] int32
    language_mask: Tensor  # [1, tokens] bool
    state: Tensor  # [1, state_dim] float32
    noise: Tensor  # [1, chunk_size, max_action_dim] float32
    self_attention_mask: Tensor  # [1, chunk_size, prefix_length + chunk_size] bool
    cross_attention_mask: Tensor  # [1, chunk_size, prefix_length] bool
    self_position_ids: Tensor  # [1, chunk_size] int64

    def __post_init__(self) -> None:
        expected_ndim = {
            "pixel_values": 5,
            "image_masks": 2,
            "language_token_ids": 2,
            "language_mask": 2,
            "state": 2,
            "noise": 3,
            "self_attention_mask": 3,
            "cross_attention_mask": 3,
            "self_position_ids": 2,
        }
        for name, value in zip(expected_ndim, self.as_model_args()):
            if not isinstance(value, Tensor):
                raise TypeError(f"{name} must be a Tensor, got {type(value)!r}")
            if value.ndim != expected_ndim[name]:
                raise ValueError(
                    f"{name} must be rank {expected_ndim[name]}, "
                    f"got {tuple(value.shape)}"
                )
            if value.shape[0] != 1:
                raise ValueError(f"{name} must have batch size 1, got {value.shape[0]}")

    def as_model_args(self) -> tuple[Tensor, ...]:
        return (
            self.pixel_values,
            self.image_masks,
            self.language_token_ids,
            self.language_mask,
            self.state,
            self.noise,
            self.self_attention_mask,
            self.cross_attention_mask,
            self.self_position_ids,
        )

    @classmethod
    def from_tensor_mapping(cls, values: Mapping[str, object]) -> "SmolVLAInputs":
        field_names = cls.__dataclass_fields__
        if set(values) != set(field_names):
            missing = sorted(set(field_names) - set(values))
            extra = sorted(set(values) - set(field_names))
            raise ValueError(f"Missing inputs: {missing}; unexpected inputs: {extra}")
        return cls(**values)  # type: ignore[arg-type]

    def to_tensor_mapping(self) -> dict[str, Tensor]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}

    def to(self, device: str | torch.device) -> "SmolVLAInputs":
        return SmolVLAInputs(
            **{
                name: value.to(device)
                for name, value in self.to_tensor_mapping().items()
            }
        )


class SmolVLAPolicy:
    """Predict SmolVLA action chunks from policy-preprocessed LeRobot batches."""

    def __init__(
        self,
        model: nn.Module,
        config: SmolVLAConfig,
        *,
        seed: int,
    ) -> None:
        self.model = model
        self.config = config
        self._generator = torch.Generator().manual_seed(seed)

    def prepare_images(self, batch: Mapping[str, Tensor]) -> tuple[Tensor, Tensor]:
        images = []
        for key in self.config.camera_keys:
            image = batch[key][:, -1] if batch[key].ndim == 5 else batch[key]
            if image.shape[1] != 3:
                raise ValueError(
                    f"{key} must have three channels, got {image.shape[1]}"
                )
            image = resize_with_pad(
                image.float(), self.config.image_size, self.config.image_size
            )
            images.append(image * 2.0 - 1.0)
        pixel_values = torch.stack(images, dim=1)
        image_masks = torch.ones(1, self.config.num_cameras, dtype=torch.bool)
        return pixel_values, image_masks

    def prepare_state(self, batch: Mapping[str, Tensor]) -> Tensor:
        state = batch[self.config.state_key]
        state = state[:, -1] if state.ndim == 3 else state
        if state.shape[-1] > self.config.state_dim:
            raise ValueError(
                f"state width must be <= {self.config.state_dim}, got {state.shape[-1]}"
            )
        return F.pad(state.float(), (0, self.config.state_dim - state.shape[-1]))

    def sample_noise(self) -> Tensor:
        return torch.randn(
            (1, self.config.chunk_size, self.config.max_action_dim),
            generator=self._generator,
        )

    @torch.inference_mode()
    def predict_action_chunk(self, batch: Mapping[str, Tensor]) -> Tensor:
        """Predict one unpadded action chunk from a preprocessed batch."""
        inputs = prepare_smolvla_inputs(batch, self.sample_noise(), self.config)
        actions = self.model(*inputs.as_model_args())
        return actions[:, :, : self.config.action_feature[0]]

    def _build_suffix_attention(
        self,
        image_masks: Tensor,
        language_mask: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Action Expert masks and positions, mirroring VLAFlowMatching.sample_actions."""
        chunk_size = self.config.chunk_size
        prefix_pad_mask = torch.cat(
            (
                image_masks.repeat_interleave(
                    self.config.image_tokens_per_camera, dim=1
                ),
                language_mask,
                torch.ones(1, 1, dtype=torch.bool),
            ),
            dim=1,
        )
        if prefix_pad_mask.shape != (1, self.config.prefix_length):
            raise ValueError(
                f"Prefix mask must have shape [1, {self.config.prefix_length}], "
                f"got {tuple(prefix_pad_mask.shape)}"
            )
        suffix_positions = torch.arange(chunk_size)
        suffix_causal_mask = (
            suffix_positions[None, :, None] >= suffix_positions[None, None, :]
        )
        cross_attention_mask = prefix_pad_mask[:, None, :].expand(-1, chunk_size, -1)
        self_attention_mask = torch.cat(
            (cross_attention_mask, suffix_causal_mask), dim=2
        )
        self_position_ids = prefix_pad_mask.sum(dim=1, keepdim=True) + suffix_positions
        return self_attention_mask, cross_attention_mask, self_position_ids


def prepare_smolvla_inputs(
    batch: Mapping[str, Tensor], noise: Tensor, config: SmolVLAConfig
) -> SmolVLAInputs:
    """Prepare one policy-preprocessed batch for static SmolVLA execution."""
    images = []
    for key in config.camera_keys:
        image = batch[key][:, -1] if batch[key].ndim == 5 else batch[key]
        if image.shape[1] != 3:
            raise ValueError(f"{key} must have three channels, got {image.shape[1]}")
        images.append(
            resize_with_pad(image.float(), config.image_size, config.image_size) * 2.0
            - 1.0
        )
    pixel_values = torch.stack(images, dim=1)
    image_masks = torch.ones(1, config.num_cameras, dtype=torch.bool)
    state = batch[config.state_key]
    state = state[:, -1] if state.ndim == 3 else state
    if state.shape[-1] > config.state_dim:
        raise ValueError(
            f"state width must be <= {config.state_dim}, got {state.shape[-1]}"
        )
    state = F.pad(state.float(), (0, config.state_dim - state.shape[-1]))
    language_mask = batch[config.language_mask_key].to(torch.bool)
    prefix_pad_mask = torch.cat(
        (
            image_masks.repeat_interleave(config.image_tokens_per_camera, dim=1),
            language_mask,
            torch.ones(1, 1, dtype=torch.bool),
        ),
        dim=1,
    )
    suffix_positions = torch.arange(config.chunk_size)
    suffix_causal_mask = (
        suffix_positions[None, :, None] >= suffix_positions[None, None, :]
    )
    cross_attention_mask = prefix_pad_mask[:, None, :].expand(-1, config.chunk_size, -1)
    self_attention_mask = torch.cat((cross_attention_mask, suffix_causal_mask), dim=2)
    return SmolVLAInputs(
        pixel_values=pixel_values,
        image_masks=image_masks,
        language_token_ids=batch[config.language_tokens_key].to(torch.int32),
        language_mask=language_mask,
        state=state,
        noise=noise,
        self_attention_mask=self_attention_mask,
        cross_attention_mask=cross_attention_mask,
        self_position_ids=prefix_pad_mask.sum(dim=1, keepdim=True) + suffix_positions,
    )


def resize_with_pad(images: Tensor, height: int, width: int) -> Tensor:
    """Resize without distortion and pad on the left and top."""
    current_height, current_width = images.shape[-2:]
    if (current_height, current_width) == (height, width):
        return images
    ratio = max(current_width / width, current_height / height)
    resized_height = int(current_height / ratio)
    resized_width = int(current_width / ratio)
    resized = F.interpolate(
        images,
        size=(resized_height, resized_width),
        mode="bilinear",
        align_corners=False,
    )
    return F.pad(resized, (width - resized_width, 0, height - resized_height, 0))
