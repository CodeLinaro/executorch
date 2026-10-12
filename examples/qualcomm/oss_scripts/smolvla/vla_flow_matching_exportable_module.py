"""Component ownership and export helpers for the SmolVLA flow-matching model."""

from __future__ import annotations

from typing import Optional
import torch
from torch import nn

from executorch.examples.qualcomm.oss_scripts.smolvla.config import (
    VISION_ENCODER_GRAPH_NAME,
    PREFIX_MODEL_GRAPH_NAME,
    ACTION_EXPERT_GRAPH_NAME,
)


class VLAFlowMatchingExportableModule(nn.Module):
    """Own eager and quantized SmolVLA components and component exports."""

    def __init__(
        self,
        model: nn.Module,
    ) -> None:
        super().__init__()
        self.model = model
        self.exported_modules: dict[str, torch.fx.GraphModule] = {}

    def forward(
        self,
        pixel_values: torch.Tensor,
        image_masks: torch.Tensor,
        language_token_ids: torch.Tensor,
        language_mask: torch.Tensor,
        state: torch.Tensor,
        noise: torch.Tensor,
        self_attention_mask: torch.Tensor,
        cross_attention_mask: torch.Tensor,
        self_position_ids: torch.Tensor,
    ) -> torch.Tensor:
        return self.model(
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

    def export(
        self,
    ) -> None:
        """Export the fixed eager Vision, Prefix, and Action Expert components."""
        self.exported_modules[VISION_ENCODER_GRAPH_NAME] = torch.export.export(
            self.model.vision_encoder,
            self.model.vision_encoder.get_example_inputs(),
            strict=True,
        ).module()
        
        self.exported_modules[PREFIX_MODEL_GRAPH_NAME] = torch.export.export(
            self.model.prefix_model,
            self.model.prefix_model.get_example_inputs(),
            strict=True,
        ).module()
        self.exported_modules[ACTION_EXPERT_GRAPH_NAME] = torch.export.export(
            self.model.action_expert,
            self.model.action_expert.get_example_inputs(),
            strict=True,
        ).module()
