import torch

from executorch.examples.qualcomm.robotics.policies.smolvla.config import (
    ACTION_EXPERT_GRAPH_NAME,
    EMBEDDING_MODEL_GRAPH_NAME,
    PREFIX_MODEL_GRAPH_NAME,
)
from torch import nn


class VLAFlowMatchingExportableModule(nn.Module):
    """Own eager and quantized components and component exports."""

    def __init__(
        self,
        model: nn.Module,
    ) -> None:
        super().__init__()
        self.model = model
        self.exported_modules: dict[str, torch.fx.GraphModule] = {}

    # def forward(
    #     self,
    #     pixel_values: torch.Tensor,
    #     image_masks: torch.Tensor,
    #     language_token_ids: torch.Tensor,
    #     language_mask: torch.Tensor,
    #     state: torch.Tensor,
    #     noise: torch.Tensor,
    #     self_attention_mask: torch.Tensor,
    #     cross_attention_mask: torch.Tensor,
    #     self_position_ids: torch.Tensor,
    # ) -> torch.Tensor:
    #     return self.model(
    #         pixel_values,
    #         image_masks,
    #         language_token_ids,
    #         language_mask,
    #         state,
    #         noise,
    #         self_attention_mask,
    #         cross_attention_mask,
    #         self_position_ids,
    #     )

    def export(
        self,
    ) -> None:
        self.exported_modules[EMBEDDING_MODEL_GRAPH_NAME] = torch.export.export(
            self.model.embedding_model,
            self.model.embedding_model.get_example_inputs(),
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
