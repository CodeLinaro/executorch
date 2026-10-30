# Copyright (c) Qualcomm Innovation Center, Inc.
# All rights reserved
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import torch
from torch import nn
from torch import Tensor
import torch.nn.functional as F
from safetensors.torch import load_file
from huggingface_hub import hf_hub_download
from executorch.examples.qualcomm.robotics.policies.smolvla.vision_encoder import SmolVLMVisionEncoder
from executorch.examples.qualcomm.robotics.policies.smolvla.prefix_decoder import SmolVLAPrefixModel
from executorch.examples.qualcomm.robotics.policies.smolvla.action_expert import SmolVLAActionExpert
from executorch.examples.qualcomm.robotics.policies.smolvla.config import SmolVLAConfig


class SmolVLAFlowMatching(nn.Module):
    def __init__(
        self,
        vision_encoder: nn.Module,
        prefix_model: nn.Module,
        action_expert: nn.Module,
        *,
        num_steps: int = 10,
    ) -> None:
        super().__init__()
        if num_steps <= 0:
            raise ValueError(f"num_steps must be positive, got {num_steps}")
        self.vision_encoder = vision_encoder
        self.prefix_model = prefix_model
        self.action_expert = action_expert
        self.num_steps = num_steps

    @classmethod
    def from_hf_policy(
        cls,
        repo_id,
    ):  
        # Load weight from huggingface
        state_dict = load_file(hf_hub_download(repo_id, "model.safetensors"))
        
        # Get SmolVLA and VLM config
        config = SmolVLAConfig.from_hf_policy(repo_id)
        vlm_config = config.vlm_config
        
        # Load vision encoder from huggingface
        vision_encoder = SmolVLMVisionEncoder.from_hf_policy(
            vlm_config, 
            policy_state_dict=state_dict,
        )
        vision_encoder.to(torch.float32).eval()

        # Load prefix decoder from huggingface
        prefix_model = SmolVLAPrefixModel.from_hf_policy(
            config.create_prefix_model_args(vlm_config),
            policy_state_dict=state_dict,
        )
        prefix_model.to(torch.float32).eval()
        
        # Load action expert weight from huggingface
        action_expert = SmolVLAActionExpert.from_hf_policy(
            config.create_action_expert_config(),
            policy_state_dict=state_dict,
        )
        action_expert.to(torch.float32).eval()
        
        return cls(
            vision_encoder=vision_encoder,
            prefix_model=prefix_model,
            action_expert=action_expert,
            num_steps=config.num_steps
        )
        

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
        camera_embeddings = torch.stack(
            [self.vision_encoder(pixel_values[:, camera]) for camera in range(2)], dim=1
        )
        prefix_caches = tuple(
            self.prefix_model(
                camera_embeddings,
                image_masks,
                language_token_ids,
                language_mask,
                state,
            )
        )
        if len(prefix_caches) != 32:
            raise ValueError(
                f"Prefix model must return 32 K/V tensors, got {len(prefix_caches)}"
            )
        if not all(isinstance(cache, torch.Tensor) for cache in prefix_caches):
            raise ValueError("Prefix model must return 32 K/V tensors")

        actions = noise
        for step in range(self.num_steps):
            timestep = torch.full(
                (actions.shape[0],),
                1.0 - step / self.num_steps,
                dtype=torch.float32,
                device=actions.device,
            )
            velocity = self.action_expert(
                actions,
                timestep,
                self_attention_mask,
                cross_attention_mask,
                self_position_ids,
                *prefix_caches,
            )
            if not isinstance(velocity, torch.Tensor) or velocity.shape != actions.shape:
                shape = getattr(velocity, "shape", None)
                raise ValueError(
                    f"Action Expert must return {tuple(actions.shape)}, got {shape}"
                )
            actions = actions - velocity / self.num_steps

        if not isinstance(actions, torch.Tensor):
            raise RuntimeError("SmolVLA flow matching must return a torch.Tensor")
        if actions.dtype is not torch.float32 or tuple(actions.shape) != (1, 50, 32):
            raise ValueError(
                "SmolVLA flow matching must return float32 [1, 50, 32], "
                f"got {actions.dtype} {tuple(actions.shape)}"
            )
        if not torch.isfinite(actions).all():
            raise RuntimeError("SmolVLA flow matching returned non-finite actions")
        return actions
