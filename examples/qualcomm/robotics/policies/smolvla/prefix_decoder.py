# Copyright (c) Qualcomm Innovation Center, Inc.
# All rights reserved
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import math

from collections.abc import Mapping

import torch
from executorch.examples.models.llama.model_args import ModelArgs
from executorch.examples.models.llama.rope import precompute_freqs_cis
from executorch.examples.qualcomm.oss_scripts.llama.model.embedding import (
    TokenEmbedding,
)
from executorch.examples.qualcomm.oss_scripts.llama.model.static_llama import (
    LlamaDecoderLayer,
)
from executorch.examples.qualcomm.robotics.policies.smolvla.vision_encoder import (
    SmolVLMVisionEncoder,
)
from torch import nn


class SmolVLAPrefixDecoder(nn.Module):
    def __init__(self, config: ModelArgs):
        super().__init__()
        setattr(config, "enable_masked_softmax", True)
        self.layers = nn.ModuleList(
            [
                LlamaDecoderLayer(layer_idx, config, output_new_cache_only=True)
                for layer_idx in range(config.n_layers)
            ]
        )
        freqs_cos, freqs_sin = precompute_freqs_cis(
            config.head_dim,
            config.max_context_len,
            10_000,
            False,
            config.rope_scale_factor,
        )
        self.register_buffer("freqs_cos", freqs_cos, persistent=False)
        self.register_buffer("freqs_sin", freqs_sin, persistent=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        freqs_cos = self.freqs_cos[position_ids[0]]
        freqs_sin = self.freqs_sin[position_ids[0]]
        key_caches = []
        value_caches = []
        for layer in self.layers:
            hidden_states, key_cache, value_cache = layer(
                hidden_states,
                freqs_cos=freqs_cos,
                freqs_sin=freqs_sin,
                atten_mask=attention_mask,
                k_caches=None,
                v_caches=None,
            )
            key_caches.extend(key_cache)
            value_caches.extend(value_cache)
        return tuple(key_caches + value_caches)


class SmolVLAEmbeddingModel(nn.Module):
    batch_size = 1
    num_cameras = 2
    image_tokens_per_camera = 64
    language_tokens = 48
    state_tokens = 1
    state_size = 32
    hidden_size = 960
    prefix_length = (
        num_cameras * image_tokens_per_camera + language_tokens + state_tokens
    )

    def __init__(
        self,
        vision_encoder: SmolVLMVisionEncoder,
        config: ModelArgs,
        use_i64_token: bool = False,
    ):
        super().__init__()
        if config.dim != self.hidden_size:
            raise ValueError(
                f"SmolVLA embeddings require hidden size {self.hidden_size}, got {config.dim}"
            )
        self.vision_encoder = vision_encoder
        self.token_embedding = TokenEmbedding(
            nn.Embedding(config.vocab_size, config.dim),
            self.batch_size,
            self.language_tokens,
            config.vocab_size,
            config.dim,
            use_i64_token,
        )
        self.state_proj = nn.Linear(self.state_size, config.dim)

    @classmethod
    def from_hf_policy(
        cls,
        vlm_config,
        config: ModelArgs,
        policy_state_dict: Mapping[str, torch.Tensor],
    ):
        model = cls(
            SmolVLMVisionEncoder.from_hf_policy(vlm_config, policy_state_dict),
            config,
        )
        model.token_embedding.load_state_dict(
            {
                "input_embedding_module.weight": policy_state_dict[
                    "model.vlm_with_expert.vlm.model.text_model.embed_tokens.weight"
                ]
            }
        )
        model.state_proj.load_state_dict(
            {
                "weight": policy_state_dict["model.state_proj.weight"],
                "bias": policy_state_dict["model.state_proj.bias"],
            }
        )
        return model

    def get_example_inputs(self) -> tuple[torch.Tensor, ...]:
        token_dtype = torch.int64 if self.token_embedding.use_i64_token else torch.int32
        return (
            torch.randn(
                self.batch_size,
                self.num_cameras,
                3,
                self.vision_encoder.img_resized_h,
                self.vision_encoder.img_resized_w,
            ),
            torch.zeros(self.batch_size, self.language_tokens, dtype=token_dtype),
            torch.zeros(self.batch_size, self.state_size),
        )

    def forward(
        self,
        pixel_values: torch.Tensor,
        language_token_ids: torch.Tensor,
        state: torch.Tensor,
    ) -> torch.Tensor:
        image_embeddings = torch.stack(
            [
                self.vision_encoder(pixel_values[:, camera])
                for camera in range(self.num_cameras)
            ],
            dim=1,
        ).reshape(
            self.batch_size,
            self.num_cameras * self.image_tokens_per_camera,
            self.hidden_size,
        )
        image_embeddings = image_embeddings * math.sqrt(self.hidden_size)
        language_embeddings = self.token_embedding(language_token_ids)
        language_embeddings = language_embeddings * math.sqrt(self.hidden_size)
        state_embeddings = self.state_proj(state).unsqueeze(1)
        return torch.cat(
            (image_embeddings, language_embeddings, state_embeddings), dim=1
        )


class SmolVLAPrefixModel(nn.Module):
    batch_size = SmolVLAEmbeddingModel.batch_size
    prefix_length = SmolVLAEmbeddingModel.prefix_length
    hidden_size = SmolVLAEmbeddingModel.hidden_size
    padding_mask_value = -255.0

    def __init__(self, config: ModelArgs):
        super().__init__()
        if config.n_layers != 16:
            raise ValueError(
                f"SmolVLA Prefix requires 16 decoder layers, got {config.n_layers}"
            )
        if config.dim != self.hidden_size:
            raise ValueError(
                f"SmolVLA Prefix requires hidden size {self.hidden_size}, got {config.dim}"
            )
        if config.max_context_len < self.prefix_length:
            raise ValueError(
                f"max_context_len must be at least {self.prefix_length}, got {config.max_context_len}"
            )
        self.decoder = SmolVLAPrefixDecoder(config)

    @classmethod
    def from_hf_policy(
        cls, config: ModelArgs, policy_state_dict: Mapping[str, torch.Tensor]
    ):
        model = cls(config)
        text_policy_prefix = "model.vlm_with_expert.vlm.model.text_model."
        layer_weights = {
            "self_attn.k_proj.weight": "attention.wk.weight",
            "self_attn.q_proj.weight": "attention.wq.weight",
            "self_attn.v_proj.weight": "attention.wv.weight",
            "self_attn.o_proj.weight": "attention.wo.weight",
            "input_layernorm.weight": "attention_norm.weight",
            "post_attention_layernorm.weight": "ffn_norm.weight",
            "mlp.gate_proj.weight": "feed_forward.w1.weight",
            "mlp.down_proj.weight": "feed_forward.w2.weight",
            "mlp.up_proj.weight": "feed_forward.w3.weight",
        }
        model.load_state_dict(
            {
                f"decoder.layers.{layer}.{target}": policy_state_dict[
                    f"{text_policy_prefix}layers.{layer}.{source}"
                ]
                for layer in range(config.n_layers)
                for source, target in layer_weights.items()
            }
        )
        return model

    @classmethod
    def attention_inputs(
        cls, image_masks: torch.Tensor, language_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Prefix additive mask and RoPE positions; the device runner mirrors this."""
        embedding = SmolVLAEmbeddingModel
        batch_size = image_masks.shape[0]
        image_mask = image_masks.repeat_interleave(
            embedding.image_tokens_per_camera, dim=1
        )
        state_mask = torch.ones(
            batch_size,
            embedding.state_tokens,
            dtype=torch.bool,
            device=image_masks.device,
        )
        pad_mask = torch.cat((image_mask, language_mask, state_mask), dim=1)
        group_ids = torch.cat(
            (
                torch.zeros(
                    batch_size,
                    cls.prefix_length - embedding.state_tokens,
                    dtype=torch.int32,
                    device=image_masks.device,
                ),
                torch.ones(
                    batch_size,
                    embedding.state_tokens,
                    dtype=torch.int32,
                    device=image_masks.device,
                ),
            ),
            dim=1,
        )
        groups = torch.cumsum(group_ids, dim=1)
        attention_mask = (groups[:, None, :] <= groups[:, :, None]) & (
            pad_mask[:, None, :] & pad_mask[:, :, None]
        )
        additive_attention_mask = torch.where(
            attention_mask, 0.0, cls.padding_mask_value
        ).to(torch.float32)
        position_ids = (torch.cumsum(pad_mask.to(torch.int32), dim=1) - 1).to(
            torch.int32
        )
        return additive_attention_mask, position_ids

    @classmethod
    def get_example_inputs(cls) -> tuple[torch.Tensor, ...]:
        return (
            torch.zeros(cls.batch_size, cls.prefix_length, cls.hidden_size),
            *cls.attention_inputs(
                torch.ones(
                    cls.batch_size, SmolVLAEmbeddingModel.num_cameras, dtype=torch.bool
                ),
                torch.ones(
                    cls.batch_size,
                    SmolVLAEmbeddingModel.language_tokens,
                    dtype=torch.bool,
                ),
            ),
        )

    def forward(
        self,
        prefix_embeddings: torch.Tensor,
        additive_attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        return self.decoder(prefix_embeddings, additive_attention_mask, position_ids)
