# Copyright (c) Qualcomm Innovation Center, Inc.
# All rights reserved
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import math

import torch

from collections.abc import Mapping
from executorch.examples.models.llama.model_args import ModelArgs
from executorch.examples.models.llama.rope import precompute_freqs_cis
from executorch.examples.qualcomm.oss_scripts.llama.model.embedding import (
    TokenEmbedding,
)
from executorch.examples.qualcomm.oss_scripts.llama.model.static_llama import (
    LlamaDecoderLayer,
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


class SmolVLAPrefixModel(nn.Module):
    batch_size = 1
    num_cameras = 2
    image_tokens_per_camera = 64
    language_tokens = 48
    state_tokens = 1
    prefix_length = num_cameras * image_tokens_per_camera + language_tokens + state_tokens
    padding_mask_value = -255.0

    def __init__(self, config: ModelArgs, use_i64_token: bool = False):
        super().__init__()
        if config.n_layers != 16:
            raise ValueError(
                f"SmolVLA Prefix requires 16 decoder layers, got {config.n_layers}"
            )
        if config.dim != 960:
            raise ValueError(
                f"SmolVLA Prefix requires hidden size 960, got {config.dim}"
            )
        if config.max_context_len < self.prefix_length:
            raise ValueError(
                f"max_context_len must be at least {self.prefix_length}, got {config.max_context_len}"
            )
        self.token_embedding = TokenEmbedding(
            nn.Embedding(config.vocab_size, config.dim),
            self.batch_size,
            self.language_tokens,
            config.vocab_size,
            config.dim,
            use_i64_token,
        )
        self.state_proj = nn.Linear(32, config.dim)
        self.decoder = SmolVLAPrefixDecoder(config)


    @classmethod
    def from_hf_policy(cls, config: ModelArgs, policy_state_dict: Mapping[str, torch.Tensor]):
        model = cls(config)
        
        # Load vision encoder weight from huggingface
        prefix_decoder_name = "model.vlm_with_expert.vlm.model.text_model."
        prefix_decoder_from_hf = {
            "embed_tokens.weight": "token_embedding.input_embedding_module.weight",
            "layers.{}.self_attn.k_proj.weight": "decoder.layers.{}.attention.wk.weight",
            "layers.{}.self_attn.q_proj.weight": "decoder.layers.{}.attention.wq.weight",
            "layers.{}.self_attn.v_proj.weight": "decoder.layers.{}.attention.wv.weight",
            "layers.{}.self_attn.o_proj.weight": "decoder.layers.{}.attention.wo.weight",
            "layers.{}.input_layernorm.weight": "decoder.layers.{}.attention_norm.weight",
            "layers.{}.post_attention_layernorm.weight": "decoder.layers.{}.ffn_norm.weight",
            "layers.{}.mlp.gate_proj.weight": "decoder.layers.{}.feed_forward.w1.weight",
            "layers.{}.mlp.down_proj.weight": "decoder.layers.{}.feed_forward.w2.weight",
            "layers.{}.mlp.up_proj.weight": "decoder.layers.{}.feed_forward.w3.weight",
        }
        
        prefix_decoder_weight_from_hf: dict[str, torch.Tensor] = {}
        for key, value in policy_state_dict.items():
            if key == "model.state_proj.weight":
                prefix_decoder_weight_from_hf["state_proj.weight"] = value
            elif key == "model.state_proj.bias":
                prefix_decoder_weight_from_hf["state_proj.bias"] = value
            elif key.startswith(prefix_decoder_name):
                text_key = key.removeprefix(prefix_decoder_name)
                for source, target in prefix_decoder_from_hf.items():
                    if "{}" not in source:
                        if text_key == source:
                            prefix_decoder_weight_from_hf[target] = value
                        continue
                    prefix, suffix = source.split("{}")
                    if text_key.startswith(prefix) and text_key.endswith(suffix):
                        layer = text_key[len(prefix) : -len(suffix)]
                        if layer.isdigit() and int(layer) < 16:
                            prefix_decoder_weight_from_hf[target.format(layer)] = value
                        break
        model.load_state_dict(
            prefix_decoder_weight_from_hf
        )
        return model

    @classmethod
    def get_example_inputs(
        cls, use_i64_token: bool = False
    ) -> tuple[torch.Tensor, ...]:
        token_dtype = torch.int64 if use_i64_token else torch.int32
        return (
            torch.zeros(
                cls.batch_size,
                cls.num_cameras,
                cls.image_tokens_per_camera,
                960,
            ),
            torch.ones(cls.batch_size, cls.num_cameras, dtype=torch.bool),
            torch.zeros(cls.batch_size, cls.language_tokens, dtype=token_dtype),
            torch.ones(cls.batch_size, cls.language_tokens, dtype=torch.bool),
            torch.zeros(cls.batch_size, 32),
        )

    def forward(
        self,
        image_embeddings: torch.Tensor,
        image_masks: torch.Tensor,
        language_token_ids: torch.Tensor,
        language_mask: torch.Tensor,
        state: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        batch_size = image_embeddings.shape[0]
        image_embeddings = image_embeddings.reshape(
            batch_size, self.num_cameras * self.image_tokens_per_camera, -1
        )
        image_embeddings = image_embeddings * math.sqrt(image_embeddings.shape[-1])
        language_embeddings = self.token_embedding(language_token_ids)
        language_embeddings = language_embeddings * math.sqrt(language_embeddings.shape[-1])
        state_embeddings = self.state_proj(state).unsqueeze(1)
        prefix_embeddings = torch.cat(
            (image_embeddings, language_embeddings, state_embeddings), dim=1
        )
        image_mask = image_masks.repeat_interleave(self.image_tokens_per_camera, dim=1)
        state_mask = torch.ones(
            batch_size, self.state_tokens, dtype=torch.bool, device=state.device
        )
        pad_mask = torch.cat((image_mask, language_mask, state_mask), dim=1)
        group_ids = torch.cat(
            (
                torch.zeros(
                    batch_size,
                    self.prefix_length - self.state_tokens,
                    dtype=torch.int32,
                    device=state.device,
                ),
                torch.ones(
                    batch_size,
                    self.state_tokens,
                    dtype=torch.int32,
                    device=state.device,
                ),
            ),
            dim=1,
        )
        groups = torch.cumsum(group_ids, dim=1)
        attention_mask = (groups[:, None, :] <= groups[:, :, None]) & (
            pad_mask[:, None, :] & pad_mask[:, :, None]
        )
        additive_attention_mask = torch.where(
            attention_mask, 0.0, self.padding_mask_value
        ).to(prefix_embeddings.dtype)
        position_ids = torch.cumsum(pad_mask.to(torch.int32), dim=1) - 1
        return self.decoder(
            prefix_embeddings,
            additive_attention_mask,
            position_ids,
        )
