# Copyright (c) Qualcomm Innovation Center, Inc.
# All rights reserved
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import math
from collections.abc import Mapping

import torch
from executorch.examples.models.llama.rope import precompute_freqs_cis
from executorch.examples.qualcomm.robotics.policies.smolvla.config import (
    SmolVLAExpertConfig,
)
from torch import nn


def apply_rope(
    states: torch.Tensor, freqs_cos: torch.Tensor, freqs_sin: torch.Tensor
) -> torch.Tensor:
    dtype = states.dtype
    states = states.to(torch.float32)
    freqs_cos = freqs_cos[None, :, None, :]
    freqs_sin = freqs_sin[None, :, None, :]
    first, second = states.chunk(2, dim=-1)
    return torch.cat(
        (
            first * freqs_cos - second * freqs_sin,
            second * freqs_cos + first * freqs_sin,
        ),
        dim=-1,
    ).to(dtype)


class ExpertAttention(nn.Module):
    def __init__(self, config: SmolVLAExpertConfig, cross_attention: bool):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.enable_masked_softmax = config.enable_masked_softmax
        kv_input_dim = (
            config.num_key_value_heads * config.head_dim
            if cross_attention
            else config.hidden_size
        )
        kv_output_dim = config.num_key_value_heads * config.head_dim
        self.q_proj = nn.Linear(
            config.hidden_size, self.num_heads * config.head_dim, bias=False
        )
        self.k_proj = nn.Linear(kv_input_dim, kv_output_dim, bias=False)
        self.v_proj = nn.Linear(kv_input_dim, kv_output_dim, bias=False)
        self.o_proj = nn.Linear(
            self.num_heads * config.head_dim, config.hidden_size, bias=False
        )

    def _attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        groups = self.num_heads // self.num_key_value_heads
        key = key[:, :, :, None, :].expand(-1, -1, -1, groups, -1)
        key = key.reshape(key.shape[0], key.shape[1], self.num_heads, self.head_dim)
        value = value[:, :, :, None, :].expand(-1, -1, -1, groups, -1)
        value = value.reshape(
            value.shape[0], value.shape[1], self.num_heads, self.head_dim
        )
        scores = query.to(torch.float32).transpose(1, 2) @ key.to(
            torch.float32
        ).transpose(1, 2).transpose(2, 3)
        scores *= self.head_dim**-0.5
        if self.enable_masked_softmax:
            scores_min = torch.amin(scores, dim=-1, keepdim=True)
            scores = torch.where(mask[:, None, :, :], scores, scores_min - 20)
        else:
            scores = torch.where(
                mask[:, None, :, :], scores, torch.finfo(scores.dtype).min
            )
        probabilities = torch.softmax(scores, dim=-1).to(value.dtype)
        output = probabilities @ value.permute(0, 2, 1, 3)
        return output.permute(0, 2, 1, 3).reshape(
            output.shape[0], -1, self.num_heads * self.head_dim
        )

    def self_attention(
        self,
        hidden_states: torch.Tensor,
        prefix_key: torch.Tensor,
        prefix_value: torch.Tensor,
        mask: torch.Tensor,
        freqs_cos: torch.Tensor,
        freqs_sin: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, suffix_len, _ = hidden_states.shape
        query = self.q_proj(hidden_states).view(
            batch_size, suffix_len, self.num_heads, self.head_dim
        )
        key = self.k_proj(hidden_states).view(
            batch_size, suffix_len, self.num_key_value_heads, self.head_dim
        )
        value = self.v_proj(hidden_states).view(
            batch_size, suffix_len, self.num_key_value_heads, self.head_dim
        )
        query = apply_rope(query, freqs_cos, freqs_sin)
        key = apply_rope(key, freqs_cos, freqs_sin)
        prefix_key = prefix_key.permute(0, 3, 1, 2).to(key.dtype)
        prefix_value = prefix_value.permute(0, 2, 1, 3).to(value.dtype)
        return self.o_proj(
            self._attention(
                query,
                torch.cat((prefix_key, key), dim=1),
                torch.cat((prefix_value, value), dim=1),
                mask,
            )
        )

    def cross_attention(
        self,
        hidden_states: torch.Tensor,
        prefix_key: torch.Tensor,
        prefix_value: torch.Tensor,
        mask: torch.Tensor,
        freqs_cos: torch.Tensor,
        freqs_sin: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, suffix_len, _ = hidden_states.shape
        query = self.q_proj(hidden_states).view(
            batch_size, suffix_len, self.num_heads, self.head_dim
        )
        prefix_key = prefix_key.permute(0, 3, 1, 2)
        prefix_value = prefix_value.permute(0, 2, 1, 3)
        key = self.k_proj(prefix_key.reshape(batch_size, prefix_key.shape[1], -1))
        key = key.view(
            batch_size, prefix_key.shape[1], self.num_key_value_heads, self.head_dim
        )
        value = self.v_proj(prefix_value.reshape(batch_size, prefix_value.shape[1], -1))
        value = value.view(
            batch_size, prefix_value.shape[1], self.num_key_value_heads, self.head_dim
        )
        return self.o_proj(
            self._attention(apply_rope(query, freqs_cos, freqs_sin), key, value, mask)
        )


class ExpertMLP(nn.Module):
    def __init__(self, config: SmolVLAExpertConfig):
        super().__init__()
        self.gate_proj = nn.Linear(
            config.hidden_size, config.intermediate_size, bias=False
        )
        self.up_proj = nn.Linear(
            config.hidden_size, config.intermediate_size, bias=False
        )
        self.down_proj = nn.Linear(
            config.intermediate_size, config.hidden_size, bias=False
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.down_proj(
            torch.nn.functional.silu(self.gate_proj(hidden_states))
            * self.up_proj(hidden_states)
        )


class ExpertLayer(nn.Module):
    def __init__(self, config: SmolVLAExpertConfig, cross_attention: bool):
        super().__init__()
        self.self_attn = ExpertAttention(config, cross_attention)
        self.input_layernorm = nn.RMSNorm(config.hidden_size, eps=config.norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(
            config.hidden_size, eps=config.norm_eps
        )
        self.mlp = ExpertMLP(config)
        self.cross_attention = cross_attention

    def forward(
        self,
        hidden_states: torch.Tensor,
        prefix_key: torch.Tensor,
        prefix_value: torch.Tensor,
        mask: torch.Tensor,
        freqs_cos: torch.Tensor,
        freqs_sin: torch.Tensor,
    ) -> torch.Tensor:
        normalized = self.input_layernorm(hidden_states)
        attention = (
            self.self_attn.cross_attention(
                normalized, prefix_key, prefix_value, mask, freqs_cos, freqs_sin
            )
            if self.cross_attention
            else self.self_attn.self_attention(
                normalized, prefix_key, prefix_value, mask, freqs_cos, freqs_sin
            )
        )
        hidden_states = hidden_states + attention
        return hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))


class SmolVLAActionExpert(nn.Module):
    def __init__(self, config: SmolVLAExpertConfig):
        super().__init__()
        self.config = config
        self.action_in_proj = nn.Linear(config.max_action_dim, config.hidden_size)
        self.action_time_mlp_in = nn.Linear(config.hidden_size * 2, config.hidden_size)
        self.action_time_mlp_out = nn.Linear(config.hidden_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [
                ExpertLayer(config, not config.is_self_attention_layer(layer_idx))
                for layer_idx in range(config.num_layers)
            ]
        )
        self.norm = nn.RMSNorm(config.hidden_size, eps=config.norm_eps)
        self.action_out_proj = nn.Linear(config.hidden_size, config.max_action_dim)
        self.register_buffer(
            "cross_position_ids",
            torch.arange(config.suffix_len).unsqueeze(0),
            persistent=False,
        )
        fraction = torch.linspace(
            0.0,
            1.0,
            config.hidden_size // 2,
            dtype=torch.float32,
        )
        periods = (
            config.min_period * (config.max_period / config.min_period) ** fraction
        )
        times = torch.tensor(
            [1.0 - step / config.num_steps for step in range(config.num_steps)],
            dtype=torch.float32,
        )
        radians = times[:, None] * (2 * math.pi / periods)
        self.register_buffer(
            "time_embedding_table",
            torch.cat((torch.sin(radians), torch.cos(radians)), dim=-1),
            persistent=False,
        )
        freqs_cos, freqs_sin = precompute_freqs_cis(
            config.head_dim, config.prefix_len + config.suffix_len, 10_000
        )
        self.register_buffer("freqs_cos", freqs_cos, persistent=False)
        self.register_buffer("freqs_sin", freqs_sin, persistent=False)

    @classmethod
    def from_hf_policy(
        cls, config: SmolVLAExpertConfig, policy_state_dict: Mapping[str, torch.Tensor]
    ):
        model = cls(config)

        # Load action expert weight from huggingface
        action_expert_weight_from_hf = {
            (
                key.removeprefix("model.")
                if key.startswith("model.action_")
                else key.removeprefix("model.vlm_with_expert.lm_expert.")
            ): value
            for key, value in policy_state_dict.items()
            if key.startswith("model.action_")
            or key.startswith("model.vlm_with_expert.lm_expert.")
        }
        model.load_state_dict(action_expert_weight_from_hf)
        return model

    def get_example_inputs(self) -> tuple[torch.Tensor, ...]:
        keys = [
            torch.zeros(
                1,
                self.config.num_key_value_heads,
                self.config.head_dim,
                self.config.prefix_len,
            )
            for _ in range(self.config.num_layers)
        ]
        values = [
            torch.zeros(
                1,
                self.config.num_key_value_heads,
                self.config.prefix_len,
                self.config.head_dim,
            )
            for _ in range(self.config.num_layers)
        ]
        return (
            torch.zeros(1, self.config.suffix_len, self.config.max_action_dim),
            torch.zeros(1, dtype=torch.long),
            torch.ones(
                1,
                self.config.suffix_len,
                self.config.prefix_len + self.config.suffix_len,
                dtype=torch.bool,
            ),
            torch.ones(
                1, self.config.suffix_len, self.config.prefix_len, dtype=torch.bool
            ),
            torch.arange(
                self.config.prefix_len, self.config.prefix_len + self.config.suffix_len
            ).unsqueeze(0),
            *keys,
            *values,
        )

    def forward(
        self,
        x_t: torch.Tensor,
        step_index: torch.Tensor,
        self_attention_mask: torch.Tensor,
        cross_attention_mask: torch.Tensor,
        self_position_ids: torch.Tensor,
        *prefix_caches: torch.Tensor,
    ) -> torch.Tensor:
        action_embedding = self.action_in_proj(x_t)
        time_embedding = self.time_embedding_table[step_index]
        time_embedding = time_embedding.to(action_embedding.dtype)
        hidden_states = self.action_time_mlp_out(
            torch.nn.functional.silu(
                self.action_time_mlp_in(
                    torch.cat(
                        (
                            action_embedding,
                            time_embedding[:, None, :].expand_as(action_embedding),
                        ),
                        dim=2,
                    )
                )
            )
        )
        prefix_keys = prefix_caches[: self.config.num_layers]
        prefix_values = prefix_caches[self.config.num_layers :]
        self_freqs_cos = self.freqs_cos[self_position_ids[0]]
        self_freqs_sin = self.freqs_sin[self_position_ids[0]]
        cross_freqs_cos = self.freqs_cos[self.cross_position_ids[0]]
        cross_freqs_sin = self.freqs_sin[self.cross_position_ids[0]]
        for layer_idx, layer in enumerate(self.layers):
            freqs_cos, freqs_sin = (
                (cross_freqs_cos, cross_freqs_sin)
                if layer.cross_attention
                else (self_freqs_cos, self_freqs_sin)
            )
            hidden_states = layer(
                hidden_states,
                prefix_keys[layer_idx],
                prefix_values[layer_idx],
                cross_attention_mask if layer.cross_attention else self_attention_mask,
                freqs_cos,
                freqs_sin,
            )
        return self.action_out_proj(self.norm(hidden_states).to(torch.float32))


__all__ = [
    "apply_rope",
    "ExpertAttention",
    "ExpertMLP",
    "ExpertLayer",
    "SmolVLAActionExpert",
]
