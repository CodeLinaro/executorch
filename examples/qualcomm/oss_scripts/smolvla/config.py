"""Static SmolVLA topology and model configuration."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


# Vision encoder graph name
VISION_ENCODER_GRAPH_NAME = "vision_encoder"
# Prefix model graph name
PREFIX_MODEL_GRAPH_NAME = "prefix_model"
# Action expert graph name
ACTION_EXPERT_GRAPH_NAME = "action_expert"


@dataclass(frozen=True)
class SmolVLAConfig:
    model_name: str = "smolvla_libero"
    policy_repo_id: str = "lerobot/smolvla_libero"
    num_cameras: int = 2
    image_tokens_per_camera: int = 64
    language_tokens: int = 48
    state_dim: int = 32
    action_horizon: int = 50
    action_dim: int = 32
    prefix_layers: int = 16
    num_steps: int = 10

    @property
    def prefix_length(self) -> int:
        return self.num_cameras * self.image_tokens_per_camera + self.language_tokens + 1

    @property
    def pte_filenames(self) -> dict[str, str]:
        return {
            VISION_ENCODER_GRAPH_NAME: "smolvla_vision_encoder.pte",
            PREFIX_MODEL_GRAPH_NAME: "smolvla_prefix_model.pte",
            ACTION_EXPERT_GRAPH_NAME: "smolvla_action_expert.pte",
        }

    def create_prefix_model_args(self, vlm_config: Any) -> Any:
        from executorch.examples.models.llama.model_args import ModelArgs

        text_config = vlm_config.text_config
        rope_parameters = getattr(text_config, "rope_parameters", None)
        if rope_parameters is None:
            rope_theta = getattr(text_config, "rope_theta", 10000.0)
        else:
            rope_theta = rope_parameters["rope_theta"]
        return ModelArgs(
            dim=text_config.hidden_size,
            hidden_dim=text_config.intermediate_size,
            n_heads=text_config.num_attention_heads,
            n_kv_heads=text_config.num_key_value_heads,
            n_layers=self.prefix_layers,
            vocab_size=text_config.vocab_size,
            norm_eps=text_config.rms_norm_eps,
            rope_theta=rope_theta,
            max_context_len=self.prefix_length,
        )


@dataclass(frozen=True)
class SmolVLAExpertConfig:
    prefix_len: int
    suffix_len: int
    max_action_dim: int
    num_layers: int
    hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    norm_eps: float
    self_attn_every_n_layers: int
    min_period: float
    max_period: float

    def is_self_attention_layer(self, layer_idx: int) -> bool:
        return layer_idx % self.self_attn_every_n_layers == 0

    @classmethod
    def from_policy_config(
        cls,
        policy_config: Mapping[str, Any],
        prefix_len: int,
        *,
        text_config: Any,
    ) -> "SmolVLAExpertConfig":
        num_layers = policy_config["num_expert_layers"]
        if num_layers <= 0:
            num_layers = policy_config["num_vlm_layers"]
        hidden_size = int(
            text_config.hidden_size * policy_config["expert_width_multiplier"]
        )
        intermediate_size = int(2 * hidden_size / 3)
        intermediate_size = int(
            getattr(text_config, "ffn_dim_multiplier", 4) * intermediate_size
        )
        multiple_of = getattr(text_config, "multiple_of", 256)
        intermediate_size = multiple_of * (
            (intermediate_size + multiple_of - 1) // multiple_of
        )
        return cls(
            prefix_len=prefix_len,
            suffix_len=policy_config["chunk_size"],
            max_action_dim=policy_config["max_action_dim"],
            num_layers=num_layers,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_attention_heads=text_config.num_attention_heads,
            num_key_value_heads=text_config.num_key_value_heads,
            head_dim=text_config.head_dim,
            norm_eps=text_config.rms_norm_eps,
            self_attn_every_n_layers=policy_config["self_attn_every_n_layers"],
            min_period=policy_config["min_period"],
            max_period=policy_config["max_period"],
        )
