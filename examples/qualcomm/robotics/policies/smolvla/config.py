"""Static SmolVLA topology and model configuration."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from huggingface_hub import hf_hub_download
from transformers import AutoConfig


# Embedding model graph name
EMBEDDING_MODEL_GRAPH_NAME = "embedding_model"
# Prefix model graph name
PREFIX_MODEL_GRAPH_NAME = "prefix_model"
# Action expert graph name
ACTION_EXPERT_GRAPH_NAME = "action_expert"
MULTI_METHOD_PTE_FILENAME = "smolvla_multi_method.pte"


@dataclass(frozen=True)
class SmolVLAConfig:
    # Read from the checkpoint config.json by from_hf_policy().
    policy_repo_id: str
    policy_config: Mapping[str, Any]
    image_size: int
    language_tokens: int
    state_dim: int
    chunk_size: int
    max_action_dim: int
    action_feature: tuple[int, ...]
    num_steps: int
    vlm_model_name: str

    num_cameras: int = 2
    image_tokens_per_camera: int = 64
    prefix_layers: int = 16
    camera_keys: tuple[str, ...] = (
        "observation.images.camera1",
        "observation.images.camera2",
    )
    state_key: str = "observation.state"
    language_tokens_key: str = "observation.language.tokens"
    language_mask_key: str = "observation.language.attention_mask"

    @classmethod
    def from_hf_policy(cls, repo_id: str) -> "SmolVLAConfig":
        with open(hf_hub_download(repo_id, "config.json")) as file:
            policy_config = json.load(file)
        image_width, image_height = policy_config["resize_imgs_with_padding"]
        if image_width != image_height:
            raise ValueError(
                "SmolVLA export expects square resize_imgs_with_padding, "
                f"got {policy_config['resize_imgs_with_padding']}"
            )
        return cls(
            policy_repo_id=repo_id,
            policy_config=policy_config,
            image_size=image_width,
            language_tokens=policy_config["tokenizer_max_length"],
            state_dim=policy_config["max_state_dim"],
            chunk_size=policy_config["chunk_size"],
            max_action_dim=policy_config["max_action_dim"],
            action_feature=tuple(policy_config["output_features"]["action"]["shape"]),
            num_steps=policy_config["num_steps"],
            vlm_model_name=policy_config["vlm_model_name"],
        )

    @property
    def vlm_config(self) -> Any:
        return AutoConfig.from_pretrained(self.vlm_model_name)

    @property
    def prefix_length(self) -> int:
        return (
            self.num_cameras * self.image_tokens_per_camera + self.language_tokens + 1
        )

    @property
    def multi_method_pte_filename(self) -> str:
        return MULTI_METHOD_PTE_FILENAME

    def create_action_expert_config(self) -> "SmolVLAExpertConfig":
        return SmolVLAExpertConfig.from_policy_config(
            self.policy_config,
            self.prefix_length,
            text_config=self.vlm_config.text_config,
        )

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
    num_steps: int
    enable_masked_softmax: bool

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
            num_steps=policy_config["num_steps"],
            enable_masked_softmax=True,
        )
