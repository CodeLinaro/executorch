"""Pure SmolVLA policy state-dict conversion functions."""

from __future__ import annotations

from collections.abc import Mapping

import torch

_POLICY_PREFIX = "model.vlm_with_expert.vlm.model.text_model."
_VISION_POLICY_PREFIX = "model.vlm_with_expert.vlm.model."
_TEXT_TO_PREFIX = {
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


def to_prefix_model(
    state_dict: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Convert policy weights consumed by the 16-layer Prefix model."""
    converted: dict[str, torch.Tensor] = {}
    for key, value in state_dict.items():
        if key == "model.state_proj.weight":
            converted["state_proj.weight"] = value
        elif key == "model.state_proj.bias":
            converted["state_proj.bias"] = value
        elif key.startswith(_POLICY_PREFIX):
            text_key = key.removeprefix(_POLICY_PREFIX)
            for source, target in _TEXT_TO_PREFIX.items():
                if "{}" not in source:
                    if text_key == source:
                        converted[target] = value
                    continue
                prefix, suffix = source.split("{}")
                if text_key.startswith(prefix) and text_key.endswith(suffix):
                    layer = text_key[len(prefix) : -len(suffix)]
                    if layer.isdigit() and int(layer) < 16:
                        converted[target.format(layer)] = value
                    break
    return converted


def to_vision_encoder(
    state_dict: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Convert policy weights consumed by the Vision encoder."""
    return {
        key.removeprefix(_VISION_POLICY_PREFIX): value
        for key, value in state_dict.items()
        if key.startswith(_VISION_POLICY_PREFIX + "vision_model.")
        or key.startswith(_VISION_POLICY_PREFIX + "connector.")
    }


def to_action_expert(
    state_dict: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Convert policy weights consumed by the flow-matching Action Expert."""
    return {
        (
            key.removeprefix("model.")
            if key.startswith("model.action_")
            else key.removeprefix("model.vlm_with_expert.lm_expert.")
        ): value
        for key, value in state_dict.items()
        if key.startswith("model.action_")
        or key.startswith("model.vlm_with_expert.lm_expert.")
    }


__all__ = ["to_action_expert", "to_prefix_model", "to_vision_encoder"]
