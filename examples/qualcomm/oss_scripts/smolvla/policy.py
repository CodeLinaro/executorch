"""Concrete host-side SmolVLA policy orchestration."""

from __future__ import annotations

import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Union

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .module.smolvla_flow_matching import SmolVLAFlowMatching, SmolVLAInputs
from .vla_flow_matching_exportable_module import VLAFlowMatchingExportableModule

if TYPE_CHECKING:
    from executorch.backends.qualcomm.export_utils import QnnConfig


_CAMERA_KEYS = (
    "observation.images.camera1",
    "observation.images.camera2",
)
_LANGUAGE_TOKENS_KEY = "observation.language.tokens"
_LANGUAGE_MASK_KEY = "observation.language.attention_mask"
_STATE_KEY = "observation.state"
_IMAGE_MASKS_KEY = "image_masks"
_NOISE_KEY = "noise"

_NUM_CAMERAS = 2
_IMAGE_TOKENS_PER_CAMERA = 64
_LANGUAGE_TOKENS = 48
_PREFIX_STATE_TOKENS = 1
_PREFIX_LENGTH = (
    _NUM_CAMERAS * _IMAGE_TOKENS_PER_CAMERA + _LANGUAGE_TOKENS + _PREFIX_STATE_TOKENS
)
_IMAGE_SIZE = 512
_STATE_DIM = 32
_ACTION_HORIZON = 50
_ACTION_DIM = 32

_VISION_INPUT_SHAPE = (1, 3, 512, 512)
_VISION_OUTPUT_SHAPE = (1, 64, 960)
_PREFIX_IMAGE_EMBEDDINGS_SHAPE = (1, 2, 64, 960)
_PREFIX_IMAGE_MASKS_SHAPE = (1, 2)
_PREFIX_LANGUAGE_TOKENS_SHAPE = (1, 48)
_PREFIX_STATE_SHAPE = (1, 32)
_PREFIX_KEY_SHAPE = (1, 5, 64, 177)
_PREFIX_VALUE_SHAPE = (1, 5, 177, 64)
_ACTIONS_SHAPE = (1, 50, 32)
_TIMESTEP_SHAPE = (1,)
_SELF_ATTENTION_MASK_SHAPE = (1, 50, 227)
_CROSS_ATTENTION_MASK_SHAPE = (1, 50, 177)
_SELF_POSITION_IDS_SHAPE = (1, 50)
_PREFIX_CACHE_COUNT = 32
_PREFIX_LAYER_COUNT = 16
_PTE_FILENAMES = {
    "vision_encoder": "smolvla_vision_encoder.pte",
    "prefix_model": "smolvla_prefix_model.pte",
    "action_expert": "smolvla_action_expert.pte",
}


def resize_with_pad(
    images: torch.Tensor,
    height: int = _IMAGE_SIZE,
    width: int = _IMAGE_SIZE,
) -> torch.Tensor:
    """Resize without distortion and pad on the left and top."""
    if images.ndim != 4:
        raise ValueError(f"Expected images [B, C, H, W], got {tuple(images.shape)}")
    current_height, current_width = images.shape[-2:]
    if current_height <= 0 or current_width <= 0:
        raise ValueError("Image height and width must be positive")
    if (current_height, current_width) == (height, width):
        return images

    ratio = max(current_width / width, current_height / height)
    resized_height = int(current_height / ratio)
    resized_width = int(current_width / ratio)
    if resized_height <= 0 or resized_width <= 0:
        raise ValueError("Image is too small to resize to the fixed input shape")
    resized = F.interpolate(
        images,
        size=(resized_height, resized_width),
        mode="bilinear",
        align_corners=False,
    )
    return F.pad(
        resized,
        (width - resized_width, 0, height - resized_height, 0),
    )


class _SmolVLAPolicyBase:
    """Own shared request preparation for all fixed SmolVLA execution policies."""

    model: Union[SmolVLAFlowMatching, VLAFlowMatchingExportableModule]

    def prepare_inputs(
        self, observation: Mapping[str, torch.Tensor]
    ) -> SmolVLAInputs:
        """Validate and prepare one unchanged socket observation mapping."""
        if not isinstance(observation, Mapping):
            raise ValueError("SmolVLA observation must be a mapping")

        required_keys = (
            *_CAMERA_KEYS,
            _STATE_KEY,
            _LANGUAGE_TOKENS_KEY,
            _LANGUAGE_MASK_KEY,
        )
        missing = [key for key in required_keys if key not in observation]
        if missing:
            raise ValueError(f"Missing required SmolVLA observation keys: {missing}")

        camera_images = []
        batch_size: int | None = None
        for key in _CAMERA_KEYS:
            image = observation[key]
            if not isinstance(image, torch.Tensor):
                raise ValueError(f"{key} must be a torch.Tensor")
            if image.ndim == 5:
                if image.shape[1] <= 0:
                    raise ValueError(f"{key} must contain at least one temporal frame")
                image = image[:, -1]
            elif image.ndim != 4:
                raise ValueError(
                    f"{key} must have shape [B, C, H, W] or [B, T, C, H, W], got "
                    f"{tuple(image.shape)}"
                )
            if image.shape[1] != 3:
                raise ValueError(f"{key} must have three channels, got {image.shape[1]}")
            if batch_size is None:
                batch_size = image.shape[0]
            elif image.shape[0] != batch_size:
                raise ValueError("SmolVLA camera tensors must share batch size")
            camera_images.append(resize_with_pad(image.float()) * 2.0 - 1.0)

        assert batch_size is not None
        if batch_size != 1:
            raise ValueError(f"SmolVLA supports static batch size 1, got {batch_size}")
        if camera_images[0].shape != camera_images[1].shape:
            raise ValueError("SmolVLA camera tensors must share shape")
        pixel_values = torch.stack(camera_images, dim=1)

        image_masks = observation.get(_IMAGE_MASKS_KEY)
        if image_masks is None:
            image_masks = torch.ones(
                batch_size, _NUM_CAMERAS, dtype=torch.bool, device=pixel_values.device
            )
        elif not isinstance(image_masks, torch.Tensor) or image_masks.shape != (
            batch_size,
            _NUM_CAMERAS,
        ):
            shape = getattr(image_masks, "shape", None)
            raise ValueError(
                f"image_masks must have shape [{batch_size}, {_NUM_CAMERAS}], got {shape}"
            )
        else:
            image_masks = image_masks.to(device=pixel_values.device, dtype=torch.bool)

        token_ids = observation[_LANGUAGE_TOKENS_KEY]
        language_mask = observation[_LANGUAGE_MASK_KEY]
        if not isinstance(token_ids, torch.Tensor) or not isinstance(
            language_mask, torch.Tensor
        ):
            raise ValueError("Language tokens and mask must be torch.Tensor values")
        if token_ids.shape != (batch_size, _LANGUAGE_TOKENS):
            raise ValueError(
                f"language tokens must have shape [{batch_size}, {_LANGUAGE_TOKENS}], got "
                f"{tuple(token_ids.shape)}"
            )
        if language_mask.shape != (batch_size, _LANGUAGE_TOKENS):
            raise ValueError(
                f"language mask must have shape [{batch_size}, {_LANGUAGE_TOKENS}], got "
                f"{tuple(language_mask.shape)}"
            )
        language_token_ids = token_ids.to(device=pixel_values.device, dtype=torch.int32)
        language_mask = language_mask.to(device=pixel_values.device, dtype=torch.bool)

        state = observation[_STATE_KEY]
        if not isinstance(state, torch.Tensor):
            raise ValueError("state must be a torch.Tensor")
        if state.ndim == 3:
            if state.shape[1] <= 0:
                raise ValueError("state must contain at least one temporal frame")
            state = state[:, -1]
        elif state.ndim != 2:
            raise ValueError(
                f"state must have shape [B, D] or [B, T, D], got {tuple(state.shape)}"
            )
        if state.shape[0] != batch_size or state.shape[1] > _STATE_DIM:
            raise ValueError(
                f"state must have shape [{batch_size}, <= {_STATE_DIM}], got "
                f"{tuple(state.shape)}"
            )
        state = F.pad(
            state.float().to(pixel_values.device), (0, _STATE_DIM - state.shape[1])
        )

        noise = observation.get(_NOISE_KEY)
        if noise is None:
            noise = torch.randn(
                batch_size,
                _ACTION_HORIZON,
                _ACTION_DIM,
                dtype=torch.float32,
                device=pixel_values.device,
            )
        elif not isinstance(noise, torch.Tensor) or noise.shape != (
            batch_size,
            _ACTION_HORIZON,
            _ACTION_DIM,
        ):
            shape = getattr(noise, "shape", None)
            raise ValueError(
                f"noise must have shape [{batch_size}, {_ACTION_HORIZON}, "
                f"{_ACTION_DIM}], got {shape}"
            )
        else:
            noise = noise.float().to(pixel_values.device)

        prefix_pad_mask = torch.cat(
            (
                image_masks.repeat_interleave(_IMAGE_TOKENS_PER_CAMERA, dim=1),
                language_mask,
                torch.ones(
                    batch_size,
                    _PREFIX_STATE_TOKENS,
                    dtype=torch.bool,
                    device=noise.device,
                ),
            ),
            dim=1,
        )
        if prefix_pad_mask.shape != (batch_size, _PREFIX_LENGTH):
            raise ValueError(
                f"Packed prefix mask must have shape [{batch_size}, {_PREFIX_LENGTH}], got "
                f"{tuple(prefix_pad_mask.shape)}"
            )

        suffix_positions = torch.arange(_ACTION_HORIZON, device=noise.device)
        suffix_causal_mask = (
            suffix_positions[None, :, None] >= suffix_positions[None, None, :]
        )
        self_attention_mask = torch.cat(
            (
                prefix_pad_mask[:, None, :].expand(-1, _ACTION_HORIZON, -1),
                suffix_causal_mask.expand(batch_size, -1, -1),
            ),
            dim=2,
        )
        cross_attention_mask = prefix_pad_mask[:, None, :].expand(
            -1, _ACTION_HORIZON, -1
        )
        self_position_ids = prefix_pad_mask.sum(dim=1, keepdim=True) + suffix_positions

        return SmolVLAInputs(
            pixel_values=pixel_values,
            image_masks=image_masks,
            language_token_ids=language_token_ids,
            language_mask=language_mask,
            state=state,
            noise=noise,
            self_attention_mask=self_attention_mask,
            cross_attention_mask=cross_attention_mask,
            self_position_ids=self_position_ids,
        )

    def forward_prepared(self, inputs: SmolVLAInputs) -> torch.Tensor:
        """Delegate prepared tensors to the configured model."""
        return self.model(
            inputs.pixel_values,
            inputs.image_masks,
            inputs.language_token_ids,
            inputs.language_mask,
            inputs.state,
            inputs.noise,
            inputs.self_attention_mask,
            inputs.cross_attention_mask,
            inputs.self_position_ids,
        )

    def forward(self, observation: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """Prepare one request and execute canonical host-side flow matching."""
        return self.forward_prepared(self.prepare_inputs(observation))


class HostPolicy(_SmolVLAPolicyBase):
    def __init__(self, model: Union[SmolVLAFlowMatching, VLAFlowMatchingExportableModule]) -> None:
        self.model: Union[SmolVLAFlowMatching, VLAFlowMatchingExportableModule] = model

    def calibrate(self, records: tuple[SmolVLAInputs, ...]) -> None:
        """Run prepared Prefix/Action Expert calibration over all records."""
        with torch.inference_mode():
            for inputs in records:
                image_embeddings = torch.stack(
                    (
                        self.model.vision_encoder(inputs.pixel_values[:, 0]),
                        self.model.vision_encoder(inputs.pixel_values[:, 1]),
                    ),
                    dim=1,
                )
                prefix_caches = self.model.prefix_model(
                    image_embeddings,
                    inputs.image_masks,
                    inputs.language_token_ids,
                    inputs.language_mask,
                    inputs.state,
                )
                self.model.action_expert(
                    inputs.noise,
                    torch.full(
                        (1,), 1.0, dtype=torch.float32, device=inputs.noise.device
                    ),
                    inputs.self_attention_mask,
                    inputs.cross_attention_mask,
                    inputs.self_position_ids,
                    *prefix_caches,
                )


class _DeviceVision(nn.Module):
    def __init__(self, policy: DevicePolicy) -> None:
        super().__init__()
        self._policy = policy

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self._policy._run_vision(pixel_values)


class _DevicePrefix(nn.Module):
    def __init__(self, policy: DevicePolicy) -> None:
        super().__init__()
        self._policy = policy

    def forward(
        self,
        image_embeddings: torch.Tensor,
        image_masks: torch.Tensor,
        language_token_ids: torch.Tensor,
        language_mask: torch.Tensor,
        state: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        return self._policy._run_prefix(
            image_embeddings,
            image_masks,
            language_token_ids,
            language_mask,
            state,
        )


class _DeviceActionExpert(nn.Module):
    def __init__(self, policy: DevicePolicy) -> None:
        super().__init__()
        self._policy = policy

    def forward(
        self,
        actions: torch.Tensor,
        timestep: torch.Tensor,
        self_attention_mask: torch.Tensor,
        cross_attention_mask: torch.Tensor,
        self_position_ids: torch.Tensor,
        *prefix_caches: torch.Tensor,
    ) -> torch.Tensor:
        return self._policy._run_action_expert(
            actions,
            timestep,
            self_attention_mask,
            cross_attention_mask,
            self_position_ids,
            *prefix_caches,
        )


class DevicePolicy(_SmolVLAPolicyBase):
    """Run the fixed component PTEs while retaining flow state on the host."""

    def __init__(
        self,
        artifact_dir: Path,
        qnn_config: QnnConfig,
        output_dir: Path,
        *,
        num_steps: int = 10,
    ) -> None:
        self._artifact_dir = artifact_dir
        self._qnn_config = qnn_config
        self._output_dir = output_dir
        self.model = SmolVLAFlowMatching(
            _DeviceVision(self),
            _DevicePrefix(self),
            _DeviceActionExpert(self),
            num_steps=num_steps,
        )

    @staticmethod
    def _sorted_output_paths(output_dir: Path) -> list[Path]:
        def output_index(path: Path) -> int:
            suffix = path.stem.rpartition("_")[2]
            if not suffix.isdecimal():
                raise RuntimeError(f"Malformed PTE raw output filename: {path}")
            return int(suffix)

        return sorted(output_dir.rglob("output_0_*.raw"), key=output_index)

    @staticmethod
    def _require_tensor(
        component_name: str,
        input_name: str,
        tensor: object,
        dtype: torch.dtype,
        shape: tuple[int, ...],
    ) -> None:
        if not isinstance(tensor, torch.Tensor):
            raise RuntimeError(
                f"{component_name} PTE input {input_name} must be a torch.Tensor"
            )
        if tensor.dtype is not dtype:
            raise RuntimeError(
                f"{component_name} PTE input {input_name} must have dtype {dtype}, "
                f"got {tensor.dtype}"
            )
        if tuple(tensor.shape) != shape:
            raise RuntimeError(
                f"{component_name} PTE input {input_name} must have shape {shape}, "
                f"got {tuple(tensor.shape)}"
            )

    @classmethod
    def _validate_vision_inputs(cls, inputs: tuple[torch.Tensor, ...]) -> None:
        if len(inputs) != 1:
            raise RuntimeError(
                f"Vision PTE expects input order (pixel_values), got {len(inputs)} inputs"
            )
        cls._require_tensor(
            "Vision",
            "pixel_values (input 0)",
            inputs[0],
            torch.float32,
            _VISION_INPUT_SHAPE,
        )

    @classmethod
    def _validate_prefix_inputs(cls, inputs: tuple[torch.Tensor, ...]) -> None:
        if len(inputs) != 5:
            raise RuntimeError(
                "Prefix PTE expects input order "
                "(image_embeddings, image_masks, language_token_ids, language_mask, "
                f"state), got {len(inputs)} inputs"
            )
        cls._require_tensor(
            "Prefix",
            "image_embeddings (input 0)",
            inputs[0],
            torch.float32,
            _PREFIX_IMAGE_EMBEDDINGS_SHAPE,
        )
        cls._require_tensor(
            "Prefix",
            "image_masks (input 1)",
            inputs[1],
            torch.bool,
            _PREFIX_IMAGE_MASKS_SHAPE,
        )
        cls._require_tensor(
            "Prefix",
            "language_token_ids (input 2)",
            inputs[2],
            torch.int32,
            _PREFIX_LANGUAGE_TOKENS_SHAPE,
        )
        cls._require_tensor(
            "Prefix",
            "language_mask (input 3)",
            inputs[3],
            torch.bool,
            _PREFIX_LANGUAGE_TOKENS_SHAPE,
        )
        cls._require_tensor(
            "Prefix", "state (input 4)", inputs[4], torch.float32, _PREFIX_STATE_SHAPE
        )

    @classmethod
    def _validate_action_expert_inputs(
        cls, inputs: tuple[torch.Tensor, ...]
    ) -> None:
        if len(inputs) != 5 + _PREFIX_CACHE_COUNT:
            raise RuntimeError(
                "Action Expert PTE expects input order "
                "(actions, timestep, self_attention_mask, cross_attention_mask, "
                "self_position_ids, prefix_keys[0:16], prefix_values[0:16]), got "
                f"{len(inputs)} inputs"
            )
        cls._require_tensor(
            "Action Expert", "actions (input 0)", inputs[0], torch.float32, _ACTIONS_SHAPE
        )
        cls._require_tensor(
            "Action Expert", "timestep (input 1)", inputs[1], torch.float32, _TIMESTEP_SHAPE
        )
        cls._require_tensor(
            "Action Expert",
            "self_attention_mask (input 2)",
            inputs[2],
            torch.bool,
            _SELF_ATTENTION_MASK_SHAPE,
        )
        cls._require_tensor(
            "Action Expert",
            "cross_attention_mask (input 3)",
            inputs[3],
            torch.bool,
            _CROSS_ATTENTION_MASK_SHAPE,
        )
        cls._require_tensor(
            "Action Expert",
            "self_position_ids (input 4)",
            inputs[4],
            torch.int64,
            _SELF_POSITION_IDS_SHAPE,
        )
        for layer_index in range(_PREFIX_LAYER_COUNT):
            cls._require_tensor(
                "Action Expert",
                f"prefix_keys[{layer_index}] (input {5 + layer_index})",
                inputs[5 + layer_index],
                torch.float32,
                _PREFIX_KEY_SHAPE,
            )
        for layer_index in range(_PREFIX_LAYER_COUNT):
            input_index = 5 + _PREFIX_LAYER_COUNT + layer_index
            cls._require_tensor(
                "Action Expert",
                f"prefix_values[{layer_index}] (input {input_index})",
                inputs[input_index],
                torch.float32,
                _PREFIX_VALUE_SHAPE,
            )

    @staticmethod
    def _read_float32_output(
        path: Path,
        output_name: str,
        expected_shape: tuple[int, ...],
    ) -> torch.Tensor:
        expected_elements = int(np.prod(expected_shape))
        expected_bytes = expected_elements * np.dtype(np.float32).itemsize
        try:
            actual_bytes = path.stat().st_size
        except OSError as error:
            raise RuntimeError(
                f"{output_name} raw output is missing or unreadable: {path}"
            ) from error
        if actual_bytes != expected_bytes:
            raise RuntimeError(
                f"{output_name} raw output has {actual_bytes} bytes, expected "
                f"{expected_bytes} bytes for shape {expected_shape}: {path}"
            )
        try:
            values = np.fromfile(path, dtype=np.float32)
        except OSError as error:
            raise RuntimeError(
                f"{output_name} raw output could not be read: {path}"
            ) from error
        if values.size != expected_elements:
            raise RuntimeError(
                f"{output_name} raw output contains {values.size} float32 values, "
                f"expected {expected_elements}: {path}"
            )
        return torch.from_numpy(values.reshape(expected_shape).copy())

    def _run_component(self, component_name: str, *inputs: torch.Tensor) -> list[Path]:
        from executorch.backends.qualcomm.export_utils import SimpleADB

        try:
            pte_filename = _PTE_FILENAMES[component_name]
        except KeyError as error:
            raise ValueError(f"Unsupported SmolVLA PTE component: {component_name}") from error
        output_dir = self._output_dir / component_name
        shutil.rmtree(output_dir, ignore_errors=True)
        output_dir.mkdir(parents=True)
        adb = SimpleADB(
            qnn_config=self._qnn_config,
            pte_path=str(self._artifact_dir / pte_filename),
            workspace=f"/data/local/tmp/smolvla_{component_name}",
        )
        adb.push(inputs=[inputs])
        adb.execute()
        adb.pull(host_output_path=str(output_dir))
        return self._sorted_output_paths(output_dir)

    def _run_vision(self, pixel_values: torch.Tensor) -> torch.Tensor:
        inputs = (pixel_values,)
        self._validate_vision_inputs(inputs)
        paths = self._run_component("vision_encoder", *inputs)
        if len(paths) != 1:
            raise RuntimeError(f"Vision PTE returned {len(paths)} outputs, expected 1")
        return self._read_float32_output(paths[0], "Vision PTE output 0", _VISION_OUTPUT_SHAPE)

    def _run_prefix(
        self,
        image_embeddings: torch.Tensor,
        image_masks: torch.Tensor,
        language_token_ids: torch.Tensor,
        language_mask: torch.Tensor,
        state: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        inputs = (
            image_embeddings,
            image_masks,
            language_token_ids,
            language_mask,
            state,
        )
        self._validate_prefix_inputs(inputs)
        paths = self._run_component("prefix_model", *inputs)
        if len(paths) != _PREFIX_CACHE_COUNT:
            raise RuntimeError(
                f"Prefix PTE returned {len(paths)} outputs, expected {_PREFIX_CACHE_COUNT}"
            )
        outputs = []
        for layer_index in range(_PREFIX_LAYER_COUNT):
            outputs.append(
                self._read_float32_output(
                    paths[layer_index],
                    f"Prefix PTE key cache {layer_index} (output {layer_index})",
                    _PREFIX_KEY_SHAPE,
                )
            )
        for layer_index in range(_PREFIX_LAYER_COUNT):
            output_index = _PREFIX_LAYER_COUNT + layer_index
            outputs.append(
                self._read_float32_output(
                    paths[output_index],
                    f"Prefix PTE value cache {layer_index} (output {output_index})",
                    _PREFIX_VALUE_SHAPE,
                )
            )
        return tuple(outputs)

    def _run_action_expert(self, *inputs: torch.Tensor) -> torch.Tensor:
        self._validate_action_expert_inputs(inputs)
        paths = self._run_component("action_expert", *inputs)
        if len(paths) != 1:
            raise RuntimeError(
                f"Action Expert PTE returned {len(paths)} outputs, expected 1"
            )
        return self._read_float32_output(
            paths[0], "Action Expert PTE output 0", _ACTIONS_SHAPE
        )


__all__ = [
    "DevicePolicy",
    "HostPolicy",
    "SmolVLAInputs",
    "resize_with_pad",
]
