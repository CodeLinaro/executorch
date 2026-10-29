from dataclasses import dataclass
import torch
from torch import nn
from torch import Tensor
import torch.nn.functional as F
from collections.abc import Mapping
from dataclasses import dataclass

@dataclass(frozen=True)
class SmolVLAInputs:
    """Tensor inputs consumed by SmolVLAFlowMatching.
    """

    pixel_values: Tensor
    image_masks: Tensor
    language_token_ids: Tensor
    language_mask: Tensor
    state: Tensor
    noise: Tensor
    self_attention_mask: Tensor
    cross_attention_mask: Tensor
    self_position_ids: Tensor

    _FIELD_NAMES = (
        "pixel_values",
        "image_masks",
        "language_token_ids",
        "language_mask",
        "state",
        "noise",
        "self_attention_mask",
        "cross_attention_mask",
        "self_position_ids",
    )

    def __post_init__(self) -> None:
        for name in self._FIELD_NAMES:
            value = getattr(self, name)

            if not isinstance(value, Tensor):
                raise TypeError(
                    f"{name} must be a torch.Tensor, "
                    f"got {type(value)!r}"
                )

        if self.pixel_values.ndim != 5:
            raise ValueError(
                "pixel_values must have shape "
                "[batch, cameras, channels, height, width], "
                f"got {tuple(self.pixel_values.shape)}"
            )

        if self.image_masks.ndim != 2:
            raise ValueError(
                "image_masks must have shape [batch, cameras], "
                f"got {tuple(self.image_masks.shape)}"
            )

        if self.language_token_ids.ndim != 2:
            raise ValueError(
                "language_token_ids must have shape "
                "[batch, sequence], "
                f"got {tuple(self.language_token_ids.shape)}"
            )

        if self.language_mask.ndim != 2:
            raise ValueError(
                "language_mask must have shape [batch, sequence], "
                f"got {tuple(self.language_mask.shape)}"
            )

        if self.state.ndim != 2:
            raise ValueError(
                "state must have shape [batch, state_dimension], "
                f"got {tuple(self.state.shape)}"
            )

        if self.noise.ndim != 3:
            raise ValueError(
                "noise must have shape "
                "[batch, action_steps, action_dimension], "
                f"got {tuple(self.noise.shape)}"
            )

        batch_size = self.pixel_values.shape[0]

        for name in self._FIELD_NAMES:
            value = getattr(self, name)

            if value.shape[0] != batch_size:
                raise ValueError(
                    f"{name} batch size differs: "
                    f"expected {batch_size}, got {value.shape[0]}"
                )

    @classmethod
    def from_tensor_mapping(
        cls,
        values: Mapping[str, object],
    ) -> "SmolVLAInputs":
        """Construct SmolVLA inputs from a decoded transport mapping."""

        missing = [
            name
            for name in cls._FIELD_NAMES
            if name not in values
        ]

        if missing:
            raise ValueError(
                f"Missing SmolVLA inputs: {missing}"
            )

        extra = sorted(
            set(values) - set(cls._FIELD_NAMES)
        )

        if extra:
            raise ValueError(
                f"Unexpected SmolVLA inputs: {extra}"
            )

        tensors: dict[str, Tensor] = {}

        for name in cls._FIELD_NAMES:
            value = values[name]

            if not isinstance(value, Tensor):
                raise TypeError(
                    f"SmolVLA input {name!r} must be a Tensor, "
                    f"got {type(value)!r}"
                )

            tensors[name] = value

        return cls(**tensors)

    def to_tensor_mapping(self) -> dict[str, Tensor]:
        """Return the named tensor representation used by transport."""

        return {
            name: getattr(self, name)
            for name in self._FIELD_NAMES
        }

    def as_model_args(self) -> tuple[Tensor, ...]:
        """Return tensors in SmolVLAFlowMatching.forward() order."""

        return (
            self.pixel_values,
            self.image_masks,
            self.language_token_ids,
            self.language_mask,
            self.state,
            self.noise,
            self.self_attention_mask,
            self.cross_attention_mask,
            self.self_position_ids,
        )

    def to(
        self,
        device: str | torch.device,
    ) -> "SmolVLAInputs":
        """Return inputs moved to the requested device."""

        return SmolVLAInputs(
            **{
                name: getattr(self, name).to(device)
                for name in self._FIELD_NAMES
            }
        )

    @classmethod
    def from_processed_observation(
        cls,
        observation: Mapping[str, object],
        *,
        noise: Tensor,
        self_attention_mask: Tensor,
        cross_attention_mask: Tensor,
        self_position_ids: Tensor,
    ) -> "SmolVLAInputs":
        camera1 = cls._require_tensor(
            observation,
            "observation.images.camera1",
        )
        camera2 = cls._require_tensor(
            observation,
            "observation.images.camera2",
        )

        pixel_values = torch.stack(
            (camera1, camera2),
            dim=1,
        )

        batch_size = pixel_values.shape[0]

        image_masks = torch.ones(
            batch_size,
            2,
            dtype=torch.bool,
            device=pixel_values.device,
        )

        return cls(
            pixel_values=pixel_values,
            image_masks=image_masks,
            language_token_ids=cls._require_tensor(
                observation,
                "observation.language.tokens",
            ),
            language_mask=cls._require_tensor(
                observation,
                "observation.language.attention_mask",
            ),
            state=cls._require_tensor(
                observation,
                "observation.state",
            ),
            noise=noise,
            self_attention_mask=self_attention_mask,
            cross_attention_mask=cross_attention_mask,
            self_position_ids=self_position_ids,
        )

    @staticmethod
    def _require_tensor(
        values: Mapping[str, object],
        name: str,
    ) -> Tensor:
        value = values.get(name)

        if not isinstance(value, Tensor):
            raise TypeError(
                f"{name!r} must be a Tensor, "
                f"got {type(value)!r}"
            )

        return value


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

def prepare_smolvla_inputs(
    observation: Mapping[str, Tensor],
) -> SmolVLAInputs:
    """Validate and prepare one processed observation for SmolVLA.

    The input is expected to be the output of the LeRobot environment and
    policy preprocessing pipeline.

    Optional fields
    ---------------
    image_masks:
        If absent, all configured cameras are marked as available.

    noise:
        If absent, a new float32 flow-matching noise tensor is generated.

    Returns
    -------
    SmolVLAInputs
        Fully prepared tensors that can be serialized with
        ``to_tensor_mapping()`` or passed to
        ``SmolVLAFlowMatching.predict_action_chunk()``.
    """

    if not isinstance(observation, Mapping):
        raise ValueError(
            "SmolVLA observation must be a mapping"
        )

    required_keys = (
        *_CAMERA_KEYS,
        _STATE_KEY,
        _LANGUAGE_TOKENS_KEY,
        _LANGUAGE_MASK_KEY,
    )

    missing = [
        key
        for key in required_keys
        if key not in observation
    ]

    if missing:
        raise ValueError(
            f"Missing required SmolVLA observation keys: {missing}"
        )

    # -------------------------------------------------------------------------
    # Camera preparation
    # -------------------------------------------------------------------------

    camera_images: list[Tensor] = []
    batch_size: int | None = None

    for key in _CAMERA_KEYS:
        image = observation[key]

        if not isinstance(image, Tensor):
            raise ValueError(
                f"{key} must be a torch.Tensor"
            )

        if image.ndim == 5:
            if image.shape[1] <= 0:
                raise ValueError(
                    f"{key} must contain at least one temporal frame"
                )

            # Use the most recent temporal frame.
            image = image[:, -1]

        elif image.ndim != 4:
            raise ValueError(
                f"{key} must have shape [B, C, H, W] or "
                f"[B, T, C, H, W], got {tuple(image.shape)}"
            )

        if image.shape[1] != 3:
            raise ValueError(
                f"{key} must have three channels, "
                f"got {image.shape[1]}"
            )

        if batch_size is None:
            batch_size = image.shape[0]

        elif image.shape[0] != batch_size:
            raise ValueError(
                "SmolVLA camera tensors must share batch size"
            )

        prepared_image = (
            resize_with_pad(image.float()) * 2.0 - 1.0
        )

        camera_images.append(prepared_image)

    if batch_size is None:
        raise RuntimeError(
            "SmolVLA camera preparation produced no camera tensors"
        )

    if batch_size != 1:
        raise ValueError(
            "SmolVLA supports static batch size 1, "
            f"got {batch_size}"
        )

    if camera_images[0].shape != camera_images[1].shape:
        raise ValueError(
            "SmolVLA camera tensors must share shape"
        )

    pixel_values = torch.stack(
        camera_images,
        dim=1,
    )

    # -------------------------------------------------------------------------
    # Camera availability masks
    # -------------------------------------------------------------------------

    image_masks = observation.get(_IMAGE_MASKS_KEY)

    if image_masks is None:
        image_masks = torch.ones(
            batch_size,
            _NUM_CAMERAS,
            dtype=torch.bool,
            device=pixel_values.device,
        )

    elif (
        not isinstance(image_masks, Tensor)
        or image_masks.shape
        != (batch_size, _NUM_CAMERAS)
    ):
        shape = getattr(image_masks, "shape", None)

        raise ValueError(
            "image_masks must have shape "
            f"[{batch_size}, {_NUM_CAMERAS}], got {shape}"
        )

    else:
        image_masks = image_masks.to(
            device=pixel_values.device,
            dtype=torch.bool,
        )

    # -------------------------------------------------------------------------
    # Language preparation
    # -------------------------------------------------------------------------

    token_ids = observation[_LANGUAGE_TOKENS_KEY]
    language_mask = observation[_LANGUAGE_MASK_KEY]

    if (
        not isinstance(token_ids, Tensor)
        or not isinstance(language_mask, Tensor)
    ):
        raise ValueError(
            "Language tokens and mask must be torch.Tensor values"
        )

    if token_ids.shape != (
        batch_size,
        _LANGUAGE_TOKENS,
    ):
        raise ValueError(
            "language tokens must have shape "
            f"[{batch_size}, {_LANGUAGE_TOKENS}], got "
            f"{tuple(token_ids.shape)}"
        )

    if language_mask.shape != (
        batch_size,
        _LANGUAGE_TOKENS,
    ):
        raise ValueError(
            "language mask must have shape "
            f"[{batch_size}, {_LANGUAGE_TOKENS}], got "
            f"{tuple(language_mask.shape)}"
        )

    language_token_ids = token_ids.to(
        device=pixel_values.device,
        dtype=torch.int32,
    )

    language_mask = language_mask.to(
        device=pixel_values.device,
        dtype=torch.bool,
    )

    # -------------------------------------------------------------------------
    # Robot state preparation
    # -------------------------------------------------------------------------

    state = observation[_STATE_KEY]

    if not isinstance(state, Tensor):
        raise ValueError(
            "state must be a torch.Tensor"
        )

    if state.ndim == 3:
        if state.shape[1] <= 0:
            raise ValueError(
                "state must contain at least one temporal frame"
            )

        # Use the most recent temporal frame.
        state = state[:, -1]

    elif state.ndim != 2:
        raise ValueError(
            "state must have shape [B, D] or [B, T, D], "
            f"got {tuple(state.shape)}"
        )

    if (
        state.shape[0] != batch_size
        or state.shape[1] > _STATE_DIM
    ):
        raise ValueError(
            "state must have shape "
            f"[{batch_size}, <= {_STATE_DIM}], got "
            f"{tuple(state.shape)}"
        )

    state = F.pad(
        state.float().to(pixel_values.device),
        (0, _STATE_DIM - state.shape[1]),
    )

    # -------------------------------------------------------------------------
    # Flow-matching noise
    # -------------------------------------------------------------------------

    noise = observation.get(_NOISE_KEY)

    expected_noise_shape = (
        batch_size,
        _ACTION_HORIZON,
        _ACTION_DIM,
    )

    if noise is None:
        noise = torch.randn(
            expected_noise_shape,
            dtype=torch.float32,
            device=pixel_values.device,
        )

    elif (
        not isinstance(noise, Tensor)
        or noise.shape != expected_noise_shape
    ):
        shape = getattr(noise, "shape", None)

        raise ValueError(
            "noise must have shape "
            f"[{batch_size}, {_ACTION_HORIZON}, "
            f"{_ACTION_DIM}], got {shape}"
        )

    else:
        noise = noise.float().to(
            pixel_values.device
        )

    # -------------------------------------------------------------------------
    # Prefix padding mask
    # -------------------------------------------------------------------------

    prefix_pad_mask = torch.cat(
        (
            image_masks.repeat_interleave(
                _IMAGE_TOKENS_PER_CAMERA,
                dim=1,
            ),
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

    if prefix_pad_mask.shape != (
        batch_size,
        _PREFIX_LENGTH,
    ):
        raise ValueError(
            "Packed prefix mask must have shape "
            f"[{batch_size}, {_PREFIX_LENGTH}], got "
            f"{tuple(prefix_pad_mask.shape)}"
        )

    # -------------------------------------------------------------------------
    # Action Expert attention masks and positions
    # -------------------------------------------------------------------------

    suffix_positions = torch.arange(
        _ACTION_HORIZON,
        device=noise.device,
    )

    suffix_causal_mask = (
        suffix_positions[None, :, None]
        >= suffix_positions[None, None, :]
    )

    self_attention_mask = torch.cat(
        (
            prefix_pad_mask[:, None, :].expand(
                -1,
                _ACTION_HORIZON,
                -1,
            ),
            suffix_causal_mask.expand(
                batch_size,
                -1,
                -1,
            ),
        ),
        dim=2,
    )

    cross_attention_mask = (
        prefix_pad_mask[:, None, :].expand(
            -1,
            _ACTION_HORIZON,
            -1,
        )
    )

    self_position_ids = (
        prefix_pad_mask.sum(
            dim=1,
            keepdim=True,
        )
        + suffix_positions
    )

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
