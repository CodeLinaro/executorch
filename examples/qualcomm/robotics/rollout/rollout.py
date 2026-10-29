"""
Client-side synchronous simulation rollout.

Responsibility boundary
-----------------------
SimulationRollout owns:

1. Episode lifecycle:
   - reset the environment
   - reset LeRobot processors
   - clear the action queue
   - run at most max_steps control steps
   - stop when terminated or truncated
   - track task success

2. Observation processing:
   - convert raw environment observations into LeRobot observations
   - attach the current language task
   - apply the environment preprocessor
   - apply the policy preprocessor
   - prepare the tensor mapping consumed by the policy predictor

3. Policy prediction:
   - request a new action chunk only when the local action queue is empty
   - invoke the injected action-chunk predictor
   - validate the returned action chunk
   - replace the local action queue with the returned chunk

4. Action execution:
   - pop one model-space action from the action queue
   - crop padded model action dimensions
   - apply the policy postprocessor
   - apply the environment postprocessor
   - call env.step()

5. Episode observation:
   - render frames
   - record success, termination, truncation, step count, and plan count
   - write the episode video
   - return EpisodeResult

SimulationRollout does not own:

- TCP connectivity
- MessagePack serialization
- RemoteClient lifecycle
- Python policy inference
- policy construction or checkpoint loading
- quantization or export
- ExecuTorch runtime execution
- policy server lifecycle
- worker lifecycle
- benchmark aggregation across multiple episodes

Execution model
---------------
This implementation is synchronous:

    action queue is empty
        -> prepare the current observation
        -> invoke the action-chunk predictor
        -> block until the predictor returns
        -> execute every action in the chunk
        -> request another chunk when the queue becomes empty

The predictor may internally use:

- RemoteClient.exchange()
- a local PyTorch policy
- an ExecuTorch runtime
- a test stub

SimulationRollout does not distinguish between these implementations.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from lerobot.envs.utils import preprocess_observation
from lerobot.utils.io_utils import write_video

from executorch.examples.qualcomm.robotics.rollout.action_queue import (
    ActionQueue,
)

import logging
logger = logging.getLogger(__name__)


# Converts a policy-preprocessed observation into the exact named tensor
# mapping consumed by the policy predictor.
PreparePolicyInputs = Callable[
    [Mapping[str, object]],
    Mapping[str, Tensor],
]


# Executes one synchronous action-chunk prediction.
#
# The return type is object so SimulationRollout can validate the runtime
# boundary and produce a clear error if the predictor returns an invalid value.
PredictActionChunk = Callable[
    [Mapping[str, Tensor]],
    object,
]


@dataclass(frozen=True)
class EpisodeResult:
    success: bool
    steps: int
    num_plans: int

    terminated: bool
    truncated: bool
    reached_max_steps: bool

    elapsed_seconds: float
    prediction_round_trip_latencies_seconds: tuple[float, ...]

    task: str
    seed: int
    video_path: Path | None

    @property
    def mean_prediction_round_trip_seconds(
        self,
    ) -> float | None:
        if not self.prediction_round_trip_latencies_seconds:
            return None

        return float(
            np.mean(
                self.prediction_round_trip_latencies_seconds
            )
        )




@dataclass(frozen=True)
class EpisodeResult:
    """Result of one completed simulation episode."""

    success: bool
    steps: int
    num_plans: int

    terminated: bool
    truncated: bool
    reached_max_steps: bool

    elapsed_seconds: float
    prediction_latencies_seconds: tuple[float, ...]

    task: str
    seed: int
    video_path: Path | None

    @property
    def mean_prediction_seconds(
        self,
    ) -> float | None:
        """Return the mean action-chunk prediction duration."""

        if not self.prediction_latencies_seconds:
            return None

        return float(
            np.mean(
                self.prediction_latencies_seconds
            )
        )

    @property
    def mean_prediction_round_trip_seconds(
        self,
    ) -> float | None:
        """Compatibility alias for remote rollout callers.

        When the injected predictor uses RemoteClient.exchange(), the measured
        prediction duration is the complete remote round-trip duration.

        When a local predictor is injected, the value represents local
        prediction latency instead.
        """

        return self.mean_prediction_seconds


class SimulationRollout:
    """Run one synchronous environment-policy closed loop."""

    def __init__(
        self,
        *,
        env: Any,
        env_preprocessor: Any,
        env_postprocessor: Any,
        policy_preprocessor: Any,
        policy_postprocessor: Any,
        prepare_policy_inputs: PreparePolicyInputs,
        predict_action_chunk: PredictActionChunk,
        action_dimension: int,
        max_steps: int,
        video_path: Path | None = None,
        video_fps: int = 30,
    ) -> None:
        """Initialize one simulation rollout.

        Args:
            environment:
                A single LeRobot simulation environment.

                The environment must provide:

                - reset(seed=...)
                - step(action)
                - call("render")
                - call("task_description")

            env_preprocessor:
                LeRobot environment-side observation processor.

            env_postprocessor:
                LeRobot environment-side action processor.

            policy_preprocessor:
                Saved LeRobot policy preprocessor.

            policy_postprocessor:
                Saved LeRobot policy postprocessor.

            prepare_policy_inputs:
                Converts the policy-preprocessed observation into the named
                tensor mapping consumed by predict_action_chunk.

                This conversion is policy-specific and is injected by the
                application entry point.

            predict_action_chunk:
                Synchronously predicts one action chunk from prepared policy
                inputs.

                SimulationRollout does not know whether this callable uses a
                remote client, a local policy, or another inference runtime.

            action_dimension:
                Number of canonical action dimensions expected by the saved
                policy postprocessor and environment.

                For example, SmolVLA may return a padded action width of 32
                while LIBERO uses 7 canonical action dimensions.

            max_steps:
                Maximum number of environment steps for one episode.

            video_path:
                Optional MP4 output path.

            video_fps:
                Frame rate used when writing the MP4.
        """

        if action_dimension <= 0:
            raise ValueError(
                "action_dimension must be positive"
            )

        if max_steps <= 0:
            raise ValueError(
                "max_steps must be positive"
            )

        if video_fps <= 0:
            raise ValueError(
                "video_fps must be positive"
            )

        if not callable(prepare_policy_inputs):
            raise TypeError(
                "prepare_policy_inputs must be callable"
            )

        if not callable(predict_action_chunk):
            raise TypeError(
                "predict_action_chunk must be callable"
            )

        self._env = env

        self._env_preprocessor = (
            env_preprocessor
        )
        self._env_postprocessor = (
            env_postprocessor
        )

        self._policy_preprocessor = (
            policy_preprocessor
        )
        self._policy_postprocessor = (
            policy_postprocessor
        )

        self._prepare_policy_inputs = (
            prepare_policy_inputs
        )
        self._predict_action_chunk = (
            predict_action_chunk
        )

        self._action_dimension = action_dimension
        self._max_steps = max_steps

        self._video_path = video_path
        self._video_fps = video_fps

        self._actions = ActionQueue()

    def run(
        self,
        *,
        seed: int,
    ) -> EpisodeResult:
        """Run one synchronous simulation episode."""

        print(
            f"[rollout] Starting simulation episode "
            f"seed={seed} "
            f"max_steps={self._max_steps}",
            flush=True,
        )

        self._reset_local_state()

        print(
            f"[rollout] Resetting environment "
            f"seed={seed}",
            flush=True,
        )

        raw_observation, _ = (
            self._env.reset(
                seed=seed
            )
        )

        task = self._get_task_description()

        print(
            f"[rollout] Environment reset completed "
            f"task={task!r}",
            flush=True,
        )

        frames: list[np.ndarray] = []
        prediction_latencies: list[float] = []

        success = False
        terminated = False
        truncated = False

        steps = 0
        num_plans = 0

        started_at = time.perf_counter()

        for step_index in range(
            self._max_steps
        ):
            if self._video_path is not None:
                frames.append(
                    self._render_frame()
                )

            if self._actions.empty:
                print(
                    f"[rollout] Action queue empty "
                    f"plan={num_plans + 1} "
                    f"step={step_index}",
                    flush=True,
                )

                prepared_inputs = (
                    self._prepare_request(
                        raw_observation=(
                            raw_observation
                        ),
                        task=task,
                    )
                )

                print(
                    f"[rollout] Predicting action chunk "
                    f"plan={num_plans + 1} "
                    f"input_count="
                    f"{len(prepared_inputs)}",
                    flush=True,
                )

                (
                    action_chunk,
                    prediction_latency,
                ) = self._request_action_chunk(
                    prepared_inputs
                )

                self._actions.replace(
                    action_chunk
                )

                prediction_latencies.append(
                    prediction_latency
                )

                num_plans += 1

                print(
                    f"[rollout] Action chunk received "
                    f"plan={num_plans} "
                    f"shape={tuple(action_chunk.shape)} "
                    f"prediction_ms="
                    f"{prediction_latency * 1000.0:.3f}",
                    flush=True,
                )

            model_action = (
                self._actions.pop()
            )

            environment_action = (
                self._prepare_action(
                    model_action
                )
            )

            (
                raw_observation,
                _,
                raw_terminated,
                raw_truncated,
                info,
            ) = self._env.step(
                environment_action
            )

            steps = step_index + 1

            success = (
                success
                or self._extract_success(info)
            )

            terminated = bool(
                np.all(raw_terminated)
            )
            truncated = bool(
                np.all(raw_truncated)
            )

            if terminated or truncated:
                print(
                    f"[rollout] Episode stopped by environment "
                    f"step={steps} "
                    f"success={success} "
                    f"terminated={terminated} "
                    f"truncated={truncated}",
                    flush=True,
                )

                self._actions.clear()
                break

        elapsed_seconds = (
            time.perf_counter()
            - started_at
        )

        reached_max_steps = (
            steps >= self._max_steps
            and not terminated
            and not truncated
        )

        if reached_max_steps:
            print(
                f"[rollout] Episode reached max steps "
                f"steps={steps}",
                flush=True,
            )

        video_path = self._write_video(
            frames
        )

        print(
            f"[rollout] Episode completed "
            f"success={success} "
            f"steps={steps} "
            f"num_plans={num_plans} "
            f"terminated={terminated} "
            f"truncated={truncated} "
            f"reached_max_steps="
            f"{reached_max_steps} "
            f"elapsed_seconds="
            f"{elapsed_seconds:.3f} "
            f"video={video_path}",
            flush=True,
        )

        return EpisodeResult(
            success=success,
            steps=steps,
            num_plans=num_plans,
            terminated=terminated,
            truncated=truncated,
            reached_max_steps=(
                reached_max_steps
            ),
            elapsed_seconds=(
                elapsed_seconds
            ),
            prediction_latencies_seconds=tuple(
                prediction_latencies
            ),
            task=task,
            seed=seed,
            video_path=video_path,
        )

    def _reset_local_state(self) -> None:
        """Reset rollout state before a new episode."""

        print(
            "[rollout] Resetting local state",
            flush=True,
        )

        self._actions.clear()

        self._reset_processor(
            self._env_preprocessor
        )
        self._reset_processor(
            self._env_postprocessor
        )
        self._reset_processor(
            self._policy_preprocessor
        )
        self._reset_processor(
            self._policy_postprocessor
        )

    @staticmethod
    def _reset_processor(
        processor: object,
    ) -> None:
        """Reset one processor when it exposes reset()."""

        reset = getattr(
            processor,
            "reset",
            None,
        )

        if reset is None:
            return

        if not callable(reset):
            raise TypeError(
                "Processor reset attribute must be callable"
            )

        reset()

    def _get_task_description(
        self,
    ) -> str:
        """Read the current task description from the environment."""

        task_descriptions = list(
            self._env.call(
                "task_description"
            )
        )

        if len(task_descriptions) != 1:
            raise ValueError(
                "SimulationRollout requires exactly one "
                "environment task description"
            )

        task = task_descriptions[0]

        if not isinstance(task, str) or not task:
            raise ValueError(
                "Environment task description must be "
                "a nonempty string"
            )

        return task

    def _prepare_request(
        self,
        *,
        raw_observation: object,
        task: str,
    ) -> dict[str, Tensor]:
        """Prepare the tensor mapping passed to the predictor."""

        observation = preprocess_observation(
            raw_observation
        )

        observation["task"] = [task]

        environment_observation = (
            self._env_preprocessor(
                observation
            )
        )

        policy_observation = (
            self._policy_preprocessor(
                environment_observation
            )
        )

        prepared_inputs = (
            self._prepare_policy_inputs(
                policy_observation
            )
        )

        return self._validate_policy_inputs(
            prepared_inputs
        )

    def _request_action_chunk(
        self,
        inputs: Mapping[str, Tensor],
    ) -> tuple[Tensor, float]:
        """Synchronously invoke the action-chunk predictor."""

        started_at = time.perf_counter()

        response = self._predict_action_chunk(
            inputs
        )

        elapsed_seconds = (
            time.perf_counter()
            - started_at
        )

        if not isinstance(response, Tensor):
            raise TypeError(
                "Action-chunk predictor must return "
                "a torch.Tensor, "
                f"got {type(response)!r}"
            )

        if response.ndim != 3:
            raise ValueError(
                "Action chunk must have shape "
                "[batch_size, action_steps, action_dimension], "
                f"got {tuple(response.shape)}"
            )

        if response.shape[0] != 1:
            raise ValueError(
                "SimulationRollout currently requires "
                "action batch size 1, "
                f"got {response.shape[0]}"
            )

        if response.shape[1] <= 0:
            raise ValueError(
                "Action chunk must contain at least "
                "one action step"
            )

        if (
            response.shape[2]
            < self._action_dimension
        ):
            raise ValueError(
                "Action width is smaller than the "
                "canonical action dimension: "
                f"model={response.shape[2]}, "
                f"canonical={self._action_dimension}"
            )

        if not response.is_floating_point():
            raise TypeError(
                "Action chunk must use a "
                "floating-point dtype"
            )

        if not torch.isfinite(
            response
        ).all():
            raise ValueError(
                "Action chunk contains nonfinite values"
            )

        return (
            response
            .detach()
            .cpu()
            .contiguous(),
            elapsed_seconds,
        )

    def _prepare_action(
        self,
        model_action: Tensor,
    ) -> np.ndarray:
        """Convert one model-space action into an environment action."""

        if model_action.ndim != 2:
            raise ValueError(
                "Queued model action must have shape "
                "[batch_size, action_dimension], "
                f"got {tuple(model_action.shape)}"
            )

        if model_action.shape[0] != 1:
            raise ValueError(
                "SimulationRollout currently requires "
                "action batch size 1"
            )

        canonical_width_action = (
            model_action[
                :,
                : self._action_dimension,
            ]
        )

        canonical_action = (
            self._policy_postprocessor(
                canonical_width_action
            )
        )

        environment_transition = (
            self._env_postprocessor(
                {
                    "action": canonical_action,
                }
            )
        )

        if not isinstance(
            environment_transition,
            Mapping,
        ):
            raise TypeError(
                "Environment postprocessor must return "
                "a mapping"
            )

        if "action" not in environment_transition:
            raise ValueError(
                "Environment postprocessor output is "
                "missing 'action'"
            )

        environment_action = (
            environment_transition["action"]
        )

        if isinstance(
            environment_action,
            Tensor,
        ):
            environment_action = (
                environment_action
                .detach()
                .cpu()
                .numpy()
            )

        if not isinstance(
            environment_action,
            np.ndarray,
        ):
            raise TypeError(
                "Environment action must be a NumPy "
                "array or torch.Tensor"
            )

        if environment_action.ndim != 2:
            raise ValueError(
                "Environment action must have shape "
                "[batch_size, action_dimension], "
                f"got {environment_action.shape}"
            )

        if environment_action.shape[0] != 1:
            raise ValueError(
                "SimulationRollout currently requires "
                "environment action batch size 1"
            )

        if not np.isfinite(
            environment_action
        ).all():
            raise ValueError(
                "Environment action contains "
                "nonfinite values"
            )

        return environment_action

    @staticmethod
    def _validate_policy_inputs(
        inputs: object,
    ) -> dict[str, Tensor]:
        """Validate the generic named-tensor prediction boundary."""

        if not isinstance(inputs, Mapping):
            raise TypeError(
                "prepare_policy_inputs must return "
                "a Mapping[str, Tensor], "
                f"got {type(inputs)!r}"
            )

        validated: dict[str, Tensor] = {}

        for name, value in inputs.items():
            if not isinstance(name, str) or not name:
                raise TypeError(
                    "Policy input names must be "
                    "nonempty strings"
                )

            if not isinstance(value, Tensor):
                raise TypeError(
                    f"Policy input {name!r} must be "
                    "a torch.Tensor, "
                    f"got {type(value)!r}"
                )

            validated[name] = (
                value
                .detach()
                .cpu()
                .contiguous()
            )

        if not validated:
            raise ValueError(
                "Policy input mapping must not be empty"
            )

        return validated

    def _render_frame(
        self,
    ) -> np.ndarray:
        """Render and validate one RGB video frame."""

        rendered_frames = list(
            self._env.call(
                "render"
            )
        )

        if len(rendered_frames) != 1:
            raise ValueError(
                "SimulationRollout requires exactly one "
                "rendered environment frame"
            )

        frame = np.asarray(
            rendered_frames[0]
        )

        if (
            frame.ndim != 3
            or frame.shape[-1] != 3
        ):
            raise ValueError(
                "Rendered frame must have HWC RGB "
                f"shape, got {frame.shape}"
            )

        if frame.dtype != np.uint8:
            if np.issubdtype(
                frame.dtype,
                np.floating,
            ):
                frame = np.clip(
                    frame,
                    0.0,
                    1.0,
                )

                frame = (
                    frame * 255.0
                ).round().astype(
                    np.uint8
                )

            else:
                frame = np.clip(
                    frame,
                    0,
                    255,
                ).astype(
                    np.uint8
                )

        return np.ascontiguousarray(
            frame
        )

    @staticmethod
    def _extract_success(
        info: Mapping[str, object],
    ) -> bool:
        """Extract the LIBERO success signal."""

        return bool(
            np.any(
                np.asarray(
                    info.get(
                        "is_success",
                        False,
                    )
                )
            )
        )

    def _write_video(
        self,
        frames: list[np.ndarray],
    ) -> Path | None:
        """Write the episode video when configured."""

        if self._video_path is None:
            return None

        if not frames:
            raise RuntimeError(
                "Cannot write an episode video "
                "without frames"
            )

        self._video_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        print(
            f"[rollout] Writing episode video "
            f"path={self._video_path} "
            f"frames={len(frames)} "
            f"fps={self._video_fps}",
            flush=True,
        )

        write_video(
            self._video_path,
            frames,
            fps=self._video_fps,
        )

        print(
            f"[rollout] Episode video written "
            f"path={self._video_path}",
            flush=True,
        )

        return self._video_path
###
'''
rollout = SimulationRollout(
    environment=env,
    remote_client=client,
    env_preprocessor=env_preprocessor,
    env_postprocessor=env_postprocessor,
    policy_preprocessor=policy_preprocessor,
    policy_postprocessor=policy_postprocessor,
    prepare_policy_inputs=prepare_smolvla_inputs,
    action_dimension=policy_config.action_feature.shape[0],
    max_steps=300,
    video_path=Path(
        "outputs/libero_task_09_seed_000.mp4"
    ),
    video_fps=30,
)
with client:
    result = rollout.run(seed=0)
'''