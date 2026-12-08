#!/usr/bin/env python

"""Run passive SmolVLA rollout and calibration workers."""

from __future__ import annotations

import argparse
import os
import shlex
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import yaml

# Must be configured before importing MuJoCo / LIBERO modules.
os.environ.setdefault("MUJOCO_GL", "glfw")


import torch

from executorch.examples.qualcomm.robotics.datasets.libero import CalibrationDataset
from executorch.examples.qualcomm.robotics.datasets.utils import (
    CalibrationConfig,
    load_calibration_config,
)
from executorch.examples.qualcomm.robotics.policies.smolvla.config import SmolVLAConfig
from executorch.examples.qualcomm.robotics.policies.smolvla.policy import (
    prepare_smolvla_inputs,
)
from executorch.examples.qualcomm.robotics.remote_inference.client import RemoteClient
from executorch.examples.qualcomm.robotics.remote_inference.worker import (
    receive_worker,
    WORKER_COMPLETE,
    WorkerType,
)
from executorch.examples.qualcomm.robotics.rollout.rollout import (
    EpisodeResult,
    SimulationRollout,
)
from executorch.examples.qualcomm.robotics.transport.frame_socket import (
    ConnectionConfig,
)

from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.envs.configs import LiberoEnv
from lerobot.envs.factory import make_env, make_env_pre_post_processors
from lerobot.policies.factory import make_pre_post_processors
from torch import Tensor
from torch.utils.data import DataLoader
from tqdm import tqdm

DEFAULT_MODEL_ID = "lerobot/smolvla_libero"
DEFAULT_SERVER_HOST = "127.0.0.1"
DEFAULT_SERVER_PORT = 5555
DEFAULT_CALIBRATION_CONFIG = (
    Path(__file__).resolve().parents[2] / "datasets" / "examples" / "libero.yaml"
)

RULE_WIDTH = 72
DEVICE_TIMING_LABELS = {
    "embedding_ms": "Embedding model (vision + language + state)",
    "prefix_ms": "Prefix decoder",
    "expert_ms": "Action expert (10 denoise steps)",
}


def _colored(text: str, color_code: str) -> str:
    return f"\033[{color_code}m{text}\033[0m" if sys.stdout.isatty() else text


OBSERVATION_RENAME_MAP = {
    "observation.images.image": "observation.images.camera1",
    "observation.images.image2": "observation.images.camera2",
}


LIBERO_CAMERA_CONFIG = {
    "camera_name": ("agentview_image," "robot0_eye_in_hand_image"),
    "camera_name_mapping": {
        "agentview_image": "image",
        "robot0_eye_in_hand_image": "image2",
    },
}


PreparePolicyInputs = Callable[
    [Mapping[str, object]],
    Mapping[str, Tensor],
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the SmolVLA eval-site rollout worker controlled by e2e-site.",
    )

    parser.add_argument(
        "--model-id",
        default=DEFAULT_MODEL_ID,
    )

    # Connection
    parser.add_argument(
        "--host",
        default=DEFAULT_SERVER_HOST,
    )
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_SERVER_PORT,
    )
    parser.add_argument(
        "--connect-timeout-seconds",
        type=float,
        default=600.0,
    )
    parser.add_argument(
        "--connect-retry-interval-seconds",
        type=float,
        default=1.0,
    )
    parser.add_argument(
        "--read-timeout-seconds",
        type=float,
        default=3000.0,
    )
    parser.add_argument(
        "--write-timeout-seconds",
        type=float,
        default=3000.0,
    )

    # Rollout
    parser.add_argument(
        "--rollout-benchmark",
        choices=(
            "libero_spatial",
            "libero_object",
            "libero_goal",
            "libero_10",
            "libero_90",
        ),
        default="libero_10",
        help="LIBERO suite: libero_spatial, libero_object, libero_goal, libero_10, or libero_90.",
    )

    parser.add_argument(
        "--rollout-task-id",
        type=int,
        default=9,
    )
    parser.add_argument(
        "--rollout-case",
        action="append",
        metavar="SUITE:TASK_ID",
        help=(
            "Run a batch case. Repeat for multiple cases, for example "
            "--rollout-case libero_10:9 --rollout-case libero_object:3."
        ),
    )
    parser.add_argument(
        "--rollout-benchmarks",
        choices=("spatial", "object", "goal", "10", "90"),
        metavar="SUITE",
        nargs="+",
        help=(
            "Run every task in each LIBERO suite. Use spatial, object, goal, 10, "
            "or 90; for example --rollout-benchmarks 10 spatial goal."
        ),
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Read live rollout commands as 'run SUITE TASK_ID [PROMPT]' or 'exit'.",
    )
    parser.add_argument(
        "--custom-text-prompt",
        help=(
            "Replace the benchmark task instruction sent to the policy during "
            "rollout. Benchmark success no longer evaluates the overridden task."
        ),
    )

    parser.add_argument(
        "--rollout-episode-seed",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--rollout-max-steps",
        type=int,
        default=300,
    )

    parser.add_argument(
        "--rollout-video-fps",
        type=int,
        default=30,
    )

    parser.add_argument(
        "--rollout-video-tail-seconds",
        type=float,
        default=0.0,
        help=(
            "Keep the policy acting for this many seconds after a successful episode, "
            "recorded only in the rollout video; success and replan counts are fixed "
            "at success."
        ),
    )

    parser.add_argument(
        "--rollout-output-directory",
        type=Path,
        default=Path("outputs"),
    )
    parser.add_argument(
        "--rollout-summary-path",
        type=Path,
        help="YAML file receiving one record for every completed rollout case.",
    )
    parser.add_argument(
        "--calibration-config",
        type=Path,
        default=DEFAULT_CALIBRATION_CONFIG,
    )

    args = parser.parse_args()
    _validate_args(parser, args)
    return args


def _validate_args(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
) -> None:
    if args.rollout_case is not None and args.interactive:
        parser.error("--rollout-case cannot be combined with --interactive")
    if args.rollout_benchmarks is not None and (
        args.rollout_case is not None or args.interactive
    ):
        parser.error(
            "--rollout-benchmarks cannot be combined with --rollout-case or --interactive"
        )
    _validate_custom_prompt(parser, args.custom_text_prompt)
    _validate_positive_args(
        parser,
        (
            ("--rollout-task-id", args.rollout_task_id, False),
            ("--rollout-max-steps", args.rollout_max_steps, True),
            ("--rollout-video-fps", args.rollout_video_fps, True),
            ("--rollout-video-tail-seconds", args.rollout_video_tail_seconds, False),
            ("--connect-timeout-seconds", args.connect_timeout_seconds, True),
            (
                "--connect-retry-interval-seconds",
                args.connect_retry_interval_seconds,
                True,
            ),
            ("--read-timeout-seconds", args.read_timeout_seconds, True),
            ("--write-timeout-seconds", args.write_timeout_seconds, True),
        ),
    )


def _validate_custom_prompt(
    parser: argparse.ArgumentParser,
    prompt: str | None,
) -> None:
    if prompt is None:
        return
    if not prompt.strip():
        parser.error("--custom-text-prompt must be nonempty")
    if len(prompt.encode("utf-8")) > 4096:
        parser.error(
            "--custom-text-prompt exceeds the QNN runner limit of 4096 UTF-8 bytes"
        )


def _validate_positive_args(
    parser: argparse.ArgumentParser,
    values: tuple[tuple[str, int | float, bool], ...],
) -> None:
    for option, value, strictly_positive in values:
        if value < 0 or strictly_positive and value == 0:
            parser.error(
                f"{option} must be {'positive' if strictly_positive else 'nonnegative'}"
            )


def _parse_rollout_case(
    parser: argparse.ArgumentParser,
    value: str,
) -> tuple[str, int]:
    suite, separator, task_id_text = value.partition(":")
    if not separator or not suite or not task_id_text:
        parser.error("--rollout-case must have format SUITE:TASK_ID")
    valid_suites = {
        "libero_spatial",
        "libero_object",
        "libero_goal",
        "libero_10",
        "libero_90",
    }
    if suite not in valid_suites:
        parser.error(f"Unsupported LIBERO suite in --rollout-case: {suite!r}")
    try:
        task_id = int(task_id_text)
    except ValueError:
        parser.error("--rollout-case TASK_ID must be an integer")
    if task_id < 0:
        parser.error("--rollout-case TASK_ID must be nonnegative")
    return suite, task_id


def create_remote_client(
    args: argparse.Namespace,
) -> RemoteClient:
    """Create one connection for one worker execution."""
    return RemoteClient(
        ConnectionConfig(
            host=args.host,
            port=args.port,
            retry_timeout_seconds=args.connect_timeout_seconds,
            retry_interval_seconds=args.connect_retry_interval_seconds,
        ),
        read_timeout_seconds=args.read_timeout_seconds,
        write_timeout_seconds=args.write_timeout_seconds,
    )


def load_policy_processors(
    model_id: str,
):
    """Load the saved policy configuration and processors."""

    policy_config = PreTrainedConfig.from_pretrained(model_id)
    policy_config.pretrained_path = model_id
    policy_config.device = "cpu"

    (
        policy_preprocessor,
        policy_postprocessor,
    ) = make_pre_post_processors(
        policy_cfg=policy_config,
        pretrained_path=model_id,
        preprocessor_overrides={
            "device_processor": {
                "device": "cpu",
            },
            "rename_observations_processor": {
                "rename_map": OBSERVATION_RENAME_MAP,
            },
        },
    )

    return (
        policy_config,
        policy_preprocessor,
        policy_postprocessor,
    )


def create_policy_input_preparation(
    policy_config: PreTrainedConfig,
    smolvla_config: SmolVLAConfig,
    *,
    seed: int,
) -> PreparePolicyInputs:
    """Create a deterministic SmolVLA input preparation callable."""
    chunk_size = policy_config.chunk_size
    max_action_dimension = policy_config.max_action_dim
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    if max_action_dimension <= 0:
        raise ValueError(
            "max_action_dim must be positive, " f"got {max_action_dimension}"
        )
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)

    def prepare_policy_inputs(
        observation: Mapping[str, object]
    ) -> Mapping[str, Tensor]:
        observation_with_noise = dict(observation)
        observation_with_noise["noise"] = torch.randn(
            (1, chunk_size, max_action_dimension),
            generator=generator,
            dtype=torch.float32,
        )
        return (
            prepare_smolvla_inputs(
                observation_with_noise, observation_with_noise["noise"], smolvla_config
            )
            .to("cpu")
            .to_tensor_mapping()
        )

    return prepare_policy_inputs


def run_calibration_worker(
    *,
    client: RemoteClient,
    calibration_config: CalibrationConfig,
    policy_config: PreTrainedConfig,
    policy_preprocessor: Any,
) -> None:
    """Send selected observations for remote PTQ calibration."""

    print(
        f"[calibration-worker] Loading dataset "
        f"dataset={calibration_config.dataset_id!r}",
        flush=True,
    )

    prepare_policy_inputs = create_policy_input_preparation(
        policy_config,
        SmolVLAConfig.from_hf_policy(policy_config.pretrained_path),
        seed=calibration_config.seed,
    )
    policy_preprocessor.reset()

    dataset = LeRobotDataset(
        calibration_config.dataset_id,
        video_backend="pyav",
    )
    calibration_dataset = CalibrationDataset(
        dataset,
        global_task_ids=calibration_config.global_task_ids,
        max_episodes=calibration_config.max_episodes,
        observation_interval=calibration_config.observation_interval,
    )
    observations = DataLoader(
        calibration_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
    )

    accepted = client.exchange({"observation_count": len(calibration_dataset)})
    if accepted is not True:
        raise RuntimeError("e2e-site did not accept calibration data")

    for idx, sample in enumerate(
        tqdm(
            observations,
            total=len(observations),
            desc="Calibrate observations",
        ),
        start=1,
    ):

        model_inputs = dict(prepare_policy_inputs(policy_preprocessor(sample)))

        acknowledged = client.exchange(model_inputs)

        if acknowledged is not True:
            raise RuntimeError(
                "e2e-site did not acknowledge " f"calibration observation " f"{idx}"
            )

    print(
        f"[calibration-worker] Completed " f"observations={len(calibration_dataset)}",
        flush=True,
    )

    return


_ROLL_OUT_SUITES = {
    "spatial": ("libero_spatial", 10),
    "object": ("libero_object", 10),
    "goal": ("libero_goal", 10),
    "10": ("libero_10", 10),
    "90": ("libero_90", 90),
}


def _rollout_cases(args: argparse.Namespace) -> list[str]:
    if args.rollout_benchmarks is not None:
        return [
            f"{suite}:{task_id}"
            for benchmark in args.rollout_benchmarks
            for suite, task_count in (_ROLL_OUT_SUITES[benchmark],)
            for task_id in range(task_count)
        ]
    return args.rollout_case or [f"{args.rollout_benchmark}:{args.rollout_task_id}"]


def _run_rollout_cases(
    *,
    client: RemoteClient,
    args: argparse.Namespace,
    policy_config: PreTrainedConfig,
    policy_preprocessor: Any,
    policy_postprocessor: Any,
    name: str,
    records: list[dict[str, object]],
) -> None:
    rollout_cases = _rollout_cases(args)
    for index, rollout_case in enumerate(rollout_cases, start=1):
        args.rollout_benchmark, args.rollout_task_id = _parse_rollout_case(
            argparse.ArgumentParser(add_help=False), rollout_case
        )
        result, device_timings_ms = run_rollout_worker(
            client=client,
            args=args,
            policy_config=policy_config,
            policy_preprocessor=policy_preprocessor,
            policy_postprocessor=policy_postprocessor,
            name=f"{name}_{index:02d}",
            rollout_number=index,
        )
        _record_rollout(
            records,
            args=args,
            graph=name,
            result=result,
            device_timings_ms=device_timings_ms,
        )


def _run_interactive_rollouts(
    *,
    client: RemoteClient,
    args: argparse.Namespace,
    policy_config: PreTrainedConfig,
    policy_preprocessor: Any,
    policy_postprocessor: Any,
    name: str,
    records: list[dict[str, object]],
) -> None:
    print("[live] Enter 'run SUITE TASK_ID [PROMPT]' or 'exit'.", flush=True)
    case_index = 0
    while True:
        try:
            command = input("smolvla> ").strip()
        except EOFError:
            command = "exit"
        if command == "exit":
            return
        try:
            fields = shlex.split(command)
        except ValueError as error:
            print(f"[live] Invalid command: {error}", flush=True)
            continue
        if len(fields) < 3 or fields[0] != "run":
            print("[live] Expected 'run SUITE TASK_ID [PROMPT]' or 'exit'.", flush=True)
            continue
        try:
            args.rollout_benchmark, args.rollout_task_id = _parse_rollout_case(
                argparse.ArgumentParser(add_help=False), f"{fields[1]}:{fields[2]}"
            )
            command_prompt = " ".join(fields[3:]) or args.custom_text_prompt
            _validate_custom_prompt(
                argparse.ArgumentParser(add_help=False), command_prompt
            )
        except SystemExit:
            print("[live] Invalid rollout case or prompt.", flush=True)
            continue
        original_prompt = args.custom_text_prompt
        args.custom_text_prompt = command_prompt
        case_index += 1
        try:
            result, device_timings_ms = run_rollout_worker(
                client=client,
                args=args,
                policy_config=policy_config,
                policy_preprocessor=policy_preprocessor,
                policy_postprocessor=policy_postprocessor,
                name=f"{name}_{case_index:02d}",
                rollout_number=case_index,
            )
        except ValueError as error:
            print(f"[live] Invalid rollout case: {error}", flush=True)
            continue
        finally:
            args.custom_text_prompt = original_prompt
        _record_rollout(
            records,
            args=args,
            graph=name,
            result=result,
            device_timings_ms=device_timings_ms,
        )


def run_rollout_worker(
    *,
    client: RemoteClient,
    args: argparse.Namespace,
    policy_config: PreTrainedConfig,
    policy_preprocessor: Any,
    policy_postprocessor: Any,
    name: str = "rollout",
    rollout_number: int = 1,
) -> tuple[EpisodeResult, list[dict[str, float]]]:
    """Run one remote closed-loop rollout."""
    env_cfg = LiberoEnv(
        task=args.rollout_benchmark,
        task_ids=[args.rollout_task_id],
        **LIBERO_CAMERA_CONFIG,
    )
    env = make_env(env_cfg, n_envs=1, use_async_envs=False)
    suite = next(iter(env))
    env = env[suite][next(iter(env[suite]))]
    env_preprocessor, env_postprocessor = make_env_pre_post_processors(
        env_cfg=env_cfg,
        policy_cfg=policy_config,
    )
    video_path = args.rollout_output_directory / (
        f"{args.rollout_benchmark}_task_{args.rollout_task_id:02d}_"
        f"seed_{args.rollout_episode_seed:03d}_{name}.mp4"
    )
    prepare_policy_inputs = create_policy_input_preparation(
        policy_config,
        SmolVLAConfig.from_hf_policy(args.model_id),
        seed=args.rollout_episode_seed,
    )
    task_descriptions = list(env.call("task_description"))
    if len(task_descriptions) != 1 or not isinstance(task_descriptions[0], str):
        raise ValueError("Expected one LIBERO task description")
    instruction = args.custom_text_prompt or task_descriptions[0]
    _print_rollout_header(args, rollout_number, task_descriptions[0])

    # The first request of each episode tells the device runner to start a new
    # noise chain. QNN rollouts reply with actions plus device compute timing;
    # eager validation rollouts reply with the action tensor only.
    new_episode = True
    device_timings_ms: list[dict[str, float]] = []

    def predict_action_chunk(inputs: Mapping[str, Tensor]) -> object:
        nonlocal new_episode
        response = client.exchange(
            {
                "instruction": instruction,
                "inputs": dict(inputs),
                "new_episode": new_episode,
            }
        )
        new_episode = False
        if isinstance(response, dict):
            device_timings_ms.append(response["device_timing_ms"])
            return response["actions"]
        return response

    def print_plan(plan: int, step: int, round_trip_seconds: float) -> None:
        line = (
            f"   Replan {plan:>2} · step {step:>3} · "
            f"round trip {round_trip_seconds * 1000.0:.0f} ms"
        )
        if len(device_timings_ms) == plan:
            line += f" · device {device_timings_ms[-1]['total_ms']:.0f} ms"
        print(line, flush=True)

    rollout = SimulationRollout(
        env=env,
        env_preprocessor=env_preprocessor,
        env_postprocessor=env_postprocessor,
        policy_preprocessor=policy_preprocessor,
        policy_postprocessor=policy_postprocessor,
        prepare_policy_inputs=prepare_policy_inputs,
        predict_action_chunk=predict_action_chunk,
        action_dimension=policy_config.action_feature.shape[0],
        max_steps=args.rollout_max_steps,
        video_path=video_path,
        video_fps=args.rollout_video_fps,
        video_tail_seconds=args.rollout_video_tail_seconds,
        task_override=args.custom_text_prompt,
        on_plan=print_plan,
    )
    result = rollout.run(seed=args.rollout_episode_seed)
    # Predictions made while recording the video tail come after the episode's plans.
    return result, device_timings_ms[: result.num_plans]


def _record_rollout(
    records: list[dict[str, object]],
    *,
    args: argparse.Namespace,
    graph: str,
    result: EpisodeResult,
    device_timings_ms: list[dict[str, float]],
) -> None:
    record = {
        "graph": graph,
        "benchmark": args.rollout_benchmark,
        "task_id": args.rollout_task_id,
        "replan_count": result.num_plans,
        "mean_prediction_seconds": result.mean_prediction_round_trip_seconds,
        "success": result.success,
        "video_path": str(result.video_path) if result.video_path else None,
    }
    if device_timings_ms:
        record["mean_device_ms"] = {
            name: sum(timing[name] for timing in device_timings_ms)
            / len(device_timings_ms)
            for name in device_timings_ms[0]
        }
    records.append(record)
    _print_rollout_summary(record, result)


def _print_rollout_header(
    args: argparse.Namespace, rollout_number: int, benchmark_task: str
) -> None:
    rule = "═" * RULE_WIDTH
    lines = [
        "",
        rule,
        f" ▶ Rollout {rollout_number} │ {args.rollout_benchmark} task {args.rollout_task_id}",
    ]
    if args.custom_text_prompt is None:
        lines.append(f"   Instruction:    {benchmark_task}")
    else:
        lines += [
            f"   Custom prompt:  {args.custom_text_prompt}",
            f"   Benchmark task: {benchmark_task}  (success still checks this task)",
        ]
    lines += [
        f"   Env seed {args.rollout_episode_seed} · max {args.rollout_max_steps} steps"
        f" · video tail {args.rollout_video_tail_seconds:g} s",
        rule,
    ]
    print("\n".join(lines), flush=True)


def _print_rollout_summary(record: dict[str, object], result: EpisodeResult) -> None:
    if result.success:
        outcome = _colored("SUCCESS", "1;32")
    elif result.reached_max_steps:
        outcome = _colored("FAILED", "1;31") + "  (max steps reached)"
    else:
        outcome = _colored("FAILED", "1;31")
    lines = [
        "┌─ Rollout summary " + "─" * (RULE_WIDTH - 18),
        f"│ • Result:          {outcome}",
        f"│ • Steps:           {result.steps}   (replans: {result.num_plans})",
        f"│ • Round trip:      {record['mean_prediction_seconds'] * 1000.0:.0f} ms / replan"
        "   (eval site ⇄ policy)",
    ]
    device_ms = record.get("mean_device_ms")
    if device_ms is not None:
        lines.append(f"│ • Device compute:  {device_ms['total_ms']:.1f} ms / replan")
        lines += [
            f"│     - {label:<46}{device_ms[name]:>6.1f} ms"
            for name, label in DEVICE_TIMING_LABELS.items()
        ]
    lines += [
        f"│ • Video:           {record['video_path']}",
        "└" + "─" * (RULE_WIDTH - 1),
    ]
    print("\n".join(lines), flush=True)


def _write_rollout_summary(path: Path, records: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as file:
        yaml.safe_dump({"rollouts": records}, file, sort_keys=False)


def _run_selected_rollout(
    *,
    client: RemoteClient,
    args: argparse.Namespace,
    policy_config: PreTrainedConfig,
    policy_preprocessor: Any,
    policy_postprocessor: Any,
    name: str,
    records: list[dict[str, object]],
) -> None:
    if args.interactive:
        _run_interactive_rollouts(
            client=client,
            args=args,
            policy_config=policy_config,
            policy_preprocessor=policy_preprocessor,
            policy_postprocessor=policy_postprocessor,
            name=name,
            records=records,
        )
        return
    _run_rollout_cases(
        client=client,
        args=args,
        policy_config=policy_config,
        policy_preprocessor=policy_preprocessor,
        policy_postprocessor=policy_postprocessor,
        name=name,
        records=records,
    )


def main() -> None:
    args = parse_args()
    args.rollout_output_directory.mkdir(parents=True, exist_ok=True)
    summary_path = args.rollout_summary_path or (
        args.rollout_output_directory / "rollout_summary.yaml"
    )
    records: list[dict[str, object]] = []
    policy_config, policy_preprocessor, policy_postprocessor = load_policy_processors(
        args.model_id
    )
    try:
        while True:
            print(
                f"[eval-site] Waiting for e2e-site host={args.host} port={args.port}",
                flush=True,
            )
            client = create_remote_client(args)
            with client:
                worker, name = receive_worker(client)
                if worker is WorkerType.SHUTDOWN:
                    print("[eval-site] SHUTDOWN requested by e2e-site", flush=True)
                    break
                if worker is WorkerType.ROLLOUT:
                    try:
                        _run_selected_rollout(
                            client=client,
                            args=args,
                            policy_config=policy_config,
                            policy_preprocessor=policy_preprocessor,
                            policy_postprocessor=policy_postprocessor,
                            name=name,
                            records=records,
                        )
                    except KeyboardInterrupt:
                        print(
                            "[eval-site] Live session interrupted; closing runner.",
                            flush=True,
                        )
                    acknowledged = client.exchange(WORKER_COMPLETE)
                    if acknowledged is not True:
                        raise RuntimeError(
                            "e2e-site did not acknowledge "
                            f"rollout completion name={name!r}"
                        )
                    continue
                if worker is WorkerType.CALIBRATION:
                    calibration_config = load_calibration_config(
                        args.calibration_config
                    )
                    run_calibration_worker(
                        client=client,
                        calibration_config=calibration_config,
                        policy_config=policy_config,
                        policy_preprocessor=policy_preprocessor,
                    )
                    acknowledged = client.exchange(WORKER_COMPLETE)
                    if acknowledged is not True:
                        raise RuntimeError(
                            "e2e-site did not acknowledge calibration completion"
                        )
                    continue
                raise RuntimeError(f"Unhandled worker type: {worker!r}")
    finally:
        _write_rollout_summary(summary_path, records)
        print(f"[eval-site] Wrote rollout summary path={summary_path}", flush=True)


if __name__ == "__main__":
    main()
