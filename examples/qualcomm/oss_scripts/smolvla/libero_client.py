"""Run one LIBERO episode against a compatible SmolVLA policy socket."""

import argparse
import os
import socket
import struct
import sys
import time
import logging
from collections import deque
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "glfw")

import msgpack
import numpy as np
import torch

# lerobot == 0.4.4
from lerobot.configs.policies import PreTrainedConfig
from lerobot.envs.factory import make_env, make_env_pre_post_processors
from lerobot.envs.configs import LiberoEnv
from lerobot.envs.utils import preprocess_observation
from lerobot.policies.factory import make_pre_post_processors
from lerobot.utils.io_utils import write_video

_FRAME = struct.Struct(">I")
_TENSOR_TAG = "__nd__"
_FIXED_NOISE: torch.Tensor | None = None

MODEL_ID = "lerobot/smolvla_libero"
TYPES = {
    "spatial": "libero_spatial",
    "object": "libero_object",
    "goal": "libero_goal",
    "10": "libero_10",
    "90": "libero_90",
}
RENAME_MAP = {
    "observation.images.image": "observation.images.camera1",
    "observation.images.image2": "observation.images.camera2",
}
CAMERA_KW = {
    "camera_name": "agentview_image,robot0_eye_in_hand_image",
    "camera_name_mapping": {
        "agentview_image": "image",
        "robot0_eye_in_hand_image": "image2",
    },
}


def _to_payload(array: np.ndarray, is_torch: bool) -> dict:
    array = np.ascontiguousarray(array)
    return {
        _TENSOR_TAG: True,
        "torch": is_torch,
        "dtype": str(array.dtype),
        "shape": list(array.shape),
        "data": array.tobytes(),
    }


def _codec_default(obj: object) -> object:
    if isinstance(obj, torch.Tensor):
        return _to_payload(obj.detach().cpu().numpy(), is_torch=True)
    if isinstance(obj, np.ndarray):
        return _to_payload(obj, is_torch=False)
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(f"Cannot serialize type {type(obj)}")


def _codec_object_hook(value: dict) -> object:
    if value.get(_TENSOR_TAG):
        array = np.frombuffer(value["data"], dtype=np.dtype(value["dtype"])).reshape(
            value["shape"]
        )
        if value["torch"]:
            return torch.from_numpy(array.copy())
        return array.copy()
    return value


def _encode(obj: object) -> bytes:
    return msgpack.packb(obj, default=_codec_default, use_bin_type=True)


def _decode(payload: bytes) -> object:
    return msgpack.unpackb(payload, object_hook=_codec_object_hook, raw=False)


def _recv_exact(connection: socket.socket, size: int) -> bytes:
    chunks = []
    remaining = size
    while remaining > 0:
        chunk = connection.recv(remaining)
        if not chunk:
            raise ConnectionError("socket closed while receiving")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _recv_message(connection: socket.socket) -> bytes:
    header = _recv_exact(connection, _FRAME.size)
    (length,) = _FRAME.unpack(header)
    return _recv_exact(connection, length)


def _receive_output_filename(sock: socket.socket) -> str | None:
    preamble = _decode(_recv_message(sock))
    if not isinstance(preamble, dict) or "output_filename" not in preamble:
        raise ValueError("Server preamble must be a mapping with output_filename")

    output_filename = preamble["output_filename"]
    if output_filename is None:
        return None
    if not isinstance(output_filename, str):
        raise ValueError("Server preamble output_filename must be a string or null")

    path = Path(output_filename)
    if (
        not output_filename
        or path.is_absolute()
        or any(part == ".." for part in path.parts)
        or "/" in output_filename
        or "\\" in output_filename
        or path.name != output_filename
    ):
        raise ValueError(f"Invalid server output filename: {output_filename!r}")
    return output_filename


def _send_message(connection: socket.socket, payload: bytes) -> None:
    connection.sendall(_FRAME.pack(len(payload)) + payload)


def build(env_cfg):
    envs = make_env(env_cfg, n_envs=1, use_async_envs=False)
    suite = next(iter(envs))
    inner = envs[suite]
    env = inner[next(iter(inner))]
    try:
        policy_cfg = PreTrainedConfig.from_pretrained(MODEL_ID)
        policy_cfg.pretrained_path = MODEL_ID
        policy_cfg.device = "cpu"
        preprocessor, postprocessor = make_pre_post_processors(
            policy_cfg=policy_cfg,
            pretrained_path=MODEL_ID,
            preprocessor_overrides={
                "device_processor": {"device": "cpu"},
                "rename_observations_processor": {"rename_map": RENAME_MAP},
            },
        )
        env_preprocessor, env_postprocessor = make_env_pre_post_processors(
            env_cfg=env_cfg, policy_cfg=policy_cfg
        )
        return (
            env,
            policy_cfg,
            preprocessor,
            postprocessor,
            env_preprocessor,
            env_postprocessor,
        )
    except BaseException:
        try:
            env.close()
        except BaseException:
            pass
        raise


def server_observation(observation: dict) -> dict:
    return {
        key: value.detach().cpu()
        for key, value in observation.items()
        if key.startswith("observation.") and isinstance(value, torch.Tensor)
    }


def _init_fixed_noise(args: argparse.Namespace, policy_cfg) -> None:
    global _FIXED_NOISE
    if args.fixed_noise and _FIXED_NOISE is None:
        generator = torch.Generator()
        generator.manual_seed(args.seed)
        _FIXED_NOISE = torch.randn(
            1, policy_cfg.chunk_size, policy_cfg.max_action_dim, generator=generator
        )


def _connect_with_retry(args: argparse.Namespace) -> socket.socket:
    timeout = args.connect_retry_seconds
    deadline = time.monotonic() + timeout
    last_error: OSError | None = None

    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            error = ConnectionError(
                f"Unable to connect to policy server {args.host}:{args.port} "
                f"within {timeout} seconds: {last_error or 'no connection attempt completed'}"
            )
            if last_error is not None:
                raise error from last_error
            raise error
        try:
            return socket.create_connection((args.host, args.port), timeout=remaining)
        except OSError as error:
            last_error = error
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ConnectionError(
                    f"Unable to connect to policy server {args.host}:{args.port} "
                    f"within {timeout} seconds: {last_error}"
                ) from last_error
            time.sleep(min(args.connect_retry_interval, remaining))


def run_episode(
    args: argparse.Namespace,
    *,
    sock: socket.socket,
    output: Path,
) -> tuple[bool, int, int, Path]:
    env = None
    frames = []
    success = False
    replans = 0
    try:
        env_cfg = LiberoEnv(task=TYPES[args.task], task_ids=[args.task_id], **CAMERA_KW)
        (
            env,
            policy_cfg,
            preprocessor,
            postprocessor,
            env_preprocessor,
            env_postprocessor,
        ) = build(env_cfg)
        raw_observation, _ = env.reset(seed=args.seed)
        task_description = list(env.call("task_description"))[0]
        print(f"[client] task={task_description!r}", flush=True)

        _init_fixed_noise(args, policy_cfg)

        torch.manual_seed(args.seed)

        actions = deque()
        for _ in range(args.max_steps):
            frames.append(env.call("render")[0])
            observation = preprocess_observation(raw_observation)
            observation["task"] = [task_description]
            observation = env_preprocessor(observation)
            observation = preprocessor(observation)

            if not actions:
                request = server_observation(observation)
                if _FIXED_NOISE is None:
                    request["noise"] = torch.randn(
                        1, policy_cfg.chunk_size, policy_cfg.max_action_dim
                    )
                else:
                    logging.info("Using fixed noise for action generation")
                    request["noise"] = _FIXED_NOISE
                print(f"[client] sending replan {replans + 1}", flush=True)
                _send_message(sock, _encode(request))
                print(f"[client] waiting for replan {replans + 1}", flush=True)
                chunk = _decode(_recv_message(sock))
                if not isinstance(chunk, torch.Tensor) or chunk.shape != (
                    1,
                    policy_cfg.chunk_size,
                    policy_cfg.max_action_dim,
                ):
                    raise ValueError(
                        "Server returned invalid action chunk "
                        f"{type(chunk)} {getattr(chunk, 'shape', None)}"
                    )
                actions.extend(chunk[0])
                replans += 1

            action = actions.popleft().unsqueeze(0)
            action = action[:, : policy_cfg.action_feature.shape[0]]
            action = postprocessor(action)
            action_numpy = env_postprocessor({"action": action})["action"].cpu().numpy()
            raw_observation, _, terminated, truncated, info = env.step(action_numpy)
            success |= bool(np.any(np.asarray(info.get("is_success", False))))
            if bool(np.all(terminated) or np.all(truncated)):
                break
    finally:
        active_error = sys.exc_info()[1]
        socket_error: BaseException | None = None
        try:
            if sock is not None:
                sock.close()
        except BaseException as error:
            socket_error = error
        try:
            if env is not None:
                env.close()
        except BaseException:
            if active_error is None and socket_error is None:
                raise
        if active_error is None and socket_error is not None:
            raise socket_error

    output.parent.mkdir(parents=True, exist_ok=True)
    write_video(output, frames, fps=30)
    print(
        f"[client] success={success} steps={len(frames)} replans={replans} video={output}",
        flush=True,
    )
    return success, len(frames), replans, output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=TYPES, default="spatial")
    parser.add_argument("--task-id", type=int, default=9)
    parser.add_argument("--host", default="localhost", help="Model policy server host")
    parser.add_argument("--port", type=int, default=5555, help="Model policy server port")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for reproducibility")
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--fixed-noise", action="store_true")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--connect-retry-seconds", type=float, default=5.0)
    parser.add_argument("--connect-retry-interval", type=float, default=1.0)
    args = parser.parse_args()
    if args.connect_retry_seconds <= 0:
        raise ValueError("--connect-retry-seconds must be greater than zero")
    if args.connect_retry_interval <= 0:
        raise ValueError("--connect-retry-interval must be greater than zero")
    while True:
        sock = _connect_with_retry(args)
        output_filename = _receive_output_filename(sock)
        if output_filename is None:
            sock.close()
            return
        run_episode(args, sock=sock, output=args.output_dir / output_filename)


if __name__ == "__main__":
    main()
