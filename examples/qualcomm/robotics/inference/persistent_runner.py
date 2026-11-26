from __future__ import annotations

import logging
import os
import socket
import struct
import subprocess
import time
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

from executorch.examples.qualcomm.robotics.policies.smolvla.policy import SmolVLAInputs
from torch import Tensor

if TYPE_CHECKING:
    from executorch.backends.qualcomm.export_utils import QnnConfig

_ACTION_HORIZON = 50
_ACTION_DIM = 32
_ACTIONS_SHAPE = (1, _ACTION_HORIZON, _ACTION_DIM)
_TIMING_FIELDS = ("embedding_ms", "prefix_ms", "expert_ms", "total_ms")


class PersistentRunnerPolicy:
    """Serve full SmolVLA requests through one resident device runner."""

    device_tokenizer = True

    _MAGIC = 0x534D564C
    _VERSION = 3
    _REQUEST = 1
    _RESPONSE = 2
    _NEW_EPISODE = 1 << 0
    # magic, version, type, request_id, flags, instruction_size
    _REQUEST_HEADER = struct.Struct("!6I")
    # magic, version, type, request_id, error, then device timing in microseconds
    _RESPONSE_HEADER = struct.Struct("!9I")

    def __init__(
        self,
        pte_path: Path,
        qnn_config: QnnConfig,
        runner_path: Path,
        tokenizer_path: Path,
        *,
        host_port: int,
        device_port: int,
        device_noise: bool = False,
        noise_seed: int = 1234,
        fixed_noise: bool = False,
        idle_timeout_seconds: int = 60,
    ) -> None:
        self._pte_path = pte_path
        self._qnn_config = qnn_config
        self._runner_path = runner_path
        self._tokenizer_path = tokenizer_path
        self._host_port = host_port
        self._device_port = device_port
        self.device_noise = device_noise
        self._noise_seed = noise_seed
        self._idle_timeout_seconds = idle_timeout_seconds
        self._fixed_noise = fixed_noise
        self._request_id = 0
        self._socket: socket.socket | None = None
        self._process: subprocess.Popen[bytes] | None = None

    def _adb_command(self, *args: str) -> list[str]:
        command = ["adb"]
        if self._qnn_config.host:
            command.extend(("-H", self._qnn_config.host))
        if self._qnn_config.device:
            command.extend(("-s", self._qnn_config.device))
        command.extend(args)
        return command

    def _connect(self, timeout: float) -> None:
        endpoint = self._qnn_config.host or "127.0.0.1"
        deadline = time.monotonic() + timeout
        while True:
            try:
                self._socket = socket.create_connection((endpoint, self._host_port), 1)
                self._socket.settimeout(None)
                return
            except OSError as error:
                if time.monotonic() >= deadline:
                    raise RuntimeError(
                        "Persistent SmolVLA runner did not become ready"
                    ) from error
                time.sleep(0.1)

    def _wait_until_listening(self, timeout: float) -> None:
        """Wait until the device runner accepts connections.

        adb forward accepts on the host before the device port listens and then
        closes the connection, so a successful connect alone proves nothing. A
        connection that stays open without data means the runner accepted it.
        """
        endpoint = self._qnn_config.host or "127.0.0.1"
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                with socket.create_connection((endpoint, self._host_port), 1) as probe:
                    probe.settimeout(0.5)
                    if probe.recv(1) == b"":
                        time.sleep(0.2)
                        continue
                    raise RuntimeError("Persistent SmolVLA runner sent unexpected data")
            except socket.timeout:
                return
            except OSError:
                time.sleep(0.2)
        raise RuntimeError("Persistent SmolVLA runner did not start listening")

    def start(self) -> None:
        if self._socket is not None:
            return
        try:
            from executorch.backends.qualcomm.export_utils import SimpleADB

            workspace = "/data/local/tmp/smolvla_persistent_runner"
            runner_name = self._runner_path.name
            # A runner left from an earlier session keeps the listen port, so the
            # new runner fails to bind and the host would talk to the old model.
            # Match the full command line: comm is truncated to 15 characters, and
            # the bracket keeps the pattern from matching this shell itself.
            stale_runner = f"[{runner_name[0]}]{runner_name[1:]} --model_path"
            subprocess.run(
                self._adb_command(
                    "shell",
                    f"pkill -f '{stale_runner}'; "
                    f"while pgrep -f '{stale_runner}' >/dev/null; do sleep 0.1; done",
                ),
                check=True,
            )
            adb = SimpleADB(
                qnn_config=self._qnn_config,
                pte_path=str(self._pte_path),
                runner=os.path.relpath(
                    self._runner_path, self._qnn_config.build_folder
                ),
                workspace=workspace,
            )
            adb.push(files=[str(self._tokenizer_path)])
            subprocess.run(
                self._adb_command(
                    "forward", f"tcp:{self._host_port}", f"tcp:{self._device_port}"
                ),
                check=True,
            )
            tokenizer_name = self._tokenizer_path.resolve().name
            noise_args = ""
            if self.device_noise:
                noise_args = f" --device_noise --noise_seed {self._noise_seed}"
                if self._fixed_noise:
                    noise_args += " --fixed_noise"
            # The braces keep the shell in the workspace so $! is the runner's pid
            # and the pid file lands where _stop_device_runner() reads it.
            command = (
                f"cd {workspace} && chmod +x {runner_name} && "
                "export LD_LIBRARY_PATH=. ADSP_LIBRARY_PATH=. && "
                f"{{ ./{runner_name} --model_path {self._pte_path.name} "
                f"--tokenizer_path {tokenizer_name} "
                f"--listen_port {self._device_port} "
                f"--idle_timeout_seconds {self._idle_timeout_seconds}{noise_args} "
                "> persistent_runner.log 2>&1 & "
                "echo $! > persistent_runner.pid; wait $!; }"
            )
            self._process = subprocess.Popen(
                self._adb_command("shell", command),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            self._wait_until_listening(120)
        except BaseException:
            self.close()
            raise
        if self.device_noise:
            logging.info(
                "Persistent SmolVLA runner ready with device-native noise stream "
                "(seed=%d, fixed_noise=%s, idle_timeout_seconds=%d); repeated "
                "instructions reuse tokenization",
                self._noise_seed,
                self._fixed_noise,
                self._idle_timeout_seconds,
            )
        else:
            logging.info(
                "Persistent SmolVLA runner ready with host-provided noise "
                "(idle_timeout_seconds=%d); repeated instructions reuse tokenization",
                self._idle_timeout_seconds,
            )

    @staticmethod
    def _recv_exact(connection: socket.socket, size: int) -> bytes:
        chunks = []
        while size:
            chunk = connection.recv(size)
            if not chunk:
                raise ConnectionError("Persistent SmolVLA runner disconnected")
            chunks.append(chunk)
            size -= len(chunk)
        return b"".join(chunks)

    def predict_action_chunk(
        self,
        inputs: Mapping[str, Tensor],
        *,
        instruction: str,
        new_episode: bool,
    ) -> tuple[Tensor, dict[str, float]]:
        """Return actions and the runner's device compute time in milliseconds."""
        return self.forward_prepared(
            SmolVLAInputs.from_tensor_mapping(inputs),
            instruction,
            new_episode=new_episode,
        )

    def forward_prepared(
        self, inputs: SmolVLAInputs, instruction: str, *, new_episode: bool
    ) -> tuple[Tensor, dict[str, float]]:
        if self._socket is None:
            self._connect(10)
        assert self._socket is not None
        if not isinstance(instruction, str) or not instruction:
            raise ValueError("Persistent runner requires a nonempty task instruction")
        instruction_bytes = instruction.encode("utf-8")
        if len(instruction_bytes) > 4096:
            raise ValueError("SmolVLA instruction exceeds persistent protocol limit")
        request_id = self._request_id
        self._request_id += 1
        payload = [
            self._REQUEST_HEADER.pack(
                self._MAGIC,
                self._VERSION,
                self._REQUEST,
                request_id,
                self._NEW_EPISODE if new_episode else 0,
                len(instruction_bytes),
            ),
            instruction_bytes,
            inputs.pixel_values.detach().cpu().contiguous().numpy().tobytes(),
            inputs.image_masks.detach().cpu().contiguous().numpy().tobytes(),
            inputs.state.detach().cpu().contiguous().numpy().tobytes(),
        ]
        if not self.device_noise:
            payload.append(inputs.noise.detach().cpu().contiguous().numpy().tobytes())
        try:
            self._socket.sendall(b"".join(payload))
            response = self._recv_exact(self._socket, self._RESPONSE_HEADER.size)
            magic, version, message_type, response_id, error, *timing_us = (
                self._RESPONSE_HEADER.unpack(response)
            )
            if (magic, version, message_type, response_id) != (
                self._MAGIC,
                self._VERSION,
                self._RESPONSE,
                request_id,
            ):
                raise RuntimeError(
                    "Persistent SmolVLA runner returned an invalid response"
                )
            if error:
                raise RuntimeError(f"Persistent SmolVLA runner failed: 0x{error:x}")
            actions = np.frombuffer(
                self._recv_exact(self._socket, _ACTION_HORIZON * _ACTION_DIM * 4),
                dtype=np.float32,
            ).copy()
        finally:
            self._socket.close()
            self._socket = None
        timing_ms = {
            name: value / 1000.0 for name, value in zip(_TIMING_FIELDS, timing_us)
        }
        return torch.from_numpy(actions.reshape(_ACTIONS_SHAPE)), timing_ms

    def _stop_device_runner(self) -> None:
        subprocess.run(
            self._adb_command(
                "shell",
                "workspace=/data/local/tmp/smolvla_persistent_runner; "
                "if test -f $workspace/persistent_runner.pid; then "
                "kill $(cat $workspace/persistent_runner.pid) 2>/dev/null || true; "
                "rm -f $workspace/persistent_runner.pid; fi",
            ),
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    def close(self) -> None:
        if self._socket is not None:
            self._socket.close()
            self._socket = None
        self._stop_device_runner()
        if self._process is not None:
            try:
                self._process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._process.terminate()
                try:
                    self._process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self._process.kill()
                    self._process.wait()
            self._process = None
        subprocess.run(
            self._adb_command("forward", "--remove", f"tcp:{self._host_port}"),
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    def __enter__(self) -> PersistentRunnerPolicy:
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


__all__ = ["PersistentRunnerPolicy"]
