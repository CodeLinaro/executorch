"""Serve one SmolVLA policy through the established framed tensor protocol."""

from __future__ import annotations

import socket
import struct
from collections.abc import Callable
from typing import TYPE_CHECKING

import msgpack
import numpy as np
import torch

if TYPE_CHECKING:
    from .module.smolvla_flow_matching import SmolVLAInputs
    from .policy import DevicePolicy, HostPolicy


CapturePreparedInput = Callable[["SmolVLAInputs"], None]

_FRAME = struct.Struct(">I")
_TENSOR_TAG = "__nd__"
_ACTION_SHAPE = (1, 50, 32)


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


def _send_message(connection: socket.socket, payload: bytes) -> None:
    connection.sendall(_FRAME.pack(len(payload)) + payload)


class PolicyServer:
    """Bind a listener for one policy-serving stage."""

    def __init__(self, host: str, port: int) -> None:
        self._host = host
        self._port = port

    def serve_stage(
        self,
        policy: HostPolicy | DevicePolicy,
        *,
        output_filename: str,
        capture_prepared_input: CapturePreparedInput | None = None,
    ) -> None:
        if (
            not output_filename
            or output_filename in {".", ".."}
            or "/" in output_filename
            or "\\" in output_filename
        ):
            raise ValueError("output_filename must be a nonempty basename")

        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        connection: socket.socket | None = None
        try:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind((self._host, self._port))
            listener.listen(1)
            connection, _ = listener.accept()
            _send_message(connection, _encode({"output_filename": output_filename}))
            self._serve_connection(connection, policy, capture_prepared_input)
        finally:
            try:
                if connection is not None:
                    connection.close()
            finally:
                listener.close()

    def serve_completion(self) -> None:
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        connection: socket.socket | None = None
        try:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind((self._host, self._port))
            listener.listen(1)
            connection, _ = listener.accept()
            _send_message(connection, _encode({"output_filename": None}))
        finally:
            try:
                if connection is not None:
                    connection.close()
            finally:
                listener.close()

    @staticmethod
    def _serve_connection(
        connection: socket.socket,
        policy: HostPolicy | DevicePolicy,
        capture_prepared_input: CapturePreparedInput | None,
    ) -> None:
        while True:
            try:
                request = _decode(_recv_message(connection))
            except ConnectionError:
                return

            with torch.inference_mode():
                if capture_prepared_input is None:
                    actions = policy.forward(request)
                else:
                    prepared = policy.prepare_inputs(request)
                    capture_prepared_input(prepared)
                    actions = policy.forward_prepared(prepared)
            PolicyServer._validate_actions(actions)
            try:
                _send_message(connection, _encode(actions))
            except ConnectionError:
                return

    @staticmethod
    def _validate_actions(actions: object) -> None:
        if not isinstance(actions, torch.Tensor):
            raise ValueError("Policy response must be a torch.Tensor")
        if actions.dtype is not torch.float32:
            raise ValueError(f"Policy response must use torch.float32, got {actions.dtype}")
        if tuple(actions.shape) != _ACTION_SHAPE:
            raise ValueError(
                f"Policy response must have shape {_ACTION_SHAPE}, got {tuple(actions.shape)}"
            )
        if not torch.isfinite(actions).all():
            raise ValueError("Policy response must contain only finite values")
