from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from pathlib import Path

import torch

from executorch.backends.qualcomm.export_utils import get_backend_type, make_quantizer
from executorch.examples.qualcomm.robotics.export.vla_flow_matching_exportable_module import (
    VLAFlowMatchingExportableModule,
)
from executorch.examples.qualcomm.robotics.inference.policy_runner import PolicyRunner
from executorch.examples.qualcomm.robotics.policies.smolvla.action_expert import (
    SmolVLAActionExpert,
)
from executorch.examples.qualcomm.robotics.policies.smolvla.input_contract import (
    SmolVLAInputs,
)
from executorch.examples.qualcomm.robotics.policies.smolvla.prefix_decoder import (
    SmolVLAPrefixModel,
)
from executorch.examples.qualcomm.robotics.policies.smolvla.smolvla_flow_matching import (
    SmolVLAFlowMatching,
)
from executorch.examples.qualcomm.robotics.policies.smolvla.vision_encoder import (
    SmolVLMVisionEncoder,
)
from executorch.examples.qualcomm.robotics.quantization.ptq import PTQ
from executorch.examples.qualcomm.robotics.scripts.smolvla.config import (
    ACTION_EXPERT_GRAPH_NAME,
    PREFIX_MODEL_GRAPH_NAME,
    SmolVLAConfig,
    SmolVLAExpertConfig,
    VISION_ENCODER_GRAPH_NAME,
)
from executorch.examples.qualcomm.robotics.scripts.smolvla.convert_weight import (
    to_action_expert,
    to_prefix_model,
    to_vision_encoder,
)
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e
from transformers import AutoConfig

SERVER_HOST = "127.0.0.1"
SERVER_PORT = 5555


def load_module() -> SmolVLAFlowMatching:
    """Load eager SmolVLA components from the policy checkpoint."""
    config = SmolVLAConfig()
    policy_config_path = hf_hub_download(config.policy_repo_id, "config.json")
    with open(policy_config_path) as file:
        policy_config = json.load(file)
    state_dict = load_file(hf_hub_download(config.policy_repo_id, "model.safetensors"))
    vlm_config = AutoConfig.from_pretrained(policy_config["vlm_model_name"])

    vision_encoder = SmolVLMVisionEncoder(vlm_config)
    prefix_model = SmolVLAPrefixModel(config.create_prefix_model_args(vlm_config))
    action_expert = SmolVLAActionExpert(
        SmolVLAExpertConfig.from_policy_config(
            policy_config,
            config.prefix_length,
            text_config=vlm_config.text_config,
        )
    )
    modules = (vision_encoder, prefix_model, action_expert)
    converted = (
        to_vision_encoder(state_dict),
        to_prefix_model(state_dict),
        to_action_expert(state_dict),
    )
    for component, converted_state_dict in zip(modules, converted, strict=True):
        component.load_state_dict(converted_state_dict, strict=True)
        component.to(torch.float32).eval()

    return SmolVLAFlowMatching(
        vision_encoder,
        prefix_model,
        action_expert,
        num_steps=config.num_steps,
    )


def quantize(
    module: VLAFlowMatchingExportableModule,
    *,
    soc_model: str,
    validate_eager: bool,
    validate_exported: bool,
    validate_qdq: bool,
) -> None:
    """Export, calibrate, and convert Prefix and Action Expert modules."""

    if validate_eager:
        _run_remote_rollout(module.model, name="eager_module_rollout")

    module.export()
    logging.info("Exported SmolVLA components")
    from executorch.backends.qualcomm.quantizer.quantizer import QuantDtype

    prefix_quantizer = make_quantizer(
        quant_dtype=QuantDtype.use_16a8w,
        per_channel_linear=True,
        per_channel_conv=True,
        backend=get_backend_type("htp"),
        soc_model=soc_model,
    )
    prefix_quantizer.set_convert_linear_to_conv2d(True)
    action_expert_quantizer = make_quantizer(
        quant_dtype=QuantDtype.use_16a8w,
        per_channel_linear=True,
        per_channel_conv=True,
        backend=get_backend_type("htp"),
        soc_model=soc_model,
    )
    action_expert_quantizer.set_convert_linear_to_conv2d(True)

    if validate_exported:
        _run_remote_rollout(
            SmolVLAFlowMatching(
                module.exported_modules[VISION_ENCODER_GRAPH_NAME],
                module.exported_modules[PREFIX_MODEL_GRAPH_NAME],
                module.exported_modules[ACTION_EXPERT_GRAPH_NAME],
                num_steps=module.model.num_steps,
            ),
            name="exported_module_rollout",
        )

    prepared_prefix = prepare_pt2e(
        module.exported_modules[PREFIX_MODEL_GRAPH_NAME],
        prefix_quantizer,
    )
    prepared_action_expert = prepare_pt2e(
        module.exported_modules[ACTION_EXPERT_GRAPH_NAME],
        action_expert_quantizer,
    )
    prepared_policy = SmolVLAFlowMatching(
        module.exported_modules[VISION_ENCODER_GRAPH_NAME],
        prepared_prefix,
        prepared_action_expert,
        num_steps=module.model.num_steps,
    )
    ptq = PTQ(prepared_policy)

    from executorch.examples.qualcomm.robotics.remote_inference.server import (
        RemoteServer,
    )
    from executorch.examples.qualcomm.robotics.remote_inference.worker import (
        select_worker,
        WORKER_COMPLETE,
        WorkerType,
    )

    calibrated = 0
    with RemoteServer(
        host=SERVER_HOST,
        port=SERVER_PORT,
        read_timeout_seconds=3000,
    ) as server:
        server.accept()
        select_worker(server, worker=WorkerType.CALIBRATION)
        calibration_description = server.recv()
        if not isinstance(calibration_description, dict):
            raise TypeError("Calibration description must be a mapping")
        observation_count = calibration_description.get("observation_count")
        if not isinstance(observation_count, int) or observation_count <= 0:
            raise ValueError("Calibration observation_count must be a positive integer")
        server.send(True)
        for _ in range(observation_count):
            message = server.recv()
            if message == WORKER_COMPLETE:
                raise RuntimeError(
                    "Calibration worker completed before sending all observations"
                )
            inputs = SmolVLAInputs.from_tensor_mapping(message)
            ptq.calibrate(*inputs.as_model_args())
            calibrated += 1
            server.send(True)
        completion = server.recv()
        if completion != WORKER_COMPLETE:
            raise RuntimeError(f"Expected calibration completion, got {completion!r}")
        server.send(True)
    logging.info("Calibrated SmolVLA with %d input(s)", calibrated)

    module.exported_modules[PREFIX_MODEL_GRAPH_NAME] = convert_pt2e(prepared_prefix)
    module.exported_modules[ACTION_EXPERT_GRAPH_NAME] = convert_pt2e(
        prepared_action_expert
    )

    if validate_qdq:
        _run_remote_rollout(
            SmolVLAFlowMatching(
                module.exported_modules[VISION_ENCODER_GRAPH_NAME],
                module.exported_modules[PREFIX_MODEL_GRAPH_NAME],
                module.exported_modules[ACTION_EXPERT_GRAPH_NAME],
                num_steps=module.model.num_steps,
            ),
            name="qdq_module_rollout",
        )


def compile(
    module: VLAFlowMatchingExportableModule,
    config: SmolVLAConfig,
    *,
    artifact_dir: Path,
    soc_model: str,
    profile_level: int,
    online_prepare: bool,
) -> Path:
    """Lower all SmolVLA components as named methods in one PTE."""
    from executorch.backends.qualcomm._passes.build_quant_io import BuildQuantIo
    from executorch.backends.qualcomm.utils.utils import (
        generate_htp_compiler_spec,
        generate_qnn_executorch_compiler_spec,
        get_soc_to_chipset_map,
        to_edge_transform_and_lower_to_qnn,
    )
    from executorch.exir import ExecutorchBackendConfig

    chipset = get_soc_to_chipset_map()[soc_model]
    quantized_specs = generate_qnn_executorch_compiler_spec(
        soc_model=chipset,
        backend_options=generate_htp_compiler_spec(use_fp16=False),
        profile_level=profile_level,
        online_prepare=online_prepare,
    )
    fp16_specs = generate_qnn_executorch_compiler_spec(
        soc_model=chipset,
        backend_options=generate_htp_compiler_spec(use_fp16=True),
        profile_level=profile_level,
        online_prepare=online_prepare,
    )
    exported_modules = {
        VISION_ENCODER_GRAPH_NAME: module.exported_modules[VISION_ENCODER_GRAPH_NAME],
        PREFIX_MODEL_GRAPH_NAME: module.exported_modules[PREFIX_MODEL_GRAPH_NAME],
        ACTION_EXPERT_GRAPH_NAME: module.exported_modules[ACTION_EXPERT_GRAPH_NAME],
    }
    edge_program = to_edge_transform_and_lower_to_qnn(
        exported_modules,
        {
            VISION_ENCODER_GRAPH_NAME: module.model.vision_encoder.get_example_inputs(),
            PREFIX_MODEL_GRAPH_NAME: module.model.prefix_model.get_example_inputs(),
            ACTION_EXPERT_GRAPH_NAME: module.model.action_expert.get_example_inputs(),
        },
        {
            VISION_ENCODER_GRAPH_NAME: fp16_specs,
            PREFIX_MODEL_GRAPH_NAME: quantized_specs,
            ACTION_EXPERT_GRAPH_NAME: quantized_specs,
        },
        convert_linear_to_conv2d=False,
    )
    program = edge_program.to_executorch(
        ExecutorchBackendConfig(passes=[BuildQuantIo()])
    )
    artifact_dir.mkdir(parents=True, exist_ok=True)
    path = artifact_dir / config.multi_method_pte_filename
    with path.open("wb") as file:
        program.write_to_file(file)
    return path


def compile_profile_components(
    module: VLAFlowMatchingExportableModule,
    *,
    artifact_dir: Path,
    soc_model: str,
    profile_level: int,
    online_prepare: bool,
) -> dict[str, Path]:
    """Write one offline OpTrace-instrumented PTE for each SmolVLA component."""
    from executorch.backends.qualcomm._passes.build_quant_io import BuildQuantIo
    from executorch.backends.qualcomm.utils.utils import (
        generate_htp_compiler_spec,
        generate_qnn_executorch_compiler_spec,
        get_soc_to_chipset_map,
        to_edge_transform_and_lower_to_qnn,
    )
    from executorch.exir import ExecutorchBackendConfig

    if online_prepare or profile_level != 3:
        raise ValueError(
            "SmolVLA component OpTrace PTEs require offline prepare and profile level 3"
        )
    chipset = get_soc_to_chipset_map()[soc_model]
    specs = {
        VISION_ENCODER_GRAPH_NAME: generate_qnn_executorch_compiler_spec(
            soc_model=chipset,
            backend_options=generate_htp_compiler_spec(use_fp16=True),
            profile_level=profile_level,
            online_prepare=online_prepare,
        ),
        PREFIX_MODEL_GRAPH_NAME: generate_qnn_executorch_compiler_spec(
            soc_model=chipset,
            backend_options=generate_htp_compiler_spec(use_fp16=False),
            profile_level=profile_level,
            online_prepare=online_prepare,
        ),
        ACTION_EXPERT_GRAPH_NAME: generate_qnn_executorch_compiler_spec(
            soc_model=chipset,
            backend_options=generate_htp_compiler_spec(use_fp16=False),
            profile_level=profile_level,
            online_prepare=online_prepare,
        ),
    }
    example_inputs = {
        VISION_ENCODER_GRAPH_NAME: module.model.vision_encoder.get_example_inputs(),
        PREFIX_MODEL_GRAPH_NAME: module.model.prefix_model.get_example_inputs(),
        ACTION_EXPERT_GRAPH_NAME: module.model.action_expert.get_example_inputs(),
    }
    artifact_dir.mkdir(parents=True, exist_ok=True)
    pte_paths = {}
    for component_name in specs:
        edge_program = to_edge_transform_and_lower_to_qnn(
            {component_name: module.exported_modules[component_name]},
            {component_name: example_inputs[component_name]},
            {component_name: specs[component_name]},
            convert_linear_to_conv2d=False,
        )
        path = artifact_dir / f"{component_name}_optrace.pte"
        with path.open("wb") as file:
            edge_program.to_executorch(
                ExecutorchBackendConfig(passes=[BuildQuantIo()])
            ).write_to_file(file)
        pte_paths[component_name] = path
    return pte_paths


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="smolvla-e2e")
    parser.add_argument("--soc-model", default="SM8850")
    parser.add_argument("--artifact", type=Path, default=Path("smolvla_qnn"))
    parser.add_argument(
        "--validate-graph-modules",
        choices=("eager", "exported", "qdq"),
        metavar="STAGE",
        nargs="+",
        help=(
            "Run rollout validation after selected graph stages: 'eager' validates "
            "the eager model before torch.export; 'exported' validates modules after "
            "torch.export; 'qdq' validates modules after PTQ calibration and "
            "convert_pt2e."
        ),
    )
    parser.add_argument(
        "--compile-only",
        action="store_true",
        help="Export, calibrate, quantize, and compile the PTE, but run no rollout.",
    )
    parser.add_argument(
        "--pre_gen_pte",
        type=Path,
        help=(
            "Skip export, calibration, quantization, and compilation; deploy the "
            "specified multi-method PTE."
        ),
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Serve a pre-generated PTE for an interactive-capable QNN session.",
    )
    parser.add_argument("--runner", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--build-folder", default="build-android")
    parser.add_argument("--adb-host")
    parser.add_argument("--device")
    parser.add_argument("--host-port", type=int, default=6000)
    parser.add_argument("--device-port", type=int, default=7000)
    parser.add_argument("--idle-timeout-seconds", type=int, default=300)
    parser.add_argument("--device-noise", action="store_true")
    parser.add_argument("--noise-seed", type=int, default=1234)
    parser.add_argument("--fixed-noise", action="store_true")
    parser.add_argument("--profile-level", choices=(0, 2, 3), type=int, default=0)
    parser.add_argument("--online-prepare", action="store_true")
    parser.add_argument(
        "--compile-profile-components",
        action="store_true",
        help=(
            "Export, calibrate, quantize, then write standalone offline OpTrace PTEs "
            "for vision_encoder, prefix_model, and action_expert."
        ),
    )
    return parser


def _require_file(path: Path | None, option: str) -> Path:
    if path is None:
        raise ValueError(f"{option} is required for runner execution")
    resolved = path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"{option} does not exist: {resolved}")
    return resolved


def _run_remote_rollout(policy: SmolVLAFlowMatching, *, name: str) -> None:
    """Run an explicitly requested closed-loop validation stage."""
    from executorch.examples.qualcomm.robotics.remote_inference.server import (
        RemoteServer,
    )
    from executorch.examples.qualcomm.robotics.remote_inference.worker import (
        select_worker,
        WORKER_COMPLETE,
        WorkerType,
    )

    policy_runner = PolicyRunner(policy)
    with RemoteServer(host=SERVER_HOST, port=SERVER_PORT) as server:
        server.accept()
        select_worker(server, worker=WorkerType.ROLLOUT, name=name)
        while True:
            request = server.recv()
            if request == WORKER_COMPLETE:
                server.send(True)
                return
            if not isinstance(request, dict):
                raise TypeError("Rollout request must be a mapping")
            inputs = request.get("inputs")
            if not isinstance(inputs, dict):
                raise TypeError("Rollout request requires an input mapping")
            server.send(policy_runner.predict_action_chunk(inputs))


def _run_persistent_qnn_rollout(
    args: argparse.Namespace,
    pte_path: Path,
    *,
    name: str = "qnn_runner_rollout",
) -> None:
    from executorch.backends.qualcomm.export_utils import QnnConfig
    from executorch.examples.qualcomm.robotics.inference.persistent_runner import (
        PersistentRunnerPolicy,
    )
    from executorch.examples.qualcomm.robotics.remote_inference.server import (
        RemoteServer,
    )
    from executorch.examples.qualcomm.robotics.remote_inference.worker import (
        select_worker,
        WORKER_COMPLETE,
        WorkerType,
    )

    runner_path = _require_file(args.runner, "--runner")
    tokenizer_path = _require_file(args.tokenizer, "--tokenizer")
    policy = PersistentRunnerPolicy(
        pte_path.resolve(),
        QnnConfig(
            soc_model=args.soc_model,
            build_folder=args.build_folder,
            host=args.adb_host,
            device=args.device,
        ),
        runner_path,
        tokenizer_path,
        host_port=args.host_port,
        device_port=args.device_port,
        device_noise=args.device_noise,
        noise_seed=args.noise_seed,
        fixed_noise=args.fixed_noise,
        idle_timeout_seconds=args.idle_timeout_seconds,
    )
    with policy, RemoteServer(
        host=SERVER_HOST,
        port=SERVER_PORT,
        read_timeout_seconds=args.idle_timeout_seconds,
    ) as server:
        server.accept()
        select_worker(server, worker=WorkerType.ROLLOUT, name=name)
        while True:
            request = server.recv()
            if request == WORKER_COMPLETE:
                server.send(True)
                return
            if not isinstance(request, dict):
                raise TypeError("QNN rollout request must be a mapping")
            instruction = request.get("instruction")
            inputs = request.get("inputs")
            if not isinstance(instruction, str) or not instruction:
                raise ValueError("QNN rollout request requires an instruction")
            if not isinstance(inputs, dict):
                raise TypeError("QNN rollout request requires an input mapping")
            server.send(policy.predict_action_chunk(inputs, instruction=instruction))


def _shutdown_remote_worker() -> None:
    from executorch.examples.qualcomm.robotics.remote_inference.server import (
        RemoteServer,
    )
    from executorch.examples.qualcomm.robotics.remote_inference.worker import (
        select_worker,
        WorkerType,
    )

    with RemoteServer(host=SERVER_HOST, port=SERVER_PORT) as server:
        server.accept()
        select_worker(server, worker=WorkerType.SHUTDOWN)


def main(argv: Sequence[str] | None = None) -> Path:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.compile_only and args.pre_gen_pte is not None:
        parser.error("--compile-only cannot be combined with --pre_gen_pte")
    if args.live and args.pre_gen_pte is None:
        parser.error("--live requires --pre_gen_pte")
    if args.compile_profile_components and (
        args.pre_gen_pte is not None or args.validate_graph_modules is not None
    ):
        parser.error(
            "--compile-profile-components cannot be combined with --pre_gen_pte or graph validation"
        )
    if args.validate_graph_modules is not None and args.pre_gen_pte is not None:
        parser.error("--validate-graph-modules cannot be combined with --pre_gen_pte")
    if args.host_port <= 0 or args.device_port <= 0:
        raise ValueError("Persistent runner ports must be positive")
    if args.idle_timeout_seconds <= 0:
        raise ValueError("--idle-timeout-seconds must be positive")

    if args.pre_gen_pte is not None:
        pte_path = _require_file(args.pre_gen_pte, "--pre_gen_pte")
    else:
        config = SmolVLAConfig()
        module = VLAFlowMatchingExportableModule(load_module())
        validation_stages = args.validate_graph_modules or ()
        quantize(
            module,
            soc_model=args.soc_model,
            validate_eager="eager" in validation_stages,
            validate_exported="exported" in validation_stages,
            validate_qdq="qdq" in validation_stages,
        )
        if args.compile_profile_components:
            pte_paths = compile_profile_components(
                module,
                artifact_dir=args.artifact,
                soc_model=args.soc_model,
                profile_level=args.profile_level,
                online_prepare=args.online_prepare,
            )
            logging.info("Wrote SmolVLA component OpTrace PTEs: %s", pte_paths)
            _shutdown_remote_worker()
            return args.artifact
        pte_path = compile(
            module,
            config,
            artifact_dir=args.artifact,
            soc_model=args.soc_model,
            profile_level=args.profile_level,
            online_prepare=args.online_prepare,
        )

    if args.compile_only:
        _shutdown_remote_worker()
    else:
        _run_persistent_qnn_rollout(
            args,
            pte_path,
            name="qnn_live_session" if args.live else "qnn_runner_rollout",
        )
        _shutdown_remote_worker()
    return pte_path


if __name__ == "__main__":
    main()
