from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from pathlib import Path


import json
import torch
import logging
from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e
from executorch.backends.qualcomm.export_utils import get_backend_type, make_quantizer, QnnConfig
from executorch.examples.qualcomm.oss_scripts.smolvla.quant_recipe import (
    SmolVLAActionExpertQuantRecipe,
    SmolVLAPrefixQuantRecipe,
)
from executorch.examples.qualcomm.oss_scripts.smolvla.dataset import (
    validate_calibration_records,
)
from executorch.examples.qualcomm.oss_scripts.smolvla.config import SmolVLAConfig, SmolVLAExpertConfig, VISION_ENCODER_GRAPH_NAME, PREFIX_MODEL_GRAPH_NAME, ACTION_EXPERT_GRAPH_NAME
from executorch.examples.qualcomm.oss_scripts.smolvla.module.smolvla_flow_matching import SmolVLAFlowMatching
from executorch.examples.qualcomm.oss_scripts.smolvla.vla_flow_matching_exportable_module import VLAFlowMatchingExportableModule
from executorch.examples.qualcomm.oss_scripts.smolvla.module.smolvla_flow_matching import SmolVLAInputs
from executorch.examples.qualcomm.oss_scripts.smolvla.policy import HostPolicy, DevicePolicy


def load_module() -> SmolVLAFlowMatching:
    """Load eager SmolVLA components from the policy checkpoint."""
    

    config = SmolVLAConfig()
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    from transformers import AutoConfig
    from .convert_weight import to_action_expert, to_prefix_model, to_vision_encoder
    from .module import SmolVLAActionExpert, SmolVLAPrefixModel, SmolVLMVisionEncoder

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
    for module, converted_state_dict in zip(modules, converted, strict=True):
        module.load_state_dict(converted_state_dict, strict=True)
        module.to(torch.float32).eval()

    return SmolVLAFlowMatching(
        vision_encoder,
        prefix_model,
        action_expert,
        num_steps=config.num_steps,
    )


def _send_request(
    args: argparse.Namespace,
    policy: HostPolicy | DevicePolicy,
    *,
    output_filename: str,
    capture_prepared_input: Callable[[SmolVLAInputs], None] | None = None,
) -> None:
    from executorch.examples.qualcomm.oss_scripts.smolvla.server import PolicyServer

    PolicyServer(args.server_host, args.server_port).serve_stage(
        policy,
        output_filename=output_filename,
        capture_prepared_input=capture_prepared_input,
    )


def _serve_completion(args: argparse.Namespace) -> None:
    from executorch.examples.qualcomm.oss_scripts.smolvla.server import PolicyServer

    PolicyServer(args.server_host, args.server_port).serve_completion()


def quantize(
    args: argparse.Namespace,
    module: VLAFlowMatchingExportableModule,
    records: tuple[SmolVLAInputs, ...],
    *,
    soc_model: str,
) -> None:
    """Export, calibrate, and convert fixed Prefix and Action Expert modules."""

    # Make quantizers
    from executorch.backends.qualcomm.quantizer.quantizer import (
        ModuleQConfig,
        QnnQuantizer,
        QuantDtype,
    )
    prefix_decoder_quantizer = make_quantizer(
        quant_dtype=QuantDtype.use_16a8w,
        per_channel_linear=True,
        per_channel_conv=True,
        backend=get_backend_type("htp"), soc_model=soc_model
    )
    # prefix_decoder_quantizer.set_recipe(SmolVLAPrefixQuantRecipe(True).recipe)
    action_expert_quantizer = make_quantizer(
        quant_dtype=QuantDtype.use_16a8w,
        per_channel_linear=True,
        per_channel_conv=True,
        backend=get_backend_type("htp"), soc_model=soc_model
    )
    # action_expert_quantizer.set_recipe(SmolVLAActionExpertQuantRecipe(True).recipe)

    # Export model
    module.export()
    logging.info("Exported model")
    policy = HostPolicy(
        SmolVLAFlowMatching(
            module.exported_modules[VISION_ENCODER_GRAPH_NAME],
            module.exported_modules[PREFIX_MODEL_GRAPH_NAME],
            module.exported_modules[ACTION_EXPERT_GRAPH_NAME],
            num_steps=module.model.num_steps,
        )
    )

    # Prepare for quantization
    prepared_prefix_model = prepare_pt2e(
        module.exported_modules[PREFIX_MODEL_GRAPH_NAME],
        prefix_decoder_quantizer,
    )
    prepared_action_expert = prepare_pt2e(
        module.exported_modules[ACTION_EXPERT_GRAPH_NAME],
        action_expert_quantizer,
    )

    # Calibrate
    logging.info("Calibrating Prefix and Action Expert modules with %d records", len(records))
    policy = HostPolicy(
        SmolVLAFlowMatching(
            module.exported_modules[VISION_ENCODER_GRAPH_NAME],
            prepared_prefix_model,
            prepared_action_expert,
            num_steps=module.model.num_steps,
        )
    )
    policy.calibrate(records)
    

    # Convert to quantized modules
    module.exported_modules[PREFIX_MODEL_GRAPH_NAME] = convert_pt2e(prepared_prefix_model)
    module.exported_modules[ACTION_EXPERT_GRAPH_NAME] = convert_pt2e(prepared_action_expert)


def compile(
    module: VLAFlowMatchingExportableModule,
    config: SmolVLAConfig,
    *,
    artifact_dir: Path,
    soc_model: str,
    profile_level: int,
    online_prepare: bool,
) -> dict[str, Path]:
    """Lower Vision, Prefix, and Action Expert and write their PTE artifacts."""
    from executorch.backends.qualcomm._passes.build_quant_io import BuildQuantIo
    from executorch.backends.qualcomm.utils.utils import (
        generate_htp_compiler_spec,
        generate_qnn_executorch_compiler_spec,
        get_soc_to_chipset_map,
        to_edge_transform_and_lower_to_qnn,
    )
    from executorch.exir import ExecutorchBackendConfig

    # Compile quatnized modules to PTE artifacts
    chipset = get_soc_to_chipset_map()[soc_model]
    quantized_specs = generate_qnn_executorch_compiler_spec(
        soc_model=chipset,
        backend_options=generate_htp_compiler_spec(use_fp16=False),
        profile_level=profile_level,
        online_prepare=online_prepare,
    )
    compile_specs = generate_qnn_executorch_compiler_spec(
        soc_model=chipset,
        backend_options=generate_htp_compiler_spec(use_fp16=True),
        profile_level=profile_level,
        online_prepare=online_prepare,
    )
    if (
        module.exported_modules[VISION_ENCODER_GRAPH_NAME] is None
        or module.exported_modules[PREFIX_MODEL_GRAPH_NAME] is None
        or module.exported_modules[ACTION_EXPERT_GRAPH_NAME] is None
    ):
        raise RuntimeError("Quantized modules were not created")

    artifact_dir.mkdir(parents=True, exist_ok=True)
    vision_edge_program = to_edge_transform_and_lower_to_qnn(
        module.exported_modules[VISION_ENCODER_GRAPH_NAME],
        module.model.vision_encoder.get_example_inputs(),
        compile_specs,
    )
    prefix_edge_program = to_edge_transform_and_lower_to_qnn(
        module.exported_modules[PREFIX_MODEL_GRAPH_NAME],
        module.model.prefix_model.get_example_inputs(),
        quantized_specs
    )
    action_expert_edge_program = to_edge_transform_and_lower_to_qnn(
        module.exported_modules[ACTION_EXPERT_GRAPH_NAME],
        module.model.action_expert.get_example_inputs(),
        quantized_specs
    )

    vision_path = artifact_dir / config.pte_filenames[VISION_ENCODER_GRAPH_NAME]
    prefix_path = artifact_dir / config.pte_filenames[PREFIX_MODEL_GRAPH_NAME]
    action_expert_path = artifact_dir / config.pte_filenames[ACTION_EXPERT_GRAPH_NAME]
    vision_program = vision_edge_program.to_executorch(
        ExecutorchBackendConfig(passes=[BuildQuantIo()])
    )
    prefix_program = prefix_edge_program.to_executorch(
        ExecutorchBackendConfig(passes=[BuildQuantIo()])
    )
    action_expert_program = action_expert_edge_program.to_executorch(
        ExecutorchBackendConfig(passes=[BuildQuantIo()])
    )
    with vision_path.open("wb") as file:
        vision_program.write_to_file(file)
    with prefix_path.open("wb") as file:
        prefix_program.write_to_file(file)
    with action_expert_path.open("wb") as file:
        action_expert_program.write_to_file(file)
    return {
        VISION_ENCODER_GRAPH_NAME: vision_path,
        PREFIX_MODEL_GRAPH_NAME: prefix_path,
        ACTION_EXPERT_GRAPH_NAME: action_expert_path,
    }


def _validate_device_args(args: argparse.Namespace) -> None:
    missing = [
        option
        for option, value in (
            ("--device", args.device),
            ("--device-output-dir", args.device_output_dir),
        )
        if value is None
    ]
    if missing:
        raise ValueError(f"Device stage requires {', '.join(missing)}")


def _require_pte_paths(
    artifact_dir: Path, config: SmolVLAConfig
) -> dict[str, Path]:
    pte_paths = {
        name: artifact_dir / config.pte_filenames[name] for name in {VISION_ENCODER_GRAPH_NAME, PREFIX_MODEL_GRAPH_NAME, ACTION_EXPERT_GRAPH_NAME}
    }
    missing = [path for path in pte_paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing generated SmolVLA PTE artifacts: "
            + ", ".join(str(path) for path in missing)
        )
    return pte_paths


def build_parser() -> argparse.ArgumentParser:
    """Build command syntax without loading checkpoint, QNN, ADB, or LIBERO code."""
    parser = argparse.ArgumentParser(prog="smolvla")
    parser.add_argument("--soc-model", default="SM8850")
    parser.add_argument("--artifact", type=Path, default=Path("smolvla_qnn"))
    parser.add_argument("--compile_only", action="store_true")
    parser.add_argument("--pre_gen_pte", type=Path)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--profile-level", choices=(0, 2, 3), type=int, default=0)
    parser.add_argument("--online-prepare", action="store_true")
    parser.add_argument("--server-host", default="0.0.0.0")
    parser.add_argument("--server-port", type=int, default=5555)
    parser.add_argument("--adb-host")
    parser.add_argument("--device")
    parser.add_argument("--build-folder", default="build-android")
    parser.add_argument("--device-output-dir", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.compile_only and args.pre_gen_pte:
        raise RuntimeError("Cannot set both compile_only and pre_gen_pte")
    if args.compile_only and args.verbose:
        raise RuntimeError("Cannot set both compile_only and verbose")

    config = SmolVLAConfig()
    if args.pre_gen_pte:
        _validate_device_args(args)
        _require_pte_paths(args.pre_gen_pte, config)
        _send_request(
            args,
            DevicePolicy(
                args.pre_gen_pte,
                QnnConfig(
                    soc_model=args.soc_model,
                    build_folder=args.build_folder,
                    host=args.adb_host,
                    device=args.device,
                ),
                args.device_output_dir,
                num_steps=config.num_steps,
            ),
            output_filename="device.mp4",
        )
        _serve_completion(args)
        return

    if not args.compile_only:
        _validate_device_args(args)

    module = VLAFlowMatchingExportableModule(load_module())
    policy = HostPolicy(module)
    captured: list[SmolVLAInputs] = []

    logging.info("Simulate eager SmolVLA")
    _send_request(
        args,
        policy,
        output_filename="eager.mp4",
        capture_prepared_input=captured.append,
    )
    records = validate_calibration_records(captured)
    quantize(args, module, records, soc_model=args.soc_model)

    if args.verbose:
        quantized_model = SmolVLAFlowMatching(
            module.exported_modules[VISION_ENCODER_GRAPH_NAME],
            module.exported_modules[PREFIX_MODEL_GRAPH_NAME],
            module.exported_modules[ACTION_EXPERT_GRAPH_NAME],
            num_steps=module.model.num_steps,
        )
        logging.info("Simulate quantized SmolVLA for validation")
        _send_request(
            args,
            HostPolicy(quantized_model),
            output_filename="qdq.mp4",
        )

    compile(
        module,
        config,
        artifact_dir=args.artifact,
        soc_model=args.soc_model,
        profile_level=args.profile_level,
        online_prepare=args.online_prepare,
    )

    if args.compile_only:
        _serve_completion(args)
        return

    _send_request(
        args,
        DevicePolicy(
            args.artifact,
            QnnConfig(
                soc_model=args.soc_model,
                build_folder=args.build_folder,
                host=args.adb_host,
                device=args.device,
            ),
            args.device_output_dir,
            num_steps=module.model.num_steps,
        ),
        output_filename="device.mp4",
    )
    _serve_completion(args)


if __name__ == "__main__":
    main()
