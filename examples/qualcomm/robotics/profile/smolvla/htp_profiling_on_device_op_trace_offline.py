"""Generate offline-prepare HTP OpTrace/QHAS reports for SmolVLA components."""

from __future__ import annotations

import argparse
import json
from multiprocessing.connection import Client
from pathlib import Path

from executorch.backends.qualcomm.debugger.utils import generate_htp_profile_result
from executorch.backends.qualcomm.export_utils import (
    QnnConfig,
    setup_common_args_and_variables,
    SimpleADB,
)
from executorch.backends.qualcomm.utils.utils import get_soc_to_chipset_map
from executorch.examples.qualcomm.robotics.policies.smolvla.config import (
    ACTION_EXPERT_GRAPH_NAME,
    PREFIX_MODEL_GRAPH_NAME,
    VISION_ENCODER_GRAPH_NAME,
)
from executorch.examples.qualcomm.robotics.scripts.smolvla.e2e import (
    DEFAULT_MODEL_ID,
    load_module,
)

_COMPONENTS = (
    VISION_ENCODER_GRAPH_NAME,
    PREFIX_MODEL_GRAPH_NAME,
    ACTION_EXPERT_GRAPH_NAME,
)


def _qnn_ordered_inputs(component_name: str, example_inputs: tuple) -> tuple:
    """Match QNN context input order after lowering has reordered arguments."""
    if component_name == VISION_ENCODER_GRAPH_NAME:
        return example_inputs
    if component_name == PREFIX_MODEL_GRAPH_NAME:
        image_embeddings, image_masks, language_token_ids, language_mask, state = (
            example_inputs
        )
        return (
            state,
            image_embeddings,
            language_token_ids,
            image_masks,
            language_mask,
        )
    if component_name == ACTION_EXPERT_GRAPH_NAME:
        (
            x_t,
            timestep,
            self_attention_mask,
            cross_attention_mask,
            self_position_ids,
            *caches,
        ) = example_inputs
        return (
            x_t,
            timestep,
            *(
                cache
                for index in range(16)
                for cache in (caches[index], caches[index + 16])
            ),
            self_position_ids,
            self_attention_mask,
            cross_attention_mask,
        )
    raise ValueError(f"Unsupported SmolVLA component: {component_name}")


def _profile_components(
    args: argparse.Namespace, qnn_config: QnnConfig
) -> dict[str, object]:
    model = load_module(DEFAULT_MODEL_ID)
    profile_components: dict[str, object] = {}
    for component_name in _COMPONENTS:
        component_dir = args.artifact / component_name
        pte_path = Path(args.pre_gen_pte) / f"{component_name}_optrace.pte"
        if not pte_path.is_file():
            raise FileNotFoundError(f"Missing component PTE: {pte_path}")
        example_inputs = _qnn_ordered_inputs(
            component_name, getattr(model, component_name).get_example_inputs()
        )
        adb = SimpleADB(
            qnn_config=qnn_config,
            pte_path=str(pte_path),
            workspace=f"/data/local/tmp/smolvla_optrace/{component_name}",
        )
        artifacts = generate_htp_profile_result(
            artifact_dir=str(component_dir),
            soc_id=get_soc_to_chipset_map()[args.soc_model],
            pte_path=str(pte_path),
            inputs=[example_inputs],
            adb=adb,
        )
        profile_components[component_name] = {
            "pte_path": str(pte_path),
            "artifacts": [
                {
                    "binary_path": artifact.binary_path,
                    "mode": artifact.mode,
                    "prepare_mode": artifact.prepare_mode,
                    "chrometrace_json": artifact.chrometrace_json,
                    "qhas_json": artifact.qhas_json,
                    "qhas_html": artifact.qhas_html,
                }
                for artifact in artifacts
            ],
        }
    return {"components": profile_components}


def main(args: argparse.Namespace) -> None:
    qnn_config = QnnConfig.load_config(args.config_file if args.config_file else args)
    if qnn_config.online_prepare:
        raise ValueError("SmolVLA OpTrace profiling requires offline prepare")
    if qnn_config.profile_level != 3:
        raise ValueError("SmolVLA OpTrace profiling requires --profile_level 3")

    result = _profile_components(args, qnn_config)
    if args.ip and args.port != -1:
        with Client((args.ip, args.port)) as connection:
            connection.send(json.dumps(result))
        return
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = setup_common_args_and_variables()
    parser.add_argument(
        "-a",
        "--artifact",
        type=Path,
        required=True,
        help="Directory receiving component PTEs and OpTrace/QHAS artifacts.",
    )
    parsed_args = parser.parse_args()
    try:
        main(parsed_args)
    except Exception as error:
        if parsed_args.ip and parsed_args.port != -1:
            with Client((parsed_args.ip, parsed_args.port)) as connection:
                connection.send(json.dumps({"Error": str(error)}))
        else:
            raise
