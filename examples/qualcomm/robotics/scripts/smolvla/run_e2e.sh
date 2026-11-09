#!/usr/bin/env bash
set -euo pipefail

# Edit these settings before running this script.
# MODE: e2e, e2e-with-validate, pre-gen-pte, live, or compile-only.
MODE=e2e-with-validate
REPO_ROOT=/local/mnt/workspace/boruchen/MLGdev/smolvla-robotics/executorch
PYTHON_PARENT=/local/mnt/workspace/boruchen/MLGdev/smolvla-robotics
CONDA_ENV=executorch
SOC_MODEL=SM8850
ADB_HOST=shewu-linux3
DEVICE=ff039d19
ARTIFACT=smolvla_qnn
PTE=/local/mnt/workspace/boruchen/MLGdev/smolvla-robotics/executorch/smolvla_qnn/smolvla_multi_method.pte
RUNNER=build-android/examples/qualcomm/robotics/runners/smolvla/qnn_smolvla_runner
TOKENIZER=/local/mnt/workspace/boruchen/.cache/huggingface/hub/models--HuggingFaceTB--SmolVLM2-500M-Video-Instruct/snapshots/7b375e1b73b11138ff12fe22c8f2822d8fe03467/tokenizer.json
HOST_PORT=6000
DEVICE_PORT=7000
IDLE_TIMEOUT_SECONDS=3600
DEVICE_NOISE=true
FIXED_NOISE=true
NOISE_SEED=1234
# VALIDATION_STAGES=(eager exported qdq)
VALIDATION_STAGES=(eager)

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"
cd "$REPO_ROOT"

args=(
  --soc-model "$SOC_MODEL"
  --artifact "$ARTIFACT"
  --build-folder build-android
  --runner "$RUNNER"
  --tokenizer "$TOKENIZER"
  --adb-host "$ADB_HOST"
  --device "$DEVICE"
  --host-port "$HOST_PORT"
  --device-port "$DEVICE_PORT"
  --idle-timeout-seconds "$IDLE_TIMEOUT_SECONDS"
  --noise-seed "$NOISE_SEED"
)

case "$MODE" in
  e2e)
    ;;
  e2e-with-validate)
    args+=(--validate-graph-modules "${VALIDATION_STAGES[@]}")
    ;;
  pre-gen-pte)
    args+=(--pre_gen_pte "$PTE")
    ;;
  live)
    args+=(--pre_gen_pte "$PTE" --live)
    ;;
  compile-only)
    args+=(--compile-only)
    ;;
  *)
    echo "Unsupported MODE: $MODE" >&2
    exit 2
    ;;
esac

if [[ "$DEVICE_NOISE" == true ]]; then
  args+=(--device-noise)
fi
if [[ "$FIXED_NOISE" == true ]]; then
  args+=(--fixed-noise)
fi

PYTHONPATH="$PYTHON_PARENT" \
python -u examples/qualcomm/robotics/scripts/smolvla/e2e.py "${args[@]}"
