#!/usr/bin/env bash
set -euo pipefail

# Edit these settings before running this script.
REPO_ROOT=/local/mnt/workspace/boruchen/MLGdev/smolvla-robotics/executorch
PYTHON_PARENT=/local/mnt/workspace/boruchen/MLGdev/smolvla-robotics
HF_HOME=/local/mnt/workspace/boruchen/.cache/huggingface
CONDA_ENV=lerobot
WORKER_HOST=127.0.0.1
WORKER_PORT=5555
ROLLOUT_SEED=1234
ROLLOUT_MAX_STEPS=600
ROLLOUT_OUTPUT_DIRECTORY=/tmp/smolvla_qnn_videos

# Every rollout mode uses one selection below. `compile-only` ignores both
# because it only runs calibration. `INTERACTIVE=true` is only valid with
# `MODE=live` in run_e2e.sh.
INTERACTIVE=false
ROLLOUT_CASES=(
  libero_spatial:3
  libero_spatial:5
  libero_spatial:7
  libero_spatial:9
)
# Set this non-empty to run every task in each named suite instead of ROLLOUT_CASES.
# Valid suite names: spatial, object, goal, 10, 90.
# ROLLOUT_BENCHMARKS=(spatial object goal 10)
ROLLOUT_BENCHMARKS=()

# Set to an empty string to use each benchmark's original instruction.
CUSTOM_TEXT_PROMPT=""

# Start this script before run_e2e.sh. It also provides calibration observations
# for e2e, e2e-with-validate, and compile-only modes.
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"
cd "$REPO_ROOT"

args=(
  --host "$WORKER_HOST"
  --port "$WORKER_PORT"
  --rollout-episode-seed "$ROLLOUT_SEED"
  --rollout-max-steps "$ROLLOUT_MAX_STEPS"
  --rollout-output-directory "$ROLLOUT_OUTPUT_DIRECTORY"
  --rollout-summary-path "$ROLLOUT_OUTPUT_DIRECTORY/rollout_benchmark_all_summary.yaml"
)

if [[ "$INTERACTIVE" == true ]]; then
  args+=(--interactive)
else
  if ((${#ROLLOUT_BENCHMARKS[@]})); then
    args+=(--rollout-benchmarks "${ROLLOUT_BENCHMARKS[@]}")
  else
    for rollout_case in "${ROLLOUT_CASES[@]}"; do
      args+=(--rollout-case "$rollout_case")
    done
  fi
fi

if [[ -n "$CUSTOM_TEXT_PROMPT" ]]; then
  args+=(--custom-text-prompt "$CUSTOM_TEXT_PROMPT")
fi

MUJOCO_GL=glfw \
HF_HOME="$HF_HOME" \
PYTHONPATH="$PYTHON_PARENT" \
xvfb-run -a python -u examples/qualcomm/robotics/scripts/smolvla/eval.py "${args[@]}"
