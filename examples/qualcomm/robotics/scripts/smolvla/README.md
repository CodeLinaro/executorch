# SmolVLA QNN workflow

`e2e.py` owns export, PTQ, QNN compilation, Android deployment, and the resident
QNN runner. `eval.py` owns calibration observations and LIBERO rollouts. Start
`eval.py` first whenever the selected workflow needs it.

## Prerequisites

Run from the ExecuTorch repository root:

```bash
cd /local/mnt/workspace/boruchen/MLGdev/smolvla-robotics/executorch
export PYTHONPATH=/local/mnt/workspace/boruchen/MLGdev/smolvla-robotics
```

Build the host extension and Android runner once:

```bash
conda activate executorch
./backends/qualcomm/scripts/build.sh --job_number 16
```

The Android runner path is:

```text
build-android/examples/qualcomm/robotics/runners/smolvla/qnn_smolvla_runner
```

Use two terminals and environments:

| Terminal | Environment | Responsibility |
| --- | --- | --- |
| eval-site | `lerobot` | PTQ samples, LIBERO, rollout video, interactive commands |
| e2e-site | `executorch` | export, PTQ, QNN compilation, ADB deployment, device runner |

Set these variables in eval-site commands:

```bash
export MUJOCO_GL=glfw
export HF_HOME=/local/mnt/workspace/boruchen/.cache/huggingface
export PYTHONPATH=/local/mnt/workspace/boruchen/MLGdev/smolvla-robotics
```

Replace these placeholders in the commands below:

```text
<RUNNER>    build-android/examples/qualcomm/robotics/runners/smolvla/qnn_smolvla_runner
<TOKENIZER> /path/to/SmolVLM2-500M-Video-Instruct/tokenizer.json
<ADB_HOST>  remote ADB host, if applicable
<DEVICE>    Android serial
```

## 1. Compile a PTE only

Compilation still requires `eval.py`: it provides the calibration observations used
by PTQ. It does not need an Android device or runner arguments.

**Terminal A — calibration worker**

```bash
conda activate lerobot
xvfb-run -a python -u examples/qualcomm/robotics/scripts/smolvla/eval.py
```

**Terminal B — compile**

```bash
conda activate executorch
python -u examples/qualcomm/robotics/scripts/smolvla/e2e.py \
  --soc-model SM8850 \
  --artifact smolvla_qnn \
  --compile-only
```

Output:

```text
smolvla_qnn/smolvla_multi_method.pte
```

After compilation, `e2e.py` tells `eval.py` to shut down.

## 2. Deploy an existing PTE and run batch rollouts

This skips export, calibration, quantization, and compilation.

**Terminal A — batch rollout worker**

```bash
conda activate lerobot
xvfb-run -a python -u examples/qualcomm/robotics/scripts/smolvla/eval.py \
  --rollout-case libero_10:9 \
  --rollout-case libero_object:3 \
  --rollout-output-directory /tmp/smolvla_qnn_videos
```

**Terminal B — deploy and run**

```bash
conda activate executorch
python -u examples/qualcomm/robotics/scripts/smolvla/e2e.py \
  --pre_gen_pte /path/to/smolvla_multi_method.pte \
  --soc-model SM8850 \
  --build-folder build-android \
  --runner <RUNNER> \
  --tokenizer <TOKENIZER> \
  --adb-host <ADB_HOST> \
  --device <DEVICE> \
  --host-port 6000 \
  --device-port 7000 \
  --idle-timeout-seconds 300
```

`eval.py` completes every listed case, sends completion, and `e2e.py` closes the
Android runner. The PTE and QNN context are loaded once for the whole batch.

## 3. Compile, deploy, and run batch rollouts

Use this when no PTE exists. The rollout worker supplies both calibration samples
and the requested batch rollouts.

**Terminal A — calibration and batch rollout worker**

```bash
conda activate lerobot
xvfb-run -a python -u examples/qualcomm/robotics/scripts/smolvla/eval.py \
  --rollout-case libero_10:9 \
  --rollout-output-directory /tmp/smolvla_qnn_videos
```

**Terminal B — full E2E**

```bash
conda activate executorch
python -u examples/qualcomm/robotics/scripts/smolvla/e2e.py \
  --soc-model SM8850 \
  --artifact smolvla_qnn \
  --build-folder build-android \
  --runner <RUNNER> \
  --tokenizer <TOKENIZER> \
  --adb-host <ADB_HOST> \
  --device <DEVICE>
```

The flow is:

```text
export → calibration → PTQ → QNN compilation → deploy → batch rollout → shutdown
```

## 4. Deploy and use interactive rollouts

Interactive versus batch is selected only by `eval.py`. `e2e.py` always starts the
same persistent device runner; it does not need a live-mode flag.

**Terminal A — interactive rollout worker**

```bash
conda activate lerobot
xvfb-run -a python -u examples/qualcomm/robotics/scripts/smolvla/eval.py \
  --interactive \
  --rollout-output-directory /tmp/smolvla_qnn_videos
```

**Terminal B — deploy an existing PTE**

```bash
conda activate executorch
python -u examples/qualcomm/robotics/scripts/smolvla/e2e.py \
  --pre_gen_pte /path/to/smolvla_multi_method.pte \
  --soc-model SM8850 \
  --build-folder build-android \
  --runner <RUNNER> \
  --tokenizer <TOKENIZER> \
  --adb-host <ADB_HOST> \
  --device <DEVICE> \
  --idle-timeout-seconds 3600
```

At Terminal A:

```text
run libero_10 9
run libero_goal 1 "put the orange juice into the box"
exit
```

`exit`, EOF, or Ctrl-C finishes the eval worker and causes `e2e.py` to stop the
runner. `--idle-timeout-seconds` is the device-side fallback if the host exits or
disconnects unexpectedly. You may omit `--pre_gen_pte` to compile before the
interactive session, but using an existing PTE avoids waiting for PTQ and compile.

## Optional validation and profiling

`--validate-graph-modules` runs requested validation rollouts before final QNN
deployment:

```bash
e2e.py --validate-graph-modules eager exported qdq ...
```

It cannot be combined with `--compile-only` or `--pre_gen_pte`.

`--compile-profile-components` writes offline OpTrace PTEs for the vision encoder,
prefix model, and action expert. It requires offline prepare and profile level 3:

```bash
e2e.py --compile-profile-components --profile-level 3 ...
```

## Common options

| Option | Meaning |
| --- | --- |
| `--pre_gen_pte PATH` | Skip export, calibration, PTQ, and compile; deploy `PATH` |
| `--compile-only` | Stop after writing `smolvla_multi_method.pte` |
| `--rollout-case SUITE:TASK_ID` | Add one batch LIBERO rollout case; repeatable |
| `--rollout-benchmarks 10 spatial` | Run every task in selected suites instead of explicit cases |
| `--interactive` | Read `run SUITE TASK_ID [PROMPT]` and `exit` from stdin |
| `--device-noise` | Generate flow-matching noise on Android |
| `--fixed-noise` | Reuse the first device-generated noise for each replan |
| `--noise-seed` | Device-noise RNG seed |
| `--idle-timeout-seconds` | Device runner fallback timeout after inactivity |
| `--rollout-video-tail-seconds` | After a successful episode, keep the policy acting for this many seconds in the video only |

Completed rollout records, including success, replan count, mean prediction time,
and video path, are written to `rollout_summary.yaml` under
`--rollout-output-directory`.
