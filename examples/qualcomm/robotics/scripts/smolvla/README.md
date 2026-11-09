# SmolVLA Qualcomm E2E scripts

`eval.py` is the LIBERO worker. It loads calibration demonstrations, creates the
LIBERO environment, preprocesses observations, renders rollout video, and exchanges
inputs/actions with `e2e.py` over `127.0.0.1:5555`.

`e2e.py` exports and quantizes SmolVLA, compiles a multi-method PTE, deploys it to
Android, and serves action chunks through the persistent QNN runner. It sends
`SHUTDOWN` to `eval.py` after its final rollout.

## Prerequisites

Run commands from the ExecuTorch repository root. `PYTHONPATH` must name the
parent directory of the `executorch` source tree:

```bash
cd /local/mnt/workspace/boruchen/MLGdev/smolvla-robotics/executorch
export PYTHONPATH=/local/mnt/workspace/boruchen/MLGdev/smolvla-robotics
```

Build the QNN host extension and Android runner before the first E2E run:

```bash
conda activate executorch
./backends/qualcomm/scripts/build.sh --job_number 16
```

This requires the QNN SDK and Android NDK configuration required by
`backends/qualcomm/scripts/build.sh`. The expected Android runner is:

```text
build-android/examples/qualcomm/robotics/runners/smolvla/qnn_smolvla_runner
```

The documented split uses two environments:

| Site | Environment | Responsibility |
| --- | --- | --- |
| e2e-site | `conda activate executorch` | export, PTQ, lowering, ADB deployment, QNN runner |
| eval-site | `conda activate lerobot` | LIBERO, MuJoCo rendering, preprocessing, rollout video |

eval-site requires a display backend. This setup uses GLFW under Xvfb:

```bash
export MUJOCO_GL=glfw
export HF_HOME=/local/mnt/workspace/boruchen/.cache/huggingface
```

## Full export, calibration, compile, and QNN rollout

Start eval-site first. It retries the local connection until e2e-site starts:

```bash
conda activate lerobot
cd /local/mnt/workspace/boruchen/MLGdev/smolvla-robotics/executorch

MUJOCO_GL=glfw \
HF_HOME=/local/mnt/workspace/boruchen/.cache/huggingface \
PYTHONPATH=/local/mnt/workspace/boruchen/MLGdev/smolvla-robotics \
xvfb-run -a python -u examples/qualcomm/robotics/scripts/smolvla/eval.py \
  --rollout-benchmark libero_10 \
  --rollout-task-id 9 \
  --rollout-episode-seed 1234 \
  --rollout-max-steps 600 \
  --rollout-output-directory /tmp/smolvla_qnn_videos
```

Then start e2e-site:

```bash
conda activate executorch
cd /local/mnt/workspace/boruchen/MLGdev/smolvla-robotics/executorch

PYTHONPATH=/local/mnt/workspace/boruchen/MLGdev/smolvla-robotics \
python -u examples/qualcomm/robotics/scripts/smolvla/e2e.py \
  --soc-model SM8850 \
  --artifact smolvla_qnn \
  --build-folder build-android \
  --runner build-android/examples/qualcomm/robotics/runners/smolvla/qnn_smolvla_runner \
  --tokenizer /path/to/SmolVLM2-500M-Video-Instruct/tokenizer.json \
  --adb-host shewu-linux3 \
  --device ff039d19 \
  --host-port 6000 \
  --device-port 7000 \
  --idle-timeout-seconds 300 \
  --device-noise \
  --fixed-noise \
  --noise-seed 1234
```

The generated PTE is:

```text
<artifact>/smolvla_multi_method.pte
```

The rollout video is written to `--rollout-output-directory`.

## `e2e.py` modes

| Mode | Command | Behavior |
| --- | --- | --- |
| Full E2E | no mode flag | Export, calibrate, quantize, compile PTE, then QNN rollout |
| Graph validation | `--validate-graph-modules eager exported qdq` | Add rollout before export, after `torch.export`, and/or after PTQ + `convert_pt2e`; QNN rollout still runs afterwards |
| Compile only | `--compile-only` | Export, calibrate, quantize, compile PTE; no rollout |
| Existing PTE | `--pre_gen_pte PATH` | Skip export/calibration/quantization/compilation; deploy `PATH` and run batch QNN rollouts |
| Live PTE session | `--pre_gen_pte PATH --live` | Skip compilation; deploy `PATH` and serve batch or interactive QNN rollouts until `eval.py` completes |


`--validate-graph-modules` accepts `eager`, `exported`, `qdq`, or any combination. It cannot be
combined with `--compile-only` or `--pre_gen_pte`. To validate only the pre-export eager model and
final QNN PTE rollout, set `VALIDATION_STAGES=(eager)` in `run_e2e.sh`.

## Launcher scripts and rollout cases

Edit these launchers in a text editor before running them in separate terminals:

```text
examples/qualcomm/robotics/scripts/smolvla/run_e2e.sh
examples/qualcomm/robotics/scripts/smolvla/run_eval.sh
```

`run_eval.sh` always owns the rollout case list. It sends the same cases to every
rollout backend selected by `run_e2e.sh`; for example, `e2e-with-validate` runs
every listed case against exported, QDQ, and QNN backends. `compile_only` does not
roll out and ignores the list, but `run_eval.sh` must still run to provide PTQ
calibration observations.

Set the `MODE` variable in `run_e2e.sh` to one of:

| `MODE` | `e2e.py` behavior |
| --- | --- |
| `e2e` | Full export, calibration, compile, then QNN rollout |
| `e2e-with-validate` | Full E2E plus eager, exported, and QDQ rollouts before QNN rollout |
| `compile-only` | Export, calibration, and compile only; then shuts down `eval.py` |
| `pre-gen-pte` | Deploy `PTE` and run batch QNN rollouts |
| `live` | Deploy `PTE` and serve batch or interactive QNN rollouts |

Configure the shared case list in `run_eval.sh`:

```bash
INTERACTIVE=false
ROLLOUT_CASES=(
  libero_10:9
  libero_object:3
)
```

To run every task in selected suites, set `ROLLOUT_BENCHMARKS` in `run_eval.sh` and leave
`INTERACTIVE=false`:

```bash
ROLLOUT_BENCHMARKS=(10 spatial goal)
```

This expands to task IDs `0..9` for each selected 10-task suite. `90` expands to `0..89` for
`libero_90`. When `ROLLOUT_BENCHMARKS` is non-empty, it takes precedence over `ROLLOUT_CASES`.

Start `run_eval.sh` first and `run_e2e.sh` second. For `e2e-with-validate`, one
case list yields this sequence:

```text
eager: each case
→ exported: each case
→ calibration
→ qdq: each case
→ qnn: each case
→ shutdown
```

`INTERACTIVE=true` is the only exception. It requires `MODE=live`, and runs `run_eval.sh` in the foreground. Commands are:

```text
run libero_10 9
run libero_goal 1 "put the orange juice into the box"
exit
```

`exit`, EOF, or Ctrl-C ends the session and sends completion to e2e-site.
Set `IDLE_TIMEOUT_SECONDS` in `run_e2e.sh` long enough for the time between live
commands; the default launcher value is 3600 seconds.



Key QNN-runner options:

| Option | Meaning |
| --- | --- |
| `--soc-model` | Qualcomm SoC model, for example `SM8850` |
| `--runner` | Android `qnn_smolvla_runner` binary |
| `--tokenizer` | SmolVLM2 `tokenizer.json` pushed to Android |
| `--adb-host`, `--device` | Remote ADB host and Android serial |
| `--host-port`, `--device-port` | ADB-forwarded host/device runner ports; defaults `6000`/`7000` |
| `--device-noise` | Generate flow-matching noise on Android rather than transfer it from host |
| `--fixed-noise` | Reuse the first device-generated noise tensor for every replan |
| `--noise-seed` | Device noise RNG seed |
| `--idle-timeout-seconds` | Exit the resident Android runner after this many seconds without a new connection |

## `eval.py` options

| Option | Meaning |
| --- | --- |
| `--rollout-case SUITE:TASK_ID` | Repeat for batch cases; used by every non-interactive rollout backend |
| `--interactive` | Accept `run SUITE TASK_ID` and `exit` commands; requires `e2e.py --pre_gen_pte PATH --live` |
| `--rollout-benchmark` | LIBERO suite: `libero_spatial`, `libero_object`, `libero_goal`, `libero_10`, or `libero_90` |
| `--rollout-task-id` | Task ID local to `--rollout-benchmark` |
| `--rollout-episode-seed` | LIBERO reset seed and host-provided rollout noise seed |
| `--rollout-max-steps` | Maximum environment steps in one rollout |
| `--rollout-output-directory` | MP4 directory and default `rollout_summary.yaml` location |
| `--rollout-summary-path` | Optional explicit YAML summary path |
| `--calibration-config` | YAML selecting training observations for PTQ calibration |
| `--custom-text-prompt` | Replace the benchmark instruction supplied to the policy |

Each completed rollout prints a record with graph, suite-local task ID, replan
count, mean action-chunk prediction time, benchmark success, and MP4 path. The
same records are written to `<rollout-output-directory>/rollout_summary.yaml`
unless `--rollout-summary-path` is set.

## Calibration YAML

`examples/qualcomm/robotics/datasets/examples/libero.yaml` selects observation
samples from the offline `lerobot/libero` training demonstrations:

```yaml
# Dataset-global IDs, not LIBERO benchmark suite-local IDs.
global_task_ids: [9, 17]
max_episodes: 5
observation_interval: 20
```

For every listed `global_task_id`, calibration selects its first `max_episodes`
episodes in dataset order and one observation every `observation_interval` frames.
The training dataset has no LIBERO suite/type field. In contrast,
`--rollout-benchmark` and `--rollout-task-id` select a LIBERO simulator suite and
suite-local task ID.
