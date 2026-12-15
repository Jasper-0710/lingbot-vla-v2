#!/usr/bin/env bash
# Reproducible single-node workflow: export -> preview -> smoke train -> full train.
set -Eeuo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
source "$ROOT/sh/vla_training_common.sh"
INVOCATION=("$0" "$@")

EXPORT_CONFIG=""
TRAIN_CONFIG=""
DATASET_OVERRIDE=""
GPU_IDS="${CUDA_VISIBLE_DEVICES:-}"
GLOBAL_BATCH_SIZE=""
FSDP_LAYOUT=""
SWANLAB_MODE_ARG=""
PROMPT_KEY=0
SKIP_CLOUD_PROBE=0
FULL_STEPS=""
SAVE_STEPS=""
SMOKE_STEPS=2
PREVIEW_EPISODES="0"
SWANLAB_PYTHON=""
SKIP_EXPORT=0
SKIP_PREVIEW=0
SKIP_SMOKE=0
AUTO_YES=0

usage() {
  cat <<'EOF'
Usage:
  ./run_vla_training_workflow.sh --export-config PATH [options]

Required:
  --export-config PATH       Data/export JSON. Its input/output select the dataset.

Optional:
  --train-config PATH        Training YAML; default: <selected dataset>/configs/train.yaml
  --dataset-root PATH        Existing LeRobot export root; use with --skip-export.
  --gpus IDS                 GPU IDs, e.g. 2,3,4,5. Defaults to CUDA_VISIBLE_DEVICES,
                             then all GPUs reported by nvidia-smi.
  --global-batch-size N      Set the effective batch; infer accumulation from micro batch and DP.
  --fsdp-layout RxS          Explicit FSDP replicas x shards, e.g. 3x2 on six GPUs.
  --steps N                  Override full training max_steps; default: YAML value.
  --save-steps N             Override checkpoint save interval; default: YAML value.
  --smoke-steps N            Short training smoke test (default: 2).
  --preview-episodes LIST    Comma-separated zero-based train episode indices (default: 0).
  --swanlab-python PATH       SwanLab environment Python; enables cloud/local SwanLab logging.
  --swanlab-mode MODE        cloud (includes a CPU probe) or local; requires --swanlab-python.
  --prompt-key               Read a personal SwanLab cloud key in the terminal for this job.
  --skip-swanlab-probe        Skip the extra test experiment after a successful cloud check.
  --skip-export              Use an already exported dataset at the export JSON's output path.
  --skip-preview             Skip generating camera preview videos.
  --skip-smoke               Skip the short training test.
  --yes                      Do not pause for manual preview review or final train confirmation.
  -h, --help                 Show this help.

Interactive mode pauses after exporting preview videos so you can inspect them, then
pauses again before starting the full run. Use tmux on a remote training server.
EOF
}

die() {
  printf 'ERROR: %s\n' "$*" >&2
  exit 2
}

is_positive_integer() {
  [[ "${1:-}" =~ ^[1-9][0-9]*$ ]]
}

confirm_or_stop() {
  local prompt="$1"
  if (( AUTO_YES )); then
    return 0
  fi
  if [[ ! -t 0 ]]; then
    die "This workflow pauses for manual review. Run it in a terminal/tmux, or pass --yes to continue automatically."
  fi
  local answer
  read -r -p "$prompt [y/N] " answer
  if [[ ! "$answer" =~ ^([yY]|[yY][eE][sS])$ ]]; then
    printf 'Paused by user. Workflow artifacts are in: %s\n' "$RUN_ROOT"
    exit 0
  fi
}

while (($#)); do
  case "$1" in
    --export-config) (($# >= 2)) || die "--export-config requires a path"; EXPORT_CONFIG="$2"; shift 2 ;;
    --train-config) (($# >= 2)) || die "--train-config requires a path"; TRAIN_CONFIG="$2"; shift 2 ;;
    --dataset-root) (($# >= 2)) || die "--dataset-root requires a path"; DATASET_OVERRIDE="$2"; shift 2 ;;
    --fsdp-layout) (($# >= 2)) || die "--fsdp-layout requires RxS"; FSDP_LAYOUT="$2"; shift 2 ;;
    --swanlab-mode) (($# >= 2)) || die "--swanlab-mode requires cloud or local"; SWANLAB_MODE_ARG="$2"; shift 2 ;;
    --prompt-key) PROMPT_KEY=1; shift ;;
    --skip-swanlab-probe) SKIP_CLOUD_PROBE=1; shift ;;
    --gpus) (($# >= 2)) || die "--gpus requires a comma-separated list"; GPU_IDS="$2"; shift 2 ;;
    --global-batch-size) (($# >= 2)) || die "--global-batch-size requires a number"; GLOBAL_BATCH_SIZE="$2"; shift 2 ;;
    --steps) (($# >= 2)) || die "--steps requires a number"; FULL_STEPS="$2"; shift 2 ;;
    --save-steps) (($# >= 2)) || die "--save-steps requires a number"; SAVE_STEPS="$2"; shift 2 ;;
    --smoke-steps) (($# >= 2)) || die "--smoke-steps requires a number"; SMOKE_STEPS="$2"; shift 2 ;;
    --preview-episodes) (($# >= 2)) || die "--preview-episodes requires indices such as 0,1"; PREVIEW_EPISODES="$2"; shift 2 ;;
    --swanlab-python) (($# >= 2)) || die "--swanlab-python requires a Python path"; SWANLAB_PYTHON="$2"; shift 2 ;;
    --skip-export) SKIP_EXPORT=1; shift ;;
    --skip-preview) SKIP_PREVIEW=1; shift ;;
    --skip-smoke) SKIP_SMOKE=1; shift ;;
    --yes) AUTO_YES=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) die "Unknown option: $1 (see --help)" ;;
  esac
done

[[ -n "$EXPORT_CONFIG" ]] || die "Pass --export-config to select the source dataset and export settings."
EXPORT_CONFIG="$(vla_resolve_path "$EXPORT_CONFIG")"
[[ -f "$EXPORT_CONFIG" ]] || die "Export config not found: $EXPORT_CONFIG"

vla_select_gpus "$GPU_IDS"
GPU_IDS="$VLA_GPU_IDS"
GPU_COUNT="$VLA_GPU_COUNT"

is_positive_integer "$SMOKE_STEPS" || die "--smoke-steps must be a positive integer."
[[ -z "$GLOBAL_BATCH_SIZE" ]] || is_positive_integer "$GLOBAL_BATCH_SIZE" || die "--global-batch-size must be a positive integer."
[[ -z "$FULL_STEPS" ]] || is_positive_integer "$FULL_STEPS" || die "--steps must be a positive integer."
[[ -z "$SAVE_STEPS" || "$SAVE_STEPS" == 0 ]] || is_positive_integer "$SAVE_STEPS" || die "--save-steps must be zero or a positive integer."
[[ -z "$SWANLAB_MODE_ARG" || -n "$SWANLAB_PYTHON" ]] || die "--swanlab-mode requires --swanlab-python"

EXPORT_META="$(python - "$EXPORT_CONFIG" <<'PY'
import json
import sys
from pathlib import Path
config_path = Path(sys.argv[1]).resolve()
config = json.loads(config_path.read_text(encoding='utf-8'))
for field in ('input', 'output', 'instruction'):
    if field not in config:
        raise SystemExit(f'Export config is missing {field!r}: {config_path}')
def resolve(value):
    p = Path(value).expanduser()
    return (p if p.is_absolute() else config_path.parent / p).resolve()
phase = config.get('phase', 'pickup')
if phase not in ('pickup', 'release'):
    raise SystemExit(f'Unsupported phase: {phase}')
print(resolve(config['input']))
print(resolve(config['output']))
print(phase)
print(f'aloha_{phase}_rgb3')
PY
)" || die "Could not read export config: $EXPORT_CONFIG"
mapfile -t EXPORT_FIELDS <<< "$EXPORT_META"
((${#EXPORT_FIELDS[@]} == 4)) || die "Could not resolve input/output/phase from export config."
SOURCE_DATA="${EXPORT_FIELDS[0]}"
DATASET_ROOT="${EXPORT_FIELDS[1]}"
if [[ -n "$DATASET_OVERRIDE" ]]; then
  (( SKIP_EXPORT )) || die "--dataset-root selects an existing export; pass --skip-export with it."
  DATASET_ROOT="$(vla_resolve_path "$DATASET_OVERRIDE")"
fi
PHASE="${EXPORT_FIELDS[2]}"
DATA_NAME="${EXPORT_FIELDS[3]}"

STAMP="$(date +%Y%m%d_%H%M%S)"
RUN_ROOT="$ROOT/outputs/vla_workflow_runs/${DATA_NAME}_${STAMP}_$$"
mkdir -p "$RUN_ROOT"
printf '%q ' "${INVOCATION[@]}" > "$RUN_ROOT/invocation.txt"
printf '\n' >> "$RUN_ROOT/invocation.txt"
cp -- "$EXPORT_CONFIG" "$RUN_ROOT/export_config.json"

export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
export DISABLE_TELEMETRY=1

printf 'Workflow run: %s\n' "$RUN_ROOT"
printf 'Source dataset: %s\nExported dataset: %s\nPhase: %s\nGPUs: %s (%s processes)\n' \
  "$SOURCE_DATA" "$DATASET_ROOT" "$PHASE" "$GPU_IDS" "$GPU_COUNT"

if (( ! SKIP_EXPORT )); then
  printf '\n[1/4] Export LeRobot training dataset\n'
  bash sh/01_export_training_dataset.sh --config "$EXPORT_CONFIG" 2>&1 | tee "$RUN_ROOT/export.log"
else
  printf '\n[1/4] Skipping export; checking existing dataset\n'
fi

vla_prepare_dataset "$DATASET_ROOT"
vla_prepare_train_config "$TRAIN_CONFIG"
vla_prepare_batch_args "$GLOBAL_BATCH_SIZE" "$FSDP_LAYOUT"
TRAIN_CONFIG="$VLA_TRAIN_CONFIG"
cp -- "$TRAIN_CONFIG" "$RUN_ROOT/train_config.yaml"
TRAIN_OPTIONS=(--dataset "$DATASET_ROOT" --train-config "$TRAIN_CONFIG" --gpus "$GPU_IDS"
  --global-batch-size "$VLA_GLOBAL_BATCH" --fsdp-layout "${VLA_REPLICAS}x${VLA_SHARDS}")

{
  printf 'run_root=%s\n' "$RUN_ROOT"
  printf 'source_data=%s\n' "$SOURCE_DATA"
  printf 'exported_dataset=%s\n' "$DATASET_ROOT"
  printf 'phase=%s\ndata_name=%s\n' "$PHASE" "$VLA_DATA_NAME"
  printf 'export_config=%s\ntrain_config=%s\n' "$EXPORT_CONFIG" "$TRAIN_CONFIG"
  printf 'gpus=%s\nprocesses=%s\n' "$GPU_IDS" "$GPU_COUNT"
  printf 'micro_batch_size=%s\ngradient_accumulation_steps=%s\ndata_parallel_size=%s\neffective_global_batch=%s\n' \
    "$VLA_MICRO_BATCH" "$VLA_GRAD_ACCUM" "$VLA_DATA_PARALLEL_SIZE" "$VLA_GLOBAL_BATCH"
  printf 'yaml_max_steps=%s\nyaml_save_steps=%s\nrequested_full_steps=%s\nsmoke_steps=%s\npreview_episodes=%s\n' \
    "$VLA_CONFIG_MAX_STEPS" "$VLA_CONFIG_SAVE_STEPS" "${FULL_STEPS:-from_yaml}" "$SMOKE_STEPS" "$PREVIEW_EPISODES"
  printf 'fsdp_layout=%sx%s\n' "$VLA_REPLICAS" "$VLA_SHARDS"
  printf 'swanlab_python=%s\n' "${SWANLAB_PYTHON:-disabled}"
  printf 'git_commit=%s\n' "$(git rev-parse HEAD 2>/dev/null || printf unknown)"
  printf 'export_config_sha256=%s\ntrain_config_sha256=%s\n' \
    "$(sha256sum "$EXPORT_CONFIG" | awk '{print $1}')" \
    "$(sha256sum "$TRAIN_CONFIG" | awk '{print $1}')"
  printf 'python=%s\n' "$(python --version 2>&1)"
  python - <<'PY'
import torch
print(f"torch={torch.__version__}; cuda={torch.version.cuda}; cuda_available={torch.cuda.is_available()}")
PY
  printf '\nworking_tree_status:\n'
  git status --short 2>/dev/null || true
} > "$RUN_ROOT/run_manifest.txt"

if (( ! SKIP_PREVIEW )); then
  printf '\n[2/4] Generate train camera previews for manual inspection\n'
  bash sh/02_preview_training_dataset.sh --dataset "$DATASET_ROOT" --split train \
    --episodes "$PREVIEW_EPISODES" --output-dir "$RUN_ROOT/previews"
  printf 'Open previews under: %s/previews/\n' "$RUN_ROOT"
  confirm_or_stop "Have you inspected the preview videos and want to continue to the training smoke test?"
else
  printf '\n[2/4] Skipping preview generation\n'
fi

if (( ! SKIP_SMOKE )); then
  printf '\n[3/4] Run %s-step training smoke test\n' "$SMOKE_STEPS"
  bash sh/03_smoke_train.sh "${TRAIN_OPTIONS[@]}" --steps "$SMOKE_STEPS" --output-dir "$RUN_ROOT/smoke"
else
  printf '\n[3/4] Skipping training smoke test\n'
fi

if (( SKIP_SMOKE )); then
  confirm_or_stop "Smoke test was skipped. Start the full training run now?"
else
  confirm_or_stop "Smoke test passed. Start the full training run now?"
fi

printf '\n[4/4] Start full training\n'
FULL_RUN="$RUN_ROOT/full_train"
FULL_ARGS=(--output-dir "$FULL_RUN")
[[ -z "$FULL_STEPS" ]] || FULL_ARGS+=(--steps "$FULL_STEPS")
[[ -z "$SAVE_STEPS" ]] || FULL_ARGS+=(--save-steps "$SAVE_STEPS")
[[ -z "$SWANLAB_PYTHON" ]] || FULL_ARGS+=(--swanlab-python "$SWANLAB_PYTHON")
[[ -z "$SWANLAB_MODE_ARG" ]] || FULL_ARGS+=(--swanlab-mode "$SWANLAB_MODE_ARG")
(( ! PROMPT_KEY )) || FULL_ARGS+=(--prompt-key)
(( ! SKIP_CLOUD_PROBE )) || FULL_ARGS+=(--skip-swanlab-probe)
bash sh/04_train_full.sh "${TRAIN_OPTIONS[@]}" "${FULL_ARGS[@]}" 2>&1 | tee "$RUN_ROOT/full_train.log"

printf '\nWorkflow complete. Run artifacts and reproducibility manifest: %s\n' "$RUN_ROOT"
