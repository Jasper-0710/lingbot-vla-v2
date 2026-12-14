#!/usr/bin/env bash
# Reproducible single-node workflow: export -> preview -> smoke train -> full train.
set -Eeuo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

EXPORT_CONFIG=""
TRAIN_CONFIG=""
DATASET_OVERRIDE=""
GPU_IDS="${CUDA_VISIBLE_DEVICES:-}"
GLOBAL_BATCH_SIZE=""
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
  --global-batch-size N      Override global batch; must match micro_batch_size x
                             data-parallel size x gradient_accumulation_steps.
  --steps N                  Override full training max_steps; default: YAML value.
  --save-steps N             Override checkpoint save interval; default: YAML value.
  --smoke-steps N            Short training smoke test (default: 2).
  --preview-episodes LIST    Comma-separated zero-based train episode indices (default: 0).
  --swanlab-python PATH       SwanLab environment Python; enables cloud/local SwanLab logging.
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

resolve_from_root() {
  python - "$1" "$ROOT" <<'PY'
from pathlib import Path
import sys
p = Path(sys.argv[1]).expanduser()
if not p.is_absolute():
    p = Path(sys.argv[2]) / p
print(p.resolve())
PY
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
EXPORT_CONFIG="$(resolve_from_root "$EXPORT_CONFIG")"
[[ -f "$EXPORT_CONFIG" ]] || die "Export config not found: $EXPORT_CONFIG"

if [[ -z "$GPU_IDS" ]]; then
  command -v nvidia-smi >/dev/null 2>&1 || die "Set --gpus or CUDA_VISIBLE_DEVICES; nvidia-smi is unavailable."
  GPU_IDS="$(nvidia-smi --query-gpu=index --format=csv,noheader | awk 'NF { printf "%s%s", sep, $1; sep="," }')"
fi
GPU_IDS="$(printf '%s' "$GPU_IDS" | tr -d '[:space:]')"
[[ -n "$GPU_IDS" && "$GPU_IDS" != -1 ]] || die "No visible GPU IDs. Pass --gpus, for example --gpus 2,3."
[[ "$GPU_IDS" != ,* && "$GPU_IDS" != *, && "$GPU_IDS" != *,,* ]] || die "Invalid GPU list: $GPU_IDS"
IFS=',' read -r -a GPU_ARRAY <<< "$GPU_IDS"
GPU_COUNT="${#GPU_ARRAY[@]}"

is_positive_integer "$SMOKE_STEPS" || die "--smoke-steps must be a positive integer."
[[ -z "$GLOBAL_BATCH_SIZE" ]] || is_positive_integer "$GLOBAL_BATCH_SIZE" || die "--global-batch-size must be a positive integer."
[[ -z "$FULL_STEPS" ]] || is_positive_integer "$FULL_STEPS" || die "--steps must be a positive integer."
[[ -z "$SAVE_STEPS" || "$SAVE_STEPS" == 0 ]] || is_positive_integer "$SAVE_STEPS" || die "--save-steps must be zero or a positive integer."
[[ -z "$SWANLAB_PYTHON" ]] || [[ -x "$SWANLAB_PYTHON" ]] || die "SwanLab Python is not executable: $SWANLAB_PYTHON"

command -v python >/dev/null 2>&1 || die "Activate the training Conda environment first (python not found)."
command -v torchrun >/dev/null 2>&1 || die "torchrun not found; activate the training Conda environment."
command -v ffmpeg >/dev/null 2>&1 || die "ffmpeg is required for camera preview generation."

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
  DATASET_ROOT="$(resolve_from_root "$DATASET_OVERRIDE")"
fi
PHASE="${EXPORT_FIELDS[2]}"
DATA_NAME="${EXPORT_FIELDS[3]}"

if [[ -z "$TRAIN_CONFIG" ]]; then
  TRAIN_CONFIG="$DATASET_ROOT/configs/train.yaml"
else
  TRAIN_CONFIG="$(resolve_from_root "$TRAIN_CONFIG")"
fi

STAMP="$(date +%Y%m%d_%H%M%S)"
RUN_ROOT="$ROOT/outputs/vla_workflow_runs/${DATA_NAME}_${STAMP}_$$"
mkdir -p "$RUN_ROOT"
printf '%q ' "$0" "$@" > "$RUN_ROOT/invocation.txt"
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
  python -u src/vla_data_process/7_export_three_camera_dataset.py \
    --config "$EXPORT_CONFIG" 2>&1 | tee "$RUN_ROOT/export.log"
else
  printf '\n[1/4] Skipping export; checking existing dataset\n'
fi

[[ -d "$DATASET_ROOT/train" ]] || die "Train split not found: $DATASET_ROOT/train"
[[ -f "$DATASET_ROOT/train/meta/info.json" ]] || die "Train LeRobot metadata missing under $DATASET_ROOT/train"
[[ -f "$DATASET_ROOT/train/meta/source_manifest.json" ]] || die "Train source manifest missing under $DATASET_ROOT/train"
[[ -f "$DATASET_ROOT/assets/norm_stats/${DATA_NAME}.json" ]] || die "Training normalization stats missing: $DATASET_ROOT/assets/norm_stats/${DATA_NAME}.json"
[[ -f "$TRAIN_CONFIG" ]] || die "Training YAML not found: $TRAIN_CONFIG"
cp -- "$TRAIN_CONFIG" "$RUN_ROOT/train_config.yaml"

python - "$DATASET_ROOT" "$DATA_NAME" <<'PY'
import json
import sys
from pathlib import Path
root = Path(sys.argv[1])
data_name = sys.argv[2]
info = json.loads((root / 'train/meta/info.json').read_text(encoding='utf-8'))
stats = json.loads((root / 'assets/norm_stats' / f'{data_name}.json').read_text(encoding='utf-8'))
if stats.get('count') != info.get('total_frames'):
    raise SystemExit(f"Norm stats count {stats.get('count')} != train frames {info.get('total_frames')}")
print(f"Dataset check OK: {info.get('total_episodes')} train episodes, {info.get('total_frames')} frames, {info.get('fps')} Hz")
print(f"Norm stats OK: {root / 'assets/norm_stats' / f'{data_name}.json'} | count={stats['count']}")
PY

TRAIN_META="$(python - "$TRAIN_CONFIG" "$GPU_COUNT" <<'PY'
import sys
import yaml
from pathlib import Path
config = yaml.safe_load(Path(sys.argv[1]).read_text(encoding='utf-8'))
data, train = config.get('data', {}), config.get('train', {})
world = int(sys.argv[2])
micro = int(train.get('micro_batch_size', 1))
accum = int(train.get('gradient_accumulation_steps', 1))
ulysses = int(train.get('ulysses_parallel_size', 1))
if ulysses < 1 or world % ulysses:
    raise SystemExit(f'GPU process count {world} must be divisible by ulysses_parallel_size={ulysses}')
dp = world // ulysses
print(data.get('data_name', ''))
print(micro)
print(accum)
print(dp)
print(train.get('global_batch_size') or '')
print(train.get('max_steps') or '')
print(train.get('save_steps') or 0)
PY
)" || die "Could not parse training YAML: $TRAIN_CONFIG"
mapfile -t TRAIN_FIELDS <<< "$TRAIN_META"
((${#TRAIN_FIELDS[@]} == 7)) || die "Could not read training batch settings from YAML."
CONFIG_DATA_NAME="${TRAIN_FIELDS[0]}"
MICRO_BATCH="${TRAIN_FIELDS[1]}"
GRAD_ACCUM="${TRAIN_FIELDS[2]}"
DATA_PARALLEL_SIZE="${TRAIN_FIELDS[3]}"
CONFIG_GLOBAL_BATCH="${TRAIN_FIELDS[4]}"
CONFIG_MAX_STEPS="${TRAIN_FIELDS[5]}"
CONFIG_SAVE_STEPS="${TRAIN_FIELDS[6]}"
EXPECTED_GLOBAL_BATCH=$((MICRO_BATCH * GRAD_ACCUM * DATA_PARALLEL_SIZE))
DATA_ARGS=(--data.data_name "$DATA_NAME"
  --data.train_path "$DATASET_ROOT/train"
  --data.robot_config_root "$DATASET_ROOT/configs/robot_configs"
  --data.norm_stats_file "$DATASET_ROOT/assets/norm_stats/${DATA_NAME}.json")

if [[ -n "$GLOBAL_BATCH_SIZE" && "$GLOBAL_BATCH_SIZE" -ne "$EXPECTED_GLOBAL_BATCH" ]]; then
  die "Global batch $GLOBAL_BATCH_SIZE is incompatible with this run: micro_batch_size=$MICRO_BATCH x data_parallel_size=$DATA_PARALLEL_SIZE x gradient_accumulation_steps=$GRAD_ACCUM = $EXPECTED_GLOBAL_BATCH. Adjust GPU count/config or use the computed batch."
fi
if [[ -n "$CONFIG_GLOBAL_BATCH" && "$CONFIG_GLOBAL_BATCH" -ne "$EXPECTED_GLOBAL_BATCH" ]]; then
  die "Training YAML global_batch_size=$CONFIG_GLOBAL_BATCH conflicts with its effective batch $EXPECTED_GLOBAL_BATCH."
fi
GLOBAL_BATCH_ARG=()
if [[ -n "$GLOBAL_BATCH_SIZE" ]]; then
  GLOBAL_BATCH_ARG=(--train.global_batch_size "$GLOBAL_BATCH_SIZE")
fi

{
  printf 'run_root=%s\n' "$RUN_ROOT"
  printf 'source_data=%s\n' "$SOURCE_DATA"
  printf 'exported_dataset=%s\n' "$DATASET_ROOT"
  printf 'phase=%s\ndata_name=%s\n' "$PHASE" "$CONFIG_DATA_NAME"
  printf 'export_config=%s\ntrain_config=%s\n' "$EXPORT_CONFIG" "$TRAIN_CONFIG"
  printf 'gpus=%s\nprocesses=%s\n' "$GPU_IDS" "$GPU_COUNT"
  printf 'micro_batch_size=%s\ngradient_accumulation_steps=%s\ndata_parallel_size=%s\neffective_global_batch=%s\n' \
    "$MICRO_BATCH" "$GRAD_ACCUM" "$DATA_PARALLEL_SIZE" "$EXPECTED_GLOBAL_BATCH"
  printf 'yaml_max_steps=%s\nyaml_save_steps=%s\nrequested_full_steps=%s\nsmoke_steps=%s\npreview_episodes=%s\n' \
    "$CONFIG_MAX_STEPS" "$CONFIG_SAVE_STEPS" "${FULL_STEPS:-from_yaml}" "$SMOKE_STEPS" "$PREVIEW_EPISODES"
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
  IFS=',' read -r -a PREVIEW_ARRAY <<< "$PREVIEW_EPISODES"
  python - "$DATASET_ROOT/train/meta/source_manifest.json" "${PREVIEW_ARRAY[@]}" <<'PY'
import json
import sys
from pathlib import Path
rows = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
indices = [int(v) for v in sys.argv[2:]]
if not indices:
    raise SystemExit('No preview episode indices requested')
for index in indices:
    if index < 0 or index >= len(rows):
        raise SystemExit(f'Preview episode {index} is out of range; train split has {len(rows)} episodes')
    row = rows[index]
    print(f"Preview train[{index}]: {row['source']} | {row['length']} frames")
PY
  for episode in "${PREVIEW_ARRAY[@]}"; do
    [[ "$episode" =~ ^[0-9]+$ ]] || die "Invalid preview episode index: $episode"
    printf -v EPISODE_LABEL '%06d' "$episode"
    python -u src/vla_data_process/8_preview_training_cameras.py \
      --dataset "$DATASET_ROOT" --split train --episode "$episode" \
      --output "$RUN_ROOT/previews/train_${EPISODE_LABEL}"
  done
  printf 'Open previews under: %s/previews/\n' "$RUN_ROOT"
  confirm_or_stop "Have you inspected the preview videos and want to continue to the training smoke test?"
else
  printf '\n[2/4] Skipping preview generation\n'
fi

if (( ! SKIP_SMOKE )); then
  printf '\n[3/4] Run %s-step training smoke test\n' "$SMOKE_STEPS"
  SMOKE_RUN="$RUN_ROOT/smoke"
  mkdir -p "$SMOKE_RUN"
  python - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit('CUDA is unavailable in the active Python environment')
print('CUDA available:', torch.cuda.get_device_name(0))
PY
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU_IDS" \
    torchrun --standalone --nproc-per-node="$GPU_COUNT" \
    tasks/vla/train_lingbotvla.py "$TRAIN_CONFIG" \
    "${DATA_ARGS[@]}" \
    "${GLOBAL_BATCH_ARG[@]}" \
    --train.output_dir "$SMOKE_RUN" \
    --train.max_steps "$SMOKE_STEPS" \
    --train.save_hf_weights false \
    --train.use_swanlab false \
    2>&1 | tee "$SMOKE_RUN/train.log"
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
mkdir -p "$FULL_RUN"
FULL_ARGS=(--train.output_dir "$FULL_RUN")
[[ -z "$GLOBAL_BATCH_SIZE" ]] || FULL_ARGS+=(--train.global_batch_size "$GLOBAL_BATCH_SIZE")
[[ -z "$FULL_STEPS" ]] || FULL_ARGS+=(--train.max_steps "$FULL_STEPS")
[[ -z "$SAVE_STEPS" ]] || FULL_ARGS+=(--train.save_steps "$SAVE_STEPS")
if [[ -n "$SWANLAB_PYTHON" ]]; then
  "$SWANLAB_PYTHON" -c 'import swanlab' >/dev/null 2>&1 || die "swanlab is not installed in $SWANLAB_PYTHON"
  FULL_ARGS+=(--train.use_swanlab true --train.swanlab_python "$SWANLAB_PYTHON")
else
  FULL_ARGS+=(--train.use_swanlab false)
fi

printf 'Full training output: %s\nLog: %s/full_train.log\n' "$FULL_RUN" "$RUN_ROOT"
printf 'Checkpoint interval: %s (0 means final checkpoint only)\n' "${SAVE_STEPS:-$CONFIG_SAVE_STEPS}"
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU_IDS" \
  torchrun --standalone --nproc-per-node="$GPU_COUNT" \
  tasks/vla/train_lingbotvla.py "$TRAIN_CONFIG" \
  "${DATA_ARGS[@]}" "${GLOBAL_BATCH_ARG[@]}" "${FULL_ARGS[@]}" \
  2>&1 | tee "$RUN_ROOT/full_train.log"

printf '\nWorkflow complete. Run artifacts and reproducibility manifest: %s\n' "$RUN_ROOT"
