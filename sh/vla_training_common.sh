#!/usr/bin/env bash
# Shared path, dataset, GPU, and batch-size helpers for the four workflow steps.

VLA_WORKFLOW_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"

vla_die() {
  printf '错误：%s\n' "$*" >&2
  exit 2
}

vla_usage_error() {
  printf '%s\n' "$*" >&2
  exit 2
}

vla_resolve_path() {
  python - "$1" "$VLA_WORKFLOW_ROOT" <<'PY'
from pathlib import Path
import sys
value = Path(sys.argv[1]).expanduser()
if not value.is_absolute():
    value = Path(sys.argv[2]) / value
print(value.resolve())
PY
}

vla_select_gpus() {
  local requested="${1:-}"
  if [[ -z "$requested" ]]; then
    requested="${CUDA_VISIBLE_DEVICES:-}"
  fi
  if [[ -z "$requested" ]]; then
    command -v nvidia-smi >/dev/null 2>&1 || vla_die '请传入 --gpus，或设置 CUDA_VISIBLE_DEVICES。'
    requested="$(nvidia-smi --query-gpu=index --format=csv,noheader | awk 'NF { printf "%s%s", sep, $1; sep="," }')" \
      || vla_die 'nvidia-smi 无法列出 GPU。'
  fi

  requested="$(printf '%s' "$requested" | tr -d '[:space:]')"
  [[ -n "$requested" && "$requested" != '-1' ]] || vla_die '没有选择可用 GPU，请使用例如 --gpus 2,3,4,5。'
  [[ "$requested" != ,* && "$requested" != *, && "$requested" != *,,* ]] \
    || vla_die "GPU 列表格式无效：$requested"

  local -a ids=()
  IFS=',' read -r -a ids <<< "$requested"
  local id
  local -A seen=()
  for id in "${ids[@]}"; do
    [[ "$id" =~ ^([0-9]+|GPU-[[:xdigit:]-]+|MIG-[[:alnum:]/-]+)$ ]] || vla_die "GPU 编号或 UUID 无效：$id"
    [[ ! ${seen[$id]+yes} ]] || vla_die "GPU 列表中重复选择了 $id。"
    seen[$id]=1
  done
  VLA_GPU_IDS="$requested"
  VLA_GPU_COUNT="${#ids[@]}"
  (( VLA_GPU_COUNT > 0 )) || vla_die 'GPU 列表为空。'
}

vla_prepare_dataset() {
  local requested="$1"
  VLA_DATASET_ROOT="$(vla_resolve_path "$requested")" || vla_die "无法解析数据集路径：$requested"
  [[ -d "$VLA_DATASET_ROOT/train" ]] || vla_die "找不到训练 split：$VLA_DATASET_ROOT/train。请先运行第 1 步导出数据集。"
  [[ -f "$VLA_DATASET_ROOT/train/meta/info.json" ]] || vla_die "缺少 LeRobot 元数据：$VLA_DATASET_ROOT/train/meta/info.json"
  [[ -f "$VLA_DATASET_ROOT/train/meta/source_manifest.json" ]] || vla_die "缺少来源清单：$VLA_DATASET_ROOT/train/meta/source_manifest.json"
  [[ -d "$VLA_DATASET_ROOT/configs/robot_configs" ]] || vla_die "缺少机器人配置目录：$VLA_DATASET_ROOT/configs/robot_configs"

  local metadata
  metadata="$(python - "$VLA_DATASET_ROOT" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
info_path = root / 'train/meta/info.json'
manifest_path = root / 'train/meta/source_manifest.json'
info = json.loads(info_path.read_text(encoding='utf-8'))
manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
if not isinstance(manifest, list):
    raise SystemExit(f'Invalid source manifest: {manifest_path}')
if not manifest or not isinstance(info.get('total_frames'), int) or info['total_frames'] < 1:
    raise SystemExit(f'训练 split 缺少 episode 或帧：{info_path}')
if len(manifest) != info.get('total_episodes'):
    raise SystemExit('Manifest has {} episodes, metadata says {}'.format(len(manifest), info.get('total_episodes')))
for row in manifest:
    parquet = root / 'train' / row['data_path']
    if not parquet.is_file() or parquet.stat().st_size == 0:
        raise SystemExit(f'训练 Parquet 缺失或为空：{parquet}')
for camera in ('cam_high', 'cam_left_wrist', 'cam_right_wrist'):
    key = f'observation.images.{camera}'
    if key not in info.get('features', {}):
        raise SystemExit(f'Missing expected camera feature: {key}')

stats_dir = root / 'assets/norm_stats'
stats_files = sorted(stats_dir.glob('*.json'))
if len(stats_files) != 1:
    raise SystemExit(f'Expected exactly one normalization JSON in {stats_dir}, found {len(stats_files)}')
stats = json.loads(stats_files[0].read_text(encoding='utf-8'))
if stats.get('count') != info.get('total_frames'):
    raise SystemExit(f'Normalization count {stats.get("count")} != train frames {info.get("total_frames")}')

print(stats_files[0].stem)
print(stats_files[0])
print(info.get('total_episodes', ''))
print(info.get('total_frames', ''))
print(info.get('fps', ''))
export_manifest = root / 'export_manifest.json'
settings = json.loads(export_manifest.read_text(encoding='utf-8'))['settings'] if export_manifest.is_file() else {}
print('hint_layout={} | box_frames={}'.format(settings.get('hint_layout', '未知'), settings.get('box_frames', '未知')))
PY
  )" || vla_die "数据集检查失败：$VLA_DATASET_ROOT"
  local -a fields=()
  mapfile -t fields <<< "$metadata"
  ((${#fields[@]} == 6)) || vla_die '读取数据集统计信息失败。'
  VLA_DATA_NAME="${fields[0]}"
  VLA_NORM_STATS_FILE="${fields[1]}"
  VLA_TRAIN_EPISODES="${fields[2]}"
  VLA_TRAIN_FRAMES="${fields[3]}"
  VLA_DATA_FPS="${fields[4]}"
  VLA_HINT_LAYOUT="${fields[5]}"
  [[ -s "$VLA_DATASET_ROOT/configs/robot_configs/$VLA_DATA_NAME.yaml" ]] || vla_die "缺少所选数据集的机器人配置：$VLA_DATA_NAME.yaml"
  VLA_DATA_ARGS=(
    --data.data_name "$VLA_DATA_NAME"
    --data.train_path "$VLA_DATASET_ROOT/train"
    --data.robot_config_root "$VLA_DATASET_ROOT/configs/robot_configs"
    --data.norm_stats_file "$VLA_NORM_STATS_FILE"
  )
}

vla_prepare_train_config() {
  local requested="${1:-}"
  if [[ -z "$requested" ]]; then
    VLA_TRAIN_CONFIG="$VLA_DATASET_ROOT/configs/train.yaml"
  else
    VLA_TRAIN_CONFIG="$(vla_resolve_path "$requested")" || vla_die "无法解析训练配置：$requested"
  fi
  [[ -f "$VLA_TRAIN_CONFIG" ]] || vla_die "找不到训练配置：$VLA_TRAIN_CONFIG。默认配置应在所选数据集的 configs/train.yaml。"
}

vla_prepare_batch_args() {
  local global_batch_override="${1:-}"
  local layout="${2:-}"
  [[ -z "$layout" || "$layout" =~ ^[1-9][0-9]*x[1-9][0-9]*$ ]] || vla_die '--fsdp-layout 格式应为 副本数x分片数，例如 3x2。'
  local plan
  plan="$(python - "$VLA_TRAIN_CONFIG" "$VLA_GPU_COUNT" "$global_batch_override" "$layout" <<'PY'
import sys
from pathlib import Path
import yaml

config = yaml.safe_load(Path(sys.argv[1]).read_text(encoding='utf-8')) or {}
train = config.get('train') or {}
world = int(sys.argv[2])
override = sys.argv[3]
parallel = 1
for key in ('pipeline_parallel_size', 'ulysses_parallel_size', 'context_parallel_size', 'tensor_parallel_size'):
    size = int(train.get(key, 1))
    if size < 1:
        raise SystemExit(f'{key} must be >= 1')
    parallel *= size
if world % parallel:
    raise SystemExit(f'{world} GPU processes are not divisible by parallel size {parallel}')
if int(train.get('pipeline_parallel_size', 1)) != 1 or int(train.get('tensor_parallel_size', 1)) != 1:
    raise SystemExit('This project training entrypoint currently requires pipeline_parallel_size=1 and tensor_parallel_size=1')
data_parallel = world // parallel
if sys.argv[4]:
    replicas, shards = map(int, sys.argv[4].split('x'))
else:
    replicas = int(train.get('data_parallel_replicate_size', -1))
    shards = int(train.get('data_parallel_shard_size', -1))
    if replicas <= 0:
        replicas = data_parallel // shards if shards > 0 else 1
    if shards <= 0:
        shards = data_parallel // replicas
if replicas < 1 or shards < 1 or replicas * shards != data_parallel:
    raise SystemExit(f'无效 FSDP 布局：replicate={replicas} × shard={shards}，要求乘积为 DP={data_parallel}')
micro = int(train.get('micro_batch_size', 1))
grad_setting = train.get('gradient_accumulation_steps')
grad = 1 if grad_setting is None else int(grad_setting)
if micro < 1 or grad < 1:
    raise SystemExit('micro_batch_size and gradient_accumulation_steps must be >= 1')
if override:
    target = int(override)
    divisor = micro * data_parallel
    if target < 1 or target % divisor:
        raise SystemExit(f'global batch {target} must be divisible by micro_batch_size({micro}) x data_parallel_size({data_parallel}) = {divisor}')
    grad = target // divisor
    if grad < 1:
        raise SystemExit('The requested global batch would require gradient accumulation < 1')
    global_batch = target
else:
    global_batch = micro * data_parallel * grad
    configured = train.get('global_batch_size')
    if configured is not None and int(configured) != global_batch:
        raise SystemExit(f'YAML global_batch_size={configured} conflicts with micro_batch_size x data_parallel_size x gradient_accumulation_steps={global_batch}')

print(micro)
print(data_parallel)
print(grad)
print(global_batch)
print(train.get('max_steps') if train.get('max_steps') is not None else 'unset')
print(train.get('save_steps', 0) or 0)
print(replicas)
print(shards)
print(f"mixed_precision={train.get('enable_mixed_precision', True)} | fp32={train.get('enable_fp32', False)}")
print(train.get('save_hf_weights', True))
PY
  )" || vla_die "训练并行或 batch 配置检查失败：$VLA_TRAIN_CONFIG"
  local -a fields=()
  mapfile -t fields <<< "$plan"
  ((${#fields[@]} == 10)) || vla_die '读取训练 batch 配置失败。'
  VLA_MICRO_BATCH="${fields[0]}"
  VLA_DATA_PARALLEL_SIZE="${fields[1]}"
  VLA_GRAD_ACCUM="${fields[2]}"
  VLA_GLOBAL_BATCH="${fields[3]}"
  VLA_CONFIG_MAX_STEPS="${fields[4]}"
  VLA_CONFIG_SAVE_STEPS="${fields[5]}"
  VLA_REPLICAS="${fields[6]}"
  VLA_SHARDS="${fields[7]}"
  VLA_PRECISION="${fields[8]}"
  VLA_CONFIG_SAVE_HF="${fields[9]}"
  VLA_BATCH_ARGS=(
    --train.data_parallel_replicate_size "$VLA_REPLICAS" --train.data_parallel_shard_size "$VLA_SHARDS"
    --train.global_batch_size "$VLA_GLOBAL_BATCH" --train.gradient_accumulation_steps "$VLA_GRAD_ACCUM"
  )
}

vla_print_training_context() {
  printf '数据集：%s\n' "$VLA_DATASET_ROOT"
  printf '训练集：%s episodes | %s frames | %s Hz\n' \
    "$VLA_TRAIN_EPISODES" "$VLA_TRAIN_FRAMES" "$VLA_DATA_FPS"
  printf '训练配置：%s\n' "$VLA_TRAIN_CONFIG"
  printf '导出提示：%s\n归一化：%s\n' "$VLA_HINT_LAYOUT" "$VLA_NORM_STATS_FILE"
  printf 'GPU：%s（%s 个进程）\n' "$VLA_GPU_IDS" "$VLA_GPU_COUNT"
  printf 'FSDP：replicate=%s × shard=%s\n精度：%s\n' "$VLA_REPLICAS" "$VLA_SHARDS" "$VLA_PRECISION"
  printf 'Batch：micro=%s × DP=%s × grad_accum=%s = global=%s\n' \
    "$VLA_MICRO_BATCH" "$VLA_DATA_PARALLEL_SIZE" "$VLA_GRAD_ACCUM" "$VLA_GLOBAL_BATCH"
}

vla_build_train_command() {
  export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$VLA_GPU_IDS"
  export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
  export PYTHONPATH="$VLA_WORKFLOW_ROOT${PYTHONPATH:+:$PYTHONPATH}"
  # Use the same interpreter for checking CUDA and starting torchrun.
  VLA_COMMAND=("$(command -v python)" -m torch.distributed.run --standalone --nproc-per-node="$VLA_GPU_COUNT"
    "$VLA_WORKFLOW_ROOT/tasks/vla/train_lingbotvla.py" "$VLA_TRAIN_CONFIG"
    "${VLA_DATA_ARGS[@]}" "${VLA_BATCH_ARGS[@]}" "$@")
}

vla_check_visible_devices() {
  python - "$VLA_GPU_COUNT" <<'PY' || vla_die "当前 Python 看不到选定的全部 GPU：$VLA_GPU_IDS。请检查 Conda 环境和 nvidia-smi。"
import sys
import torch
count = torch.cuda.device_count()
if count != int(sys.argv[1]) or not torch.cuda.is_available():
    raise SystemExit(f'{sys.executable}: torch={torch.__version__}, visible GPUs={count}, expected={sys.argv[1]}')
PY
}

vla_record_launch() {
  # Record only known non-secret fields, never dump the process environment.
  mkdir -p -- "$(dirname -- "$1")"
  mkdir -- "$1" || vla_die "无法创建新的运行目录：$1"
  {
    vla_print_training_context
    printf 'git=%s\n' "$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
    printf 'train.yaml SHA256：'; sha256sum -- "$VLA_TRAIN_CONFIG"
    printf '训练命令：'; printf '%q ' "${VLA_COMMAND[@]}"; printf '\n'
  } > "$1/launch.txt"
}
