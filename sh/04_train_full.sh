#!/usr/bin/env bash
# Step 4: Start the full multi-GPU training run.
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/vla_training_common.sh"
cd "$VLA_WORKFLOW_ROOT"

DATASET=""
TRAIN_CONFIG=""
GPU_IDS=""
GLOBAL_BATCH_SIZE=""
MAX_STEPS=""
SAVE_STEPS=""
OUTPUT_DIR=""
SWANLAB_PYTHON=""
BACKGROUND=0

usage() {
  cat <<'HELP'
用法：
  bash sh/04_train_full.sh --dataset DATASET [选项]

参数：
  --dataset PATH       第 1 步导出的训练集目录。
  --train-config YAML  训练配置；默认使用 DATASET/configs/train.yaml。
  --gpus IDS           GPU 编号或 UUID 列表，例如 2,3,4,5；默认读取 CUDA_VISIBLE_DEVICES。
  --global-batch-size N 可选。脚本根据 micro batch 和 GPU 数设置梯度累积；不可整除时会报错。
  --steps N            覆盖 YAML 的 max_steps；默认沿用 YAML（导出模板通常为 10000）。
  --save-steps N       覆盖保存间隔；0 表示只在训练结束时保存。
  --output-dir DIR     训练输出目录；默认 outputs/full_train/<数据集名>/<时间戳>。
  --swanlab-python PATH 启用 SwanLab，并指定安装了 swanlab 的 Python 解释器。
  --background         nohup 后台启动，返回 PID 和日志路径；默认前台运行并实时显示日志。
  -h, --help           显示帮助。

远程服务器建议在 tmux 中以前台方式运行，断开 SSH 后训练仍会继续。
HELP
}

while (($#)); do
  case "$1" in
    --dataset) (($# >= 2)) || vla_usage_error '--dataset 需要路径'; DATASET="$2"; shift 2 ;;
    --train-config) (($# >= 2)) || vla_usage_error '--train-config 需要 YAML 路径'; TRAIN_CONFIG="$2"; shift 2 ;;
    --gpus) (($# >= 2)) || vla_usage_error '--gpus 需要编号列表'; GPU_IDS="$2"; shift 2 ;;
    --global-batch-size) (($# >= 2)) || vla_usage_error '--global-batch-size 需要正整数'; GLOBAL_BATCH_SIZE="$2"; shift 2 ;;
    --steps) (($# >= 2)) || vla_usage_error '--steps 需要正整数'; MAX_STEPS="$2"; shift 2 ;;
    --save-steps) (($# >= 2)) || vla_usage_error '--save-steps 需要非负整数'; SAVE_STEPS="$2"; shift 2 ;;
    --output-dir) (($# >= 2)) || vla_usage_error '--output-dir 需要路径'; OUTPUT_DIR="$2"; shift 2 ;;
    --swanlab-python) (($# >= 2)) || vla_usage_error '--swanlab-python 需要 Python 路径'; SWANLAB_PYTHON="$2"; shift 2 ;;
    --background) BACKGROUND=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) vla_usage_error "未知参数：$1（使用 --help 查看用法）" ;;
  esac
done

[[ -n "$DATASET" ]] || vla_usage_error '请用 --dataset 指定训练数据集。'
[[ -z "$MAX_STEPS" || "$MAX_STEPS" =~ ^[1-9][0-9]*$ ]] || vla_usage_error '--steps 必须是正整数。'
[[ -z "$SAVE_STEPS" || "$SAVE_STEPS" =~ ^(0|[1-9][0-9]*)$ ]] || vla_usage_error '--save-steps 必须是 0 或正整数。'
[[ -z "$GLOBAL_BATCH_SIZE" || "$GLOBAL_BATCH_SIZE" =~ ^[1-9][0-9]*$ ]] \
  || vla_usage_error '--global-batch-size 必须是正整数。'
vla_require_training_runtime
vla_prepare_dataset "$DATASET"
vla_select_gpus "$GPU_IDS"
vla_prepare_train_config "$TRAIN_CONFIG"
vla_prepare_batch_args "$GLOBAL_BATCH_SIZE"

if [[ -n "$SWANLAB_PYTHON" ]]; then
  if [[ "$SWANLAB_PYTHON" == */* ]]; then
    # Preserve venv/bin/python, which is often a symlink to the training Python.
    SWANLAB_PYTHON="$(python -c 'import sys; from pathlib import Path; print(Path(sys.argv[1]).expanduser().absolute())' "$SWANLAB_PYTHON")" \
      || vla_die "无法解析 SwanLab Python：$SWANLAB_PYTHON"
  else
    SWANLAB_PYTHON="$(command -v "$SWANLAB_PYTHON")" || vla_die "找不到 SwanLab Python：$SWANLAB_PYTHON"
  fi
  [[ -x "$SWANLAB_PYTHON" ]] || vla_die "SwanLab Python 不存在或不可执行：$SWANLAB_PYTHON"
  SWANLAB_VERSION="$("$SWANLAB_PYTHON" -I -c 'from importlib.metadata import version; import swanlab; print(version("swanlab"))')" \
    || vla_die "指定的 Python 无法导入 swanlab：$SWANLAB_PYTHON"
  printf 'SwanLab SDK %s (%s)\n' "$SWANLAB_VERSION" "$SWANLAB_PYTHON"
  if [[ "$SWANLAB_VERSION" != '0.7.20' && "$SWANLAB_VERSION" != '0.10.7' ]]; then
    printf '提示：当前 SwanLab %s 未在此项目验证，已验证版本为 0.7.20 和 0.10.7。\n' "$SWANLAB_VERSION" >&2
  fi
fi

STAMP="$(date +%Y%m%d_%H%M%S)_$$"
if [[ -z "$OUTPUT_DIR" ]]; then
  OUTPUT_DIR="$VLA_WORKFLOW_ROOT/outputs/full_train/$VLA_DATA_NAME/$STAMP"
else
  OUTPUT_DIR="$(vla_resolve_path "$OUTPUT_DIR")" || vla_die "无法解析输出目录：$OUTPUT_DIR"
fi
[[ ! -e "$OUTPUT_DIR" ]] || vla_die "训练输出目录已存在，为防止覆盖已停止：$OUTPUT_DIR"
mkdir -p "$OUTPUT_DIR"
LOG="$OUTPUT_DIR/train.log"

TRAIN_ARGS=(--train.output_dir "$OUTPUT_DIR")
[[ -z "$GLOBAL_BATCH_SIZE" ]] || TRAIN_ARGS+=("${VLA_BATCH_ARGS[@]}")
[[ -z "$MAX_STEPS" ]] || TRAIN_ARGS+=(--train.max_steps "$MAX_STEPS")
[[ -z "$SAVE_STEPS" ]] || TRAIN_ARGS+=(--train.save_steps "$SAVE_STEPS")
if [[ -n "$SWANLAB_PYTHON" ]]; then
  TRAIN_ARGS+=(--train.use_swanlab true --train.swanlab_python "$SWANLAB_PYTHON")
else
  TRAIN_ARGS+=(--train.use_swanlab false)
fi

vla_print_training_context
printf '步骤 4/4：启动完整训练\n'
printf 'max_steps：%s\n' "${MAX_STEPS:-$VLA_CONFIG_MAX_STEPS}"
printf 'save_steps：%s（0 表示结束时保存）\n' "${SAVE_STEPS:-$VLA_CONFIG_SAVE_STEPS}"
printf 'SwanLab：%s\n' "${SWANLAB_PYTHON:-关闭}"
printf '输出目录：%s\n日志：%s\n' "$OUTPUT_DIR" "$LOG"

if (( BACKGROUND )); then
  nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$VLA_GPU_IDS" \
    HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
    torchrun --standalone --nproc-per-node="$VLA_GPU_COUNT" \
    "$VLA_WORKFLOW_ROOT/tasks/vla/train_lingbotvla.py" "$VLA_TRAIN_CONFIG" \
    "${VLA_DATA_ARGS[@]}" "${TRAIN_ARGS[@]}" \
    > "$LOG" 2>&1 < /dev/null &
  TRAIN_PID=$!
  printf '%s\n' "$TRAIN_PID" > "$OUTPUT_DIR/train.pid"
  printf '后台训练已启动，PID：%s\n日志：%s\nPID 文件：%s/train.pid\n' \
    "$TRAIN_PID" "$LOG" "$OUTPUT_DIR"
else
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$VLA_GPU_IDS" \
    HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
    torchrun --standalone --nproc-per-node="$VLA_GPU_COUNT" \
    "$VLA_WORKFLOW_ROOT/tasks/vla/train_lingbotvla.py" "$VLA_TRAIN_CONFIG" \
    "${VLA_DATA_ARGS[@]}" "${TRAIN_ARGS[@]}" \
    2>&1 | tee "$LOG"
fi
