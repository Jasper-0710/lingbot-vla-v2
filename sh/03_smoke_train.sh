#!/usr/bin/env bash
# Step 3: Run a short multi-GPU training smoke test on the selected exported dataset.
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/vla_training_common.sh"
cd "$VLA_WORKFLOW_ROOT"

DATASET=""
TRAIN_CONFIG=""
GPU_IDS=""
FSDP_LAYOUT=""
GLOBAL_BATCH_SIZE=""
STEPS=2
OUTPUT_DIR=""

usage() {
  cat <<'HELP'
用法：
  bash sh/03_smoke_train.sh --dataset DATASET [选项]

参数：
  --dataset PATH       第 1 步导出的训练集目录。
  --train-config YAML  训练配置；默认使用 DATASET/configs/train.yaml。
  --gpus IDS           GPU 编号或 UUID 列表，例如 2,3,4,5；默认读取 CUDA_VISIBLE_DEVICES。
  --global-batch-size N 可选。脚本会按 micro batch 和 GPU 数计算梯度累积；不可整除时会报错。
  --fsdp-layout RxS    数据并行副本数 x 分片数，例如六卡 3x2。省略时按 YAML 推算。
  --steps N            短跑步数，默认 2。
  --output-dir DIR     测试输出目录；默认 outputs/training_smoke/<数据集名>/<时间戳>。
  -h, --help           显示帮助。

短跑使用独立输出目录，关闭 SwanLab 和 HF 权重导出，不覆盖正式训练目录。
HELP
}

while (($#)); do
  case "$1" in
    --dataset) (($# >= 2)) || vla_usage_error '--dataset 需要路径'; DATASET="$2"; shift 2 ;;
    --train-config) (($# >= 2)) || vla_usage_error '--train-config 需要 YAML 路径'; TRAIN_CONFIG="$2"; shift 2 ;;
    --gpus) (($# >= 2)) || vla_usage_error '--gpus 需要编号列表'; GPU_IDS="$2"; shift 2 ;;
    --fsdp-layout) (($# >= 2)) || vla_usage_error '--fsdp-layout 需要 RxS'; FSDP_LAYOUT="$2"; shift 2 ;;
    --global-batch-size) (($# >= 2)) || vla_usage_error '--global-batch-size 需要正整数'; GLOBAL_BATCH_SIZE="$2"; shift 2 ;;
    --steps) (($# >= 2)) || vla_usage_error '--steps 需要正整数'; STEPS="$2"; shift 2 ;;
    --output-dir) (($# >= 2)) || vla_usage_error '--output-dir 需要路径'; OUTPUT_DIR="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) vla_usage_error "未知参数：$1（使用 --help 查看用法）" ;;
  esac
done

[[ -n "$DATASET" ]] || vla_usage_error '请用 --dataset 指定训练数据集。'
[[ "$STEPS" =~ ^[1-9][0-9]*$ ]] || vla_usage_error '--steps 必须是正整数。'
[[ -z "$GLOBAL_BATCH_SIZE" || "$GLOBAL_BATCH_SIZE" =~ ^[1-9][0-9]*$ ]] \
  || vla_usage_error '--global-batch-size 必须是正整数。'
vla_prepare_dataset "$DATASET"
vla_select_gpus "$GPU_IDS"
vla_prepare_train_config "$TRAIN_CONFIG"
vla_prepare_batch_args "$GLOBAL_BATCH_SIZE" "$FSDP_LAYOUT"

STAMP="$(date +%Y%m%d_%H%M%S)_$$"
if [[ -z "$OUTPUT_DIR" ]]; then
  OUTPUT_DIR="$VLA_WORKFLOW_ROOT/outputs/training_smoke/$VLA_DATA_NAME/$STAMP"
else
  OUTPUT_DIR="$(vla_resolve_path "$OUTPUT_DIR")" || vla_die "无法解析输出目录：$OUTPUT_DIR"
fi
[[ ! -e "$OUTPUT_DIR" ]] || vla_die "测试输出目录已存在，为防止覆盖已停止：$OUTPUT_DIR"
LOG="$OUTPUT_DIR/train.log"
vla_build_train_command \
  --train.output_dir "$OUTPUT_DIR" --train.max_steps "$STEPS" \
  --train.save_steps 0 --train.save_epochs 0 --train.save_hf_weights false --train.use_swanlab false

vla_print_training_context
printf '步骤 3/4：运行 %s step 训练测试\n输出：%s\n日志：%s\n' "$STEPS" "$OUTPUT_DIR" "$LOG"
vla_check_visible_devices
vla_record_launch "$OUTPUT_DIR"
"${VLA_COMMAND[@]}" 2>&1 | tee "$LOG"
python - "$LOG" "$STEPS" <<'PY'
import math
import re
import sys

last_step = None
with open(sys.argv[1], encoding='utf-8', errors='replace') as log:
    for line in log:
        match = re.search(r'\bStep (\d+)/\d+, Epoch \d+, Loss ([^,]+),', line)
        if match:
            last_step = int(match[1])
            if not math.isfinite(float(match[2])):
                raise SystemExit(f'短跑失败，Step {last_step} 的 Loss 为 {match[2]}。')
if last_step != int(sys.argv[2]):
    raise SystemExit(f'短跑日志最后的优化步为 {last_step}，期望 {sys.argv[2]}。请查看 {sys.argv[1]}')
print(f'短跑通过，已完成 Step {last_step}，Loss 有限。')
PY
