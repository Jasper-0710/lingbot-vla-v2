#!/usr/bin/env bash
# Step 1: Export one annotated phase into the LeRobot training dataset format.
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/vla_training_common.sh"
cd "$VLA_WORKFLOW_ROOT"

CONFIG="$VLA_WORKFLOW_ROOT/src/vla_data_process/configs/export_three_camera.json"
DRY_RUN=0

usage() {
  cat <<'HELP'
用法：
  bash sh/01_export_training_dataset.sh [--config JSON] [--dry-run]

参数：
  --config JSON  导出配置，配置中选择输入数据目录、输出目录、phase 和指令。
                默认使用 src/vla_data_process/configs/export_three_camera.json
  --dry-run      只检查输入并列出将导出的数据，不写训练集。
  -h, --help     显示帮助。

示例：
  bash sh/01_export_training_dataset.sh --config src/vla_data_process/configs/export_pickup_one_box.json --dry-run
  bash sh/01_export_training_dataset.sh --config src/vla_data_process/configs/export_pickup_one_box.json
HELP
}

while (($#)); do
  case "$1" in
    --config) (($# >= 2)) || vla_usage_error '--config 需要 JSON 路径'; CONFIG="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) vla_usage_error "未知参数：$1（使用 --help 查看用法）" ;;
  esac
done

CONFIG="$(vla_resolve_path "$CONFIG")" || vla_die "无法解析导出配置：$CONFIG"
[[ -f "$CONFIG" ]] || vla_die "找不到导出配置：$CONFIG"
command -v python >/dev/null 2>&1 || vla_die '找不到 python。请先激活项目 Conda 环境。'

STAMP="$(date +%Y%m%d_%H%M%S)_$$"
LOG_DIR="$VLA_WORKFLOW_ROOT/logs/training_workflow"
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/export_$STAMP.log"

printf '步骤 1/4：导出 LeRobot 训练集\n配置：%s\n日志：%s\n' "$CONFIG" "$LOG"
ARGS=(--config "$CONFIG")
(( DRY_RUN == 0 )) || ARGS+=(--dry-run)
python -u "$VLA_WORKFLOW_ROOT/src/vla_data_process/7_export_three_camera_dataset.py" \
  "${ARGS[@]}" 2>&1 | tee "$LOG"
