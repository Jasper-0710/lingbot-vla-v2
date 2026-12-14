#!/usr/bin/env bash
# Step 2: Generate RGB camera previews for manual inspection.
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/vla_training_common.sh"
cd "$VLA_WORKFLOW_ROOT"

DATASET=""
SPLIT=train
EPISODES=0
OUTPUT_DIR=""

usage() {
  cat <<'HELP'
用法：
  bash sh/02_preview_training_dataset.sh --dataset DATASET [选项]

参数：
  --dataset PATH    第 1 步导出的数据集目录（必须包含 train/）。
  --split SPLIT     train 或 val，默认 train。
  --episodes LIST  逗号分隔的 episode 索引，默认 0，例如 0,12,30。
  --output-dir DIR  MP4 输出目录；默认 outputs/camera_previews/<数据集名>/<时间戳>。
  -h, --help        显示帮助。

每个 episode 输出 cam_high、左右腕部相机视频，以及三路横向拼接的 three_cameras.mp4。
HELP
}

while (($#)); do
  case "$1" in
    --dataset) (($# >= 2)) || vla_usage_error '--dataset 需要路径'; DATASET="$2"; shift 2 ;;
    --split) (($# >= 2)) || vla_usage_error '--split 需要 train 或 val'; SPLIT="$2"; shift 2 ;;
    --episodes) (($# >= 2)) || vla_usage_error '--episodes 需要索引列表'; EPISODES="$2"; shift 2 ;;
    --output-dir) (($# >= 2)) || vla_usage_error '--output-dir 需要目录'; OUTPUT_DIR="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) vla_usage_error "未知参数：$1（使用 --help 查看用法）" ;;
  esac
done

[[ -n "$DATASET" ]] || vla_usage_error '请用 --dataset 指定第 1 步导出的数据集目录。'
[[ "$SPLIT" == train || "$SPLIT" == val ]] || vla_usage_error '--split 只能是 train 或 val。'

vla_prepare_dataset "$DATASET"
SPLIT_ROOT="$VLA_DATASET_ROOT/$SPLIT"
[[ -f "$SPLIT_ROOT/meta/info.json" && -f "$SPLIT_ROOT/meta/source_manifest.json" ]] \
  || vla_die "找不到 $SPLIT split 元数据：$SPLIT_ROOT/meta"

IFS=',' read -r -a EPISODE_ARRAY <<< "$EPISODES"
((${#EPISODE_ARRAY[@]} > 0)) || vla_usage_error '--episodes 列表为空。'
for episode in "${EPISODE_ARRAY[@]}"; do
  [[ "$episode" =~ ^[0-9]+$ ]] || vla_usage_error "episode 索引必须是非负整数：$episode"
done

STAMP="$(date +%Y%m%d_%H%M%S)_$$"
if [[ -z "$OUTPUT_DIR" ]]; then
  OUTPUT_DIR="$VLA_WORKFLOW_ROOT/outputs/camera_previews/$(basename -- "$VLA_DATASET_ROOT")/$STAMP"
else
  OUTPUT_DIR="$(vla_resolve_path "$OUTPUT_DIR")" || vla_die "无法解析输出目录：$OUTPUT_DIR"
fi
python - "$VLA_DATASET_ROOT" "$OUTPUT_DIR" <<'PY'
from pathlib import Path
import sys
root, output = map(lambda value: Path(value).resolve(), sys.argv[1:])
if output == root or root in output.parents:
    raise SystemExit(f'预览视频不能保存在训练数据集目录内部：{output}')
PY
mkdir -p "$OUTPUT_DIR"
LOG="$OUTPUT_DIR/preview.log"
PREVIEW_SCRIPT="$VLA_WORKFLOW_ROOT/src/vla_data_process/8_preview_training_cameras.py"
command -v ffmpeg >/dev/null 2>&1 || vla_die '找不到 ffmpeg，无法生成 MP4。'

printf '步骤 2/4：生成训练视频供抽查\n数据集：%s\nSplit：%s\nEpisodes：%s\n输出：%s\n日志：%s\n' \
  "$VLA_DATASET_ROOT" "$SPLIT" "$EPISODES" "$OUTPUT_DIR" "$LOG"
for episode in "${EPISODE_ARRAY[@]}"; do
  printf -v LABEL '%06d' "$((10#$episode))"
  python -u "$PREVIEW_SCRIPT" \
    --dataset "$VLA_DATASET_ROOT" --split "$SPLIT" --episode "$episode" \
    --output "$OUTPUT_DIR/${SPLIT}_${LABEL}" 2>&1 | tee -a "$LOG"
done
printf '抽查视频已生成：%s\n' "$OUTPUT_DIR"
