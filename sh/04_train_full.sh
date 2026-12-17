#!/usr/bin/env bash
# Step 4: Start the full multi-GPU training run.
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/vla_training_common.sh"
cd "$VLA_WORKFLOW_ROOT"

DATASET=""
TRAIN_CONFIG=""
GPU_IDS=""
FSDP_LAYOUT=""
GLOBAL_BATCH_SIZE=""
MAX_STEPS=""
SAVE_STEPS=""
OUTPUT_DIR=""
SWANLAB_PYTHON=""
SWANLAB_REQUESTED_MODE=""
PROMPT_KEY=0
CHECK_ONLY=0
SKIP_CLOUD_PROBE=0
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
  --fsdp-layout RxS    数据并行副本数 x 分片数，例如六卡 3x2。省略时按 YAML 推算。
  --steps N            覆盖 YAML 的 max_steps；默认沿用 YAML（导出模板通常为 10000）。
  --save-steps N       覆盖保存间隔；0 表示只在训练结束时保存。
  --output-dir DIR     训练输出目录；默认 outputs/full_train/<数据集名>/<时间戳>。
  --swanlab-python PATH 启用 SwanLab，并指定安装了 swanlab 的 Python 解释器。
  --swanlab-mode MODE  cloud 上传网站，local 本地记录。省略时沿用 SWANLAB_MODE 或 local。
                       云端预检会先建立一个独立的 vla-preflight 实验并写入 probe/ok。
  --prompt-key         共用账号时用此项在当前终端隐藏输入 Key，仅供本次云端作业使用。
                       不加此项则沿用作业环境中的 SWANLAB_API_KEY 或 SDK 登录状态。
  --check-only         只检查数据、训练参数和所选 logger。跳过 CUDA 检查和训练。
  --skip-swanlab-probe 已验证云端握手时，跳过额外的测试实验，继续检查 SDK 版本。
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
    --fsdp-layout) (($# >= 2)) || vla_usage_error '--fsdp-layout 需要 RxS'; FSDP_LAYOUT="$2"; shift 2 ;;
    --global-batch-size) (($# >= 2)) || vla_usage_error '--global-batch-size 需要正整数'; GLOBAL_BATCH_SIZE="$2"; shift 2 ;;
    --steps) (($# >= 2)) || vla_usage_error '--steps 需要正整数'; MAX_STEPS="$2"; shift 2 ;;
    --save-steps) (($# >= 2)) || vla_usage_error '--save-steps 需要非负整数'; SAVE_STEPS="$2"; shift 2 ;;
    --output-dir) (($# >= 2)) || vla_usage_error '--output-dir 需要路径'; OUTPUT_DIR="$2"; shift 2 ;;
    --swanlab-python) (($# >= 2)) || vla_usage_error '--swanlab-python 需要 Python 路径'; SWANLAB_PYTHON="$2"; shift 2 ;;
    --swanlab-mode) (($# >= 2)) || vla_usage_error '--swanlab-mode 需要 cloud 或 local'; SWANLAB_REQUESTED_MODE="$2"; shift 2 ;;
    --prompt-key) PROMPT_KEY=1; shift ;;
    --check-only) CHECK_ONLY=1; shift ;;
    --skip-swanlab-probe) SKIP_CLOUD_PROBE=1; shift ;;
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
[[ -z "$SWANLAB_REQUESTED_MODE" || -n "$SWANLAB_PYTHON" ]] || vla_usage_error '--swanlab-mode 需与 --swanlab-python 一起使用。'
vla_prepare_dataset "$DATASET"
vla_select_gpus "$GPU_IDS"
vla_prepare_train_config "$TRAIN_CONFIG"
vla_prepare_batch_args "$GLOBAL_BATCH_SIZE" "$FSDP_LAYOUT"

if [[ -n "$SWANLAB_PYTHON" ]]; then
  export SWANLAB_MODE="${SWANLAB_REQUESTED_MODE:-${SWANLAB_MODE:-local}}"
  case "$SWANLAB_MODE" in
    online) SWANLAB_MODE=cloud ;;
    cloud|local|offline|disabled) ;;
    *) vla_die "不支持的 SwanLab 模式：$SWANLAB_MODE" ;;
  esac
  if [[ "$SWANLAB_PYTHON" == */* ]]; then
    # Preserve venv/bin/python, which is often a symlink to the training Python.
    SWANLAB_PYTHON="$(python -c 'import sys; from pathlib import Path; print(Path(sys.argv[1]).expanduser().absolute())' "$SWANLAB_PYTHON")" \
      || vla_die "无法解析 SwanLab Python：$SWANLAB_PYTHON"
  else
    SWANLAB_PYTHON="$(command -v "$SWANLAB_PYTHON")" || vla_die "找不到 SwanLab Python：$SWANLAB_PYTHON"
  fi
  [[ -x "$SWANLAB_PYTHON" ]] || vla_die "SwanLab Python 不存在或不可执行：$SWANLAB_PYTHON"
  # Keep import-time SDK output out of the version string.
  CUDA_VISIBLE_DEVICES='' "$SWANLAB_PYTHON" -I -c 'import swanlab' \
    || vla_die 'SwanLab 环境检查失败，请按 docs/swanlab_cloud.md 检查独立环境。'
  SWANLAB_SDK_VERSION="$("$SWANLAB_PYTHON" -I -c 'from importlib.metadata import version; print(version("swanlab"))')" \
    || vla_die "无法读取 SwanLab SDK 版本：$SWANLAB_PYTHON"
  printf 'SwanLab SDK %s (%s), mode=%s\n' "$SWANLAB_SDK_VERSION" "$SWANLAB_PYTHON" "$SWANLAB_MODE"
  if [[ "$SWANLAB_MODE" == cloud ]]; then
    # packaging is a training dependency, not a requirement of the isolated SDK venv.
    python - "$SWANLAB_SDK_VERSION" <<'PY'
import sys
from packaging.version import Version

if Version(sys.argv[1]) < Version('0.9.0'):
    raise SystemExit('云端项目要求 SDK >= 0.9.0。请在该独立解释器中安装已验证的 0.10.7。')
PY
  fi
fi
if (( PROMPT_KEY )) && [[ -z "$SWANLAB_PYTHON" || "${SWANLAB_MODE:-}" != cloud ]]; then
  vla_usage_error '--prompt-key 需要启用 SwanLab 云端模式。'
fi

STAMP="$(date +%Y%m%d_%H%M%S)_$$"
if [[ -z "$OUTPUT_DIR" ]]; then
  OUTPUT_DIR="$VLA_WORKFLOW_ROOT/outputs/full_train/$VLA_DATA_NAME/$STAMP"
else
  OUTPUT_DIR="$(vla_resolve_path "$OUTPUT_DIR")" || vla_die "无法解析输出目录：$OUTPUT_DIR"
fi
[[ ! -e "$OUTPUT_DIR" ]] || vla_die "训练输出目录已存在，为防止覆盖已停止：$OUTPUT_DIR"
LOG="$OUTPUT_DIR/train.log"

TRAIN_ARGS=(--train.output_dir "$OUTPUT_DIR")
[[ -z "$MAX_STEPS" ]] || TRAIN_ARGS+=(--train.max_steps "$MAX_STEPS")
[[ -z "$SAVE_STEPS" ]] || TRAIN_ARGS+=(--train.save_steps "$SAVE_STEPS")
if [[ -n "$SWANLAB_PYTHON" ]]; then
  TRAIN_ARGS+=(--train.use_swanlab true --train.swanlab_python "$SWANLAB_PYTHON")
else
  TRAIN_ARGS+=(--train.use_swanlab false)
fi
vla_build_train_command "${TRAIN_ARGS[@]}"

vla_print_training_context
printf '步骤 4/4：正式训练启动检查\n'
printf 'max_steps：%s\n' "${MAX_STEPS:-$VLA_CONFIG_MAX_STEPS}"
printf 'save_steps：%s（0 表示结束时保存）\n' "${SAVE_STEPS:-$VLA_CONFIG_SAVE_STEPS}"
printf 'save_hf_weights：%s\nSwanLab：%s\n' "$VLA_CONFIG_SAVE_HF" "${SWANLAB_PYTHON:-关闭}"

if (( ! CHECK_ONLY )); then vla_check_visible_devices; fi
if [[ -n "$SWANLAB_PYTHON" && "$SWANLAB_MODE" == cloud ]]; then
  if (( PROMPT_KEY )); then
    # Avoid using a cached login from someone else on a shared Linux account.
    set +x
    [[ -t 0 ]] || vla_die '--prompt-key 需要终端。非交互作业请从环境传入 SWANLAB_API_KEY 并省略 --prompt-key。'
    IFS= read -rs -p '输入你自己的 SwanLab API Key（不回显）：' SWANLAB_API_KEY || vla_die '未读到 API Key。'
    printf '\n'
    [[ -n "$SWANLAB_API_KEY" ]] || vla_die 'API Key 为空。'
    export SWANLAB_API_KEY
  fi
  if (( ! SKIP_CLOUD_PROBE )); then
    printf '正在 CPU 上创建独立的 vla-preflight 实验并写入 probe/ok…\n'
    CUDA_VISIBLE_DEVICES='' python -m lingbotvla.utils.swanlab_logger --probe-cloud "$SWANLAB_PYTHON" \
      || vla_die 'SwanLab 云端预检失败。请检查上方第一个异常、网络和工作空间权限。'
    printf 'SwanLab 云端预检通过。正式训练的实验链接将写入 train.log。\n'
  else
    printf '已按 --skip-swanlab-probe 跳过云端写入测试。\n'
  fi
fi
if (( CHECK_ONLY )); then
  printf '预检完成，未启动训练。\n'
  exit 0
fi

vla_record_launch "$OUTPUT_DIR"
if [[ -n "$SWANLAB_PYTHON" ]]; then
  printf 'SwanLab mode=%s\n' "$SWANLAB_MODE" >> "$OUTPUT_DIR/launch.txt"
fi
printf '输出目录：%s\n日志：%s\n' "$OUTPUT_DIR" "$LOG"

if (( BACKGROUND )); then
  nohup "${VLA_COMMAND[@]}" > "$LOG" 2>&1 < /dev/null &
  TRAIN_PID=$!
  printf '%s\n' "$TRAIN_PID" > "$OUTPUT_DIR/train.pid"
  printf '已提交后台进程 PID %s。用以下命令确认出现 Step 1/ 和 Loss：\ntail -f %q\n' "$TRAIN_PID" "$LOG"
else
  "${VLA_COMMAND[@]}" 2>&1 | tee "$LOG"
fi
