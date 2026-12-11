#!/usr/bin/env bash
# Start the resumable ALOHA pipeline without tying it to this terminal.
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ENTRY="$ROOT_DIR/src/vla_data_process/run_pipeline.py"
LOG_DIR="$ROOT_DIR/logs"
PID_FILE="$LOG_DIR/data_pipeline.pid"
LATEST_LOG="$LOG_DIR/data_pipeline.latest.log"

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  cat <<'HELP'
用法：bash start_data_pipeline.sh [run_pipeline.py 参数...]

先激活安装了数据处理依赖的 Conda 环境。默认使用当前 PATH 中的 python，
也可以通过 PYTHON=/绝对路径/bin/python 指定解释器。

示例（路径相对于项目根目录）：
  bash start_data_pipeline.sh
  bash start_data_pipeline.sh --episode PICKPLACE_023
  bash start_data_pipeline.sh --input src/vla_data_process/collection_data
  bash start_data_pipeline.sh --config src/vla_data_process/configs/pipeline_config.json

后台运行，断开终端后继续；按原配置续跑，不自动添加 --overwrite。
每次启动写独立日志：logs/data_pipeline_时间戳_随机后缀.log
最新日志：logs/data_pipeline.latest.log
运行 PID：logs/data_pipeline.pid（正常退出后自动清理）

查看日志：tail -f logs/data_pipeline.latest.log
查看进程：ps -fp "$(cat logs/data_pipeline.pid)"
停止任务：kill -TERM "$(cat logs/data_pipeline.pid)"
续跑任务：再次执行相同启动命令

同一项目通过本脚本最多启动一个任务；已有结果由 pipeline 自动检查/复用。
完整处理参数：python src/vla_data_process/run_pipeline.py --help
HELP
  exit 0
fi

cd -- "$ROOT_DIR"
PYTHON_BIN="${PYTHON:-python}"
if ! PYTHON_BIN="$(command -v -- "$PYTHON_BIN")" || [[ ! -x "$PYTHON_BIN" ]]; then
  printf '错误：找不到 Python 解释器。请先激活 Conda 环境或设置 PYTHON。\n' >&2
  exit 1
fi
[[ -f "$ENTRY" ]] || { printf '错误：找不到入口：%s\n' "$ENTRY" >&2; exit 1; }
for tool in nohup flock; do
  command -v "$tool" >/dev/null || { printf '错误：需要命令 %s\n' "$tool" >&2; exit 1; }
done

mkdir -p -- "$LOG_DIR"
# The Python process inherits this descriptor and holds the lock until exit.
# Do not explicitly unlock it in the parent: that would unlock the child too.
exec 9>"$LOG_DIR/.data_pipeline.lock"
if ! flock -n 9; then
  printf '已有本项目的数据处理后台任务运行，未重复启动。\n' >&2
  if [[ -f "$PID_FILE" ]]; then
    printf 'PID：%s\n' "$(cat "$PID_FILE")" >&2
  fi
  printf '查看日志：tail -f %q\n' "$LATEST_LOG" >&2
  exit 1
fi

LOG_FILE="$(mktemp "$LOG_DIR/data_pipeline_$(date +%Y%m%d_%H%M%S)_XXXXXX.log")"
{
  printf '启动时间：%s\n项目根目录：%s\n解释器：%s\n' "$(date -Is)" "$ROOT_DIR" "$PYTHON_BIN"
  printf '处理命令：'
  printf '%q ' "$PYTHON_BIN" -u "$ENTRY" "$@"
  printf '\n\n'
} >"$LOG_FILE"
ln -sfn -- "$(basename -- "$LOG_FILE")" "$LATEST_LOG"

# Bash background jobs may inherit ignored SIGINT. Restore it, and translate
# SIGTERM into KeyboardInterrupt so the pipeline can save its interruption state.
# runpy keeps the PID equal to $! and preserves normal script imports/arguments.
nohup "$PYTHON_BIN" -u -c '
import os
from pathlib import Path
import runpy
import signal
import sys

pid_path = Path(sys.argv[1])
sys.argv = sys.argv[2:]
sys.path[0] = str(Path(sys.argv[0]).parent)
pid = str(os.getpid())
signal.signal(signal.SIGINT, signal.default_int_handler)
signal.signal(signal.SIGTERM, signal.default_int_handler)
try:
    temp = pid_path.with_suffix(".pid.tmp")
    temp.write_text(pid + "\n", encoding="utf-8")
    temp.replace(pid_path)
    runpy.run_path(sys.argv[0], run_name="__main__")
except KeyboardInterrupt:
    raise SystemExit(130)
finally:
    if pid_path.exists() and pid_path.read_text(encoding="utf-8").strip() == pid:
        pid_path.unlink()
' "$PID_FILE" "$ENTRY" "$@" >>"$LOG_FILE" 2>&1 < /dev/null &
PID=$!
exec 9>&-

sleep 1
if ! kill -0 "$PID" 2>/dev/null; then
  RESULT=0
  wait "$PID" || RESULT=$?
  printf '任务已结束，退出码：%s；日志：%s\n' "$RESULT" "$LOG_FILE"
  tail -n 30 -- "$LOG_FILE"
  exit "$RESULT"
fi

printf '后台进程已启动（不代表处理已完成），可关闭终端。\nPID：%s\n日志：%s\n' "$PID" "$LOG_FILE"
printf '查看日志：tail -f %q\n' "$LOG_FILE"
printf '查看进程：ps -fp %s\n停止任务：kill -TERM %s\n' "$PID" "$PID"
printf '停止后重跑相同命令即可续跑；不要添加 --overwrite，除非要强制重建。\n'
