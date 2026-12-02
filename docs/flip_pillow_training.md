# 翻枕头：LingBot-VLA v2 6B 微调

服务器的 `data/flip_150_v30_pillow` 已是 LeRobot v3.0，包含 151 条轨迹、84,676 帧，任务为 `flip_the_pillow`。模型读三路相机和 `observation.state`，学习 `action` 里的示范命令；不会重写 Parquet。两臂 12 维加夹爪 2 维在预训练模型的 55 维布局中占 14 个有效槽，不用 `base_action`。

## 1. 服务器准备和离线预检

先把本地的 `configs/vla/real_robot/flip_pillow_aloha.yaml`、`src/check_flip_pillow_training.py` 和 `lingbotvla/data/vla_data/base_dataset.py` 同步到服务器相同路径。要用 SwanLab，还需同步 `tasks/vla/train_lingbotvla.py`、`lingbotvla/utils/vla_arguments.py` 和 `lingbotvla/utils/swanlab_logger.py`。不需要传数据或权重；确认服务器也已有 `configs/robot_configs/flip_pillow_aloha.yaml`。以下准备和训练命令在同一服务器 Shell 中顺序执行：

```bash
source /data1/wp_ws/miniforge3/etc/profile.d/conda.sh
conda activate lingbotvla
cd /data1/wp_ws/lingbot-vla-v2

export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1 DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export HF_DATASETS_CACHE=/data1/wp_ws/lingbot_cache/datasets

cfg=configs/vla/real_robot/flip_pillow_aloha.yaml
data_root="$PWD/data/flip_150_v30_pillow"
norm_full="$PWD/assets/norm_stats/flip_pillow_aloha.json"
ls -l "$cfg" src/check_flip_pillow_training.py configs/robot_configs/flip_pillow_aloha.yaml

flip_norm() {
  CUDA_VISIBLE_DEVICES="" torchrun --standalone --nproc-per-node=1 \
    scripts/compute_norm_stats.py configs/vla/norm_compute/post_data.yaml \
    --data.data_name flip_pillow_aloha --data.train_path "$1" \
    --data.num_workers 4 --train.chunk_size 50 \
    --data.data_ratio_for_norm_compute 1.0 --data.norm_path "$2"
}

mkdir -p "$(dirname "$norm_full")" "$HF_DATASETS_CACHE"
if [ -s "$norm_full" ] || flip_norm "$data_root" "$norm_full"; then
  CUDA_VISIBLE_DEVICES="" python -u src/check_flip_pillow_training.py "$cfg"
fi
```

如果已有统计文件却被预检拒绝（例如 `count=846` 是 1% 抽样），用 `flip_norm "$data_root" "$norm_full"` 重算后再预检。完整数据的统计计数应为 `84676`，预检应打印 `3 current/future cameras, actions (50, 55), 14 active joints`。首次实读图像可能创建较大的本地 Arrow 缓存；命令不下载模型，也不会占用训练 GPU。

配置需要以下本地资源。如果已有文件存放在其他位置，可改 `$cfg` 中相应路径，勿把缺失的文件用空占位符补上。

| 用途 | 配置的本地位置 |
|---|---|
| 6B 初始化权重及索引 | `weights/lingbot-vla-v2-6b/`（直接指向六个分片所在目录） |
| Qwen3-VL 配置、processor、tokenizer | `weights/Qwen3-VL-4B-Instruct/`（本入口不需要另外下载 Qwen 模型分片） |
| MoGe-2 深度教师 | `weights/moge-2-vitb-normal/model.pt` |
| LingBot-Depth | `weights/lingbot-vla-v2-6b/depth/model.pt` |
| DINO 视频教师 | `weights/lingbot-vla-v2-6b/dino_video/teacher_step_10000.pth` 及同目录的 `config.yaml` |

Qwen 目录名保留 `Qwen3-VL`，不要设置 `model.vlm_repo_id`，也不要改用 `init_device: meta`。真实机器人预训练检查点带有对齐头，不能通过删掉 `align_params` 来绕过缺失文件。预检只确认输入和样本；权重是否可严格加载、算子是否能运行，要由下一步验证。

## 2. 跑 2 个优化器步

SwanLab 使用本地看板，不登录、不上传。看板依赖与训练环境固定的 `rich` 版本不兼容，因此用独立 venv 安装（只执行一次），**不要在 `lingbotvla` 里直接 `pip install swanlab`**。训练 Shell 仍保持 `conda activate lingbotvla`，不激活看板 venv。

```bash
viz=/data1/wp_ws/venvs/lingbot-swanlab
python -m venv "$viz" && \
  "$viz/bin/python" -m pip install 'swanlab[dashboard]==0.7.20'
```

如果默认 PyPI 源慢，可以在这条 `pip install` 命令中加 `-i https://pypi.tuna.tsinghua.edu.cn/simple`。启用 SwanLab 后，只有 rank 0 会把每个优化器步的标量写到 `<output_dir>/swanlab/`；原 TensorBoard 日志保留。不复制视频、轨迹、权重，也不改变归一化或训练配置。仅想跑训练时，省略两个 SwanLab 参数即可。

```bash
nvidia-smi --query-gpu=index,memory.used,memory.free,utilization.gpu --format=csv
df -h "$PWD" "$HF_DATASETS_CACHE"
```

下例假设卡 **1、2、3、4** 此刻都空闲。按实际情况调整 `CUDA_VISIBLE_DEVICES` 和 `--nproc-per-node`，二者卡数必须一致。即使关闭 HF 导出和定期保存，达到 `max_steps` 后仍会写一次包含优化器的 DCP；请给检查点和数据缓存留出足够的磁盘空间。

```bash
out="$PWD/outputs/flip_pillow_smoke_$(date +%Y%m%d_%H%M%S)"
printf '本次输出目录：%s\n' "$out"
(
  set -e -o pipefail
  mkdir -p "$out"
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2,3,4 \
    torchrun --standalone --nproc-per-node=4 tasks/vla/train_lingbotvla.py "$cfg" \
    --train.output_dir "$out" \
    --train.use_swanlab true --train.swanlab_python "$viz/bin/python" \
    2>&1 | tee "$out/train.log"
)
```

成功标志：跑出 `Step 1`、`Step 2`，`Loss`、`VLA_Loss`、`GradNorm` 都为有限值，最后出现 `Reached max_steps=2`、`Distributed checkpoint saved`，并正常退出。这里用全量数据只验通管线，**不要用这个冒烟检查点续跑正式实验**。

## 3. 打开 SwanLab 看板

训练生成 `swanlab` 日志后，在服务器另一个终端执行。把 `out` 换成上一步打印的完整输出目录；看正式微调时则用正式运行的 `run` 目录。训练结束后也能用同一条命令查看。

```bash
viz=/data1/wp_ws/venvs/lingbot-swanlab
out=/data1/wp_ws/lingbot-vla-v2/outputs/替换为本次运行目录
"$viz/bin/swanlab" watch "$out/swanlab" --host 127.0.0.1 --port 5092
```

在**本地电脑**的终端建 SSH 隧道（把 `SERVER` 换成你平时连接服务器的主机名或 IP），并保持这个终端打开：

```bash
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:5092:127.0.0.1:5092 omnisky@SERVER
```

浏览器打开 `http://127.0.0.1:5092`。先看 `training/vla_loss`（动作损失）、`training/loss`（总损失）、`training/grad_norm`（梯度范数）和 `training/lr`（学习率）。如果本机的 5092 已占用，只需把 `-L` 中的第一个 5092 和浏览器端口改成空闲端口。关闭看板不会停止训练。

## 4. 划分留出轨迹，再正式微调

按整条轨迹划分，不按帧随机切。以下是可复现的 136/15 离线划分；若数据有采集 session 或不同摆放工况，优先按组留出，而不是把同一组的相似演示分散到两边。该操作会在 `data/flip_pillow_split_v1` 写出两份新的 LeRobot 子集，原始目录不改动；预留数据副本和缓存空间。

```bash
split_root="$PWD/data/flip_pillow_split_v1"
python - "$data_root" "$split_root" <<'PY'
import json
import random
import sys
from pathlib import Path

from lerobot.datasets.dataset_tools import split_dataset
from lerobot.datasets.lerobot_dataset import LeRobotDataset

source, output = map(Path, sys.argv[1:])
if output.exists():
    raise SystemExit(f"Output already exists: {output}")
ds = LeRobotDataset(repo_id=source.name, root=source, download_videos=False)
ids = list(range(ds.meta.total_episodes))
val = sorted(random.Random(42).sample(ids, 15))
splits = {"train": sorted(set(ids) - set(val)), "val": val}
result = split_dataset(ds, splits, output_dir=output)
(output / "original_episode_ids.json").write_text(json.dumps(splits, indent=2) + "\n")
for name, subset in result.items():
    print(name, subset.meta.total_episodes, "episodes", len(subset), "frames")
PY

train_data="$split_root/train"
train_norm="$PWD/assets/norm_stats/flip_pillow_aloha_train_v1.json"
flip_norm "$train_data" "$train_norm" && \
CUDA_VISIBLE_DEVICES="" python -u src/check_flip_pillow_training.py "$cfg" \
  --data.train_path "$train_data" --data.norm_stats_file "$train_norm"
```

预检通过后，从官方 6B 权重重新起跑。第一轮可先用 1,000 步、基础学习率 `2e-5`；四张卡、每卡 micro batch 1、累积 2 次的有效 batch 是 8。这个设置是首轮试验起点，不是最优参数；先看留出轨迹再决定是否加步数。

```bash
run="$PWD/outputs/flip_pillow_sft_$(date +%Y%m%d_%H%M%S)"
(
  set -e -o pipefail
  mkdir -p "$run"
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2,3,4 \
    torchrun --standalone --nproc-per-node=4 tasks/vla/train_lingbotvla.py "$cfg" \
    --data.train_path "$train_data" --data.norm_stats_file "$train_norm" \
    --train.output_dir "$run" --train.max_steps 1000 \
    --train.gradient_accumulation_steps 2 --train.save_hf_weights true \
    --train.use_swanlab true --train.swanlab_python "$viz/bin/python" \
    2>&1 | tee "$run/train.log"
)
```

## 5. 在留出轨迹上做开环验证

```bash
ckpt="$run/checkpoints/global_step_1000/hf_ckpt"
test -d "$ckpt" && \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
QWEN3VL_PATH="$PWD/weights/Qwen3-VL-4B-Instruct" \
  python scripts/open_loop_eval.py --model_path "$ckpt" \
    --robo_name flip_pillow_aloha --norm_path "$train_norm" \
    --data_path "$split_root/val" --traj_ids 0 1 2 --use_length 50 \
    --use_bf16 --save_plot_path "$run/open_loop"
```

如配置修改了 Qwen 路径，这里的 `QWEN3VL_PATH` 也一起改。评估只读验证集，但仍用**训练集**的归一化统计来恢复动作尺度。先看双臂和夹爪的动作曲线、MAE/MSE 与抓取、翻转、放下时序，再增加验证轨迹；训练 loss 和开环误差都不等同于实机翻枕头成功率。
