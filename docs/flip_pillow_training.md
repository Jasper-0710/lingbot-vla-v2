# LingBot-VLA v2 翻枕头训练流程

本文记录当前服务器上 `flip_the_pillow` 任务从数据准备、归一化、预检到正式启动训练的完整流程。 通用流程见 [LingBot-VLA v2 自定义数据微调指南](lingbot_vla_finetuning_guide.md)；本文保留翻枕头任务的具体数据路径和参数。命令默认在服务器的项目目录执行：

```text
项目：/data1/wp_ws/lingbot-vla-v2
Conda：/data1/wp_ws/miniforge3
环境：lingbotvla
训练 GPU：2、3、4、5
```

> 本文对应当前仓库的 `configs/vla/real_robot/flip_pillow_aloha.yaml`。如果修改了数据路径、GPU 数量、batch size 或模型目录，应同步修改命令中的覆盖参数。

## 1. 整体流程

```text
原始 LeRobot v2.1 数据
        │
        ├─ 1. v2.1 转换为 v3.0
        │
        ├─ 2. 任务标签统一为 flip_the_pillow
        │
        ├─ 3. 按整条轨迹划分 train / val
        │
        ├─ 4. 只用 train 计算 mean/std 归一化统计
        │
        ├─ 5. 检查数据、权重、教师模型和统计文件
        │
        ├─ 6. 可选：2 个 step 冒烟测试
        │
        └─ 7. 4 卡 BF16 全量微调，并写入 SwanLab
```

当前已经准备好的数据状态：

| 阶段 | 路径 | 状态 |
|---|---|---|
| 原始数据 | `data/flip_150` | LeRobot v2.1，151 条轨迹，84,676 帧；包含 `pick_cup` 101 条、`flip_the_pillow` 50 条 |
| v3.0 数据 | `data/flip_150_v30` | LeRobot v3.0，151 条轨迹，84,676 帧 |
| 标签统一后 | `data/flip_150_v30_pillow` | 151 条轨迹全部标记为 `flip_the_pillow` |
| 训练子集 | `data/flip_pillow_split_v1/train` | 136 条轨迹，76,974 帧 |
| 验证子集 | `data/flip_pillow_split_v1/val` | 15 条轨迹 |
| 训练归一化统计 | `assets/norm_stats/flip_pillow_aloha_train_v1.json` | 由 76,974 帧训练数据计算 |

训练时**不直接修改原始 Parquet 或视频文件**。数据加载器读取当前帧和未来帧，并将每路 RGB 图像 resize 到 `256×256`；深度对齐分支使用 `224×224`。当前配置使用三路相机：

```text
camera_top
camera_wrist_left
camera_wrist_right
```

## 2. 服务器环境和离线变量

### 2.1 激活环境

```bash
source /data1/wp_ws/miniforge3/etc/profile.d/conda.sh
conda activate lingbotvla
cd /data1/wp_ws/lingbot-vla-v2
```

确认 Python、PyTorch、CUDA 和 GPU：

```bash
python - <<'PY'
import platform
import sys
import torch

print("Python:", sys.version.split()[0])
print("Machine:", platform.machine())
print("PyTorch:", torch.__version__)
print("Torch CUDA:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU 0:", torch.cuda.get_device_name(0))
PY

nvidia-smi --query-gpu=index,name,memory.used,memory.free,utilization.gpu --format=csv
```

当前环境已经验证过：PyTorch `2.8.0+cu128`、CUDA `12.8`，FlashAttention 的 BF16 前向和反向测试通过。

### 2.2 设置离线和缓存环境变量

模型、Qwen3-VL processor、MoGe、LingBot-Depth 和 DINO 教师都使用本地文件，因此训练时可以保持 Hugging Face 离线：

```bash
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
export DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export HF_DATASETS_CACHE=/data1/wp_ws/lingbot_cache/datasets

mkdir -p "$HF_DATASETS_CACHE"
```

如果使用 SwanLab 云端同步，不需要关闭上述 Hugging Face 离线设置；SwanLab 连接云端是单独的功能。

### 2.3 定义后续命令使用的变量

```bash
cfg="$PWD/configs/vla/real_robot/flip_pillow_aloha.yaml"
raw_data="$PWD/data/flip_150"
v30_data="$PWD/data/flip_150_v30"
pillow_data="$PWD/data/flip_150_v30_pillow"
split_root="$PWD/data/flip_pillow_split_v1"
train_data="$split_root/train"
val_data="$split_root/val"
train_norm="$PWD/assets/norm_stats/flip_pillow_aloha_train_v1.json"
```

## 3. 检查模型和辅助权重

正式训练需要以下本地资源：

| 用途 | 路径 |
|---|---|
| LingBot-VLA v2 6B 初始化权重 | `weights/lingbot-vla-v2-6b/` |
| Qwen3-VL-4B-Instruct 配置、tokenizer、processor | `weights/Qwen3-VL-4B-Instruct/` |
| MoGe-2 深度教师 | `weights/moge-2-vitb-normal/model.pt` |
| LingBot-Depth | `weights/lingbot-vla-v2-6b/depth/model.pt` |
| DINO 视频教师 | `weights/lingbot-vla-v2-6b/dino_video/teacher_step_10000.pth` |
| DINO 视频教师配置 | `weights/lingbot-vla-v2-6b/dino_video/config.yaml` |
| 机器人动作/相机映射 | `configs/robot_configs/flip_pillow_aloha.yaml` |

快速检查：

```bash
weights="$PWD/weights/lingbot-vla-v2-6b"
qwen="$PWD/weights/Qwen3-VL-4B-Instruct"

find "$weights" -maxdepth 1 -type f -name 'model-*.safetensors' -printf '%f\n' | sort

test -s "$weights/model.safetensors.index.json"
test -s "$qwen/config.json"
test -s "$PWD/weights/moge-2-vitb-normal/model.pt"
test -s "$weights/depth/model.pt"
test -s "$weights/dino_video/teacher_step_10000.pth"
test -s "$weights/dino_video/config.yaml"
test -s "$PWD/configs/robot_configs/flip_pillow_aloha.yaml"

echo "模型和辅助文件检查完成"
```

`model.safetensors.index.json` 应引用 6 个 6B 分片。Qwen3-VL 目录只需要包含本地配置、tokenizer 和 processor 资源；本训练入口使用 `weights/lingbot-vla-v2-6b` 作为 VLA 初始化权重。

## 4. 数据准备

如果服务器上已经存在 `data/flip_150_v30_pillow`，可以直接跳到第 4.3 节。下面记录从原始数据重新生成的完整命令。

### 4.1 LeRobot v2.1 转换为 v3.0

原始 `data/flip_150` 是 LeRobot v2.1。当前 LeRobot `0.4.2` 读取 v2.1 数据时会提示格式不兼容，因此先转换到新目录：

```bash
cd /data1/wp_ws/lingbot-vla-v2

if [ ! -d "$v30_data" ]; then
  HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python -u src/convert_lerobot_v21_to_v30.py \
    --input "$raw_data" \
    --output "$v30_data"
else
  echo "已存在：$v30_data"
fi
```

转换脚本只重新组织 LeRobot 数据文件，不改变动作数值、不重新编码图像，也不修改原始目录。预期结果：

```text
151 episodes
84676 frames
```

### 4.2 统一任务标签

原数据中有 101 条轨迹标签为 `pick_cup`，但本次训练目标是翻枕头。使用仓库中的脚本将这 101 条轨迹的任务标签统一为 `flip_the_pillow`：

```bash
if [ ! -d "$pillow_data" ]; then
  HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python -u src/relabel_lerobot_v30.py \
    --input "$v30_data" \
    --output "$pillow_data" \
    --from-task pick_cup \
    --to-task flip_the_pillow \
    --expect-source-episodes 101
else
  echo "已存在：$pillow_data"
fi
```

预期输出：

```text
151 episodes | 84676 frames | task 0: flip_the_pillow
```

这一步只改变任务标签，不改变图像、状态、动作和轨迹长度。

### 4.3 按轨迹划分 train / val

训练和验证必须按**整条轨迹**划分，不能按帧随机切分，否则同一条轨迹的相邻帧会同时出现在训练集和验证集，造成数据泄漏。

下面用固定随机种子 `42` 留出 15 条验证轨迹，生成 136/15 划分。原始 `pillow_data` 不会被修改：

```bash
if [ ! -d "$split_root" ]; then
  python - "$pillow_data" "$split_root" <<'PY'
import json
import random
import sys
from pathlib import Path

from lerobot.datasets.dataset_tools import split_dataset
from lerobot.datasets.lerobot_dataset import LeRobotDataset

source, output = map(Path, sys.argv[1:])
if output.exists():
    raise SystemExit(f"Output already exists: {output}")

ds = LeRobotDataset(
    repo_id=source.name,
    root=source,
    download_videos=False,
)

ids = list(range(ds.meta.total_episodes))
val_ids = sorted(random.Random(42).sample(ids, 15))
splits = {
    "train": sorted(set(ids) - set(val_ids)),
    "val": val_ids,
}

result = split_dataset(ds, splits, output_dir=output)
(output / "original_episode_ids.json").write_text(
    json.dumps(splits, indent=2) + "\n",
    encoding="utf-8",
)

for name, subset in result.items():
    print(name, subset.meta.total_episodes, "episodes", len(subset), "frames")
PY
else
  echo "已存在：$split_root"
fi
```

检查划分结果：

```bash
python - "$train_data" "$val_data" <<'PY'
import json
import sys
from pathlib import Path

for name, path_text in zip(("train", "val"), sys.argv[1:]):
    root = Path(path_text)
    info = json.loads((root / "meta/info.json").read_text(encoding="utf-8"))
    print(f"{name}: episodes={info['total_episodes']}, frames={info['total_frames']}, tasks={info['total_tasks']}")
PY
```

当前应得到：

```text
train: episodes=136, frames=76974, tasks=1
val:   episodes=15,  frames=7702,  tasks=1
```

## 5. 计算训练归一化统计

归一化文件保存的是训练数据中 `observation.state` 和 `action` 的 mean/std。训练读取数据时使用这些统计将状态和动作归一化；推理时必须使用同一份训练集统计恢复动作尺度。

注意：

- 只使用 `train` 计算统计，不使用 `val`，避免验证集信息泄漏；
- 归一化不会修改原始 Parquet、视频或动作数据；
- 当前机器人配置中包含 12 个机械臂关节和 2 个夹爪维度；
- `subtract_state: false`，本次训练使用录制的绝对动作命令，不转换成相对动作；
- `base_action` 不在策略动作映射中。

定义统计计算函数：

```bash
flip_norm() {
  local data_path="$1"
  local output_path="$2"

  CUDA_VISIBLE_DEVICES="" torchrun --standalone --nproc-per-node=1 \
    scripts/compute_norm_stats.py \
    configs/vla/norm_compute/post_data.yaml \
    --data.data_name flip_pillow_aloha \
    --data.train_path "$data_path" \
    --data.num_workers 4 \
    --train.chunk_size 50 \
    --data.data_ratio_for_norm_compute 1.0 \
    --data.norm_path "$output_path"
}
```

为正式训练集计算统计：

```bash
mkdir -p "$(dirname "$train_norm")"
flip_norm "$train_data" "$train_norm"
```

检查计数：

```bash
python - "$train_norm" <<'PY'
import json
import sys

path = sys.argv[1]
stats = json.load(open(path, encoding="utf-8"))
print("norm file:", path)
print("count:", stats.get("count"))
print("expected:", 76974)
if stats.get("count") != 76974:
    raise SystemExit("归一化统计不是当前 136 条训练轨迹的完整统计，请重新计算")
PY
```

## 6. 数据和权重预检

预检脚本不会加载 6B VLA 模型进行训练，只检查：

- train 数据是 LeRobot v3.0；
- 任务标签为 `flip_the_pillow`；
- 归一化统计的帧数与 train 数据一致；
- 6 个 6B safetensors 分片和索引存在；
- Qwen3-VL 本地配置可读取；
- MoGe、LingBot-Depth、DINO 视频教师存在；
- 三路相机、50 步 action chunk 和 14 个有效动作维度能读取。

执行：

```bash
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
CUDA_VISIBLE_DEVICES="" LOCAL_RANK=0 RANK=0 WORLD_SIZE=4 \
python -u src/check_flip_pillow_training.py "$cfg" \
  --data.train_path "$train_data" \
  --data.norm_stats_file "$train_norm" \
  --train.global_batch_size 16
```

预检成功时应看到类似：

```text
OK: six checkpoint files, depth/video assets and matching mean/std statistics present
OK: ... | 136 episodes | 76974 frames | 50 Hz
OK: flip_the_pillow, 3 current/future cameras, actions (50, 55), 14 active joints
```

如果出现 `count=846`，说明使用了之前按比例抽样得到的旧统计文件，需要用第 5 节的命令重新计算完整 train 统计。

## 7. 当前训练配置

配置文件：

```text
configs/vla/real_robot/flip_pillow_aloha.yaml
```

### 7.1 模型和数据输入

```yaml
model:
  model_path: weights/lingbot-vla-v2-6b
  tokenizer_path: weights/Qwen3-VL-4B-Instruct
  post_training: true
  config_key: LingbotVLAV2Config

data:
  train_path: data/flip_pillow_split_v1/train
  cameras: [camera_top, camera_wrist_left, camera_wrist_right]
  use_future_image: true
```

模型输入包括：

1. 三路当前 RGB 图像；
2. 三路未来 RGB 图像；
3. `observation.state`；
4. 文本任务 `flip_the_pillow`；
5. 由当前帧预测 50 步动作 chunk。

`data.img_size` 当前没有显式写在 YAML 中，代码默认使用 `256`，因此训练读取的 RGB 图像为 `256×256`。视频教师的输入也是 `256×256`；深度教师单独使用 `224×224`。

### 7.2 动作映射

`configs/robot_configs/flip_pillow_aloha.yaml` 将原始 14 维有效动作映射到预训练模型的 55 维布局：

```text
左臂 6 维 + 左夹爪 1 维
右臂 6 维 + 右夹爪 1 维
= 14 个有效动作维度
```

当前配置：

```yaml
subtract_state: false
```

因此训练目标是原始记录的绝对动作，而不是：

```text
action - observation.state
```

### 7.3 优化和并行参数

| 参数 | 当前值 |
|---|---:|
| GPU | 2、3、4、5，共 4 张 |
| 每卡 micro batch | 2 |
| gradient accumulation | 2 |
| global batch | `4 × 2 × 2 = 16` |
| 最大优化器步数 | 10,000 |
| optimizer | Muon |
| learning rate | `2e-5` |
| lr scheduler | constant |
| mixed precision | BF16 |
| FSDP | FSDP2 + full shard |
| vision encoder | 不冻结，参与全量微调 |
| LoRA | 未启用，本次不是 LoRA |
| action chunk | 50 |
| save_hf_weights | true |

`enable_mixed_precision: true`、`enable_fp32: false` 表示计算使用 BF16 混合精度；优化器/归约仍可能保留 FP32 状态。训练结束导出的 Hugging Face 权重按当前配置保存为 BF16。

## 8. 可选：先做 2 step 冒烟测试

正式训练前建议先跑 2 个优化器 step，确认数据、模型、FlashAttention、深度教师和视频教师都能进入 forward/backward。冒烟测试不应用于正式续训：

```bash
viz=/data1/wp_ws/venvs/lingbot-swanlab
smoke="$PWD/outputs/flip_pillow_smoke_$(date +%Y%m%d_%H%M%S)"

(
  set -euo pipefail
  mkdir -p "$smoke"
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2,3,4,5 \
    torchrun --standalone --nproc-per-node=4 \
    tasks/vla/train_lingbotvla.py "$cfg" \
    --data.train_path "$train_data" \
    --data.norm_stats_file "$train_norm" \
    --train.output_dir "$smoke" \
    --train.global_batch_size 16 \
    --train.max_steps 2 \
    --train.save_hf_weights false \
    --train.use_swanlab true \
    --train.swanlab_python "$viz/bin/python" \
    2>&1 | tee "$smoke/train.log"
)
```

成功标志：

```text
Step 1 / Step 2 正常出现
Loss、VLA_Loss、GradNorm 为有限值
Reached max_steps=2
Distributed checkpoint saved
进程正常退出
```

## 9. SwanLab 设置

项目对 SwanLab 使用独立虚拟环境，避免和训练环境中固定版本的 `rich` 冲突。只需安装一次：

```bash
viz=/data1/wp_ws/venvs/lingbot-swanlab

[ -x "$viz/bin/python" ] || python -m venv "$viz"
"$viz/bin/python" -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple 'swanlab[dashboard]==0.10.7'
```

默认是本地模式，不需要登录，不上传云端。正式训练命令中加入：

```bash
--train.use_swanlab true \
--train.swanlab_python "$viz/bin/python"
```

### 9.1 本地看板

训练产生日志后，在服务器另一个终端执行：

```bash
viz=/data1/wp_ws/venvs/lingbot-swanlab
run=/data1/wp_ws/lingbot-vla-v2/outputs/替换为本次运行目录

"$viz/bin/swanlab" watch "$run/swanlab" \
  --host 127.0.0.1 \
  --port 5092
```

在本地电脑建立 SSH 隧道：

```bash
ssh -N -o ExitOnForwardFailure=yes \
  -L 127.0.0.1:5092:127.0.0.1:5092 \
  omnisky@服务器IP
```

然后在本地浏览器打开：

```text
http://127.0.0.1:5092
```

重点查看：

```text
training/loss       总损失
training/vla_loss  动作预测损失
training/grad_norm  梯度范数
training/lr        学习率
```

### 9.2 云端实时同步

云端同步在启动训练之前设置。多人共用 Ubuntu 账号时，在执行第 10.2 节命令的同一终端隐藏输入自己的 Key。若使用 `sh/04_train_full.sh` 启动脚本 7 导出的数据集，可直接传 `--swanlab-python "$viz/bin/python" --swanlab-mode cloud --prompt-key`。详见[云端预检说明](swanlab_cloud.md)。

```bash
unset SWANLAB_WORKSPACE
read -rsp 'SwanLab API Key: ' SWANLAB_API_KEY
printf '\n'
export SWANLAB_API_KEY SWANLAB_MODE=cloud
```

如果不想上传云端，明确使用本地模式：

```bash
export SWANLAB_MODE=local
unset SWANLAB_WORKSPACE
```

训练已经启动后再登录，不会把正在运行的本地进程切换成云端模式。

## 10. 正式启动训练

### 10.1 建议使用 tmux

SSH 断开时，直接前台运行的训练可能收到终端信号。建议使用 tmux：

```bash
tmux new -s lingbot-pillow
```

进入 tmux 后，重新执行第 2.1、2.2、2.3 节中的环境变量和路径定义，再执行下面的正式启动命令。

### 10.2 正式启动命令

```bash
run="$PWD/outputs/flip_pillow_sft_$(date +%Y%m%d_%H%M%S)"
viz=/data1/wp_ws/venvs/lingbot-swanlab

(
  set -euo pipefail
  mkdir -p "$run"
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2,3,4,5 \
    torchrun --standalone --nproc-per-node=4 \
    tasks/vla/train_lingbotvla.py "$cfg" \
    --data.train_path "$train_data" \
    --data.norm_stats_file "$train_norm" \
    --train.output_dir "$run" \
    --train.global_batch_size 16 \
    --train.use_swanlab true \
    --train.swanlab_python "$viz/bin/python" \
    2>&1 | tee "$run/train.log"
)
```

训练启动后另开终端查看：

```bash
run=/data1/wp_ws/lingbot-vla-v2/outputs/替换为本次运行目录

tail -f "$run/train.log"
nvidia-smi
```

训练参数会写入：

```text
$run/lingbotvla_cli.yaml
```

优先以这个文件确认本次实际生效的参数，而不是只看原始 YAML。重点检查：

```text
train.global_batch_size
train.micro_batch_size
train.gradient_accumulation_steps
train.max_steps
train.enable_mixed_precision
train.enable_fp32
data.train_path
data.norm_stats_file
```

## 11. 保存、导出和续训

当前配置为：

```yaml
save_steps: 0
save_epochs: 0
save_hf_weights: true
```

因此默认在达到 `max_steps=10000` 时保存最终检查点：

```text
outputs/flip_pillow_sft_时间戳/
├── checkpoints/
│   └── global_step_10000/
│       ├── model/          # DCP 分布式模型状态
│       ├── optimizer/      # 优化器状态
│       ├── extra_state/    # global_step、scheduler、dataloader、RNG 等
│       └── hf_ckpt/        # Hugging Face safetensors 导出
├── runs/                   # TensorBoard 日志
├── swanlab/                # SwanLab 本地日志
├── images/                 # 对齐可视化图片（如果生成）
├── lingbotvla_cli.yaml     # 本次实际参数
└── train.log               # 训练日志
```

- **推理/评估**使用：`global_step_10000/hf_ckpt`；
- **断点续训**使用整个：`global_step_10000`；
- 不要只复制 `model/` 来续训，因为 optimizer 和 extra_state 也需要。

如果希望每 2,500 step 保存一次，在正式启动命令增加：

```bash
--train.save_steps 2500
```

每个保存点可能同时导出 HF 权重，会占用较多磁盘空间。继续训练时应复用同一个 `run` 目录，并显式打开：

```bash
--train.enable_resume true
```

## 12. 验证集开环评估

训练结束后，使用训练集统计文件恢复动作尺度，在留出的验证轨迹上做开环评估：

```bash
run=/data1/wp_ws/lingbot-vla-v2/outputs/替换为本次运行目录
ckpt="$run/checkpoints/global_step_10000/hf_ckpt"

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 \
QWEN3VL_PATH="$PWD/weights/Qwen3-VL-4B-Instruct" \
python scripts/open_loop_eval.py \
  --model_path "$ckpt" \
  --robo_name flip_pillow_aloha \
  --norm_path "$train_norm" \
  --data_path "$val_data" \
  --traj_ids 0 1 2 \
  --use_length 50 \
  --use_bf16 \
  --save_plot_path "$run/open_loop"
```

验证时必须使用训练集的 `train_norm`，不要重新用验证集计算归一化统计。开环误差、训练 loss 和实际机器人翻枕头成功率不是同一个指标，应结合动作曲线和实机测试判断。

## 13. 常见问题

### 13.1 v2.1 数据无法读取

看到 `BackwardCompatibilityError` 时，不要直接修改 `meta/info.json`，重新执行第 4.1 节的 v2.1 → v3.0 转换。

### 13.2 归一化统计 count 不对

正式 train 数据是 76,974 帧，因此：

```text
assets/norm_stats/flip_pillow_aloha_train_v1.json
```

的 `count` 必须为 `76974`。如果是 `846`，通常是旧的 1% 抽样统计，重新执行第 5 节。

### 13.3 global batch 不匹配

4 卡时：

```text
global_batch = GPU 数 × micro_batch × gradient_accumulation
            = 4 × 2 × 2
            = 16
```

如果改成 1 张卡、2 张卡或 8 张卡，必须同步调整 `CUDA_VISIBLE_DEVICES`、`--nproc-per-node` 和 batch 参数。

显存不足时可以保持 global batch 16，改为：

```bash
--train.micro_batch_size 1 \
--train.gradient_accumulation_steps 4
```

### 13.4 SwanLab 看不到曲线

确认：

1. 训练启动命令包含 `--train.use_swanlab true`；
2. `--train.swanlab_python` 指向 `/data1/wp_ws/venvs/lingbot-swanlab/bin/python`；
3. 本地模式下执行了 `swanlab watch "$run/swanlab"`；
4. 云端模式必须在训练启动前设置 `SWANLAB_MODE=cloud`；
5. 运行目录里的 `swanlab/` 正在生成日志。

### 13.5 训练中断或 SSH 断开

优先使用 tmux：

```bash
tmux attach -t lingbot-pillow
```

如果训练已经保存了 DCP 检查点，使用原运行目录并增加：

```bash
--train.enable_resume true
```

不要把推理用的 `hf_ckpt` 当作断点续训目录。
