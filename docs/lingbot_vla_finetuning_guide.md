# LingBot-VLA v2 自定义数据微调指南

本文整理从 LeRobot 示范数据，到计算归一化统计、检查输入、启动多卡微调、查看 SwanLab 曲线和保存检查点的通用流程。命令以仓库根目录为工作目录；数据名、路径、GPU 和训练参数都需要按自己的任务替换。若手头只有相机视频、ROS bag 或机器人日志，需先用对应采集系统的转换工具整理成 LeRobot 数据；本指南不假定所有机器人共享同一个原始数据转换器。

> 当前仓库提供的真实机器人示例配置是全量微调流程（没有配置 LoRA）。本指南覆盖单个机器人配置、单个 LeRobot 数据集的常见流程。多数据集、仿真和模型结构变更请再参考 `configs/vla/Training_Config.md` 与 `lingbotvla/data/vla_data/README.md`。
>
> 如果要复现已经整理好的翻枕头任务，可参考 [flip_pillow_training.md](flip_pillow_training.md)，其中包含对应数据路径、标签、切分和实际参数。
> 三路 RGB 抓取数据使用脚本 7 导出时，按[首帧红框六卡训练流程](pickup_one_box_training.md)选择数据集和训练 YAML。

## 1. 流程总览

```text
采集/整理机器人演示
   ↓
LeRobot 数据集（推荐使用仓库环境兼容的 v3.0 格式）
   ↓
核对任务标签、相机、state/action 字段和 FPS
   ↓
编写 configs/robot_configs/<DATA_NAME>.yaml 特征映射
   ↓
按完整 episode 切分 train / val（不可按帧随机切）
   ↓
只用 train 计算 norm_stats.json
   ↓
准备 VLA 初始权重、tokenizer/processor 和配置启用的教师权重
   ↓
配置训练 YAML → 预检/短跑 smoke test
   ↓
torchrun 多卡训练 + SwanLab
   ↓
使用 HF checkpoint 推理/评估；使用完整 DCP checkpoint 断点续训
```

## 2. 训练前需要确定的信息

建议先将下面的变量定义清楚，后续配置与命令保持一致：

| 名称 | 含义 | 示例 |
|---|---|---|
| `DATA_NAME` | 机器人配置名，也是 `configs/robot_configs/` 下的文件名（不含 `.yaml`） | `my_robot` |
| `TASK_TEXT` | 数据集中每条轨迹对应的自然语言任务文本 | `pick up the cup` |
| `RAW_DATA` | 原始 LeRobot 数据目录 | `/data/project/data/raw_task` |
| `TRAIN_DATA` / `VAL_DATA` | 按 episode 切分后的数据目录 | `/data/project/data/task_split/train`、`.../val` |
| `NORM_STATS` | 训练集计算得到的归一化统计文件 | `assets/norm_stats/my_robot_train.json` |
| `GPU_IDS` | 这次训练使用的物理 GPU 编号 | `2,3,4,5` |
| `MODEL_PATH` | LingBot-VLA v2 初始化权重目录 | `weights/lingbot-vla-v2-6b` |
| `TOKENIZER_PATH` | Qwen3-VL 配置、tokenizer 和 processor 目录 | `weights/Qwen3-VL-4B-Instruct` |

先在项目根目录按实际路径设置变量；以下只是示例值：

```bash
DATA_NAME=my_robot
RAW_DATA="$PWD/data/my_task_raw"
V30_DATA="$PWD/data/my_task_v30"       # 已是兼容 v3.0 时可不使用
SPLIT_ROOT="$PWD/data/my_task_split"
TRAIN_DATA="$SPLIT_ROOT/train"
VAL_DATA="$SPLIT_ROOT/val"
NORM_STATS="$PWD/assets/norm_stats/${DATA_NAME}_train.json"
MODEL_PATH="$PWD/weights/lingbot-vla-v2-6b"
TOKENIZER_PATH="$PWD/weights/Qwen3-VL-4B-Instruct"
GPU_IDS=0,1,2,3
VIZ=/path/to/lingbot-swanlab
```

`DATA_NAME`、数据路径、权重路径和 GPU 编号均需替换。`MODEL_PATH` 与 `TOKENIZER_PATH` 应写入训练 YAML（或通过对应 CLI 参数覆盖）；`VIZ` 只在启用 SwanLab 时需要。

**先确认动作定义和推理控制器一致：**示范中的 `action` 是绝对位置命令，还是相对当前状态的增量？机器人配置中的 `subtract_state` 必须明确设置；训练、归一化、评估和部署必须使用相同定义。

## 3. 环境和代码

### 3.1 激活已有训练环境

在训练服务器执行：

```bash
source /path/to/miniforge3/etc/profile.d/conda.sh
conda activate lingbotvla
cd /path/to/lingbot-vla-v2
```

如需从头创建环境，可先检查本仓库脚本参数：

```bash
bash tools/create_train_env.sh --help
```

脚本会安装仓库锁定的训练依赖（Python 3.12、PyTorch/CUDA 对应版本、LeRobot、FlashAttention 和深度依赖）。如果服务器无法访问外网，应先准备所需 wheel/源码包，再按脚本的 `--flash-attn-wheel`、`--lerobot-wheel` 等选项安装；不要在 PyTorch/CUDA 版本不匹配时直接编译 FlashAttention。

简单核验：

```bash
python - <<'PY'
import sys, torch
print("Python:", sys.version.split()[0])
print("PyTorch:", torch.__version__)
print("PyTorch CUDA:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
PY
python -c 'import lerobot; print("LeRobot import OK")'
nvidia-smi
```

训练服务器与本机工作区不是同一个目录时，确保服务器拿到了**同一版本的配置和代码**。已提交并推送代码时，在服务器 `git pull --ff-only`；尚未提交的本地改动可从本机仓库使用 `rsync -avR` 同步需要的配置/脚本。不要反复覆盖服务器正在使用的训练代码，也不需要通过 Git 同步大型数据和权重。

### 3.2 推荐离线设置

若模型、数据和教师权重都已在服务器本地，可在训练 shell 设置：

```bash
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
export DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
```

Hugging Face 离线变量不会关闭 SwanLab 网络同步；SwanLab 本地/云端模式单独设置。

## 4. 准备并核对 LeRobot 数据

### 4.1 数据集结构与标签

训练数据应当包含逐帧状态、动作、任务索引和相机图像，并有 LeRobot 的 `meta/` 元数据。先看数据集版本、轨迹数、帧数、频率、特征和任务标签：

```bash
python - "$RAW_DATA" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
info = json.loads((root / "meta/info.json").read_text(encoding="utf-8"))
print(json.dumps({k: info.get(k) for k in (
    "codebase_version", "total_episodes", "total_frames", "fps", "features"
)}, indent=2, ensure_ascii=False))
tasks = root / "meta/tasks.jsonl"
if tasks.exists():
    print("tasks:")
    for line in tasks.read_text(encoding="utf-8").splitlines():
        if line.strip(): print(line)
PY
```

检查每项任务标签是否准确反映演示内容。**不要为了让训练通过而把语义不同的任务统一改名**：重标记只改任务描述，不会改变动作或图像。不同任务要合并训练时，应保留正确的任务描述并确认模型配置/数据加载能读到这些任务。

### 4.2 格式转换（仅在需要时）

本仓库当前训练环境使用 LeRobot `0.4.2`，推荐先将 v2.1 数据转换成 v3.0。若数据已经是兼容的 v3.0，跳过此步。仓库脚本 `src/convert_lerobot_v21_to_v30.py` 适用于本地、包含嵌入式图像的 v2.1 数据，并要求输出到一个**尚不存在的新目录**；它不支持 MP4/video-backed 或只有视频路径的数据集。

```bash
V30_DATA=/path/to/data/task_v30
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python -u src/convert_lerobot_v21_to_v30.py \
  --input "$RAW_DATA" \
  --output "$V30_DATA"
```

转换后重新读取 `meta/info.json`，核对 episode 数、帧数、FPS、features 和任务表。若输入本来已是兼容的 v3.0，则跳过转换并将 `V30_DATA="$RAW_DATA"`（或在后续 split 命令里直接使用现有 v3.0 路径）。不要手工把 `meta/info.json` 的版本号改成 v3.0 来代替转换。

### 4.3 按 episode 划分训练集和验证集

应以完整轨迹为单位切分，避免一条轨迹相邻帧同时进入 train 和 val。下面是一个固定 seed、留出约 10% episode 的 v3.0 示例。若任务/采集 session/工况不均衡，验证集应按任务或采集组分层或留组，避免随机切分后某类只落在一侧。若已有合理的 train/val 目录，跳过即可。

```bash
SPLIT_ROOT=/path/to/data/task_split
python - "$V30_DATA" "$SPLIT_ROOT" <<'PY'
import json, random, sys
from pathlib import Path
from lerobot.datasets.dataset_tools import split_dataset
from lerobot.datasets.lerobot_dataset import LeRobotDataset

source, output = map(Path, sys.argv[1:])
if output.exists():
    raise SystemExit(f"Output already exists; refusing to overwrite: {output}")
ds = LeRobotDataset(repo_id=source.name, root=source, download_videos=False)
episode_ids = list(range(ds.meta.total_episodes))
if len(episode_ids) < 2:
    raise SystemExit("至少需要 2 条 episode 才能切分 train/val")
val_count = max(1, round(len(episode_ids) * 0.1))
val_ids = sorted(random.Random(42).sample(episode_ids, val_count))
splits = {
    "train": sorted(set(episode_ids) - set(val_ids)),
    "val": val_ids,
}
result = split_dataset(ds, splits, output_dir=output)
(output / "original_episode_ids.json").write_text(
    json.dumps(splits, indent=2) + "\n", encoding="utf-8"
)
for name, subset in result.items():
    print(f"{name}: {subset.meta.total_episodes} episodes, {len(subset)} frames")
PY

TRAIN_DATA="$SPLIT_ROOT/train"
VAL_DATA="$SPLIT_ROOT/val"
```

确认两边的 episode 数和帧数加总等于转换后总量；两边的任务标签也应符合预期。

## 5. 建立机器人特征映射

复制最接近的示例机器人配置到：

```text
configs/robot_configs/<DATA_NAME>.yaml
```

至少要逐项核对：

1. `states`：原始 state 字段/切片如何映射到模型的 `observation.state.<feature>`；
2. `actions`：原始动作字段/切片如何映射到 `action.<feature>`；设置正确的 `subtract_state`；
3. `images`：原始图像键映射到训练使用的 camera 名；
4. `norm_stats`：指向本任务后续生成的归一化统计文件。

配置里的原始字段名和切片必须与 LeRobot `meta/info.json`、一条真实样本对应。不要照抄示例中的维度：双臂、单臂、夹爪和末端位姿维数可能不同。

训练 YAML 的 `data.joints` 应声明 robot config 中实际用到的 feature 及其对齐维度；`data.cameras` 应列出有效相机名。`data.data_name` 应与 robot config 文件名对应，例如 `my_robot` 对应 `my_robot.yaml`。检查机器人配置规范可参阅 [`lingbotvla/data/vla_data/README.md`](../lingbotvla/data/vla_data/README.md) 和 [`configs/vla/Training_Config.md`](../configs/vla/Training_Config.md)。

## 6. 计算归一化统计

统计文件用于训练时归一化状态/动作、推理时反归一化动作。**只用 train split 计算**，不要把 val 数据混入；原始数据文件不会因此被改写。统计配置中的 robot config、动作绝对/相对定义、chunk size 等要和正式训练一致。

```bash
DATA_NAME=my_robot
NORM_STATS="$PWD/assets/norm_stats/${DATA_NAME}_train.json"
mkdir -p "$(dirname "$NORM_STATS")"

CUDA_VISIBLE_DEVICES="" torchrun --standalone --nproc-per-node=1 \
  scripts/compute_norm_stats.py \
  configs/vla/norm_compute/post_data.yaml \
  --data.data_name "$DATA_NAME" \
  --data.train_path "$TRAIN_DATA" \
  --data.robot_config_root "$PWD/configs/robot_configs" \
  --data.num_workers 4 \
  --data.data_ratio_for_norm_compute 1.0 \
  --train.chunk_size 50 \
  --data.norm_path "$NORM_STATS"
```

若机器人 config 里的 `norm_stats` 正常指向该文件，训练 YAML 中的 `data.norm_stats_file` 也使用同一路径。检查 JSON 已生成、mean/std 均为有限值、维度和数据定义相符。统计 `count` 应与脚本实际遍历的**训练帧数**对应；数据采样/抽样方式改变后需重新计算。

## 7. 准备权重与训练 YAML

### 7.1 权重文件

至少需要：

- LingBot-VLA v2 初始化 checkpoint；
- 对应的 Qwen3-VL tokenizer/config/processor 文件；
- YAML 中启用的深度或视频蒸馏教师权重及配置（例如 MoGe、LingBot-Depth、DINO-Video）。

以 YAML 中的 `model.model_path`、`model.tokenizer_path` 和 `train.align_params` 路径为准。若关闭某个 alignment 分支，则确认代码/config 不再要求它对应的教师文件。大权重通常放本地 `weights/`，确认 `.safetensors.index.json` 引用的每个分片都完整，不要把下载中的 `.part` 文件当成已完成权重。

### 7.2 从示例配置复制

可从 `configs/vla/real_robot/real_robot.yaml` 复制并创建任务专属配置，例如：

```text
configs/vla/real_robot/<DATA_NAME>.yaml
```

最少检查或更新：

```yaml
model:
  model_path: /path/to/lingbot-vla-v2-6b
  tokenizer_path: /path/to/Qwen3-VL-4B-Instruct
  post_training: true
  config_key: LingbotVLAV2Config

data:
  datasets_type: vla
  data_name: my_robot
  train_path: /absolute/path/to/train
  robot_config_root: configs/robot_configs
  norm_stats_file: /absolute/path/to/norm_stats.json
  cameras: [camera_top]
  use_future_image: true  # 只有任务/数据提供未来图像且 alignment 需要时开启

train:
  output_dir: outputs/my_robot_sft
  micro_batch_size: 1
  gradient_accumulation_steps: 1
  max_steps: 10000
  save_steps: 1000
  save_hf_weights: true
```

这是结构示意，不是可直接用于任意机器人的完整配置；保留示例中和模型结构匹配的其它 MoE、action/state 维度、optimizer、alignment 等字段，再按硬件和数据修改。训练数据路径建议用绝对路径，避免由工作目录变化导致读错数据。

## 8. 预检与短跑

开始训练前至少确认：

- train 数据版本可由当前 LeRobot 环境读取，meta 与实际分片一致；
- task 标签、state/action 映射、相机名和特征维数正确；
- train/val 无 episode 重叠，norm 只来自 train；
- 初始模型、tokenizer/processor、所有启用的教师权重齐全；
- GPU 空闲、磁盘空间足够、PyTorch CUDA 可用；
- 实际运行参数保存在输出目录的 `lingbotvla_cli.yaml`。

仓库的 `src/check_flip_pillow_training.py` 是**翻枕头数据专用**预检，不可原样用于其它任务；自定义数据需按上面的项目逐项检查或写对应预检脚本。

先用独立输出目录运行 1–2 step smoke test，覆盖完整数据读取和 forward/backward。下面是 2-step 模板（与正式训练使用相同配置和数据路径，但使用独立输出目录且不导出 HF 权重）：

```bash
SMOKE_RUN="$PWD/outputs/${DATA_NAME}_smoke_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$SMOKE_RUN"
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU_IDS" \
  torchrun --standalone --nproc-per-node="$GPU_COUNT" \
  tasks/vla/train_lingbotvla.py "$CFG" \
  --data.data_name "$DATA_NAME" \
  --data.train_path "$TRAIN_DATA" \
  --data.robot_config_root "$PWD/configs/robot_configs" \
  --data.norm_stats_file "$NORM_STATS" \
  --train.output_dir "$SMOKE_RUN" \
  --train.global_batch_size 16 \
  --train.max_steps 2 \
  --train.save_hf_weights false \
  2>&1 | tee "$SMOKE_RUN/train.log"
```

按实际值修改 GPU 和 global batch。确认 loss 有限、完成 2 步并正常退出后，再单独启动正式 run；不要把 smoke-test 目录用于正式续训。

## 9. 启动多卡训练

### 9.1 计算 batch 并选择 GPU

单机纯数据并行场景下：

```text
global_batch_size = 每卡 micro_batch_size × data_parallel_size × gradient_accumulation_steps
```

例如 4 卡、每卡 micro batch 2、累积 2 次，global batch 为 16。确认 FSDP/并行配置和 GPU 数一致；改 GPU 数时重新核对 `--nproc-per-node` 与 global batch。

### 9.2 正式启动模板

可在训练服务器使用 tmux 运行，避免 SSH 断开影响前台进程：

```bash
tmux new -s lingbot-train
```

在 tmux 里重新激活环境、进入仓库根目录并定义变量，再启动：

```bash
CFG="$PWD/configs/vla/real_robot/${DATA_NAME}.yaml"
GPU_IDS=0,1,2,3                 # 改成实际空闲的物理 GPU
GPU_COUNT=$(awk -F, '{print NF}' <<< "$GPU_IDS")
RUN="$PWD/outputs/${DATA_NAME}_sft_$(date +%Y%m%d_%H%M%S)"
VIZ=/path/to/lingbot-swanlab    # 若启用 SwanLab，需有此独立环境
mkdir -p "$RUN"

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU_IDS" \
  torchrun --standalone --nproc-per-node="$GPU_COUNT" \
  tasks/vla/train_lingbotvla.py "$CFG" \
  --data.data_name "$DATA_NAME" \
  --data.train_path "$TRAIN_DATA" \
  --data.robot_config_root "$PWD/configs/robot_configs" \
  --data.norm_stats_file "$NORM_STATS" \
  --train.output_dir "$RUN" \
  --train.global_batch_size 16 \
  --train.use_swanlab true \
  --train.swanlab_python "$VIZ/bin/python" \
  2>&1 | tee "$RUN/train.log"
```

把 `GPU_IDS`、global batch 和配置/路径换为实际值。直接使用 `torchrun` 时，YAML 或 CLI 中的 `gradient_accumulation_steps` 必须满足 `global_batch_size = micro_batch_size × data_parallel_size × gradient_accumulation_steps`。第 3、4 步脚本的 `--global-batch-size` 会计算累积步数并传给训练器。若不用 SwanLab，删掉 `--train.use_swanlab` 和 `--train.swanlab_python` 两项即可。

仓库顶层 `train.sh` 也可启动同一训练脚本，它会按 `CUDA_VISIBLE_DEVICES` 推断进程数；但默认把日志写到仓库根目录的 `log.txt`。上面的直接 `torchrun` 示例便于将日志按 run 保存。

## 10. SwanLab 可视化

项目集成的 SwanLab 默认写本地日志，不自动上传云端。训练启动前安装/准备独立环境（避免影响训练环境）：

```bash
[ -x "$VIZ/bin/python" ] || python -m venv "$VIZ"
"$VIZ/bin/python" -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple 'swanlab[dashboard]==0.10.7'
```

共用账号时，`sh/04_train_full.sh` 支持 `--swanlab-python "$VIZ/bin/python" --swanlab-mode cloud --prompt-key`。直接使用上节 `torchrun` 命令时，在同一终端先执行下面的设置。参见[云端预检说明](swanlab_cloud.md)。

```bash
unset SWANLAB_WORKSPACE
read -rsp 'SwanLab API Key: ' SWANLAB_API_KEY
printf '\n'
export SWANLAB_API_KEY SWANLAB_MODE=cloud
```

若只保存在本地：

```bash
export SWANLAB_MODE=local
unset SWANLAB_WORKSPACE
```

查看日志：

```bash
tail -f "$RUN/train.log"
nvidia-smi
```

本地 SwanLab dashboard 可在服务器另一个终端运行：

```bash
"$VIZ/bin/swanlab" watch "$RUN/swanlab" --host 127.0.0.1 --port 5092
```

之后从本地电脑建立 SSH 隧道（将 `SERVER` 换为服务器地址/SSH alias）：

```bash
ssh -N -L 127.0.0.1:5092:127.0.0.1:5092 USER@SERVER
```

浏览器访问 `http://127.0.0.1:5092`。训练已经启动后才登录账号，不会将当前 local run 自动改成云端 run。

## 11. 保存、推理和断点续训

训练参数由配置 YAML 和命令行覆盖共同决定；本次最终值记录在：

```text
$RUN/lingbotvla_cli.yaml
```

默认设置 `save_steps: 0` 时，训练代码会在达到 `max_steps` 时保存最终 checkpoint；设置正整数（例如 `save_steps: 1000`）则额外按间隔保存。HF 导出可能增加耗时和磁盘占用，按需要设置 `save_hf_weights`。

常见 checkpoint 结构：

```text
$RUN/checkpoints/global_step_<N>/
├── model/       # 分布式模型状态
├── optimizer/   # 优化器状态
├── extra_state/ # step、scheduler、dataloader、RNG 等续训状态
└── hf_ckpt/     # 面向推理/部署的 Hugging Face 权重（启用导出时）
```

- 推理/评估通常加载 `global_step_<N>/hf_ckpt`；
- 断点续训使用完整 `global_step_<N>` 对应的 checkpoint，并在原 run 配置中启用 `--train.enable_resume true`；
- 新实验使用新的输出目录，避免覆盖旧实验；不要只复制 `model/` 来续训。

## 12. 评估和结果解读

可使用仓库的 `scripts/open_loop_eval.py` 对留出的验证数据做开环评估。具体参数（机器人名、验证轨迹编号、动作 horizon、Qwen 路径）需按配置调整；评估和训练必须使用**同一份训练归一化统计**。训练 loss、开环误差和实机成功率不是同一个指标，最终还要看动作曲线、真实控制频率、夹爪/坐标定义及实机安全测试。

## 13. 常见错误排查

- **LeRobot `BackwardCompatibilityError`**：核对数据集格式；需要时使用受支持的 v2.1→v3.0 转换，不要手改版本元数据。
- **任务数/标签异常**：核对 `meta/tasks.jsonl` 与 episode 的 `task_index`；不要在没确认演示语义时强制重标。
- **机器人配置找不到 feature**：核对原始 Parquet feature 名、切片范围、`data.joints`、`data.cameras`。
- **归一化维数或 count 不匹配**：确保 norm 统计由同一 train split、同一 robot config、同一动作定义和 chunk 配置生成。
- **模型/教师文件缺失或联网失败**：核对 YAML 展开的本地路径、权重分片是否齐全；需要下载时先单独验证网络和文件校验和。
- **CUDA/FlashAttention mismatch**：PyTorch 编译 CUDA 与本机 CUDA toolkit/编译工具链需兼容；不要靠跳过版本检查强行继续。
- **global batch 不一致**：检查可见 GPU 数、torchrun rank 数、micro batch 和 gradient accumulation。
- **训练中断**：先检查最新 checkpoint 是否完整，再用原 run 路径续训；不要把仅有的 `hf_ckpt` 当完整断点。

## 参考

- [`configs/vla/Training_Config.md`](../configs/vla/Training_Config.md)：训练参数、MoE、FSDP、checkpoint 等说明。
- [`lingbotvla/data/vla_data/README.md`](../lingbotvla/data/vla_data/README.md)：自定义 LeRobot 数据、robot config 和归一化说明。
- [`docs/flip_pillow_training.md`](flip_pillow_training.md)：本项目翻枕头训练的具体数据和命令记录。
