# LingBot-VLA v2 通用训练流程

[设置参数](#环境和参数) → [1. 导出数据](#1-导出训练集) → [2. 抽查样本](#2-抽查训练视频) → [3. 短跑两步](#3-检查参数并短跑两步) → [4. 正式训练](#4-启动正式训练) → [取出推理权重](#取出推理权重)

| 手头的数据或目标 | 从哪里开始 |
| --- | --- |
| ALOHA 抓放原始录制，目录形如 `<episode>/take-01/raw/` | 设置环境和参数，先[切分、标注和复核](#原始录制的预处理) |
| 已复核的 `pickup/` 或 `release/`，每条轨迹有 `annotation.json` | 设置环境和参数，从[第 1 步](#1-导出训练集)开始 |
| 已用脚本 7 导出，目录中有 `train/`、`configs/`、`assets/` | 设置环境和训练参数，指定已有 `DATASET`，从[第 2 步](#2-抽查训练视频)开始 |
| 翻枕头、开抽屉等完整动作，或一个模型学习多条不同指令 | 保留完整示范和真实任务标签，走[自定义数据流程](#完整动作多任务和其他机器人) |

四个 `sh` 脚本适用于 **ALOHA 双臂、三路 RGB、14 维绝对关节和夹爪目标**。[脚本 7](../src/vla_data_process/7_export_three_camera_dataset.py) 每次导出一个阶段，所有轨迹共用一条指令。同一批抓放录制可以只切分一次，分别导出 `pickup` 和 `release`，各训练一个模型。

## 环境和参数

在同一个 Bash 终端中逐段执行，确认每步结果后再继续。以下路径沿用训练服务器的安装位置。换终端后重新设置变量和数组。

```bash
cd /data1/wp_ws/lingbot-vla-v2
source /data1/wp_ws/miniforge3/etc/profile.d/conda.sh
conda activate lingbotvla
```

### 训练参数

这组示例使用 GPU 1–6、全局 BS 24，训练 **4000 个优化步**，第 **2000、4000** 步保存。按任务和机器修改即可。

```bash
GPUS=1,2,3,4,5,6
FSDP_LAYOUT=3x2
BS=24
STEPS=4000
SAVE_STEPS=2000
TRAIN_CONFIG=''   # 留空使用所选数据集的 configs/train.yaml，也可填自定义 YAML 路径

# 使用个人 SwanLab 云端空间。关闭 SwanLab 时，把下方 CLOUD 整行替换为 CLOUD=()
unset SWANLAB_WORKSPACE
CLOUD=(--swanlab-python /data1/wp_ws/venvs/lingbot-swanlab/bin/python --swanlab-mode cloud --prompt-key)
```

| 方案 | `GPUS` | `FSDP_LAYOUT`（副本数 × 分片数） | `BS` |
| --- | --- | --- | --- |
| 六卡 | `1,2,3,4,5,6` | `3x2` | `24` |
| 四卡 | `1,2,3,4` | `1x4` | `16` |

示例 YAML 的每卡 `micro_batch_size` 为 2，其他并行维度均为 1。此时副本数 × 分片数等于卡数，**全局 BS = 每卡 micro batch × 卡数 × 梯度累积步数**。脚本按 `BS` 自动计算累积步数，表中两种方案均累积 2 次。换卡数时一起调整这三项，确保能整除。

### 选择数据集

**已有导出结果**时，只设置下面这一项，跳到[第 2 步](#2-抽查训练视频)。路径指向包含 `train/` 的上一级目录。下例选择一次已有的放置训练集。

```bash
DATASET="$PWD/data/PP_task_release_rgb3_training"
```

**需要新导出**时，改用下面这段。`TASK` 用来命名数据目录，`INSTRUCTION` 才是模型读到的任务指令。原始目录和处理目录可直接换成实际路径。

```bash
TASK=tabletop
VERSION=v1
PHASE=pickup
INSTRUCTION='Pick up the object in the red box.'
HINT_LAYOUT=native
BOX_FRAMES=1
RELEASE_POINT_MODE=persistent

RAW="$PWD/data/${TASK}_raw"
PROCESSED="$PWD/data/${TASK}_processed"
NAME="${TASK}_${PHASE}_${HINT_LAYOUT}_${VERSION}"
CFG="$PWD/src/vla_data_process/configs/export_${NAME}.json"
DATASET="$PWD/data/$NAME"
```

| 想训练的行为 | `PHASE` | `INSTRUCTION` 示例 | 主摄提示 |
| --- | --- | --- | --- |
| 抓取框内任意物体 | `pickup` | `Pick up the object in the red box.` | `native` + `BOX_FRAMES=1` 只在第 0 帧画红框 |
| 抓取指定物体 | `pickup` | `Pick up the mug in the red box.` | 确认所选轨迹抓的都是杯子 |
| 放到蓝点 | `release` | `Place the object held in the gripper at the blue marked point.` | `native` + `RELEASE_POINT_MODE=persistent` 全程画蓝点，`first_frame` 只画首帧 |

`HINT_LAYOUT=reference_panel` 会让主摄左侧一直显示带提示的首帧，右侧显示当前帧。此时提示帧数只控制右侧。两路腕部画面都保留原图。`native` 只显示当前帧，首帧提示消失后，后续独立采样的画面不再含参考图。

切换阶段时同时改 `PHASE` 和 `INSTRUCTION`，重新执行整段变量定义。改变指令、提示方式或数据内容时，建议递增 `VERSION`，保留原实验的数据和配置。

## 原始录制的预处理

已有复核结果可跳过。首次处理先按[数据处理说明](../src/vla_data_process/README.md)准备依赖、检测、分割和 VLM 服务，核对 [pipeline_config.json](../src/vla_data_process/configs/pipeline_config.json)。密钥通过环境变量提供。

```bash
python -u src/vla_data_process/run_pipeline.py --input "$RAW" --output "$PROCESSED"
```

检查 `$PROCESSED/pipeline_report.json` 中的失败项。切分和标注结束后，对包含各阶段的处理根目录执行复核。

```bash
python -u src/vla_data_process/6_review_annotations.py --input "$PROCESSED"
```

复核会原位修正标注。结合 `review_errors.json` 和 `review_comparisons/` 检查未解决的条目。等复核结束再导出，导出时的格式检查无法判断框里的物体是否抓对。

## 1. 导出训练集

已有导出 JSON 时，设置 `CFG` 为文件路径，`DATASET` 为其中的 `output` 目录，跳过配置生成。可参考[抓取配置](../src/vla_data_process/configs/export_pickup_one_box.json)和[放置配置](../src/vla_data_process/configs/export_release_three_camera.json)。JSON 里的相对路径以 **JSON 所在目录** 为基准。

新任务用下面的命令生成独立的 JSON。示例使用绝对路径，遇到同名但内容不同的配置会停止，避免覆盖。

```bash
python - "$CFG" "$PROCESSED/$PHASE" "$DATASET" "$PHASE" "$INSTRUCTION" \
  "$HINT_LAYOUT" "$BOX_FRAMES" "$RELEASE_POINT_MODE" <<'PY'
import json, sys
from pathlib import Path

cfg, source, output, phase, instruction, layout, frames, point = sys.argv[1:]
path = Path(cfg)
config = {
    'input': source, 'output': output, 'phase': phase, 'instruction': instruction,
    'hint_layout': layout, 'box_frames': int(frames), 'release_point_mode': point,
    'val_ratio': 0.1, 'seed': 42, 'horizon': 50, 'training_root': None,
}
if path.exists():
    if json.loads(path.read_text(encoding='utf-8')) != config:
        raise SystemExit(f'配置已存在且内容不同，请核对或换 VERSION 后重试：{path}')
else:
    with path.open('x', encoding='utf-8') as f:
        json.dump(config, f, ensure_ascii=False, indent=2)
        f.write('\n')
print(path, path.read_text(encoding='utf-8'), sep='\n')
PY
```

先核对打印的输入、输出和指令。可选的 `--dry-run` 会读取并检查全部候选轨迹，列出划分结果，不写训练集。正式导出也会做同样的检查，数据量大时可以只执行正式导出。

```bash
bash sh/01_export_training_dataset.sh --config "$CFG" --dry-run
```

确认选择正确后，执行正式导出。

```bash
bash sh/01_export_training_dataset.sh --config "$CFG"
```

看到 `Export ready` 或 `validated existing output` 后，检查 `$DATASET/preflight_report.json` 中的 `total`、`accepted`、`skipped_count` 和每条 `skipped` 的原因。缺标注、图像损坏等异常轨迹会被跳过，无有效轨迹时停止。日志保存在 `logs/training_workflow/`。

| `$DATASET/` 下的文件 | 用途 |
| --- | --- |
| `train/`、可选的 `val/` | 按原始录制划分，示例验证集比例为 10%，随机种子 42 |
| `export_manifest.json` | 核对 `settings` 里的阶段、指令、提示布局和 `horizon` |
| `configs/train.yaml` | 根据[训练模板](../configs/vla/real_robot/lingbot_2_40_train.yaml)生成，`horizon=50` 对应动作块长度 `chunk_size=50` |
| `configs/robot_configs/aloha_<phase>_rgb3.yaml` | 主摄、左腕、右腕映射及绝对动作定义 `subtract_state: false` |
| `assets/norm_stats/aloha_<phase>_rgb3.json` | 仅由本次 `train/` 计算，训练和推理共用 |

## 2. 抽查训练视频

```bash
bash sh/02_preview_training_dataset.sh --dataset "$DATASET" --split train --episodes 0
```

需要 `ffmpeg`。脚本直接解码训练 Parquet，输出到 `outputs/camera_previews/<数据集名>/<时间戳>/train_000000/`。用 `cam_high.mp4` 逐帧确认红框或蓝点的位置和持续时间，用 `three_cameras.mp4` 检查左右腕顺序、动作和同步。三路并排只用于预览，训练时模型分别读取三路图像。

建议再抽查不同物体和场景。可传 `--episodes 0,12,30`，索引需在所选 split 内有效。有验证集时可换成 `--split val`。

## 3. 检查参数并短跑两步

短跑和正式训练共用 `PLAN`。**换数据集、训练 YAML 或 GPU 后，重新执行下面这段**，Bash 数组会保留定义时的值。

```bash
PLAN=(--dataset "$DATASET" --gpus "$GPUS" --fsdp-layout "$FSDP_LAYOUT" --global-batch-size "$BS")
if [[ -n "$TRAIN_CONFIG" ]]; then
  PLAN+=(--train-config "$TRAIN_CONFIG")
fi

bash sh/04_train_full.sh "${PLAN[@]}" --steps "$STEPS" --save-steps "$SAVE_STEPS" --check-only
```

这条命令仅在 CPU 上检查数据和参数。核对摘要中的数据集、训练配置、归一化文件、提示布局、GPU、全局 BS、总步数和保存间隔。要导出推理权重，确认 `save_hf_weights` 为 `True`。即使选了自定义 YAML，脚本也会用 `--dataset` 对应的训练路径、机器人配置目录、数据名和归一化文件覆盖 YAML 里的这四项。

正式占卡前，确认 `nvidia-smi` 中所选卡空闲、磁盘空间足够。训练脚本使用离线模型文件。默认从 `weights/lingbot-vla-v2-6b` 微调，需提前备好 `weights/Qwen3-VL-4B-Instruct` 及 YAML 启用的深度、视频教师权重。详见[权重和训练配置](../docs/lingbot_vla_finetuning_guide.md#7-准备权重与训练-yaml)。

```bash
bash sh/03_smoke_train.sh "${PLAN[@]}" --steps 2
```

这一步实际执行数据读取、前向和反向传播，关闭 SwanLab 和 HF 权重导出，结果写入 `outputs/training_smoke/`。看到 `短跑通过` 且 Loss 有限后再继续。正式训练会按所选 YAML 初始化，不接着短跑的第 2 步训练。

## 4. 启动正式训练

每次实验使用新的 `RUN`。脚本会创建输出目录，已有同名目录时会停止。

```bash
RUN="$PWD/outputs/$(basename -- "$DATASET")_bs${BS}_$(date +%Y%m%d_%H%M%S)"
bash sh/04_train_full.sh "${PLAN[@]}" \
  --steps "$STEPS" --save-steps "$SAVE_STEPS" \
  "${CLOUD[@]}" --output-dir "$RUN" --background
```

使用云端时，在终端按提示粘贴自己的原始 API Key，不加引号，不写入脚本、配置或 Git。脚本先创建独立的 `vla-preflight` 测试实验并尝试写入 `probe/ok`。正式实验链接在下面的日志中。设置 `CLOUD=()` 时仍可查看 `$RUN/runs/` 的 TensorBoard 记录。

```bash
tail -f "$RUN/train.log"
```

| 看到的内容 | 如何判断 |
| --- | --- |
| 后台 PID | 进程已提交。`Ctrl+C` 退出 `tail -f` 后后台训练继续 |
| `SwanLab run:` | 正式实验链接。查看 `training/loss`、`training/vla_loss`、`training/lr` 和 `training/grad_norm` |
| `Step 1/…`、`Step 2/…` 且 Loss 有限 | 模型已开始更新。`/` 后是每个 epoch 的步数，训练上限看 `max_steps` |
| `Distributed checkpoint saved` | 已保存分布式训练状态。继续等待对应步数的 HF 导出完成 |

保留 `$RUN/launch.txt`（Git 提交号、YAML 哈希和启动命令）、`$RUN/lingbotvla_cli.yaml`（最终生效的参数）和数据集的 `export_manifest.json`，便于复现实验。后台进程号记录在 `$RUN/train.pid`。

## 取出推理权重

等日志出现对应步数的 `[async_hf] HF checkpoint finished` 后，**部署时只复制整个 `hf_ckpt/`**。例如上面的训练会生成 `$RUN/checkpoints/global_step_2000/hf_ckpt/` 和 `$RUN/checkpoints/global_step_4000/hf_ckpt/`。断点续训要保留完整的 `global_step_<步数>/`。

```text
hf_ckpt/
├── config.json、模型权重、索引和分词器文件
├── norm_stats/<data_name>.json
└── inference_assets/
    ├── training_config.yaml
    ├── robot_config.yaml
    ├── norm_stats.json
    └── export_manifest.json  # 数据集有导出清单时附带
```

在推理机上可按 `ckpt/<任务名>_<步数>_<布局>/` 区分版本。使用该检查点自带的统计和机器人配置，按清单核对指令、`hint_layout` 和提示持续时间。配套 `aloha_vla_server` 使用 `--mode pickup` 对应抓取，`--mode place` 对应训练阶段 `release`。比较检查点时保持测试场景、指令和控制参数一致，记录任务成功率。训练 Loss 只反映训练目标上的误差。

## 完整动作、多任务和其他机器人

这类任务也可以沿用四步检查顺序。脚本 7 只接受 `pickup` 和 `release`，第 2–4 步的脚本还会检查 `train/meta/source_manifest.json`、指定三路相机和配套统计目录。其他格式的 LeRobot 数据可直接按下面的流程准备。

1. **准备数据**。完整动作保留起点到终点的示范。多任务保留每条轨迹的 `task_index` 和对应指令，按原始录制划分训练集和验证集。翻枕头可参考[完整动作实例](../docs/flip_pillow_training.md)。
2. **抽查样本**。对照图像、状态和动作检查相机顺序、关节切片及绝对或相对动作定义。按[机器人映射说明](../lingbotvla/data/vla_data/README.md)准备 `<data_name>.yaml`，只用训练集计算归一化统计。
3. **短跑**。用该任务自己的 YAML 和 `torchrun` 跑两步。确认加载的任务标签、相机、动作维度和统计文件正确。
4. **正式训练**。复用短跑的数据和并行参数，设置新的输出目录、总步数和保存间隔。`data_name=multi` 不会自动打包单机器人推理资源。

从准备 LeRobot 数据到启动 `torchrun` 的命令见[自定义数据微调指南第 4–9 节](../docs/lingbot_vla_finetuning_guide.md#4-准备并核对-lerobot-数据)。

## 常见问题

| 现象 | 优先检查 |
| --- | --- |
| `Preflight 1/N` 后一段时间没输出 | 预检会解码图像，通常在第 1 条、每 25 条和最后一条打印进度。查看导出日志中的 `SKIP` 和报错 |
| `--config` 指向目录或输入路径不存在 | 打印 `CFG` 和 `PROCESSED`。`--config` 要传 JSON 文件，`--train-config` 要传训练 YAML |
| 摘要仍指向上次的数据集 | 核对 `DATASET`，重新定义 `PLAN`，再运行 `--check-only` |
| SwanLab 初始化失败 | 确认独立解释器路径，检查服务端返回正文。脚本要求云端 SDK 至少为 `0.9.0`。详见[云端配置](../docs/swanlab_cloud.md)和[故障复盘](../docs/pickup_one_box_training.md) |
| 只有 `ChildFailedError` 或其他进程收到 `SIGTERM` | 向前找 `train.log` 中第一个异常和对应 rank，检查具体失败原因 |
| 保存了训练状态却没有 `hf_ckpt/` | 核对 `train.save_hf_weights`、磁盘空间、HF 导出日志和 `$RUN/checkpoints/async_hf_failures.jsonl`（若有） |
