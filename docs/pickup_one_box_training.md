# Pickup 首帧红框训练：六卡启动与故障复盘

这次训练用 `data/PP_task_pickup_one_box_training`。主摄保留原始画幅，只有第 0 帧画红框，两路腕部相机保留原画面。目标为 GPU `1,2,3,4,5,6`，FSDP **3 副本 × 2 分片**，每卡 micro batch 2、梯度累积 2 次，全局 BS 为 `2 × 6 × 2 = 24`。训练 **4000 个优化步**，在第 **2000、4000** 步保存。

## 服务器上先设置一次

在同一个 Bash 终端执行下面各步。换过终端或 tmux 窗格就重新运行这段。

```bash
cd /data1/wp_ws/lingbot-vla-v2
source /data1/wp_ws/miniforge3/etc/profile.d/conda.sh
conda activate lingbotvla
unset SWANLAB_WORKSPACE

DATASET="$PWD/data/PP_task_pickup_one_box_training"
EXPORT_CFG=src/vla_data_process/configs/export_pp_pickup_one_box.json
VIZ=/data1/wp_ws/venvs/lingbot-swanlab/bin/python
CLOUD=(--swanlab-python "$VIZ" --swanlab-mode cloud --prompt-key)
```

这套服务器的 SwanLab 独立环境已用 `0.10.7` 验证。首次准备环境或收到 SDK 版本错误时，按[云端环境说明](swanlab_cloud.md)安装。共用 Linux 账号时，脚本在当前终端隐藏读取个人 API Key。

## 换一组数据或任务指令

同一套 ALOHA 双臂、14 维绝对关节动作和三路 RGB，可以沿用下方四个脚本。以下用“抓取红框里的杯子”举例。手上数据的处理进度决定从哪里开始。

| 已有数据 | 从哪里开始 |
| --- | --- |
| 原始抓放录制，例如 `data/mug_raw/<episode>/take-01/raw/` | 在装有处理依赖并配置好检测服务的环境里运行下面两条 Python 命令，然后导出。 |
| 已切分、已复核的 `pickup/` 或 `release/`，每条合格轨迹都有 `annotation.json` | 直接填写新任务的导出 JSON，执行第 1 步。 |
| 脚本 7 已导出的新训练集，根目录里有 `train/`、`configs/train.yaml` 和 `assets/norm_stats/` | 把 `DATASET` 指向这份导出，从第 2 步开始。 |

```bash
python -u src/vla_data_process/run_pipeline.py --input "$PWD/data/mug_raw" --output "$PWD/data/mug_processed"
python -u src/vla_data_process/6_review_annotations.py --input "$PWD/data/mug_processed"
```

在项目根目录为这次导出新建一份配置。下面的 `input`、`output` 相对 JSON 所在目录解析。`DATASET` 指向与 `output` 相同的导出根目录。

```bash
EXPORT_CFG=src/vla_data_process/configs/export_mug_pickup_v1.json
DATASET="$PWD/data/mug_pickup_v1"
cat > "$EXPORT_CFG" <<'JSON'
{
  "input": "../../../data/mug_processed/pickup",
  "output": "../../../data/mug_pickup_v1",
  "phase": "pickup",
  "instruction": "Pick up the mug in the red box.",
  "hint_layout": "native",
  "box_frames": 1,
  "release_point_mode": "persistent",
  "val_ratio": 0.1,
  "seed": 42,
  "horizon": 50
}
JSON
```

训练放置时，另存一份配置，选择 `"phase": "release"`，将 `input`、`output` 分别改为 `../../../data/mug_processed/release`、`../../../data/mug_release_v1`，并设置 `DATASET="$PWD/data/mug_release_v1"`。指令可写 `Place the mug at the blue point.`。`native` 搭配 `persistent` 会在主摄原画幅全程显示蓝点。

每次导出只有一个阶段，所有轨迹共用一条指令。开抽屉、翻枕头等完整动作使用完整示范及对应的任务标签。要让同一个策略学习多个任务，需保留各轨迹自己的指令。参见[自定义数据微调指南](lingbot_vla_finetuning_guide.md)。

## 1. 导出训练数据

**已有完整导出可直接从第 2 步开始。** 核对终端打印的 `Input`、`Output` 和 `task[0]` 与本次任务一致。

```bash
bash sh/01_export_training_dataset.sh --config "$EXPORT_CFG"
```

看到 `Export ready` 后查看 `$DATASET/preflight_report.json` 中跳过的条目。导出器仅用本次 `train` 计算归一化统计，并生成配套的 `configs/train.yaml` 和 `configs/robot_configs/`。两个 pickup 任务都可能有 `assets/norm_stats/aloha_pickup_rgb3.json`，部署时按**完整数据集路径**选取对应文件。

## 2. 抽查训练帧

```bash
bash sh/02_preview_training_dataset.sh --dataset "$DATASET" --split train --episodes 0
```

脚本从训练 Parquet 读取图像，最后打印预览目录。打开其中 `train_000000/cam_high.mp4`，从第 0 帧逐帧核对提示。上面的 pickup 配置只在首帧画红框，release 示例全程画蓝点。`cam_left_wrist.mp4` 和 `cam_right_wrist.mp4` 是腕部视角。`three_cameras.mp4` 把三路并排供抽查，训练时分别读取三个相机字段。

## 3. 用正式配置短跑两步

选定 `DATASET` 后再生成下面的 `PLAN`，第 3、4 步共用它。默认读取 `$DATASET/configs/train.yaml`，从模板的 `weights/lingbot-vla-v2-6b` 开始微调。

```bash
PLAN=(--dataset "$DATASET" --gpus 1,2,3,4,5,6 --fsdp-layout 3x2 --global-batch-size 24)
# 如需用自己的训练参数，取消下一行注释，填入实际路径。
# PLAN+=(--train-config /实际路径/train.yaml)
bash sh/03_smoke_train.sh "${PLAN[@]}" --steps 2
```

核对输出中的数据集、提示布局和并行参数。上面的首帧红框示例应显示 `hint_layout=native | box_frames=1`、`replicate=3 × shard=2`、`micro=2 × DP=6 × grad_accum=2 = global=24`。看到 `短跑通过`，表示训练进程正常退出、日志到达 Step 2 且记录的 Loss 均为有限值。短跑关闭 SwanLab 和 HF 导出，训练器仍会写最后一步的分布式检查点，位置在脚本打印的 `outputs/training_smoke/...` 中。

## 4. 开启 SwanLab 并在后台训练

```bash
RUN="$PWD/outputs/$(basename -- "$DATASET")_bs24_$(date +%Y%m%d_%H%M%S)"
bash sh/04_train_full.sh "${PLAN[@]}" --steps 4000 --save-steps 2000 \
  "${CLOUD[@]}" --output-dir "$RUN" --background
```

脚本先打印训练计划，检查 GPU 数量和独立解释器中的 SwanLab SDK。云端模式会在启动 `torchrun` 前，用 CPU 和同一个 logger 创建 `vla-preflight-*` 云端实验，写入 `probe/ok=1` 并结束。预检失败会把错误打印在当前终端。正式训练使用以 `$RUN` 目录名命名的另一个实验。

若只想在 CPU 上检查参数和云端连接，把 `--background` 换成 `--check-only`。刚在**同一环境、同一账号**完成云端预检时，可在正式命令加 `--skip-swanlab-probe`，省去重复创建测试实验。只看本地曲线时将 `"${CLOUD[@]}"` 换成 `--swanlab-python "$VIZ" --swanlab-mode local`。省略所有 SwanLab 参数时，训练仍写 TensorBoard。

### 判断正式训练进度

```bash
tail -f "$RUN/train.log"
```

| 现场信号 | 已经验证的事情 |
| --- | --- |
| 打印后台 PID，生成 `$RUN/train.pid` | 启动器已提交作业。`$RUN/launch.txt` 可核对数据集、配置摘要和启动参数。 |
| 正式 `train.log` 里出现 `SwanLab run:` | rank 0 已拿到正式实验链接。打开这个实验看 `training/loss`。 |
| `Step 1/…`，同一行有有限 `Loss`，随后出现 `Step 2/…` | 六卡作业已经执行优化步。日志中 `/` 后面是每个 epoch 的步数，本次停止条件看 `max_steps=4000`。 |
| `Distributed checkpoint saved`、`Reached max_steps=4000` | 核对 `$RUN/checkpoints/global_step_2000/` 和 `global_step_4000/`。这份 YAML 开启 HF 导出，推理权重放在各步目录的 `hf_ckpt/`。 |

### 只复制 `hf_ckpt/` 部署

单机器人训练开启 `train.save_hf_weights: true` 后，每个保存点都会把推理资源和权重一起导出。等日志中对应步数的 `[async_hf] HF checkpoint finished` 出现后，再复制整个 `hf_ckpt/`。以 2000 步的放置任务为例，拷到推理机时可把文件夹命名为 `ckpt/hf_ckpt_2000_native/`。

```text
global_step_2000/hf_ckpt/
├── config.json、model-*.safetensors、索引及分词器文件
├── norm_stats/aloha_release_rgb3.json
└── inference_assets/
    ├── training_config.yaml
    ├── robot_config.yaml
    ├── norm_stats.json
    └── export_manifest.json  # 有导出清单时附带
```

`training_config.yaml` 保存本次启动参数覆盖后的 `lingbotvla_cli.yaml`。机器人配置和归一化统计按本次训练的数据集读取，pickup 对应 `aloha_pickup_rgb3.json`。两处统计内容相同，均为普通文件，方便经 exFAT 移动硬盘复制。推理时按清单中的 `hint_layout` 选择 `native` 或 `reference_panel`，放置任务使用 `--mode place`。断点续训仍需完整的 `global_step_N/`。

## 2026-12-14 的失败原因

| 日志线索 | 这次定位到的问题 | 下次如何判断 |
| --- | --- | --- |
| `swanlab_python` 显示训练 Conda 目录中的 `python3.12` | 旧启动器解析了 venv 的 Python 符号链接，实际运行的解释器偏离了指定环境。 | 查预检输出中的 `SwanLab SDK … (/data1/wp_ws/venvs/lingbot-swanlab/bin/python)`。 |
| Key 格式通过，`POST /api/project` 仍返回 422 | 服务端正文要求新版本项目使用 SDK `>=0.9.0`。 | 用独立环境的 `0.10.7` 做真实的项目创建和指标写入。 |
| SDK 显示云端实验已创建，rank 0 随即 `SwanLab startup failed` | 旧 logger 的就绪信号与 SDK 输出共用 stdout，对新版实验 URL 的读取也需要兼容。 | `c57726f` 隔离就绪信号并兼容新版 URL。服务器在拉到该修复后已经用真实 logger 写入 `probe/ok=1`，收到 `Upload complete: 12 records`。 |
| 日志中出现旧的 `PP_task_pickup_rgb3_training`、六卡 `1×6` 或 `save_steps=1000` | 不同启动尝试混用了数据目录和默认参数。20:22 的尝试已是正确的 one-box、`3×2` 和 `4000/2000`，那次退出发生在 logger 启动时。 | 短跑和正式训练复用 `PLAN`，以启动摘要和 `$RUN/lingbotvla_cli.yaml` 核对实际值。 |
| `git pull-jasper` 提示会覆盖 `sh/04_train_full.sh` | 拉取被服务器上的本地脚本修改挡住，工作树仍是旧代码。 | 先用 `git diff -- sh/04_train_full.sh` 核对并保留需要的改动，再更新。`bash sh/04_train_full.sh --help` 应列出 `--fsdp-layout`、`--check-only`。 |

排障时从 `train.log` 的**第一个异常**往上读。这次最先退出的是 rank 0 的 SwanLab logger，随后 torchrun 对其他进程发送 SIGTERM 并汇总成 `ChildFailedError`。开头的 `OMP_NUM_THREADS` 和 Pydantic 提示出现在这段异常之前。服务器日志已验证云端握手，正式训练的进度以该次作业自己的 Step 和 Loss 为准。
