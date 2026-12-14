# ALOHA 抓取／放置数据后处理

推荐使用 `run_pipeline.py` 按 episode 串行执行三个阶段，共用 `aloha_pipeline.py`；三个编号脚本也可以单独运行。对每条原始数据依次执行 `split → pickup 识别/记录/可视化 → release 识别/记录/可视化`，因此一条数据完成后即可抽查对应的 `visualization.mp4`，不需要等待其他 episode。适配 `collection_data/<episode>/take-*/raw/` 的 **LeRobot v2.1 内嵌图像 Parquet** 数据；每个 take 对应一个 Parquet episode。原始数据不修改。

配置按用途分开（路径从项目根目录算起）：

- **数据处理**：`src/vla_data_process/configs/`。[pipeline_config.json](configs/pipeline_config.json) 控制切分、标注和复核；[export_three_camera.json](configs/export_three_camera.json) 控制脚本 7 的数据目录、任务指令、红框显示帧数和训练/验证划分。两个 JSON 中的相对路径以**各自配置文件所在目录**为基准。
- **训练**：`configs/vla/`。脚本 4、5、7 共用 [real_robot/lingbot_2_40_train.yaml](../../configs/vla/real_robot/lingbot_2_40_train.yaml) 作为训练模板。导出器会填入本次数据集的路径、相机和归一化统计，生成 `<导出目录>/configs/train.yaml`。启动训练时使用这份生成的 YAML，不直接使用模板。

默认数据目录仍是本模块的 `collection_data/`、`processed_data/`、`training_data/`。脚本 7 的运行方法见[三路 RGB 导出](#脚本-7单阶段三路-rgb-训练集)。

## 运行

需要 Python 3.10+、系统 `ffmpeg`（含 libx264）以及以下依赖。在**项目根目录**、准备运行处理脚本的 Conda 环境中执行：

```bash
python -m pip install -r src/vla_data_process/requirements.txt
python src/vla_data_process/run_pipeline.py
```

注意：项目根目录的 `requirements.txt` 是训练依赖，不能代替本目录的数据处理依赖。
例如检测工具需要 `openai` SDK 调用配置的 OpenAI-compatible 检测服务；这不表示要改用 OpenAI 云端服务。

完整流水线会在任何分段/VLM 请求之前检查检测/分割工具能否导入；单独运行 pickup/release 入口时也会检查。
缺少依赖会立即退出并提示当前 Python 和安装命令，不会让整批数据逐条重复失败，也不会覆盖已有进度。
此检查仅验证本地导入，不代表 VLM、检测或 SAM3 服务可访问。

如果旧版日志先出现 `No module named 'openai'`，随后变成 `aloha_detection_tools has no attribute 'DetectionHandler'`，
后者可能是首次导入失败后留下的不完整模块缓存，不是另一个需要安装的包。
先确认并停止旧后台进程（见下节），在**同一环境**安装上述依赖，确认旧进程退出，再重新运行相同启动命令。
新版已清理失败的模块缓存。保持输入、输出和处理配置不变，已完成的有效分段会复用，失败的标注会重试；不要删除输出或加 `--overwrite`。

### 从项目根目录后台启动

先激活已经安装上述依赖的 Conda 环境（本机例如 `conda activate jasper`，服务器按实际环境名），然后在项目根目录运行：

```bash
bash start_data_pipeline.sh
tail -f logs/data_pipeline.latest.log
```

脚本自动定位项目根目录，也可以从其他目录用其绝对路径调用。默认使用当前环境的 `python`；需要指定解释器时使用 `PYTHON=/你的环境/bin/python bash start_data_pipeline.sh`。后台进程通过 `nohup` 启动，终端断开后继续执行；`python -u` 将标准输出和错误实时写入 `logs/data_pipeline_时间戳_随机后缀.log`，`logs/data_pipeline.latest.log` 指向最近一次日志。日志、PID 和锁文件均已加入 Git 忽略。

除启动脚本自身的 `--help` 外，参数直接传递给 `run_pipeline.py`，命令行中的相对路径以项目根目录为准，配置文件内路径仍以配置文件所在目录为准：

```bash
bash start_data_pipeline.sh --episode PICKPLACE_023
bash start_data_pipeline.sh \
  --input src/vla_data_process/collection_data \
  --output src/vla_data_process/processed_data
```

查看或停止任务（先确认 PID 对应本次处理进程）：

```bash
ps -fp "$(cat logs/data_pipeline.pid)"
kill -TERM "$(cat logs/data_pipeline.pid)"
```

停止信号会交给原有中断处理逻辑，已完成阶段和缓存保留；可在日志中确认退出。正常退出时自动清理 PID 文件。强制杀死进程或重启后可能留下旧 PID 文件，不能仅凭文件存在判断仍在运行；新启动由文件锁判断是否已有任务。不要使用 `kill -9`，除非普通停止无效。

本脚本不允许同一项目重复后台启动；直接运行 Python 入口时仍由原有输出目录锁防止并发写入。停止后再次执行**相同命令**即可续跑，不需要清理输出，也不要加 `--overwrite`。启动成功只表示进程已启动，处理结果及失败原因请查看日志和 `pipeline_progress.json`。本脚本仅运行拆分/标注流程，不会自动导出训练集或启动训练。

### 新增数据后的固定流程

1. 将录制完成的数据放到 `src/vla_data_process/collection_data/<新的episode>/take-*/`，保持 `raw`、`episode.json` 等原有结构。
2. 执行 `python src/vla_data_process/run_pipeline.py`。脚本按 episode 自动完成拆分 → pickup → release；每条数据的 release 可视化在该条识别、记录完成后立即生成。已经完成且符合当前规则的结果跳过，新增或失败项继续处理。
3. 查看 `processed_data/pipeline_report.json` 的逐阶段汇总和各阶段报告。`index.json` 汇总所有完成项的简短目标、坐标和文件路径，`overview.jpg` 展示前 10 条的首帧对照；每次一键运行都会更新。某条失败不会中断其他数据，全部结束后返回非零退出码；服务恢复后运行同一命令即可重试。

常用参数和固定配置：

```bash
python src/vla_data_process/run_pipeline.py --episode PICKPLACE_026
python src/vla_data_process/run_pipeline.py \
  --input src/vla_data_process/collection_data \
  --output src/vla_data_process/processed_data
python src/vla_data_process/run_pipeline.py --refresh-targets   # 只精简已有目标及更新展示
python src/vla_data_process/run_pipeline.py --overwrite         # 重建所有选中结果
```

服务地址、模型、采样、阈值、预览时长及过渡比例统一保存在 `pipeline_config.json`，可通过 `--config 文件路径` 选择配置。配置内相对路径以配置文件所在目录为基准。`VLM_API_KEY` 通过环境变量设置。输出目录有进程锁，防止两个一键任务同时写入。

当前规则为简短 target 和持物过渡均分。旧版描述会自动升级。旧版拆分只有在审计切点、源帧数、规则版本、过渡比例、源 episode 路径、分段范围及 Parquet 行数均通过校验后才会补齐续跑标记；已有数据、视频和注释不会因此重建。校验不通过的阶段才会单独重建。默认按 episode 串行执行，并按已完成的分段标记、pickup/release 注释和 VLM 请求缓存增量续跑：日志会打印 episode/阶段进度、耗时、成功/跳过/失败状态及 VLM 缓存命中；按 `Ctrl+C` 停止后，再运行同一命令即可跳过已完成项。正在处理的当前 episode 若尚未提交完成，会从该阶段重做；已缓存且请求内容未变的 VLM 回复会复用，不会从文件开头重新处理所有 episode。`processed_data/pipeline_progress.json` 会记录当前 episode、阶段、上次完成阶段及中断状态，供检查续跑位置。源 Parquet、信息元数据或分段参数变化时会使相应拆分缓存失效。`--overwrite` 强制重建选中结果。`--limit N` 是按排序选取前 N 条（含已完成项），需要处理全部新增数据时不加此参数。

### 释放点显示模式

`pipeline_config.json` 中通过 `release_point_mode` 配置，默认 `persistent`：

| 配置值 | 头部主相机的 release 展示视频 |
| --- | --- |
| `persistent` | 首帧预览和整段每一帧都显示蓝色释放点 |
| `first_frame` | 首帧预览及动作第 0 帧显示蓝点，后续帧不显示 |

两种模式均保存 `first_frame_annotated.png`，开头预览时长仍由 `preview_seconds` 控制。也可以临时覆盖配置：

```bash
python src/vla_data_process/run_pipeline.py --release-point-mode persistent
python src/vla_data_process/run_pipeline.py --release-point-mode first_frame
# 单独更新 release 阶段
python src/vla_data_process/3_annotate_release.py --release-point-mode persistent
```

修改模式后再次运行即可；已经完成标注的数据只重新生成展示及对应显示元数据，不重复调用 VLM、检测或分割。无需 `--overwrite`。当前模式记录在 `annotation.json` 的 `visualization.overlay_mode` 中。全程显示使用已保存的首帧像素坐标固定叠加，不进行逐帧跟踪或相机运动补偿，适用于当前固定头部相机。pickup 红框仍仅显示于首帧。

### target 的固定规则

使用足以唯一确定物体的最短英文短语，通常 2–8 个单词，最多 12 个。例如：

| 场景 | target 示例 |
| --- | --- |
| 桌右侧的绿色长方形物体 | `green rectangular object on the right` |
| 两根香蕉中抓左侧那根 | `left banana` |
| 两根香蕉中抓右侧那根 | `right banana` |
| 同类物体较多、仅左右仍不明确 | `second banana from the left` |

只保留必要的类别、颜色／形状和一个简单方位；只有仍有歧义才加入序号或参照物，不罗列多个周边物体。形似香蕉的物体保留 `banana-shaped object` 等外观描述，不强行认作香蕉。每个简化后的描述会重新检测：必须只匹配一个目标，且与原目标框 IoU ≥0.5，才更新正式结果。原模型回复保留在 `audit`；JSON 的 target、任务文本和展示视频同步更新。

默认连接实际部署的服务：

| 用途 | 地址 | 模型 |
| --- | --- | --- |
| 流程分析和目标回溯 | `http://192.168.10.20:8001/v1` | `DeepSeek-V4.1-Flash-1017` |
| 目标检测 | `http://192.168.10.42:8008/v1` | `lora-detect` |
| SAM3 分割 | `http://192.168.10.42:8100` | 服务默认模型 |

检测直接调用 `0_detect_and_seg_tools.py` 的 `DetectionHandler.detect()`，分割直接调用其 `segment()`，未修改原工具。脚本会将视频抽帧图片发送至这些服务。

单条试跑：

```bash
python src/vla_data_process/1_split_episodes.py --episode PICKPLACE_021
python src/vla_data_process/2_annotate_pickup.py --episode PICKPLACE_021
python src/vla_data_process/3_annotate_release.py --episode PICKPLACE_021
```

自定义输出及服务：

```bash
python src/vla_data_process/1_split_episodes.py \
  --input src/vla_data_process/collection_data --output src/vla_data_process/my_output \
  --vlm-url http://192.168.10.20:8001/v1 --model DeepSeek-V4.1-Flash-1017
python src/vla_data_process/2_annotate_pickup.py --input src/vla_data_process/my_output/pickup
python src/vla_data_process/3_annotate_release.py --input src/vla_data_process/my_output/release
```

通用参数：`--episode` 按路径子串筛选；`--limit N` 限制数量；`--samples 20` 设置每轮抽帧数；`--min-confidence 0.75` 设置 VLM 自报置信度门槛；`--timeout 300` 设置服务超时；`--preview-seconds 1.5` 设置展示视频首帧停留时间；`--camera observation.images.cam_high` 指定主摄像头列。`--help` 查看全部参数。置信度是模型自报分数，不是标定过的准确率。

已完成结果默认跳过。`--overwrite` 重新生成；同一请求仍复用 `audit` 下的 VLM 缓存。修改输入、相机或阈值后应加 `--overwrite`；需要重新请求相同模型输入时，删除对应 `audit/*identity.json` 或 `audit/split_*.json` 缓存。脚本 1 在指定 `--overwrite`、拆分规则升级或过渡比例变化时会重建对应 pickup/release 目录，之后需重新运行脚本 2、3；一键入口会自动完成这些步骤。不要对同一个输出目录同时执行多个写入命令。

## 输出

```text
processed_data/
  audit/<episode>/take-01/           # 完整流程抽帧拼图、模型回复、最终拆分边界
  split_report.json
  pickup/
    pickup_report.json
    <episode>/take-01/
      raw/data/chunk-000/episode_000000.parquet
      raw/meta/{info.json,tasks.jsonl,episodes.jsonl,episodes_stats.jsonl,...}
      episode.json
      provenance.json
      split_complete.json
      source_metadata/              # 原始注释和参考图，仅作来源记录
      first_frame.png
      main.mp4                      # 未标注的主摄像头视频，帧数与数据一致
      audit/                        # 本阶段独立 VLM 分析和抽帧拼图
      annotation.json               # 脚本 2 的正式结果
      first_frame_annotated.png      # 红框抓取目标
      visualization.mp4
  release/
    release_report.json
    <episode>/take-01/
      ...                           # 同上；脚本 3 的 annotation.json 保存释放点
      settled_frame.png             # 释放、稳定且可见的选定结果帧
      target_mask.png                # SAM3 单实例二值 mask，255 为目标
      settled_mask_contact.png       # mask 和最终帧接触点检查图
      first_frame_annotated.png      # 映射到首帧的蓝色释放点
      visualization.mp4
```

每段都是**独立的单 episode LeRobot 数据集**，因此两段的 `episode_index`、`index`、`frame_index`、`task_index` 均从 0 开始。不能直接把两个独立数据集的 Parquet 文件拼接后当作已经合并的数据集。

## 处理语义

1. **拆分**：VLM 分别识别“完成抓稳并抬升”和“开始明确的放置运动”，再逐步细化到连续帧。粗分和细化均明确列出可选的绝对帧号；模型若返回未提供、非法或顺序错误的帧号，会携带错误反馈最多追加两次重选，不会直接取整或就近替换为未验证的切点。连续三次无效则报告该条失败。两者之间的持物停顿、晃动／微调是过渡段，默认按中点分给 pickup 和 release，让 pickup 尾部保留持稳过程。没有过渡段时直接衔接，不补帧、不重复动作。`pipeline_config.json` 中 `transition_ratio=0.5` 表示各分一半；如希望 pickup 保留更多过渡，可设为 `0.6`，或单独执行 `python src/vla_data_process/1_split_episodes.py --transition-ratio 0.6`。改变比例后会重新拆分并更新注释。设边界为 `s`，pickup 为 `[0,s)`，release 为 `[s,N)`，不重叠、不丢帧；两端事件、过渡区间及分给双方的帧数记录在 `audit/.../split.json`。如果切点处关节位移明显高于持稳阈值，会在其后 2 秒内检查是否存在至少 0.2 秒的持稳段；再用主摄像头及可用腕部相机确认物体仍离桌被夹持，确认后才在这段内均分。这样避免把桌边夹取停顿或快速抬升误作持物过渡。视觉确认失败会报告待复核。这里调整阶段边界，保留原始晃动和时序，不进行运动平滑。
2. **元数据**：所有相机、深度、关节、动作和采集字段按同一行区间切分；动作和传感器值保持不变。重置局部帧号、时间戳、elapsed_time 和 segment_index；真实硬件时间戳保留。重建任务、长度、split、统计信息；脚本 2、3 完成后会同步任务文本、物体名称和注释文件引用。彩色图像按通道在 `[0,1]` 内统计；深度统计汇总为一个通道，单位与原始 uint16 一致，不沿用原始整段统计。首帧和原始区间记录在 `provenance.json`，旧抓放联合注释只放入 `source_metadata`，避免错误地当成新阶段注释。
3. **pickup**：重新分析 pickup 视频，从最后实际抓起的物体追溯至第 0 帧。英文 `target` 只保留唯一定位所需的最少区别信息。检测器在未画框的第 0 帧上定位。若检测到零个或多个匹配对象，会报错，不任意选第一个。VLM 必须确认第 0 帧处于动作之前，且目标可见；检测后结合首尾帧及可用腕部视角再次检查，首帧框中的实例必须就是最终夹持并抬起的物体，拒绝一直留在桌上的干扰物。复核写入 `pickup_identity_verification`，缺少记录的旧结果自动重跑。
4. **release**：重新分析 release 视频，选出物体已经松开并稳定的帧，英文 `target` 描述它在该帧中的位置。先检测 bbox，再调用 SAM3，选择与该 bbox 对应的连通域。检测后结合首帧、结果帧及可用腕部视角，确认该框确实是起初夹持、随后释放的同一物体，拒绝桌上未移动的相似干扰物。检测或身份不匹配时最多追加两轮关键帧复核；如果脚本 2 已生成同源 pickup 注释，始终使用已确认的物体身份作为约束，但仍从 release 图像重新判断最终位置。身份复核记录在 `release_identity_verification`；旧版结果缺少此记录时自动重跑 release。平躺物体取 mask 质心；直立瓶、罐等取底部轮廓中部的接触点，平躺瓶不会使用瓶身底部策略。
5. **映射**：先通过分布在图像各处的 SIFT 匹配验证相机是否固定：至少 40 个内点、内点率 ≥65%、覆盖面积 ≥25%、中位重投影误差 ≤0.75px，并且拟合视图的网格最大位移 ≤2px。只有通过验证才使用恒等映射，保留测得变换和误差；不是未经检查地假设相机静止。否则再单独提供首帧和结果帧给 VLM 定位支撑桌面边界。在同一个支撑桌面范围内，用 SIFT 特征和 RANSAC 估计“释放后帧 → release 首帧”的单应矩阵；排除结果帧中目标 mask 及其周边，检查匹配数量、内点比例、重投影误差、目标附近支持范围及变换形状。桌面边界不包含结果点或配准失败时，最多再请求两轮边界复核；仍不达标则报错。匹配不足不会静默假设相机固定。输出为主摄像头二维像素坐标，**不是机器人基坐标或三维坐标**。单目 mask 的质心／底边是接触位置近似；离桌面有高度的表面存在视差，精确三维落点还需要相机标定和对应深度。
6. **可视化**：先显示 1.5 秒带红框／蓝点的主摄像头首帧，再播放完整阶段（动作序列第 0 帧也带标注）。pickup 红框只显示于首帧；release 蓝点按 `release_point_mode` 选择首帧显示或全程固定显示。展示 MP4 比原数据多预览帧；训练 Parquet 与 `main.mp4` 没有添加帧。

`annotation.json` 坐标采用原图分辨率（当前 640×480），左上角为原点，x 向右、y 向下。pickup 的 `bbox_xyxy` 是首帧框，`center_xy` 是框中心；release 的 `point_xy` 是**映射后的首帧桌面点**，`settled_contact_xy` 是结果帧上的原始估计点。归一化坐标按 x/width、y/height 计算。`target` 和 `object_name` 均用英文。

低置信度、目标歧义、缺少合适首帧、检测或分割失败、配准不可靠都会写入批次报告；该条不产生新的完成注释，继续处理其他 episode，最后返回非零退出码。原始录制已经开始动作时，不能凭空恢复动作之前的首帧，需要回看原数据或重录。重建开始时会失效旧的完成标记；如果本次失败，下次运行会重试，不会把旧结果误认为本次已完成。

## 验证

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests
```

禁用宿主环境自动加载的 ROS pytest 插件，避免其 Python 版本／依赖干扰。测试覆盖切分数据守恒与索引重建、分段统计、柱状物体底部点、已知相机位移的坐标映射、不可配准时拒绝输出及展示视频帧数。

## 脚本 6：简单复核与原位修正

执行顺序是 **run_pipeline → 6 → 导出**。配对的四路 RGB-D 用脚本 5，单阶段三路 RGB 用脚本 7，二者不需要串行运行：

```bash
python src/vla_data_process/run_pipeline.py
python src/vla_data_process/6_review_annotations.py
python src/vla_data_process/5_export_training_dataset.py
# 也可只检查一条，或指定其他处理结果目录
python src/vla_data_process/6_review_annotations.py --episode PICKPLACE_021
python src/vla_data_process/6_review_annotations.py --input /path/to/processed_data
```

脚本 6 只检查：pickup 首帧框和 release 落稳框是否对应实际抓放的物体，以及释放点是否正确。用原图和腕部视角确认物体，标记图只画边框和细十字、不填充物体颜色。释放点先核对落稳物体上的接触位置，再通过相机配准检查首帧目标坐标；首帧目标处尚无物体是正常情况。

- **正确：**不重写该阶段的标注、图片、视频和任务元数据。
- **错误：**在当前 `pickup/` 或 `release/` 目录直接重新生成该阶段的标注及视频；不改动 collection_data、分段或动作数据。每个错误阶段只重处理一次，再检查修正结果。修正失败会恢复原标注和展示文件，返回非零退出码。
- **视频对比：**保存在 `processed_data/review_comparisons/<episode>/take-*/<phase>/<时间编号>/before.mp4`、`after.mp4`。同时保留前后 `annotation.json` 快照。若新候选仍未通过，`after.mp4` 仅供比较，正式目录恢复旧版本。
- **错误清单：**`processed_data/review_errors.json` 只记录发现的问题和执行失败，不记录正确条目。`episode`/`phase` 标识数据，`errors` 说明哪里错，`corrected` 表示是否成功修正，`before_video`/`after_video` 为相对于 processed_data 的路径；失败时增加 `error`。后续运行保留之前的错误记录，首次全部正确则为 `[]`。

服务及采样配置继续读取 `pipeline_config.json`，可用 `--config` 指定。没有状态指纹、全量复核通过门槛或导出拦截；旧版 `annotation_review_report.json` 和 `annotation_review_state.json` 不再参与流程。脚本 5 无需改命令，直接读取原目录中已修正的标注，并根据原有导出指纹自动重建训练集。脚本 6 若返回失败，应先查看错误清单；不要同时运行复核和导出。

离线测试（仓库根目录）：

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q src/vla_data_process/tests/test_simple_review.py
```

## 脚本 9：浏览器手动复核

先运行 `run_pipeline.py` 和脚本 6，再启动手动复核服务：

```bash
python src/vla_data_process/9_manual_review.py
```

终端会打印含随机访问令牌的网址。在本机运行时直接打开；在远端服务器运行时，从本机建立 SSH 端口转发 `ssh -L 8765:127.0.0.1:8765 用户@服务器`，然后把打印网址中的主机名改为 `127.0.0.1`，在本机浏览器打开。默认只监听服务器的 `127.0.0.1`；如需直接监听其他网卡可指定 `--host 0.0.0.0 --port 8765`，建议仍通过 SSH 转发访问。支持 `--input /path/to/processed_data`、`--episode PICKPLACE_021`、`--config` 和 `--token`。

页面按阶段排序：先逐条复核所有 pickup，再逐条复核所有 release。←/→ 离开当前条目时会自动保存并记为已复核，不弹确认框；↓ 保存当前条目并进入下一条，若坐标没改也会记为已复核。复核者可以回看自己已完成的条目。在首帧拖动 pickup 框可移动，拖四角可放大或缩小，点击“删除框，重新画”后拖出新框；release 点可拖动或点击重设。可先点击“预览修改后的视频”检查完整展示。不能把空框保存为有效标注。

保存会更新原阶段目录的 `annotation.json`、`first_frame_annotated.png`、`visualization.mp4` 和处理结果索引，保留原始 Parquet 与动作数据；框的中心及归一化坐标、点的归一化坐标会一起更新。例如正式视频在 `processed_data/pickup/PICKPLACE_021/take-01/visualization.mp4`。修改前后的标注快照及 `before.mp4`、`after.mp4` 保存在 `processed_data/manual_review_history/<episode>/take-*/<phase>/<时间编号>/`，标注内也附有简短的手动修改记录。`processed_data/manual_review_progress.json` 记录每个阶段条目的复核状态；重新启动时打开第一条未完成数据。若流水线重建了标注，文件指纹变化会使该条重新待复核。保存使用与流水线、脚本 6/7 共用的 `.pipeline.lock`，请勿同时运行这些写入操作。

少量复核者直接使用同一个链接即可，无需账号。每个浏览器标签页会领取当前条目；其他人列表中会隐藏正在被领取和已经复核的条目，而本人已完成的条目带 ✓ 可回看。切换条目时会完成当前复核；关闭页面且未离开当前条目时会释放领取，异常断线的领取在 15 分钟后自动失效，防止仅打开过的数据永久漏审。页面保持打开时每分钟续期。领取、保存和完成状态均受 `.pipeline.lock` 保护，若另一人先完成了当前条目，旧页面不能再覆盖其结果。无人可领时页面会每 15 秒检查一次新条目。共享处理目录上运行多个脚本 9 服务时，同样使用该进度文件协调。

复核完成后运行脚本 7，会从正式目录读取最新 `annotation.json` 与原始 Parquet，按新框或点重新绘制训练图像；导出不读取展示用的 `visualization.mp4`。脚本 7 的指纹包含每条 `annotation.json` 的哈希，改动后再次运行会重建导出结果，无需 `--overwrite`。默认配置只导出 pickup；要导出 release，需把导出配置的 `phase` 和 `input` 指向 release。

## 脚本 7：单阶段三路 RGB 训练集

已经复核过的 `processed_data/pickup` 可以直接导出，无需 `release` 配对，也不用先运行脚本 4/5。只读每条轨迹正式目录里的 `annotation.json` 和 `raw/`，不读取 `review_comparisons/` 或展示 MP4，不请求模型、不启动训练。请在复核结束后运行。

在项目根目录执行：

```bash
python src/vla_data_process/7_export_three_camera_dataset.py --dry-run
python src/vla_data_process/7_export_three_camera_dataset.py
# 使用另一份配置：
python src/vla_data_process/7_export_three_camera_dataset.py --config /path/to/my_export.json
```

脚本 7 默认**报告并跳过不合格的轨迹**。`--dry-run` 与正式导出使用相同预检，逐批读取 Parquet、解码三路相机帧，因此不是瞬时的文件计数；只想生成训练集时可以直接运行正式命令。终端逐条打印 `SKIP <阶段/轨迹/take>：原因`，最后汇总候选、通过和跳过数量。`--dry-run` 不写文件；正式导出把本次清单保存在 **`<output>/preflight_report.json`**，其中 `skipped` 是轨迹与原因列表，`splits` 是实际 train/val 数量。每个 split 的 `meta/source_manifest.json` 列出实际纳入的轨迹。

- 检查 `split_complete.json`、`annotation.json`、`provenance.json`、`raw/meta/info.json` 和唯一的源 Parquet；核对标注来源、物体身份标记、首帧框/点坐标、帧数、关节与相机列、数值和逐帧图像。不会调用模型判断框得**对不对**；不要求存在 `visualization.mp4`、RealSense 或人工复核视频。
- 重复的源录制不混入不同 split；同一导出只用 FPS、所选特征尺寸和 dtype 一致的最大一组（并列取路径排序最先的一组）。跳过项不参与划分、索引或归一化，也不改源数据。只有一条合格录制时只导出 train；一条都没有时打印原因并非零退出，保留已有导出。配置错误、输出写入或最终校验失败仍会报错，不当作坏样本跳过。
- 修好缺标注的轨迹后重跑同一命令即可将它纳入。仅排除清单变化时会更新报告，不必重建相同的训练集。本策略只适用于脚本 7；脚本 4/5 仍严格要求配对的 RGB-D 数据。

编辑 `src/vla_data_process/configs/export_three_camera.json`：

| 字段 | 作用 |
| --- | --- |
| `input`、`phase` | 默认 `../processed_data/pickup`、`pickup`。也可以选处理根目录，只读 `phase` 子目录。导出放置阶段时，改为 `../processed_data/release` 和 `release`，并改写指令及输出路径。 |
| `instruction` | 整个导出数据集的任务指令。例如 `Pick up the object in the red box.`；两个 split 的 `meta/tasks.parquet` 和 episode 元数据都使用这句话，每帧 `task_index=0`。 |
| `output`、`training_root` | 本地输出默认 `../training_data/pickup_rgb3_v1`。在服务器本机导出时 `training_root` 留 `null` 即可；如打算搬运到另一台机器，可填在那里部署的**绝对路径**，只影响生成的 YAML，不上传文件。 |
| `box_frames` | **按原始帧数**计，正整数，默认 `1`。当前头部画面仅在 `0 ≤ frame_index < box_frames` 时叠加首帧红框，超过轨迹长度就显示到轨迹末尾。50 Hz 时 `1` 帧为 0.02 秒，`25` 帧为 0.5 秒；框坐标固定，不跟踪移动物体。 |
| `hint_layout` | 默认 `reference_panel`：左边全程是带框首帧，右边是当前画面，只有右边受 `box_frames` 限制。`native` 保留原始尺寸，第 N 帧起确实看不到框。两种方式都不增加预览帧；推理须用相同布局。 |
| `release_point_mode` | 仅对 `release` 生效，当前画面的蓝点可选 `persistent` 或 `first_frame`；`box_frames` 不控制蓝点。 |
| `val_ratio`、`seed`、`horizon` | 默认 `0.1`、`42`、`50`。仅用预检合格的原始录制分组切分，验证集不参与训练归一化；只有一条合格录制或设置 `val_ratio: 0` 时不生成 `val/`。 |

导出的是与翻枕头微调相同字段的 **LeRobot v3.0 单任务数据**：三路 RGB（`cam_high`、`cam_left_wrist`、`cam_right_wrist`）、原始 14 维绝对状态/动作及原记录的辅助数值字段。没有 RealSense 彩色、深度或设备时间戳。提示只写入头部相机图像，腕部图像字节不变。默认布局下头部为 1280×480（左右各 640×480），两个腕部仍为 640×480。

输出包含 `train/`、可选的 `val/`、`original_episode_ids.json`、`validation.json`，以及配套的 `configs/train.yaml`、`configs/robot_configs/aloha_pickup_rgb3.yaml`、`assets/norm_stats/aloha_pickup_rgb3.json`（放置阶段为 `aloha_release_rgb3`）。训练时使用新生成的配置，不复用翻枕头的指令或统计文件。相同输入和配置重新运行会校验并复用结果；修改指令或显示帧数会重建，旧版本保存在同级 `.previous` 后缀目录。请勿把输出设到源数据目录中。

### 抽看导出后的三路相机

```bash
python src/vla_data_process/8_preview_training_cameras.py \
  --dataset src/vla_data_process/training_data/PP_task_pickup_rgb3_v1 --split train --episode 0
```

`--dataset` 指向脚本 7 的导出目录，不是 `processed_data/pickup`。脚本按该 split 的 `meta/source_manifest.json` 找到对应轨迹，直接从训练 Parquet 解码，不重新画框，不启动训练。`outputs/camera_previews/<数据集名>/train_000000/` 内有按原始帧率、导出分辨率保存的 `cam_high.mp4`、`cam_left_wrist.mp4`、`cam_right_wrist.mp4`，以及按默认训练读取尺寸（每路 256×256）并排缩放的 `three_cameras.mp4`，顺序为头部、左腕、右腕。预览是有损视频，不是模型归一化后的张量。已有预览不会被覆盖；可用 `--output` 指定新的目录。

## 脚本 4/5：导出带 RealSense RGB-D 的可训练数据

推荐用独立选择器运行；交互终端中可直接输入要导出的 `processed_data` 路径，非交互环境则默认读取 `pipeline_config.json` 的 `output`：

```bash
python src/vla_data_process/5_export_training_dataset.py
# 或明确指定输入与输出
python src/vla_data_process/5_export_training_dataset.py \
  --input src/vla_data_process/processed_data \
  --output src/vla_data_process/training_data/pickup_release_rgbd_v1
```

底层导出脚本也可直接指定路径：

```bash
python src/vla_data_process/4_export_lingbot_dataset.py \
  --input src/vla_data_process/processed_data \
  --output src/vla_data_process/training_data/pickup_release_rgbd_v1
```

导出脚本离线运行，不连接服务器、不调用检测或 VLM；需先完成脚本 1～3。它会把 pickup/release episode 按原始录制分组划分到 train/val（seed=42，默认约 9:1；同一录制的两阶段不会跨集合）。小数据量不足以切验证集时，可用 `--val-ratio 0` 全量训练。

训练数据结构沿用原导出格式和原有字段，并**新增一路 RealSense RGB 相机和一张对齐的原始深度图**：

- 4 路 RGB：头部 `cam_high`、左右腕部、`cam_realsense_color`；新相机在训练配置中命名为 `camera_realsense`。
- 深度字段：`observation.depth.cam_realsense_depth`，保持 `uint16` 的 PNG16 字节，不做 RGB 转换、不缩放、不量化；导出校验会检查数据可解码且尺寸与 RealSense 彩色图对齐。
- `meta/realsense.json` 和逐 episode 的 `source_manifest.json` 保留采集设备信息及深度编码说明。
- RealSense 帧号/时间戳等额外 recording 字段仍不导出；源数据保留不变。

**注意：导出文件中包含实际 RealSense 深度，不等于当前 VLA 训练 DataLoader 已把这张深度图喂给模型。**生成的配置将 4 路 RGB 纳入相机输入；当前数据映射没有原生深度输入通道，深度先作为训练集中的同步监督/备用数据字段保存。若要模型直接消费 RealSense 深度，还需另行扩展 dataloader/model，而不能只靠导出 Parquet。

**动作采用 2.40 的绝对值语义**：保留原始 14 维 action/state，关节和夹爪均不减 state、不差分、不归一化后写回。归一化统计只从 train 计算，默认动作 horizon 为 50，并计入 episode 末尾动作补齐。

固定任务文本：

- pickup：`Pick up the object in the red box.`
- release：`Place the object held in the gripper at the blue marked point.`

图像提示直接写入训练 Parquet 的头部相机图像，不把展示 MP4 开头的预览停帧加入训练，也不改变动作对齐。默认输出 `training_data/pickup_release_rgbd_v1`，不会覆盖此前 RGB-only 的 `pickup_release_split_v1`。

### 首帧提示与训练采样

2.40 加载器随机取当前帧，不会自动记住第 0 帧。默认 `--hint-layout reference_panel` 将“带标记的首帧参考图”放在头部图像左侧，“当前帧”放在右侧，每个训练样本都能看到任务提示。头部图像因此变为 1280×480（原图为 640×480 时），meta 中同步记录尺寸；RealSense RGB 仍保持原始分辨率。相机输入为四路 RGB。推理端也需要将开始执行时缓存的带标记首帧与当前帧按相同方式拼接。缩放后的小物体提示仍需通过实际训练评估。

如果需要严格保留原生视角、只在抓取首帧画框：

```bash
python src/vla_data_process/5_export_training_dataset.py --hint-layout native --pickup-box-mode first_frame
```

该模式原图尺寸不变，但第 0 帧以后的 pickup 训练样本没有红框；需要训练/推理系统自行提供首帧记忆，才能持续知道用户选择了哪个目标。也支持 `--pickup-box-mode persistent`，它在每帧原始像素位置固定画框，不进行物体跟踪。

release 默认 `--release-point-mode persistent`，当前画面每帧保留蓝点；可切换为 `first_frame`。参考图布局下，左侧首帧参考图始终保留标记，显示模式只控制右侧当前画面。导出参数独立于展示视频配置。

### 输出与训练配置

```text
training_data/pickup_release_rgbd_v1/
  train/                         # LeRobot v3，episode/index 从 0 重编
    data/chunk-000/file-000.parquet
    meta/info.json
    meta/tasks.parquet           # 两个英文任务，索引 0、1
    meta/episodes/chunk-000/file-000.parquet
    meta/stats.json
    meta/source_manifest.json
  val/                           # 独立数据集，与 train 无同源采集交叉
  assets/norm_stats/aloha_pickup_release_rgbd.json
  configs/robot_configs/aloha_pickup_release_rgbd.yaml
  configs/train.yaml              # 基于 2.40 当前训练配置生成
  original_episode_ids.json
  export_manifest.json
  validation.json
```

每个 episode 对应一个 Parquet 文件；文件指针、全局索引、任务、统计均重建。模型仍采用 55 维预训练布局，使用 12 个臂关节和 2 个夹爪位置。归一化只统计 train，按实际 horizon（默认 50）包含末尾动作补齐，不能使用原翻枕头统计或相对动作统计。

如果准备将生成目录复制到 2.40，可在导出时指定最终路径，使 YAML 内的数据及统计引用与部署位置一致：

```bash
python src/vla_data_process/4_export_lingbot_dataset.py \
  --training-root /data1/wp_ws/lingbot-vla-v2/data/pickup_release_rgbd_v1
```

这仍只在本机生成；不会上传或启动训练。将整个输出目录复制到该路径后，在 2.40 的 LingBot 项目中使用其中的 `configs/train.yaml`，模型权重仍沿用该服务器已有的 `weights/` 配置。验证集目录用于独立评估，训练配置只指向 train。

新增已标注数据后再次执行同一命令：输入和参数未变时校验后跳过；有变化时在临时目录完整构建并校验，再替换脚本自己生成的输出，上一版本保留为 `.previous`。不会覆盖无导出标记的普通目录。增加数据时 train/val 按全部采集重新分组，因此如需固定实验划分，请保留对应 `original_episode_ids.json` 和导出版本。`--overwrite` 强制重建；`--input`、`--output` 可指定其他路径。
