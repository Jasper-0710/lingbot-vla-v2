# 在 SwanLab 网站看 LingBot-VLA 的训练曲线

## 准备独立的 SDK 环境

训练在 `lingbotvla` Conda 环境运行，rank 0 用另一个 Python 写指标。用独立环境自己的 `bin/python` 安装和检查 SDK。2026-12-14，这个云端项目对旧 SDK 返回 HTTP 422，要求版本 `>=0.9.0`。服务器上通过真实指标写入测试的版本是 `0.10.7`。安装目录已存在时，同一条 pip 命令也能升级里面的旧版。

```bash
viz=/data1/wp_ws/venvs/lingbot-swanlab
[ -x "$viz/bin/python" ] || python -m venv "$viz"
"$viz/bin/python" -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple 'swanlab[dashboard]==0.10.7'
"$viz/bin/python" -I -c 'import sys, swanlab; from importlib.metadata import version; print(sys.executable, version("swanlab"))'
```

`sh/04_train_full.sh` 用独立环境导入 SwanLab、读取 SDK 版本，再用训练环境中 `requirements.txt` 已列出的 `packaging` 比较版本。旧版脚本如果在打印 `SwanLab SDK 0.10.7` 后报 `No module named 'packaging'`，可更新启动脚本，或先在服务器执行 `"$viz/bin/python" -I -m pip install 'packaging==25.0'` 后重试。`--skip-swanlab-probe` 仍会检查版本。

## 云端预检和训练

在 SwanLab 网页的用户设置里复制个人 API Key。共用 Ubuntu 账号时，用 `--prompt-key` 在启动终端隐藏输入，Key 只交给这次作业，脚本不会把它写入启动记录。相同 Linux UID 仍共享系统权限。清除别人的 `SWANLAB_WORKSPACE` 设置可让 SDK 使用该 Key 对应的个人工作空间。

```bash
cd /data1/wp_ws/lingbot-vla-v2
unset SWANLAB_WORKSPACE
bash sh/04_train_full.sh \
  --dataset data/PP_task_pickup_one_box_training --gpus 1,2,3,4,5,6 \
  --fsdp-layout 3x2 --global-batch-size 24 --steps 4000 --save-steps 2000 \
  --swanlab-python "$viz/bin/python" --swanlab-mode cloud --prompt-key --check-only
```

云端预检走与训练 rank 0 相同的 logger，创建独立实验 `vla-preflight-*`、写入 `probe/ok`、结束实验，全程使用 CPU。正式启动将 `--check-only` 换成 `--background`。同一环境和账号刚通过云端预检时，加上 `--skip-swanlab-probe` 可以省去第二次测试实验。四步操作和本次故障记录见[抓取训练流程](pickup_one_box_training.md)。

继续使用已有的直接 `torchrun` 命令时，在启动的 shell 中执行 `read -rsp 'SwanLab API Key: ' SWANLAB_API_KEY; printf '\n'`，再执行 `export SWANLAB_API_KEY SWANLAB_MODE=cloud` 和 `unset SWANLAB_WORKSPACE`。保留原训练参数，并添加 `--train.use_swanlab true --train.swanlab_python "$viz/bin/python"`。可在子 shell 中执行整段命令，训练作业继承环境后，临时 Key 随启动 shell 退出而清除。

## 看正式训练的 loss

打开正式作业 `train.log` 中 `SwanLab run:` 后的链接，或在个人工作空间的 `lingbot-vla-v2` 项目下按训练输出目录名找到实验。第一个优化步结束后，全局 rank 0 开始记录 `training/loss`（总损失）、`training/vla_loss`（动作预测损失）、`training/lr` 和 `training/grad_norm`。若只用本地看板，第 4 步传 `--swanlab-python "$viz/bin/python" --swanlab-mode local`，然后在另一个终端运行 `"$viz/bin/swanlab" watch "$RUN/swanlab"`。
