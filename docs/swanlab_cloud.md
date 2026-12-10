# 在 SwanLab 网站看 LingBot-VLA 的训练曲线

在训练服务器的 `lingbotvla` 环境里运行以下命令。如果使用 tmux，在启动训练的窗格里设置这些变量。

```bash
viz=/data1/wp_ws/venvs/lingbot-swanlab
# 首次准备记录指标的独立 Python 环境
if [ ! -x "$viz/bin/swanlab" ]; then
  python -m venv "$viz" && "$viz/bin/python" -m pip install 'swanlab[dashboard]==0.7.20'
fi

read -r -s -p '输入你自己的 SwanLab API Key，按回车继续 ' SWANLAB_API_KEY
printf '\n'
export SWANLAB_API_KEY
export SWANLAB_MODE=cloud
unset SWANLAB_WORKSPACE  # 使用这个 API Key 对应的个人工作空间
```

从 SwanLab 网页上的用户设置获取 API Key。在自己的 Linux 账号下已通过 `"$viz/bin/swanlab" login` 登录时，可以跳过上面的密钥输入和导出。多人共用同一个 Linux 账号时，同一账号下的进程仍共享系统权限。

保留现有的训练配置和参数，在 `tasks/vla/train_lingbotvla.py` 的启动参数末尾、日志重定向之前加上这两项：

```bash
--train.use_swanlab true --train.swanlab_python "$viz/bin/python"
```

启动成功后，打开训练日志中 `SwanLab run:` 后的实验链接。也可以登录 SwanLab 网站，在个人工作空间打开 `lingbot-vla-v2` 项目，按训练输出目录名找到实验。第一个优化器步完成后，`training/loss` 显示总损失，`training/vla_loss` 显示动作预测损失，`training/lr` 和 `training/grad_norm` 分别显示学习率和梯度范数。多卡训练由全局 rank 0 每个优化器步记录一次。
