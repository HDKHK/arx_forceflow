# ARX / LeRobot π0 两机推理

服务器使用 LeRobot π0 检查点生成动作，机器人端通过 ROS2 读取两路 RGB 图像及右臂状态，并通过 WebSocket 访问推理服务。动作是 6 个绝对关节目标（弧度）与 1 个夹爪目标（采集原始单位）。

## 启动推理服务

在训练服务器上按任务选择检查点和文本：

```bash
cd /home/wjb/PI_Project/inference
bash run_server.sh \
  --checkpoint ../runs/pi0_expert_whiteboard_smooth64/checkpoints/004500/pretrained_model \
  --task "Pick up the whiteboard eraser and wipe the writing off the whiteboard." \
  --device cuda:0
```

检查点路径为示例，选择实际存在的权重。服务默认监听 `127.0.0.1:10093`，启动时严格加载权重并预热。日志中的 `horizon` 由检查点的 `chunk_size` 决定，`inference_steps` 由检查点配置决定，也可用 `--inference-steps` 指定。

## 机器人端连接

按现场环境配置 `run_robot.sh` 的 ROS 工作空间和 Python 路径。运行隧道脚本时填写训练服务器的 SSH 用户名、地址和端口。启动机器人驱动和相机后，在机器人端执行：

```bash
cd /home/arx/wjb/PI_Project/inference
bash open_tunnel.sh <服务器用户名> <服务器地址> <SSH端口>
bash run_robot.sh preview --strategy first --action-steps 8 \
  --noise-mode fixed --seed 42 --max-chunks 3 --max-seconds 20
```

`preview` 只读观测和模拟目标，不发送控制命令。`execute` 会向右臂发布真实目标。执行前应核对机器人初始状态、动作范围及夹爪范围。按 Ctrl+C 停止客户端，实体急停使用机器人急停装置。

## 动作策略

`--strategy first` 每次同步获取观测并请求完整动作序列，然后依次使用前 `--action-steps N` 个目标，再进行下一次推理。N 默认为 1，范围为 1 到当前服务返回的 `horizon`。例如，32 步检查点允许 1～32，64 步检查点允许 1～64。这个参数控制执行多少步，模型仍会生成完整序列。

`--interpolate` 对每个目标进行五次插值，六个关节和夹爪一起过渡。默认每个目标过渡 0.3 秒，名义频率 30 Hz，可分别用 `--interpolation-duration` 和 `--interpolation-hz` 调整。插值前仍检查完整目标的跳变。控制频率不等于模型推理频率，发送目标也不表示机械臂已经到位。

`--strategy queue` 使用时间队列，`--plan-steps` 控制使用的预测长度，默认为 32，不能超过服务端 `horizon`。队列根据计划时间过滤过期目标，推理与发令并行。

## 常用参数

- `--noise-mode fixed --seed 42` 每次用相同种子生成初始噪声。选 `random` 则每次请求使用不同种子。
- `--max-seconds` 限制运行时长，`--max-chunks` 限制请求的动作块数量，默认 0 表示不按动作块数量限制。
- `--max-joint-step-deg` 和 `--max-gripper-step` 分别限制相邻目标变化，默认 3° 和 0.3 夹爪原始单位。
- `--gripper-range` 控制夹爪目标范围，默认 `-3.4 0.0`，应按任务和实际夹爪设置。
- 默认输出位于机器人端 `inference/runs`，包含事件和结果摘要。

服务端读取检查点中的归一化参数处理观测并反归一化动作。机器人端将两路图像直接缩放到 240×320，编码为 RGB PNG。训练、部署应使用相同的数据和动作约定。
