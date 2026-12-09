# ARX LeRobot π0 训练与推理

本项目使用 LeRobot π0 训练右臂策略。训练服务器接收 Zarr，转换为 LeRobotDataset；机器人通过 ROS2 采集两路图像和右臂状态，使用 SSH 隧道访问服务器推理服务。

## 环境与文件

项目不包含数据、模型权重及 Python 环境。服务器已有环境可复用 `/home/wjb/PI_Project/.venv`。历史环境采用 Python 3.12 与 LeRobot 源码版本 `45a0756dfda4010eef6c0bfb2a95c5dd23c03fc6`。该服务器的 LeRobot 目录没有 Git 元数据，历史运行使用的源码存在项目环境依赖，单凭版本号尚不能保证新环境与原环境完全一致。

需要单独准备 `lerobot/pi0_base` 权重、PaliGemma tokenizer 及对应访问权限。修改配置中的数据、权重、预处理脚本和输出路径。现有 `configs/whiteboard_smooth64.yaml` 是白板任务示例，`data_preprocess` 包含原始预处理脚本。

## 数据准备

修改配置中的 `preparation.sources`、`smoothed_low_dim_dir`、`smooth_script`、`cut_script`、`source_zarr`、`dataset_root` 和任务描述。将 `smooth_script` 和 `cut_script` 指向仓库内 `data_preprocess` 里的脚本绝对路径。

```bash
cd /home/wjb/PI_Project
.venv/bin/python -B data_preprocess/prepare_collections.py \
  --config configs/whiteboard_smooth64.yaml \
  --joint-filter gaussian --joint-windows 59 59 59 59 59 59
.venv/bin/python -B run.py convert --config configs/whiteboard_smooth64.yaml
```

转换目标需不存在。平滑后按配置的比例裁剪首尾静止段，保留原轨迹划分，训练帧计算状态和动作的均值、标准差。输入为当前观测，动作标签从同一行开始；64 步配置预测 64 个 7 维绝对动作目标。转换报告会写入数据目录。

## 训练、续训与评估

```bash
cd /home/wjb/PI_Project
PI_PROJECT_CONFIG="$PWD/configs/whiteboard_smooth64.yaml" bash start_training.sh --check-only
PI_PROJECT_CONFIG="$PWD/configs/whiteboard_smooth64.yaml" bash start_training.sh
```

配置示例为三卡、每卡 batch 32、BF16、训练动作专家、10,000 步，每 500 步验证和保存。请先确认 GPU 及磁盘容量。

```bash
.venv/bin/python -B run.py train --config configs/whiteboard_smooth64.yaml \
  --resume-checkpoint runs/pi0_expert_whiteboard_smooth64/checkpoints/004500
.venv/bin/python -B run.py evaluate --config configs/whiteboard_smooth64.yaml \
  --checkpoint runs/pi0_expert_whiteboard_smooth64/checkpoints/004500/pretrained_model
```

续训需保留检查点中的 `pretrained_model` 和 `training_state`。离线动作评估不等于实机成功率。

## 两机推理

在服务器端启动，按实际任务替换权重路径与任务文本：

```bash
cd /home/wjb/PI_Project/inference
bash run_server.sh --checkpoint ../runs/pi0_expert_whiteboard_smooth64/checkpoints/004500/pretrained_model \
  --task "Pick up the whiteboard eraser and wipe the writing off the whiteboard." --device cuda:0
```

在机器人端准备 ROS2 Jazzy、ARX X5 工作空间及 Python 环境，检查 `run_robot.sh` 的 ROS 工作空间、Python 路径和 ROS_DOMAIN_ID。将 `open_tunnel.sh` 中的服务器地址改为实际地址，建立隧道并预览：

```bash
cd /home/arx/wjb/PI_Project/inference
bash open_tunnel.sh
bash run_robot.sh preview --strategy first --action-steps 8 \
  --interpolate --interpolation-duration 0.1 --interpolation-hz 30 \
  --noise-mode fixed --seed 44 --max-seconds 10
```

`preview` 仅预览。需要实机运动时将 `preview` 改为 `execute`，先确认机器人初始姿态、夹爪范围和环境。插值时长针对每个动作目标，`Ctrl+C` 停止客户端，实体急停使用机器人急停装置。更多参数见 `inference/README.md`，其中部分实验数字对应早期 32 步权重。
