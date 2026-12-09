#!/usr/bin/env bash
# 只加载现有ROS环境，然后运行客户端。缺省preview，不启动驱动、不移动底座。
set -e
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source /opt/ros/jazzy/setup.bash
source "${X5_WORKSPACE:-/home/arx/Arx_Lift2s/Src/LIFT/ARX_X5/ROS2/X5_ws}/install/setup.bash"
# 当前现场驱动与相机使用137；SSH非交互会话不会读取.bashrc中的设置。
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-137}"
exec "${ROBOT_PYTHON:-/home/arx/wjb/DP_Project/.venv/bin/python}" -B "$SCRIPT_DIR/robot_client.py" "$@"
