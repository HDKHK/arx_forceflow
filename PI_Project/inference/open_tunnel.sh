#!/usr/bin/env bash
# 在机器人执行。交互输入服务器SSH密码，不在文件中保存密码。
# 后台转发本机10093到GPU服务器127.0.0.1:10093；不会接触ROS。
set -e
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$SCRIPT_DIR/runtime"
SOCKET="$SCRIPT_DIR/runtime/tunnel.sock"
if ssh -S "$SOCKET" -O check ${SERVER_USER:-your-user}@${SERVER_HOST:-your-server} 2>/dev/null; then
    echo "推理SSH隧道已在运行。"
    exit 0
fi
exec ssh -M -S "$SOCKET" -fNT -p 7002 \
    -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 -o ServerAliveCountMax=3 \
    -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile="$SCRIPT_DIR/runtime/known_hosts" \
    -L 127.0.0.1:10093:127.0.0.1:10093 ${SERVER_USER:-your-user}@${SERVER_HOST:-your-server}
