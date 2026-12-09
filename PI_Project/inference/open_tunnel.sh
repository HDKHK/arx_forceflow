#!/usr/bin/env bash
# 在机器人端运行，参数为训练服务器 SSH 用户名、地址和端口。
set -e

if [ "$#" -ne 3 ]; then
    echo "用法：bash open_tunnel.sh <服务器用户名> <服务器地址> <SSH端口>"
    exit 1
fi

SERVER_USER="$1"
SERVER_HOST="$2"
SERVER_PORT="$3"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$SCRIPT_DIR/runtime"
SOCKET="$SCRIPT_DIR/runtime/tunnel.sock"

if ssh -S "$SOCKET" -O check "$SERVER_USER@$SERVER_HOST" 2>/dev/null; then
    echo "推理 SSH 隧道已在运行。"
    exit 0
fi

exec ssh -M -S "$SOCKET" -fNT -p "$SERVER_PORT" \
    -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 -o ServerAliveCountMax=3 \
    -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile="$SCRIPT_DIR/runtime/known_hosts" \
    -L 127.0.0.1:10093:127.0.0.1:10093 "$SERVER_USER@$SERVER_HOST"
