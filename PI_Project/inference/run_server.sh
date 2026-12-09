#!/usr/bin/env bash
# 单GPU推理；--checkpoint、--device、--inference-steps等参数原样传给server.py。
set -e
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
exec "$SCRIPT_DIR/../.venv/bin/python" -B "$SCRIPT_DIR/server.py" "$@"
