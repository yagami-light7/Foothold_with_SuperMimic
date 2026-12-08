#!/usr/bin/env bash
# 使用 M8.0 的虚拟环境与只读容器挂载；产物独立写入 M8.1。
set -euo pipefail
root="$(cd "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
export M80_MODULE=roban_motion.m8_1
export M80_OUTPUT_DIR="$root/outputs/m8_1"
export M80_DOCKER="${M81_DOCKER:-0}"
exec bash "$root/tools/run_m80_benchmark.sh" "$@"
