#!/usr/bin/env bash
# 从原验证镜像运行有限的工程验收，使用新的独立输出路径。
set -euo pipefail
here="$(cd "$(dirname -- "$0")" && pwd -P)"
root="$(dirname -- "$here")"
export M77_MODULE=roban_motion.m7_7_1
export M77_OUTPUT_DIR="${M771_OUTPUT_DIR:-$root/outputs/m7_7_1}"
exec bash "$here/run_m77_training.sh" "$@"
