#!/usr/bin/env bash
set -euo pipefail

# 指定 M6.3.1，复用 Roban 的 CUDA 容器和训练会话入口。
exec env ROBAN_TRAIN_PROFILE=631 bash "$(dirname -- "${BASH_SOURCE[0]}")/run_m61_training.sh" "$@"
