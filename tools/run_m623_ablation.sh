#!/usr/bin/env bash
set -euo pipefail

# 复用 Roban CUDA 容器与 GPU 互斥检查，在一个 tmux 会话内顺序训练。
exec env ROBAN_TRAIN_PROFILE=623 bash "$(dirname -- "${BASH_SOURCE[0]}")/run_m61_training.sh" "$@"
