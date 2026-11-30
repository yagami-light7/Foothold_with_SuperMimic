#!/usr/bin/env bash
set -euo pipefail

# 复用 Roban 容器、GPU 检查和独立 tmux 会话。
exec env ROBAN_TRAIN_PROFILE=622 bash "$(dirname -- "${BASH_SOURCE[0]}")/run_m61_training.sh" "$@"
