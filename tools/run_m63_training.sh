#!/usr/bin/env bash
set -euo pipefail

# 沿用 Roban 容器、GPU 互斥检查和训练会话。
exec env ROBAN_TRAIN_PROFILE=63 bash "$(dirname -- "${BASH_SOURCE[0]}")/run_m61_training.sh" "$@"
