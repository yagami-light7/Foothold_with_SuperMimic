#!/usr/bin/env bash
set -euo pipefail

# M6.4 沿用 Roban 的容器、tmux 与 SwanLab 启动入口。
exec env ROBAN_TRAIN_PROFILE=64 bash "$(dirname -- "${BASH_SOURCE[0]}")/run_m61_training.sh" "$@"
