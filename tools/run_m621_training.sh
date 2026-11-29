#!/usr/bin/env bash
set -euo pipefail

# 共用 Roban 容器、GPU 探测和 tmux 生命周期。
exec env ROBAN_TRAIN_PROFILE=621 bash "$(dirname -- "${BASH_SOURCE[0]}")/run_m61_training.sh" "$@"
