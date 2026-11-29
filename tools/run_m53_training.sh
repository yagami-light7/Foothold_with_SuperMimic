#!/usr/bin/env bash
# 复用 M5.2 的 Docker、tmux 和故障恢复入口，使用独立的 M5.3 配置与目录。
set -euo pipefail
export SUPERMIMIC_M5_PROFILE=m53
exec bash "$(dirname "${BASH_SOURCE[0]}")/run_m52_training.sh" "$@"
