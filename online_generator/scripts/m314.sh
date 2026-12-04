#!/usr/bin/env bash
# 在原依赖中运行生成器验收；不创建策略、Newton 环境或训练任务。
set -euo pipefail
cd "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export WARP_CACHE_PATH="${WARP_CACHE_PATH:-/tmp/roban-m314-warp}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME_M314:-/tmp/roban-m314-cache}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$XDG_CACHE_HOME/matplotlib}"
mkdir -p "$XDG_CACHE_HOME/torch/kernels"
exec .venv/bin/python -u -m roban_motion.m3_14 "$@"
