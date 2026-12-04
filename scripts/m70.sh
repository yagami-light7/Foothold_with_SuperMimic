#!/usr/bin/env bash
# M7.0 验收、落脚可视化与平地压力测试。
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export XDG_CACHE_HOME="${XDG_CACHE_HOME_M70:-/tmp/roban-m70-cache}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$XDG_CACHE_HOME/matplotlib}"
export WARP_CACHE_PATH="${WARP_CACHE_PATH:-$XDG_CACHE_HOME/warp}"
mkdir -p "$XDG_CACHE_HOME/torch/kernels"
exec .venv/bin/python -u -m roban_motion.m7_0 "$@"
