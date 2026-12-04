#!/usr/bin/env bash
# M7.1 统一入口，缓存留在临时目录。
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
export PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export XDG_CACHE_HOME="${XDG_CACHE_HOME_M71:-/tmp/roban-m71-cache}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$XDG_CACHE_HOME/matplotlib}"
export WARP_CACHE_PATH="${WARP_CACHE_PATH:-$XDG_CACHE_HOME/warp}"
export MUJOCO_GL="${MUJOCO_GL:-osmesa}"
mkdir -p "$XDG_CACHE_HOME/torch/kernels"
exec .venv/bin/python -u -m roban_motion.m7_1 "$@"
