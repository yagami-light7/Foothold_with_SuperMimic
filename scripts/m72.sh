#!/usr/bin/env bash
# M7.2 实验入口，设备缓存和会话输出留在临时目录。
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
export PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export XDG_CACHE_HOME="${XDG_CACHE_HOME_M72:-/tmp/roban-m72-cache}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$XDG_CACHE_HOME/matplotlib}"
export WARP_CACHE_PATH="${WARP_CACHE_PATH:-/tmp/roban-m71-cache/warp}"
export MUJOCO_GL="${MUJOCO_GL:-osmesa}"
mkdir -p "$XDG_CACHE_HOME/torch/kernels"
if [[ ${1:-} == --tmux ]]; then
  shift
  session="$1"
  shift
  command -v tmux >/dev/null || { echo "当前系统没有 tmux"; exit 1; }
  printf -v command '%q ' "$PWD/scripts/m72.sh" "$@"
  exec tmux new-session -d -s "$session" "$command"
fi
exec .venv/bin/python -u -m roban_motion.m7_2 "$@"
