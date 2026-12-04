#!/usr/bin/env bash
# M3.14.1 统一诊断、分阶段对比、完整验收与可视化入口；支持 tmux 与断点续跑。
# 严禁修改 SuperMimic 工作区、覆盖历史 outputs/m3_14 或启动强化学习训练。
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export WARP_CACHE_PATH="${WARP_CACHE_PATH:-/tmp/roban-m3141-warp}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME_M3141:-/tmp/roban-m3141-cache}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$XDG_CACHE_HOME/matplotlib}"
mkdir -p "$XDG_CACHE_HOME/torch/kernels"

# 支持 --tmux [会话名] 参数，将长耗时验收放入后台 tmux 会话执行。
TMUX_SESSION=""
FORWARD_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --tmux)
      if [[ $# -ge 2 && "$2" != --* ]]; then
        TMUX_SESSION="$2"
        shift 2
      else
        TMUX_SESSION="roban-m3141"
        shift 1
      fi
      ;;
    --tmux=*)
      TMUX_SESSION="${1#--tmux=}"
      shift 1
      ;;
    *)
      FORWARD_ARGS+=("$1")
      shift 1
      ;;
  esac
done

if [[ -n "$TMUX_SESSION" ]]; then
  if ! command -v tmux >/dev/null 2>&1; then
    echo "错误：未找到 tmux，无法使用 --tmux 模式。" >&2
    exit 1
  fi
  if tmux has-session -t "$TMUX_SESSION" 2>/dev/null; then
    echo "错误：tmux 会话 '$TMUX_SESSION' 已存在，请先查看或更换会话名。" >&2
    exit 1
  fi
  CMD=("$ROOT/scripts/m3141.sh" "${FORWARD_ARGS[@]}")
  QUOTED_CMD="$(printf '%q ' "${CMD[@]}")"
  tmux new-session -d -s "$TMUX_SESSION" "cd $(printf '%q' "$ROOT") && $QUOTED_CMD"
  echo "已在 tmux 会话 '$TMUX_SESSION' 启动：${CMD[*]}"
  exit 0
fi

exec .venv/bin/python -u -m roban_motion.m3_14_1 "${FORWARD_ARGS[@]}"
