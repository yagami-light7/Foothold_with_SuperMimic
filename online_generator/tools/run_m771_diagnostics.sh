#!/usr/bin/env bash
# 默认使用本机镜像；服务器入口显式使用已经授权的评估 GPU。
set -euo pipefail
here="$(cd "$(dirname -- "$0")" && pwd -P)"
if [[ "${1:-}" == --server ]]; then
  shift
  exec bash "$here/run_m771_training.sh" diagnostics A "$@"
fi
exec bash "$here/run_m771_preflight.sh" diagnostics "$@"
