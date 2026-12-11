#!/usr/bin/env bash
# 在原服务器 Git 工作区中运行独立最终评估。
set -euo pipefail
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/run_m832_server.sh" eval "$@"
