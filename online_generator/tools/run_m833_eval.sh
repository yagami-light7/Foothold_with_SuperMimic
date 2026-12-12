#!/usr/bin/env bash
# 终评独立运行，渲染与归档不阻塞训练。
set -euo pipefail
exec "$(dirname "$0")/run_m833_server.sh" eval
