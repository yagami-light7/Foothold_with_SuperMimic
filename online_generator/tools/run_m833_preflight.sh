#!/usr/bin/env bash
# 全部短测都丢弃权重，正式训练从旧 A final 重新加载。
set -euo pipefail
server="$(dirname "$0")/run_m833_server.sh"
"$server" initial
"$server" physics
for cards in 1 2; do
  for batch in 512 1024; do
    "$server" bench "$cards" "$batch"
  done
done
