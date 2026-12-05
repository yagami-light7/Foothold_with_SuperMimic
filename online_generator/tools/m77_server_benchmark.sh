#!/usr/bin/env bash
# 相同有效样本预算和 Replay 长度。记录各批量的成功及失败状态。
set -euo pipefail
here="$(cd "$(dirname -- "$0")" && pwd -P)"
if [[ "${M77_IN_CONTAINER:-0}" != 1 ]]; then exec bash "$here/m77_server_setup.sh" benchmark "$@"; fi
batches=(256 512 1024 2048)
if [[ "${1:-}" == --include-4096 ]]; then batches=(4096); fi
ok=0
for b in "${batches[@]}"; do
  code=0
  bash "$here/m77_server_setup.sh" on-gpu train bash "$here/run_m77_training.sh" benchmark --batch "$b" --steps 32 || code=$?
  if ((code == 0)); then
    ok=1
  else
    "$M77_PYTHON" - "$b" "$code" <<'PY'
import os,sys
from pathlib import Path
from roban_motion.m72_bridge import merge_results
file=Path(os.environ["M77_OUTPUT_DIR"])/"preflight/benchmark.csv"
row=dict(batch=int(sys.argv[1]),steps=32,affinity=os.getenv("M77_BENCH_TAG","default"),status=f"exit_{sys.argv[2]}")
merge_results(file,[row],("batch","steps","affinity"))
PY
  fi
done
((ok))
