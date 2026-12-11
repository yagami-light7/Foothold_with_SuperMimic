#!/usr/bin/env bash
# 复用现有 Isaac Lab 容器，按用户授权的物理卡隔离预检和手动训练。
set -euo pipefail
mode="${1:?请选择 check、preflight、start 或 status}"
shift
root="$(cd "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)"
host="${M831_SERVER_ROOT:-/home/lpz/ljy/workspace}"
workspace=/workspace/ljy
container="${M831_CONTAINER:-MySuperMimic}"
gpu="${M831_GPU:-1}"
session="${M831_TMUX:-roban-m831}"
out="$host/results/m8_3_1"
repo="$workspace/${root#"$host/"}"
[[ "$root" == "$host/"* ]] || { echo "源码须位于已有容器挂载 $host 下"; exit 2; }
[[ "$mode" == status ]] && {
  [[ ! -f "$out/train.exitcode" ]] || cat "$out/train.exitcode"
  if docker exec "$container" tmux has-session -t "$session" 2>/dev/null; then
    echo "$session 正在运行"
  else
    echo "$session 当前无训练会话"
  fi
  exit 0
}
[[ "$gpu" == 1 ]] || { echo "本轮授权的是服务器物理 GPU 1"; exit 2; }
uuid="$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)"
[[ "$uuid" == GPU-* && -z "$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)" ]] ||
    { echo "物理 GPU $gpu 正被占用或没有有效 UUID"; exit 2; }

mkdir -p "$out" "$host/cache/m831"
for p in runtime/history/m3_10/fixed_prior/periodic_prior.npz runtime/m7_6/checkpoints/best_unified_final.pt runtime/roban_task_contract.pt; do
  test -r "$host/$p"
done
link() {
  if [[ ! -e "$1" && ! -L "$1" ]]; then ln -sr -- "$2" "$1"; fi
  [[ "$(realpath -e "$1")" == "$(realpath -e "$2")" ]]
}
mkdir -p "$root/assets/roban" "$root/library"
link "$root/online_generator/outputs" "$host/runtime/history"
link "$root/PMT" "$host/runtime/PMT"
link "$root/MySupermimic" "$host/runtime/MySupermimic"
link "$root/assets/roban/usd" "$host/runtime/MySupermimic/assets/roban/usd"
link "$root/library/model" "$host/runtime/MySupermimic/library/model"

commit="${M831_COMMIT:-$(git -C "$root" log -1 --format=%h 2>/dev/null || cat "$root/.m831_commit")}"
cache="$workspace/cache/m831"
dest="$workspace/results/m8_3_1"
env_args=(--env "CUDA_VISIBLE_DEVICES=$uuid" --env "M831_COMMIT=$commit"
          --env "PYTHONPATH=$repo/online_generator:$repo:$workspace/runtime/MySupermimic"
          --env "M77_M76_OUTPUT=$workspace/runtime/m7_6" --env "M77_TASK_CONTRACT=$workspace/runtime/roban_task_contract.pt"
          --env SUPERMIMIC_ROBOT=roban --env ROBAN_REFERENCE_REVISION=F --env PYTHONDONTWRITEBYTECODE=1
          --env OMP_NUM_THREADS=1 --env MKL_NUM_THREADS=1 --env OPENBLAS_NUM_THREADS=1
          --env "XDG_CACHE_HOME=$cache" --env "WARP_CACHE_PATH=$cache/warp" --env "CUDA_CACHE_PATH=$cache/cuda"
          --env "MUJOCO_GL=${M831_RENDER_GL:-egl}")
if [[ -n "${M831_SWAN_MODE:-}" ]]; then env_args+=(--env "M831_SWAN_MODE=$M831_SWAN_MODE"); fi
batch_args=(taskset -c "${M831_CPUSET:-0-7}")
run=(docker exec -i "${env_args[@]}" --workdir "$repo/online_generator" "$container")
python=/opt/isaaclab-venv/bin/python
if [[ "$mode" == preflight ]]; then
  mkdir -p "$out/server_preflight"
  {
    echo "Commit $commit"
    nvidia-smi -i "$gpu" --query-gpu=name,memory.total,driver_version --format=csv,noheader
    nvidia-smi topo -m | awk 'NR==1 || /^GPU1[[:space:]]/'
    "${run[@]}" "${batch_args[@]}" "$python" -c 'import torch, warp, newton, os; print(torch.__version__, torch.version.cuda, warp.__version__, getattr(newton,"__version__","unknown")); print("CPU", sorted(os.sched_getaffinity(0)))'
  } >"$out/server_preflight/system.txt"
  exec "${run[@]}" "${batch_args[@]}" "$python" -u -m roban_motion.m831_diagnostics preflight --output "$dest/server_preflight" "$@"
fi
batch="${M831_BATCH:-}"
batch="$(python3 - "$out/server_preflight/preflight/preflight_benchmark.csv" "$batch" <<'PY'
import csv,sys
from collections import defaultdict
grouped=defaultdict(list)
with open(sys.argv[1]) as f:
    for row in csv.DictReader(f):
        grouped[int(row["batch"])].append(row)
# 每次更新至少需要推进一个完整 Newton 向量批，以原 UTD 目标 640 转移/轮约束正式批量。
ok=[(min(float(r["valid_tps"]) for r in rs),b) for b,rs in grouped.items()
    if b <= 640 and (not sys.argv[2] or b == int(sys.argv[2]))
    and len(rs)==3 and all(r["status"]=="OK" and float(r["peak_vram_mib"]) < 22_000 for r in rs)]
if not ok:
    raise SystemExit("需要一档通过 A/B/C 配对预检且符合每轮采样目标的批量")
print(max(ok)[1])
PY
)"
for p in wm_pretraining/wm_a_dense.pt wm_pretraining/wm_b_sparse.pt wm_validation/fixed_windows.pt; do
  test -r "$out/$p"
done
if [[ "$mode" == check || "$mode" == start ]]; then
  "${run[@]}" "${batch_args[@]}" "$python" - "$dest" <<'PY'
from importlib.util import find_spec
import os
from pathlib import Path
import sys
import torch

from roban_motion.m83_trainer import load_m83_cfg, resolve_source_checkpoint

dest = Path(sys.argv[1])
assert torch.cuda.device_count() == 1
checkpoint = resolve_source_checkpoint(load_m83_cfg("A_dense")[0])
assert torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)["progress"]["joint"] == 3000
for name in ("wm_a_dense.pt", "wm_b_sparse.pt"):
    wm = torch.load(dest / "wm_pretraining" / name, map_location="cpu", weights_only=True, mmap=True)
    assert wm["physics_clock"] == "8x2.5ms"
fixed = torch.load(dest / "wm_validation/fixed_windows.pt", map_location="cpu", weights_only=True, mmap=True)
assert (fixed["windows"]["lengths"] >= 32).any() and fixed["protect_steps"] >= 32
assert fixed["terrain"]["active"].shape[0] == 32
if os.getenv("M831_SWAN_MODE") and find_spec("swanlab") is None:
    raise RuntimeError("容器 Python 中未安装 swanlab，请安装后启用或使用 CSV 记录")
print("公共权重、物理时钟、固定 H32 验证集和单卡可见性检查通过")
PY
fi
if [[ "$mode" == check ]]; then
  echo "Commit $commit，物理 GPU $gpu，训练批量 $batch，CPU ${M831_CPUSET:-0-7}"
  exit 0
fi
if [[ "$mode" == start ]]; then
  # tmux 在已运行的容器内持久在线。只有用户显式执行 start 才进入正式训练。
  exports=()
  for ((i=1; i<${#env_args[@]}; i+=2)); do exports+=("${env_args[i]}"); done
  printf -v line '%q ' env "${exports[@]}" "${batch_args[@]}" "$python" -u -m roban_motion.m831_training --output "$dest" --batch "$batch" "$@"
  printf -v cdline 'cd %q && ' "$repo/online_generator"
  printf -v command '%s%s >> %q 2>&1; rc=$?; printf "%%s\\n" "$rc" > %q; exit "$rc"' "$cdline" "$line" "$dest/train.log" "$dest/train.exitcode"
  if "${run[@]}" tmux has-session -t "$session" 2>/dev/null; then
    echo "会话 $session 已存在"
    exit 2
  fi
  printf 'running\n' >"$out/train.exitcode"
  if ! "${run[@]}" tmux new-session -d -s "$session" "$command"; then
    printf 'launcher_failed\n' >"$out/train.exitcode"
    exit 2
  fi
  echo "会话 $session，物理 GPU $gpu，训练批量 $batch，日志 $out/train.log"
else
  exit 2
fi
