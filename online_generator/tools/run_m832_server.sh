#!/usr/bin/env bash
# 从长期 Git 工作区启动，使用容器内已有的 Newton 环境。
set -euo pipefail
mode="${1:?请选择 check、perf、preflight、start、status、pause 或 eval}"
shift
root="$(cd "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)"
host="${M832_SERVER_ROOT:-/home/lpz/ljy/workspace}"
container="${M832_CONTAINER:-MySuperMimic}"
session="${M832_TMUX:-roban-m832}"
gpu="${M832_GPU:-6}"
out="$host/results/m8_3_2"
case "$mode" in
  status)
    if [[ -f "$out/train.exitcode" ]]; then cat "$out/train.exitcode"; fi
    if docker exec "$container" tmux has-session -t "$session" 2>/dev/null; then
      echo "$session 正在运行"
    else
      echo "$session 当前无训练会话"
    fi
    exit 0 ;;
  pause) exec docker exec "$container" tmux send-keys -t "$session" C-c ;;
esac
[[ "$root" == "$host/"* && "$(git -C "$root" branch --show-current)" == feature-m8.3 ]] ||
  { echo '需要在服务器挂载中的 feature-m8.3 Git 工作区执行'; exit 2; }
git -C "$root" diff --quiet
git -C "$root" diff --cached --quiet
commit="$(git -C "$root" rev-parse --short HEAD)"
[[ "$gpu" == 6 || "$gpu" == 1 ]] || { echo '请输入已获授权的物理 GPU 编号'; exit 2; }
uuid="$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)"
[[ "$uuid" == GPU-* ]] || { echo "未找到物理 GPU $gpu"; exit 2; }
compute_apps="$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)"
if [[ "$mode" != check && -n "$compute_apps" ]]; then
  echo "物理 GPU $gpu 当前被占用"
  exit 2
fi
repo="/workspace/ljy/${root#"$host/"}"
dest=/workspace/ljy/results/m8_3_2
runtime=/workspace/ljy/runtime
inputs="$dest/inputs"
python=/opt/isaaclab-venv/bin/python
default_cpus=0-7
if [[ "$gpu" == 6 ]]; then default_cpus=64-71; fi
cpus="${M832_CPUSET:-$default_cpus}"
vars=("CUDA_VISIBLE_DEVICES=$uuid" "M832_PERF=${M832_PERF:-}" "TORCHINDUCTOR_COMPILE_THREADS=2" "M832_COMMIT=$commit" "M832_GPU=$gpu" "M832_CPUSET=$cpus" "PYTHONPATH=$repo/online_generator:$repo:$runtime/MySupermimic"
      "M77_M76_OUTPUT=$runtime/m7_6" "M77_TASK_CONTRACT=$runtime/roban_task_contract.pt"
      "SUPERMIMIC_ROBOT=roban" "ROBAN_REFERENCE_REVISION=F" "PYTHONDONTWRITEBYTECODE=1"
      "OMP_NUM_THREADS=1" "MKL_NUM_THREADS=1" "OPENBLAS_NUM_THREADS=1" "MUJOCO_GL=egl"
      "XDG_CACHE_HOME=/workspace/ljy/cache/m832" "WARP_CACHE_PATH=/workspace/ljy/cache/m832/warp")
run=(docker exec -i --workdir "$repo/online_generator" "$container" env "${vars[@]}" taskset -c "$cpus" "$python" -u)
for needed in "$out/inputs/wm_pretraining/wm_a_dense.pt" "$out/inputs/wm_pretraining/wm_b_sparse.pt" \
              "$out/inputs/wm_validation/fixed_windows.pt" "$host/runtime/roban_task_contract.pt"; do
  [[ -r "$needed" ]] || { echo "缺少 $needed"; exit 2; }
done
batch="${M832_BATCH:-512}"
if [[ "$mode" == perf ]]; then
  if docker exec "$container" tmux has-session -t "$session" 2>/dev/null; then
    echo "正式训练运行中，跳过性能测试"
    exit 2
  fi
  exec "${run[@]}" -m roban_motion.m832_perf --inputs "$inputs" --output "${dest}_perf" --batch "$batch" "$@"
fi
[[ "$batch" == 512 || "$batch" == 256 ]] || { echo '正式批量支持 B512 或 B256'; exit 2; }
case "$mode" in
  check)
    "${run[@]}" -m roban_motion.m832_training --output "$dest" --inputs "$inputs" --check-assets
    "${run[@]}" - "$inputs" <<'PY'
from pathlib import Path
import sys
import torch
from roban_motion.m832_learner import config
from roban_motion.m83_trainer import resolve_source_checkpoint

assert torch.cuda.device_count() == 1
root = Path(sys.argv[1])
cfg, _ = config("A_dense")
assert cfg["training"]["wm_window"] == 8 and cfg["training"]["horizon"] == 16
ck = torch.load(resolve_source_checkpoint(cfg), map_location="cpu", weights_only=True, mmap=True)
assert ck["progress"]["joint"] == 3000
for path in (root / "wm_pretraining").glob("*.pt"):
    assert torch.load(path, map_location="cpu", weights_only=True, mmap=True)["physics_clock"] == "8x2.5ms"
fixture = torch.load(root / "wm_validation/fixed_windows.pt", map_location="cpu", weights_only=True, mmap=True)
assert fixture["terrain"]["active"].shape[0] == 32 and fixture["critic"]["sparse"].shape[-1] == 68
print("已检查单卡、M7.6 J3000、W8/H16 和独立验证集")
PY
    echo "Commit $commit，物理 GPU $gpu，批量 $batch，CPU $cpus" ;;
  preflight)
    for group in A_dense B_sparse C_sparse_cut; do
      "${run[@]}" -m roban_motion.m832_training --inputs "$inputs" --output "$dest" --batch "$batch" --benchmark "$group" "$@"
    done ;;
  start)
    for group in A_dense B_sparse C_sparse_cut; do
      test -s "$out/server_preflight/${group}_B$batch.csv" || { echo "请先完成 B$batch 三组短预检"; exit 2; }
    done
    python3 - "$out/server_preflight" "$batch" "$gpu" "$cpus" "${M832_PERF:-}" <<'PY'
import csv
from pathlib import Path
import sys

folder, batch = Path(sys.argv[1]), sys.argv[2]
for group in ("A_dense", "B_sparse", "C_sparse_cut"):
    with (folder / f"{group}_B{batch}.csv").open() as stream:
        row = next(csv.DictReader(stream))
    if float(row["peak_vram_mib"]) >= 22000 or float(row["valid_tps"]) <= 0:
        raise SystemExit(f"{group} 短预检余量不足，请核对 B256")
    if (row["physical_gpu"], row["cpu_set"]) != tuple(sys.argv[3:5]):
        raise SystemExit(f"{group} 短预检的物理卡或 CPU 绑定与当前配置不符")
    if row.get("perf", "") != sys.argv[5]:
        raise SystemExit(f"{group} 短预检的性能开关与当前配置不符")
PY
    if docker exec "$container" tmux has-session -t "$session" 2>/dev/null; then
      echo "会话 $session 已存在"
      exit 2
    fi
    printf -v cmd '%q ' env "${vars[@]}" taskset -c "$cpus" "$python" -u -m roban_motion.m832_training \
      --inputs "$inputs" --output "$dest" --batch "$batch" "$@"
    printf -v launch 'cd %q && %s >>%q 2>&1; rc=$?; printf "%%s\\n" "$rc" >%q; exit "$rc"' \
      "$repo/online_generator" "$cmd" "$dest/train.log" "$dest/train.exitcode"
    printf 'running\n' > "$out/train.exitcode"
    if ! docker exec "$container" tmux new-session -d -s "$session" "$launch"; then
      printf 'launcher_failed\n' > "$out/train.exitcode"
      exit 2
    fi
    echo "$session 物理 GPU $gpu B$batch，日志 $out/train.log" ;;
  eval) exec "${run[@]}" -m roban_motion.m832_eval --output "$dest" "$@" ;;
  *) exit 2 ;;
esac
