#!/usr/bin/env bash
# 复用固定仿真镜像，只挂载本阶段输出目录为可写。
set -euo pipefail
cd "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export WARP_CACHE_PATH="${WARP_CACHE_PATH:-/tmp/roban-m313-warp}"
stage="${1:-cpu}"
if (( $# )); then shift; fi
device="${M313_DEVICE:-cuda:0}"
card="${M313_GPU_INDEX:-0}"

idle() {
  if ps -eo args | awk '/^bash .*tools\/run_m51_training.sh _supervise/ {busy=1} END {exit !busy}'; then
    printf 'M5.1 调度器仍在运行。\n' >&2
    return 1
  fi
  if ps -eo args | awk '/^([^ ]+\/)?python[^ ]* .* -m supermimic\.integration\.m51_evaluation final/ {busy=1} END {exit !busy}'; then
    printf 'M5.1 最终评估正在使用 GPU。\n' >&2
    return 1
  fi
  local compute
  compute="$(nvidia-smi -i "$card" --query-compute-apps=pid --format=csv,noheader,nounits)"
  if [[ -n "$compute" ]]; then
    printf 'GPU 已有计算进程 %s。\n' "$compute" >&2
    return 1
  fi
}

host() {
  .venv/bin/python -u -m roban_motion.m3_13 "$@"
}

sim() {
  local selected="$1"
  shift
  local parent="${PWD%/*}" folder="${PWD##*/}"
  local -a resources=()
  if [[ "$selected" == cuda* ]]; then
    idle
    resources+=(--gpus "device=$card" -e NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics)
  else
    resources+=(-e CUDA_VISIBLE_DEVICES=)
  fi
  local cache=/tmp/roban-m313-container-warp
  mkdir -p outputs/m3_13 "$cache"
  docker run --rm --network none "${resources[@]}" --shm-size=1g --user "$(id -u):$(id -g)" \
    --mount "type=bind,src=$parent,dst=/work,readonly" \
    --mount "type=bind,src=$PWD/outputs/m3_13,dst=/work/$folder/outputs/m3_13" \
    --mount "type=bind,src=$cache,dst=/tmp/m313-warp" \
    -w "/work/$folder" -e PYTHONPATH=/work/MySupermimic -e SUPERMIMIC_ROBOT=roban \
    -e M313_CONTAINER_IDLE_CHECKED=1 -e WARP_CACHE_PATH=/tmp/m313-warp \
    -e PYTORCH_KERNEL_CACHE_PATH=/tmp/m313-torch -e PYTHONDONTWRITEBYTECODE \
    -e MUJOCO_GL=egl \
    -e OPENBLAS_NUM_THREADS -e OMP_NUM_THREADS supermimic:latest \
    bash -ec 'mkdir -p "$PYTORCH_KERNEL_CACHE_PATH"; exec python -u -m roban_motion.m3_13 "$@"' m313 \
    "$@" --device "$selected"
}

case "$stage" in
  --dry-run)
    host --help
    .venv/bin/python -c 'from roban_motion.m313_support import configuration; print(configuration())'
    if command -v nvidia-smi >/dev/null; then
      nvidia-smi -i "$card" --query-gpu=name,driver_version,memory.total,memory.used --format=csv
      idle
    fi
    ;;
  cpu)
    host temporal --device cpu "$@"
    host quality --device cpu "$@"
    sim cpu cache "$@"
    sim cpu snapshot --update-stride 128 --learning-batch 16 "$@"
    ;;
  gpu)
    idle
    host temporal --device "$device" "$@"
    host benchmark --device "$device" "$@"
    host quality --device "$device" "$@"
    ;;
  paired)
    for run_mode in debug training; do
      sim "$device" rollout --envs 256 --steps 30 --mode "$run_mode" --profile
    done
    sim "$device" rollout --envs 256 --steps 420 --mode debug --profile
    for n in 256 512 1024; do
      sim "$device" rollout --envs "$n" --steps 420 --mode training --profile
    done
    ;;
  profile)
    sim "$device" rollout --envs 256 --steps 30 --mode debug --profile --trace-steps 3 "$@"
    sim "$device" rollout --envs 256 --steps 420 --mode training --profile "$@"
    ;;
  long)
    sim "$device" rollout --envs 256 --steps 10000 --mode training --stress --dynamic --update-stride 100 --groups R0 R2 "$@"
    ;;
  lifecycle)
    sim "$device" hybrid --envs 32 --steps 1536 --ratios .5 --learning-batch 16 \
      --stress --dynamic --update-stride 100 --verify-save "$@"
    ;;
  smoke)
    for n in 8 32 64 256; do
      sim "$device" hybrid --envs "$n" --steps 32 --ratios .5 --learning-batch 8 --verify-save "$@"
    done
    sim "$device" hybrid --envs 64 --steps 420 --learning-batch 16 --verify-save "$@"
    ;;
  all)
    bash "$0" cpu
    bash "$0" gpu
    bash "$0" paired
    bash "$0" long
    bash "$0" lifecycle
    bash "$0" closed
    bash "$0" smoke
    host figures
    ;;
  snapshot) sim "$device" snapshot --update-stride 128 --learning-batch 16 "$@" ;;
  cache|rollout|hybrid|closed|pilot) sim "$device" "$stage" "$@" ;;
  temporal|benchmark|quality) host "$stage" --device "$device" "$@" ;;
  *) host "$stage" "$@" ;;
esac
