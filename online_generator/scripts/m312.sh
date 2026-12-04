#!/usr/bin/env bash
# 运行独立 M3.12 实验，复用原模型、参考与仿真镜像。
set -euo pipefail
cd "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export WARP_CACHE_PATH="${WARP_CACHE_PATH:-/tmp/roban-m312-warp}"
mode="${1:-all}"
if (( $# )); then shift; fi
device="${M312_DEVICE:-cuda:0}"
card="${M312_GPU_INDEX:-0}"

host() {
  .venv/bin/python -u -m roban_motion.m3_12 "$@"
}

render() {
  MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LIBGL_ALWAYS_SOFTWARE=1 host render
}

sim() {
  local listed parent folder
  listed="$(nvidia-smi -i "$card" --query-compute-apps=pid --format=csv,noheader,nounits)"
  if [[ -n "$listed" ]]; then
    printf 'GPU 正有计算进程，M3.12 暂停仿真阶段。\n%s\n' "$listed" >&2
    return 1
  fi
  parent="$(dirname -- "$PWD")"
  folder="$(basename -- "$PWD")"
  mkdir -p outputs/m3_12
  docker run --rm --network none --gpus "device=$card" --shm-size=1g --user "$(id -u):$(id -g)" \
    --mount "type=bind,src=$parent,dst=/work,readonly" \
    --mount "type=bind,src=$PWD/outputs/m3_12,dst=/work/$folder/outputs/m3_12" \
    -w "/work/$folder" -e PYTHONPATH=/work/MySupermimic -e SUPERMIMIC_ROBOT=roban \
    -e M312_CONTAINER_GPU_IDLE_CHECKED=1 -e WARP_CACHE_PATH=/tmp/m312-warp \
    -e PYTORCH_KERNEL_CACHE_PATH=/tmp/m312-torch -e PYTHONDONTWRITEBYTECODE \
    -e OPENBLAS_NUM_THREADS -e OMP_NUM_THREADS supermimic:latest \
    bash -ec 'mkdir -p "$PYTORCH_KERNEL_CACHE_PATH"; exec "$@"' m312 "$@"
}

cpu() {
  export CUDA_VISIBLE_DEVICES=""
  host audit
  host precision
  host quality
  PYTHONPATH=../MySupermimic .venv/bin/python -m roban_motion.m312_rollout features
  PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest
}

gpu() {
  host solvers --device "$device"
  host precision --device "$device"
  host profile --device "$device" --batches 16
  host benchmark --device "$device"
  host scheduling --device "$device"
  host quality --device "$device"
  host large-sample --device "$device"
  host demo --device "$device"
  host comparison --device "$device"
  host dynamics
  render
}

curobo() {
  local source toolkit
  source="${M312_CUROBO_ROOT:-../../Toolbox/curobo_humanoid}"
  toolkit="${CUDA_HOME:-$(.venv/bin/python -c 'from pathlib import Path; import nvidia; print(next((Path(x)/"cu13" for x in nvidia.__path__ if (Path(x)/"cu13/include/nvrtc.h").is_file()), ""))')}"
  if [[ ! -d "$source/curobo" || ! -f "$toolkit/include/nvrtc.h" ]]; then
    printf '请通过 M312_CUROBO_ROOT 和 CUDA_HOME 指定本地 cuRobo V2 与 NVRTC 头文件。\n' >&2
    return 1
  fi
  CUDA_HOME="$toolkit" PYTHONPATH="$source${PYTHONPATH:+:$PYTHONPATH}" host curobo --device "$device" "$@"
}

rollouts() {
  sim bash -ec '
    if [[ "$1" == 16 ]]; then
      python -u -m roban_motion.m312_rollout rollout --num-envs 16 --steps 30 --commands G3 --save-smoke
    fi
    for n in 64 256; do
      python -u -m roban_motion.m312_rollout rollout --num-envs "$n" --steps 30 --commands G1
    done
    python -u -m roban_motion.m312_rollout rollout --num-envs 256 --steps 420 --commands G1 --groups R0 R2 --audit-stride 10
    python -u -m roban_motion.m312_rollout rollout --num-envs 64 --steps 420 --commands G3 --groups R2 --audit-stride 10
    python -u -m roban_motion.m312_rollout closed --steps 260
  ' m312 "${1:-16}"
}

case "$mode" in
  cpu) (cpu) ;;
  gpu) gpu ;;
  curobo) curobo "$@" ;;
  rollout|closed) sim python -u -m roban_motion.m312_rollout "$mode" "$@" ;;
  rollouts) rollouts "$@" ;;
  render) render ;;
  all)
    (cpu)
    gpu
    rollouts
    host figures
    curobo
    ;;
  *) host "$mode" "$@" ;;
esac
