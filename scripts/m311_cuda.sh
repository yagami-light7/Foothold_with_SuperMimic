#!/usr/bin/env bash
# 独立运行 M3.11。仅将本轮输出写入容器的可写挂载。
set -euo pipefail
cd "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
device="${M311_DEVICE:-cuda:0}"
stage="${1:-all}"
if [[ "$#" -gt 0 ]]; then shift; fi
case "$stage" in
  rollout|rollouts)
    listed=$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader,nounits)
    if [[ -n "$listed" ]]; then
      printf 'GPU 正有计算进程，待其结束后运行 M3.11。\n%s\n' "$listed" >&2
      exit 1
    fi
    mkdir -p outputs/m3_11
    parent="$(dirname -- "$PWD")"
    if [[ "$stage" == rollout ]]; then
      count="${1:-16}"
      if [[ "$#" -gt 0 ]]; then shift; fi
      command=(python -m roban_motion.m311_rollout --device cuda:0 --num-envs "$count" "$@")
    else
      # 同一容器保存短测试之间的编译缓存，退出后自动移除。
      command=(bash -c 'for count in 16 64 256; do python -m roban_motion.m311_rollout --device cuda:0 --num-envs "$count" "$@" || exit; done' m311 "$@")
    fi
    docker run --rm --network none --gpus device=0 --shm-size=1g --user "$(id -u):$(id -g)" \
      --mount "type=bind,src=$parent,dst=/work,readonly" \
      --mount "type=bind,src=$PWD/outputs/m3_11,dst=/work/$(basename -- "$PWD")/outputs/m3_11" \
      -w "/work/$(basename -- "$PWD")" -e PYTHONPATH=/work/MySupermimic -e SUPERMIMIC_ROBOT=roban \
      -e M311_CONTAINER_GPU_IDLE_CHECKED=1 -e WARP_CACHE_PATH=/tmp/m311-warp \
      -e PYTORCH_KERNEL_CACHE_PATH=/tmp/m311-torch -e OPENBLAS_NUM_THREADS -e OMP_NUM_THREADS \
      supermimic:latest "${command[@]}"
    ;;
  all)
    .venv/bin/python -m roban_motion.m3_11 --stage gpu-all --device "$device" "$@"
    bash scripts/m311_cuda.sh rollouts
    .venv/bin/python -m roban_motion.m3_11 --stage figures
    ;;
  *)
    .venv/bin/python -m roban_motion.m3_11 --stage "$stage" --device "$device" "$@"
    ;;
esac
