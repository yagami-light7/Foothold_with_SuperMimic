#!/usr/bin/env bash
# 本地 RTX 4060 (8 GB) M7.7.1-Perf 性能基准、Profile、等价性与稳定性验证入口。
set -euo pipefail
root="$(cd "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
workspace="$(cd "$root/.." && pwd -P)"
foothold="$(dirname -- "$workspace")"
output="${M771_PERF_OUTPUT_DIR:-$root/outputs/m7_7_1_perf}"
historical="${M771_HISTORICAL:-$root/outputs/m7_7}"
peer="${M77_PEER_DIR:-$foothold/MySupermimic}"
history="${M77_HISTORY_OUTPUTS:-$foothold/Humanoid_Online_Motion_Generator/outputs}"
assets="${M77_PMT_ASSETS:-$foothold/PMT/library/model/roban_s22_0901}"
cache="${M77_CACHE_DIR:-${TMPDIR:-/tmp}/roban-m77-cache}"
mkdir -p "$output/profiles" "$cache/inductor"
project=/workspace/Foothold/Humanoid_Online_Motion_Generator
mimic=/workspace/Foothold/MySupermimic

env_args=()
for key in M771_PERF_GPU_COVERAGE M771_PERF_HMAP_FP32 M771_PERF_BPTT M771_PERF_WM \
           M771_PERF_GENERATOR M771_PERF_FUSED_OPT M771_PERF_ASYNC_CLIP \
           M771_PERF_TORCH_THREADS M771_PERF_CPUSET OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS; do
  if [[ -v "$key" ]]; then
    env_args+=(--env "$key=${!key}")
  fi
done

entry=(python -u -m roban_motion.m771_perf --output /m771_perf --historical /m77 "$@")
if [[ -n "${M771_PERF_CPUSET:-}" ]]; then
  entry=(taskset -c "$M771_PERF_CPUSET" "${entry[@]}")
fi

exec docker run --rm --network none --gpus "device=${M77_GPU:-0}" --shm-size=2g --user "$(id -u):$(id -g)" \
  --mount "type=bind,src=$root,dst=$project,readonly" \
  --mount "type=bind,src=$peer,dst=$mimic,readonly" \
  --mount "type=bind,src=$workspace/supermimic,dst=$mimic/supermimic,readonly" \
  --mount "type=bind,src=$workspace/configs,dst=$mimic/configs,readonly" \
  --mount "type=bind,src=$assets,dst=/workspace/Foothold/PMT/library/model/roban_s22_0901,readonly" \
  --mount "type=bind,src=$history,dst=$project/outputs,readonly" \
  --mount "type=bind,src=$root/outputs/m7_6,dst=/m76,readonly" \
  --mount "type=bind,src=$historical,dst=/m77,readonly" \
  --mount "type=bind,src=$output,dst=/m771_perf" \
  --mount "type=bind,src=$cache,dst=/cache" \
  --env "PYTHONPATH=$project:$mimic" \
  --env SUPERMIMIC_ROBOT=roban --env ROBAN_REFERENCE_REVISION=F \
  --env M77_M76_OUTPUT=/m76 \
  --env M77_TASK_CONTRACT=/m77/deployment/roban_task_contract.pt \
  --env PYTHONDONTWRITEBYTECODE=1 \
  --env "OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}" \
  --env "OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}" \
  --env "MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}" \
  --env XDG_CACHE_HOME=/cache --env WARP_CACHE_PATH=/cache/warp \
  --env TORCHINDUCTOR_CACHE_DIR=/cache/inductor --env CUDA_CACHE_PATH=/cache/cuda \
  --env TRITON_CACHE_DIR=/cache/triton --env HOME=/cache \
  "${env_args[@]}" \
  --workdir "$project" --entrypoint "${entry[0]}" \
  "${M77_IMAGE:-supermimic:latest}" "${entry[@]:1}"
