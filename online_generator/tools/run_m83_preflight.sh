#!/usr/bin/env bash
# M8.3 Phase 0/4/6 基础设施审计、梯度正确性单测与 A/B/C Preflight 性能基准入口。
set -euo pipefail
root="$(cd "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
workspace="$(cd "$root/.." && pwd -P)"
foothold="$(dirname -- "$workspace")"
output="${M83_OUTPUT_DIR:-$root/outputs/m8_3}"
peer="${M77_PEER_DIR:-$foothold/MySupermimic}"
history="${M77_HISTORY_OUTPUTS:-$foothold/Humanoid_Online_Motion_Generator/outputs}"
assets="${M77_PMT_ASSETS:-$foothold/PMT/library/model/roban_s22_0901}"
cache="${M83_CACHE_DIR:-${TMPDIR:-/tmp}/roban-m82-cache}"
entry=( -m roban_motion.m83_trainer preflight )
if [[ "${1:-}" == m831 ]]; then
  shift
  output="${M83_OUTPUT_DIR:-$root/outputs/m8_3_1}"
  entry=( -m roban_motion.m831_diagnostics )
fi
if [[ "${1:-}" == m832 ]]; then
  shift
  output="${M83_OUTPUT_DIR:-$root/outputs/m8_3_2}"
  entry=( -m roban_motion.m832_training --inputs /m832_inputs )
fi
if [[ "${1:-}" == m832-perf ]]; then
  shift
  output="${M83_OUTPUT_DIR:-$root/outputs/m8_3_2_perf}"
  entry=( -m roban_motion.m832_perf --inputs /m832_inputs )
fi
inputs="${M832_INPUT_DIR:-$root/outputs/m8_3_1}"
mkdir -p "$output" "$cache/warp" "$cache/cuda" "$cache/triton" "$cache/inductor"

project=/workspace/Foothold/Humanoid_Online_Motion_Generator
mimic=/workspace/Foothold/MySupermimic

exec docker run --rm --network none --gpus "device=${M83_GPU:-0}" --shm-size=2g --user "$(id -u):$(id -g)" \
  --mount "type=bind,src=$root,dst=$project,readonly" \
  --mount "type=bind,src=$peer,dst=$mimic,readonly" \
  --mount "type=bind,src=$workspace/supermimic,dst=$mimic/supermimic,readonly" \
  --mount "type=bind,src=$workspace/configs,dst=$mimic/configs,readonly" \
  --mount "type=bind,src=$assets,dst=/workspace/Foothold/PMT/library/model/roban_s22_0901,readonly" \
  --mount "type=bind,src=$history,dst=$project/outputs,readonly" \
  --mount "type=bind,src=$root/outputs/m7_6,dst=/m76,readonly" \
  --mount "type=bind,src=$root/outputs/m7_7,dst=/m77,readonly" \
  --mount "type=bind,src=$root/outputs/m8_3,dst=/m83_history,readonly" \
  --mount "type=bind,src=$output,dst=/m83_out" \
  --mount "type=bind,src=$inputs,dst=/m832_inputs,readonly" \
  --mount "type=bind,src=$cache,dst=/cache" \
  --env "PYTHONPATH=$project:$mimic" \
  --env SUPERMIMIC_ROBOT=roban --env ROBAN_REFERENCE_REVISION=F \
  --env "M832_PERF=${M832_PERF:-}" --env TORCHINDUCTOR_COMPILE_THREADS=2 \
  --env M77_M76_OUTPUT=/m76 \
  --env M77_TASK_CONTRACT=/m77/deployment/roban_task_contract.pt \
  --env PYTHONDONTWRITEBYTECODE=1 \
  --env "MUJOCO_GL=${M83_RENDER_GL:-egl}" --env NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics \
  --env OMP_NUM_THREADS=1 --env OPENBLAS_NUM_THREADS=1 --env MKL_NUM_THREADS=1 \
  --env XDG_CACHE_HOME=/cache --env WARP_CACHE_PATH=/cache/warp \
  --env TORCHINDUCTOR_CACHE_DIR=/cache/inductor --env CUDA_CACHE_PATH=/cache/cuda \
  --env TRITON_CACHE_DIR=/cache/triton --env HOME=/cache \
  --workdir "$project" --entrypoint python \
  "${M83_IMAGE:-supermimic:latest}" -u "${entry[@]}" --output /m83_out "$@"
