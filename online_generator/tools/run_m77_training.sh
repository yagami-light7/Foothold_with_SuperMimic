#!/usr/bin/env bash
# 本地用历史镜像及现有实验数据。容器内直接调用 Python，不嵌套 Docker。
set -euo pipefail
root="$(cd "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
workspace="$(cd "$root/.." && pwd -P)"
foothold="$(dirname -- "$workspace")"
output="${M77_OUTPUT_DIR:-$root/outputs/m7_7}"
module="${M77_MODULE:-roban_motion.m7_7}"
mode="${1:?请选择 probe、domain、stress、zero-shot、smoke、render、preflight、benchmark、start、status 或 finish}"
shift
case "$mode" in
  status|start|finish)
    exec bash "$root/tools/m77_server_setup.sh" "$mode" "$@"
    ;;
esac
if [[ "${M77_IN_CONTAINER:-0}" == 1 ]]; then
  cd "$root"
  if [[ "$mode" == final-worker ]]; then mode=finish; fi
  export SUPERMIMIC_ROBOT=roban ROBAN_REFERENCE_REVISION=F PYTHONDONTWRITEBYTECODE=1
  export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
  export MUJOCO_GL="${MUJOCO_GL:-egl}"
  exec "${M77_PYTHON:-python}" -u -m "$module" "$mode" --output "$output" "$@"
fi
peer="${M77_PEER_DIR:-$foothold/MySupermimic}"
history="${M77_HISTORY_OUTPUTS:-$foothold/Humanoid_Online_Motion_Generator/outputs}"
assets="${M77_PMT_ASSETS:-$foothold/PMT/library/model/roban_s22_0901}"
cache="${M77_CACHE_DIR:-${TMPDIR:-/tmp}/roban-m77-cache}"
mkdir -p "$output" "$cache"
project=/workspace/Foothold/Humanoid_Online_Motion_Generator
mimic=/workspace/Foothold/MySupermimic
contract=()
if [[ "$module" == roban_motion.m7_7_1 ]]; then
  contract=(--mount "type=bind,src=$root/outputs/m7_7,dst=/m77-history,readonly"
            --env M771_HISTORICAL=/m77-history)
  if [[ -f "$root/outputs/m7_7/deployment/roban_task_contract.pt" ]]; then
    contract+=(--env M77_TASK_CONTRACT=/m77-history/deployment/roban_task_contract.pt)
  fi
elif [[ -f "$output/deployment/roban_task_contract.pt" ]]; then
  contract=(--env M77_TASK_CONTRACT=/m77/deployment/roban_task_contract.pt)
fi
exec docker run --rm --network none --gpus "device=${M77_GPU:-0}" --shm-size=2g --user "$(id -u):$(id -g)" \
  --mount "type=bind,src=$root,dst=$project,readonly" \
  --mount "type=bind,src=$peer,dst=$mimic,readonly" \
  --mount "type=bind,src=$workspace/supermimic,dst=$mimic/supermimic,readonly" \
  --mount "type=bind,src=$workspace/configs,dst=$mimic/configs,readonly" \
  --mount "type=bind,src=$assets,dst=/workspace/Foothold/PMT/library/model/roban_s22_0901,readonly" \
  --mount "type=bind,src=$history,dst=$project/outputs,readonly" \
  --mount "type=bind,src=$root/outputs/m7_6,dst=/m76,readonly" \
  --mount "type=bind,src=$output,dst=/m77" --mount "type=bind,src=$cache,dst=/cache" \
  --env "PYTHONPATH=$project:$mimic" --env SUPERMIMIC_ROBOT=roban --env ROBAN_REFERENCE_REVISION=F \
  --env M77_M76_OUTPUT=/m76 "${contract[@]}" \
  --env "MUJOCO_GL=${M77_RENDER_GL:-egl}" --env NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics \
  --env PYTHONDONTWRITEBYTECODE=1 --env OMP_NUM_THREADS=1 --env OPENBLAS_NUM_THREADS=1 \
  --env XDG_CACHE_HOME=/cache --env WARP_CACHE_PATH=/cache/warp --workdir "$project" --entrypoint python \
  "${M77_IMAGE:-supermimic:latest}" -u -m "$module" "$mode" --output /m77 "$@"
