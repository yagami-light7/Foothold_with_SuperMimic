#!/usr/bin/env bash
# 默认复用项目虚拟环境，也可在现成 Isaac Lab 容器中指定解释器。
set -euo pipefail
root="$(cd "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$root"
python="${M80_PYTHON:-$root/.venv/bin/python}"
module="${M80_MODULE:-roban_motion.m8_0}"
export PYTHONPATH="$root:$root/..${PYTHONPATH:+:$PYTHONPATH}"
export ROBAN_REFERENCE_REVISION=F PYTHONDONTWRITEBYTECODE=1 SUPERMIMIC_ROBOT=roban
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export WARP_CACHE_PATH="${WARP_CACHE_PATH:-${TMPDIR:-/tmp}/roban-m80-warp}"
if [[ "${1:-}" == newton && "${M80_DOCKER:-0}" == 1 ]]; then
  shift
  workspace="$(dirname -- "$root")"
  parent="$(dirname -- "$workspace")"
  project=/workspace/Foothold/Humanoid_Online_Motion_Generator
  peer=/workspace/Foothold/MySupermimic
  output="${M80_OUTPUT_DIR:-$root/outputs/m8_0}"
  stair="${M80_M74_CATALOGUE:-$root/outputs/m7_4}"
  if [[ ! -f "$stair/generator.csv" ]]; then
    stair="$parent/Humanoid_Online_Motion_Generator/outputs/m7_4"
  fi
  mkdir -p "$output" "$WARP_CACHE_PATH"
  exec docker run --rm --network none --gpus "device=${M80_GPU:-0}" --shm-size=2g --user "$(id -u):$(id -g)" \
    --mount "type=bind,src=$root,dst=$project,readonly" \
    --mount "type=bind,src=$parent/MySupermimic,dst=$peer,readonly" \
    --mount "type=bind,src=$workspace/supermimic,dst=$peer/supermimic,readonly" \
    --mount "type=bind,src=$workspace/configs,dst=$peer/configs,readonly" \
    --mount "type=bind,src=$parent/PMT/library/model/roban_s22_0901,dst=/workspace/Foothold/PMT/library/model/roban_s22_0901,readonly" \
    --mount "type=bind,src=$output,dst=/m80" --mount "type=bind,src=$WARP_CACHE_PATH,dst=/cache" \
    --mount "type=bind,src=$stair/generator.csv,dst=/m74-catalogue/generator.csv,readonly" \
    --env "PYTHONPATH=$project:$peer" --env SUPERMIMIC_ROBOT --env ROBAN_REFERENCE_REVISION \
    --env PYTHONDONTWRITEBYTECODE --env OMP_NUM_THREADS --env OPENBLAS_NUM_THREADS --env MUJOCO_GL \
    --env NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics --env XDG_CACHE_HOME=/cache \
    --env WARP_CACHE_PATH=/cache --env M80_M74_CATALOGUE=/m74-catalogue \
    --env M77_TASK_CONTRACT="$project/outputs/m7_7/deployment/roban_task_contract.pt" \
    --workdir "$project" --entrypoint python "${M80_IMAGE:-supermimic:latest}" \
    -u -m "$module" newton --output /m80 --asset-root /workspace/Foothold/PMT/library/model/roban_s22_0901 "$@"
fi
exec "$python" -u -m "$module" "$@"
