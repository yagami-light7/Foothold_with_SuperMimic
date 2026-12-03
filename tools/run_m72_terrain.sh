#!/usr/bin/env bash
# SuperMimic 独立验收入口，实测输出写回 M7.2，不写历史模型。
set -euo pipefail
here="$(cd "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
root_default="$(cd "$here/.." && pwd)"
if [[ -d "$root_default/roban_motion" ]]; then
  generator="$root_default"
else
  generator="$root_default/../Humanoid_Online_Motion_Generator"
fi
generator="$(cd "${M72_GENERATOR_ROOT:-$generator}" && pwd)"
mimic="$(cd "${M72_SUPERMIMIC_ROOT:-$generator/../MySupermimic}" && pwd)"
if [[ ${1:-} == --container ]]; then
  shift
  output="$generator/outputs/m7_2"
  cache="/tmp/roban-m72-container"
  assets="$(cd "$generator/../PMT/library/model/roban_s22_0901" && pwd)"
  mkdir -p "$output" "$cache"
  location=/workspace/Foothold/Humanoid_Online_Motion_Generator
  peer=/workspace/Foothold/MySupermimic
  options=(--rm --network none --gpus "device=${M72_GPU:-0}" --shm-size=2g
    --user "$(id -u):$(id -g)"
    --mount "type=bind,src=$generator,dst=$location,readonly"
    --mount "type=bind,src=$mimic,dst=$peer,readonly"
    --mount "type=bind,src=$assets,dst=/workspace/Foothold/PMT/library/model/roban_s22_0901,readonly"
    --mount "type=bind,src=$output,dst=$location/outputs/m7_2"
    --mount "type=bind,src=$cache,dst=/tmp/m72"
    --env "PYTHONPATH=$location:$peer" --env SUPERMIMIC_ROBOT=roban --env ROBAN_REFERENCE_REVISION=F
    --env PYTHONDONTWRITEBYTECODE=1 --env OMP_NUM_THREADS=1 --env OPENBLAS_NUM_THREADS=1
    --env XDG_CACHE_HOME=/tmp/m72 --env WARP_CACHE_PATH=/tmp/m72/warp
    --workdir "$location" --entrypoint python)
  exec docker run "${options[@]}" "${M72_IMAGE:-supermimic:latest}" -u -m roban_motion.m72_bridge "$@"
fi
isaac="${M72_ISAAC_ROOT:-$generator/../../Toolbox/IsaacLab_3_0}"
export SUPERMIMIC_ROBOT=roban ROBAN_REFERENCE_REVISION=F
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export XDG_CACHE_HOME="${XDG_CACHE_HOME_M72:-/tmp/roban-m72-cache}"
export WARP_CACHE_PATH="${WARP_CACHE_PATH:-/tmp/roban-m71-cache/warp}"
export PYTHONPATH="$generator:$mimic${PYTHONPATH:+:$PYTHONPATH}"
for dir in "$isaac"/source/*; do
  if [[ -d "$dir" ]]; then export PYTHONPATH="$PYTHONPATH:$dir"; fi
done
cd "$mimic"
exec "$generator/.venv/bin/python" -u -m roban_motion.m72_bridge "$@"
