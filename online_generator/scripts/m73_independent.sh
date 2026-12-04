#!/usr/bin/env bash
# 只读挂载两套工程，评估产物单独保留在生成器输出目录。
set -euo pipefail
root="$(cd "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
peer="$(cd "$root/../MySupermimic" && pwd)"
asset="$(cd "$root/../PMT/library/model/roban_s22_0901" && pwd)"
dest="$root/outputs/m7_3/independent"
cache=/tmp/roban-m73-cache
mkdir -p "$cache" "$dest"
part="${1:?请选择 short、medium、long 或 smoke}"
shift
project=/workspace/Foothold/Humanoid_Online_Motion_Generator
mimic=/workspace/Foothold/MySupermimic
extra=()
if [[ "${1:-}" == --j5000 ]]; then
  backup="$(realpath -- "${2:?请提供 J5000 原断点的路径}")"
  test -f "$backup"
  extra=(--mount "type=bind,src=$backup,dst=/j5000.pt,readonly")
  shift 2
  set -- --j5000 /j5000.pt "$@"
fi
exec docker run --rm --network none --gpus "device=${M73_GPU:-0}" --shm-size=2g \
  --user "$(id -u):$(id -g)" \
  --mount "type=bind,src=$root,dst=$project,readonly" \
  --mount "type=bind,src=$peer,dst=$mimic,readonly" \
  --mount "type=bind,src=$asset,dst=/workspace/Foothold/PMT/library/model/roban_s22_0901,readonly" \
  --mount "type=bind,src=$dest,dst=/results" --mount "type=bind,src=$cache,dst=/tmp/m73" \
  --env "PYTHONPATH=$project:$mimic" --env SUPERMIMIC_ROBOT=roban --env ROBAN_REFERENCE_REVISION=F \
  --env PYTHONDONTWRITEBYTECODE=1 --env OMP_NUM_THREADS=1 --env OPENBLAS_NUM_THREADS=1 \
  --env XDG_CACHE_HOME=/tmp/m73 --env WARP_CACHE_PATH=/tmp/m73/warp \
  "${extra[@]}" --workdir "$project" --entrypoint python "${M73_IMAGE:-supermimic:latest}" \
  -u -m roban_motion.m73_independent /results "$part" "$@"
