#!/usr/bin/env bash
# 共享原 Newton 镜像。正式任务使用文件锁，另保留退出状态和聚合指标。
set -euo pipefail
root="$(cd "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
peer="$(cd "$root/../MySupermimic" && pwd)"
output="$root/outputs/m7_4"
cache=/tmp/roban-m73-cache
mode="${1:?请选择 generator、flat、zero、smoke、train、start 或 status}"
shift
mkdir -p "$output" "$cache"
case "$mode" in
  generator|flat|zero|smoke|train)
    project=/workspace/Foothold/Humanoid_Online_Motion_Generator
    mimic=/workspace/Foothold/MySupermimic
    assets="$(cd "$root/../PMT/library/model/roban_s22_0901" && pwd)"
    run=(--rm --network none --gpus "device=${M74_GPU:-0}" --shm-size=2g --user "$(id -u):$(id -g)"
       --mount "type=bind,src=$root,dst=$project,readonly"
       --mount "type=bind,src=$peer,dst=$mimic,readonly"
       --mount "type=bind,src=$assets,dst=/workspace/Foothold/PMT/library/model/roban_s22_0901,readonly"
       --mount "type=bind,src=$output,dst=$project/outputs/m7_4"
       --mount "type=bind,src=$cache,dst=/tmp/m73"
       --env "PYTHONPATH=$project:$mimic" --env SUPERMIMIC_ROBOT=roban --env ROBAN_REFERENCE_REVISION=F
       --env PYTHONDONTWRITEBYTECODE=1 --env OMP_NUM_THREADS=1 --env OPENBLAS_NUM_THREADS=1
       --env XDG_CACHE_HOME=/tmp/m73 --env WARP_CACHE_PATH=/tmp/m73/warp --workdir "$project" --entrypoint python)
    if [[ "$mode" == train ]]; then run+=(--name roban-m74-training); fi
    exec docker run "${run[@]}" "${M74_IMAGE:-supermimic:latest}" -u -m roban_motion.m7_4 "$mode" "$@"
    ;;
  start)
    if command -v tmux >/dev/null; then
      printf -v launch '%q ' "$root/tools/run_m74_training.sh" worker "$@"
      tmux new-session -d -s roban-m74 "$launch"
    else
      setsid -f bash "$root/tools/run_m74_training.sh" worker "$@" </dev/null >/dev/null 2>&1
    fi
    ;;
  worker)
    exec 9>"$output/.train.lock"
    flock -n 9 || exit 1
    printf '%s\n' "$$" >"$output/train.pid"
    printf 'running\n' >"$output/train.exitcode"
    set +e
    (
      exec 9>&-
      py="$peer/.venv-swanlab/bin/python"
      "$py" "$root/roban_motion/m73_swanlab.py" "$output" --milestone M7.4 ||
        "$py" "$root/roban_motion/m73_swanlab.py" "$output" --milestone M7.4 --mode offline
    ) </dev/null >>"$output/swanlab.log" 2>&1 &
    bash "$root/tools/run_m74_training.sh" train "$@" >>"$output/train.log" 2>&1
    code=$?
    printf '%s\n' "$code" >"$output/train.exitcode"
    exit "$code"
    ;;
  status)
    [[ ! -s "$output/train.exitcode" ]] || cat "$output/train.exitcode"
    [[ ! -s "$output/train.log" ]] || tail -5 "$output/train.log"
    [[ ! -s "$output/swanlab_run_id" ]] || cat "$output/swanlab_run_id"
    ;;
  *) exit 2 ;;
esac
