#!/usr/bin/env bash
# 冻结容器运行 M7.3。长任务保留日志和退出状态，训练与 SwanLab 分进程。
set -euo pipefail
mimic="$(cd "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
root="$(cd "${M73_GENERATOR_ROOT:-$mimic/../Humanoid_Online_Motion_Generator}" && pwd)"
output="$mimic/outputs/m7_3"
cache=/tmp/roban-m73-cache
mode="${1:?请选择 generator、smoke、eval-smoke、train、start、status 或 worker}"
shift
mkdir -p "$output" "$cache"
case "$mode" in
  generator|smoke|eval-smoke|train)
    project=/workspace/Foothold/Humanoid_Online_Motion_Generator
    peer=/workspace/Foothold/MySupermimic
    assets="$(cd "$root/../PMT/library/model/roban_s22_0901" && pwd)"
    docker_options=(--rm --network none --gpus "device=${M73_GPU:-0}" --shm-size=2g
      --user "$(id -u):$(id -g)"
      --mount "type=bind,src=$root,dst=$project,readonly"
      --mount "type=bind,src=$mimic,dst=$peer,readonly"
      --mount "type=bind,src=$assets,dst=/workspace/Foothold/PMT/library/model/roban_s22_0901,readonly"
      --mount "type=bind,src=$output,dst=$peer/outputs/m7_3"
      --mount "type=bind,src=$cache,dst=/tmp/m73"
      --env "PYTHONPATH=$project:$peer" --env SUPERMIMIC_ROBOT=roban --env ROBAN_REFERENCE_REVISION=F
      --env PYTHONDONTWRITEBYTECODE=1 --env OMP_NUM_THREADS=1 --env OPENBLAS_NUM_THREADS=1
      --env XDG_CACHE_HOME=/tmp/m73 --env WARP_CACHE_PATH=/tmp/m73/warp
      --workdir "$project" --entrypoint python)
    if [[ "$mode" == train ]]; then docker_options+=(--name roban-m73-training); fi
    exec docker run "${docker_options[@]}" "${M73_IMAGE:-supermimic:latest}" -u -m roban_motion.m7_3 "$mode" "$@"
    ;;
  start)
    if [[ -s "$output/train.pid" ]] && kill -0 "$(<"$output/train.pid")" 2>/dev/null; then
      echo 'M7.3 已在运行'; exit 1
    fi
    if command -v tmux >/dev/null; then
      printf -v command '%q ' "$mimic/tools/run_m73_training.sh" worker "$@"
      tmux new-session -d -s roban-m73 "$command"
    else
      setsid -f "$mimic/tools/run_m73_training.sh" worker "$@" </dev/null >/dev/null 2>&1
    fi
    ;;
  worker)
    exec 9>"$output/.train.lock"
    flock -n 9 || exit 1
    printf '%s\n' "$$" >"$output/train.pid"
    printf 'running\n' >"$output/train.exitcode"
    set +e
    # 监控单独运行，只发送聚合数值；网络错误不会打断训练。
    (
      exec 9>&-
      py="$mimic/.venv-swanlab/bin/python"
      "$py" "$root/roban_motion/m73_swanlab.py" "$output" ||
        "$py" "$root/roban_motion/m73_swanlab.py" "$output" --mode offline
    ) </dev/null >>"$output/swanlab.log" 2>&1 &
    "$mimic/tools/run_m73_training.sh" train "$@" >>"$output/train.log" 2>&1
    code=$?
    printf '%s\n' "$code" >"$output/train.exitcode"
    exit "$code"
    ;;
  status)
    [[ ! -s "$output/train.exitcode" ]] || cat "$output/train.exitcode"
    [[ ! -s "$output/train.log" ]] || tail -4 "$output/train.log"
    [[ ! -s "$output/swanlab_run_id" ]] || cat "$output/swanlab_run_id"
    ;;
  *) exit 2 ;;
esac
