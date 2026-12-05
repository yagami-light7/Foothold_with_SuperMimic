#!/usr/bin/env bash
# 共享原 Newton 镜像。正式任务使用文件锁，另保留退出状态和聚合指标。
set -euo pipefail
root="$(cd "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
workspace="$root"
if [[ -d "$root/../supermimic/integration" ]]; then
  workspace="$(cd "$root/.." && pwd -P)"
fi
foothold="$(dirname -- "$workspace")"
peer="${M76_PEER_DIR:-$foothold/MySupermimic}"
history="${M76_HISTORY_OUTPUTS:-$foothold/Humanoid_Online_Motion_Generator/outputs}"
output="${M76_OUTPUT_DIR:-$root/outputs/m7_6}"
cache=/tmp/roban-m73-cache
mode="${1:?请选择 baseline、smoke、train、final、render、report、finish、start 或 status}"
shift
case "$mode" in
  baseline|smoke|train|final|render)
    mkdir -p "$output" "$cache"
    output="$(cd "$output" && pwd -P)"
    peer="$(cd "$peer" && pwd -P)"
    history="$(cd "$history" && pwd -P)"
    project=/workspace/Foothold/Humanoid_Online_Motion_Generator
    mimic=/workspace/Foothold/MySupermimic
    assets="$(cd "$foothold/PMT/library/model/roban_s22_0901" && pwd -P)"
    run=(--rm --network none --gpus "device=${M76_GPU:-0}" --shm-size=2g --user "$(id -u):$(id -g)"
       --mount "type=bind,src=$root,dst=$project,readonly"
       --mount "type=bind,src=$peer,dst=$mimic,readonly"
       --mount "type=bind,src=$assets,dst=/workspace/Foothold/PMT/library/model/roban_s22_0901,readonly"
       --mount "type=bind,src=$history,dst=$project/outputs,readonly"
       --mount "type=bind,src=$root/outputs/m7_5,dst=$project/outputs/m7_5,readonly"
       --mount "type=bind,src=$output,dst=/m76"
       --mount "type=bind,src=$cache,dst=/tmp/m73"
       --env "PYTHONPATH=$project:$mimic" --env SUPERMIMIC_ROBOT=roban --env ROBAN_REFERENCE_REVISION=F
       --env "MUJOCO_GL=${M76_RENDER_GL:-egl}" --env PYTHONDONTWRITEBYTECODE=1 --env OMP_NUM_THREADS=1 --env OPENBLAS_NUM_THREADS=1
       --env XDG_CACHE_HOME=/tmp/m73 --env WARP_CACHE_PATH=/tmp/m73/warp --workdir "$project" --entrypoint python)
    if [[ "$workspace" != "$root" ]]; then
      # 用当前分支的运行时代码与配置，历史环境提供模型、资产和实验输入。
      run+=(--mount "type=bind,src=$workspace/supermimic,dst=$mimic/supermimic,readonly"
            --mount "type=bind,src=$workspace/configs,dst=$mimic/configs,readonly")
    fi
    if [[ "$mode" == train ]]; then run+=(--name roban-m76-training); fi
    if [[ "$mode" == render ]]; then run+=(--env NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics); fi
    exec docker run "${run[@]}" "${M76_IMAGE:-supermimic:latest}" -u -m roban_motion.m7_6 "$mode" --output /m76 "$@"
    ;;
  report)
    exec python3 "$root/roban_motion/m76_report.py" "$output" "$root/docs/report/m7.6_report.md"
    ;;
  finish)
    bash "$root/tools/run_m76_training.sh" final "$@"
    bash "$root/tools/run_m76_training.sh" render
    bash "$root/tools/run_m76_training.sh" report
    ;;
  start)
    if command -v tmux >/dev/null; then
      printf -v launch '%q ' "$root/tools/run_m76_training.sh" worker "$@"
      tmux new-session -d -s roban-m76 "$launch"
    else
      setsid -f bash "$root/tools/run_m76_training.sh" worker "$@" </dev/null >/dev/null 2>&1
    fi
    ;;
  worker)
    mkdir -p "$output"
    exec 9>"$output/.train.lock"
    flock -n 9 || exit 1
    printf 'M7.6 启动｜%s\n' "$(date '+%F %T %Z')" >>"$output/train.log"
    printf '%s\n' "$$" >"$output/train.pid"
    printf 'running\n' >"$output/train.exitcode"
    set +e
    (
      exec 9>&-
      py="$peer/.venv-swanlab/bin/python"
      "$py" "$root/roban_motion/m73_swanlab.py" "$output" --milestone M7.6 ||
        "$py" "$root/roban_motion/m73_swanlab.py" "$output" --milestone M7.6 --mode offline
    ) </dev/null >>"$output/swanlab.log" 2>&1 &
    bash "$root/tools/run_m76_training.sh" train "$@" >>"$output/train.log" 2>&1
    code=$?
    if [[ "$code" == 0 ]]; then
      printf 'M7.6 开始独立评估和视频生成｜%s\n' "$(date '+%F %T %Z')" >>"$output/train.log"
      bash "$root/tools/run_m76_training.sh" finish >>"$output/train.log" 2>&1
      code=$?
    fi
    printf '%s\n' "$code" >"$output/train.exitcode"
    exit "$code"
    ;;
  status)
    if [[ -z "${M76_OUTPUT_DIR:-}" && ! -s "$output/train.exitcode" ]]; then
      output="$history/m7_6"
    fi
    if [[ ! -s "$output/train.exitcode" ]]; then
      printf 'M7.6 暂无训练状态（%s）\n' "$output"
      exit 0
    fi
    state="$(cat "$output/train.exitcode")"
    printf '%s\n' "$state"
    if [[ "$state" == running && -e "$output/train.pid" && ! "$output/train.log" -nt "$output/train.pid" ]]; then
      printf '本次训练正在启动，等待进程输出。\n'
    elif [[ -s "$output/train.log" ]]; then
      # 状态只显示最近一次启动的日志，旧故障仍保存在原始日志里。
      awk '/^M7\.6 启动｜/ {n=0} {lines[n++%5]=$0}
           END {for (i=(n>5?n-5:0); i<n; i++) print lines[i%5]}' "$output/train.log"
    fi
    [[ ! -s "$output/swanlab_run_id" ]] || cat "$output/swanlab_run_id"
    ;;
  *) exit 2 ;;
esac
