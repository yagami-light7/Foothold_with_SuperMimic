#!/usr/bin/env bash
# 在已部署的 M7.7 容器运行分组实验，各组有独立持久目录。
set -euo pipefail
here="$(cd "$(dirname -- "$0")" && pwd -P)"
command="${1:?请选择 preflight、start、status、finish 或 diagnostics}"
shift
group="${1:-A}"
if (($#)); then shift; fi
case "$group" in
  A) name=a_rollout_fixed ;;
  B) name=b_history_balanced ;;
  C) name=c_history_balanced_low_lr ;;
  *) printf '实验组必须为 A、B 或 C\n' >&2; exit 2 ;;
esac
host="${M77_SERVER_WORKSPACE:-/home/lpz/ljy/workspace}"
workspace="${M77_CONTAINER_WORKSPACE:-/workspace/ljy}"
repo="${M77_REPO_DIR:-$workspace/MySupermimic}"
container="${M77_CONTAINER:-MySuperMimic}"
if [[ "${M77_IN_CONTAINER:-0}" != 1 ]]; then
  case "$command" in
    status)
      out="$host/results/m7_7_1/$name"
      test -f "$out/train.exitcode"
      cat "$out/train.exitcode"
      tail -n 10 "$out/train.log"
      exit
      ;;
    start)
      train_key="TRAIN_GPU_$group"
      export TRAIN_GPU="${!train_key:-${TRAIN_GPU:-}}"
      test -n "$TRAIN_GPU" || { printf '请指定 TRAIN_GPU_%s\n' "$group" >&2; exit 2; }
      export EVAL_GPU="${EVAL_GPU:-$TRAIN_GPU}"
      mkdir -p "$host/results/m7_7_1/$name"
      vars=("TRAIN_GPU=$TRAIN_GPU" "EVAL_GPU=$EVAL_GPU" "M77_GPU_AUTHORIZED=${M77_GPU_AUTHORIZED:-0}"
            "M77_CONTAINER=$container" "M77_REPO_DIR=$repo" "M77_CONTAINER_WORKSPACE=$workspace"
            "M77_SERVER_WORKSPACE=$host" "M771_SWAN_PYTHON=${M771_SWAN_PYTHON:-}")
      if command -v tmux >/dev/null 2>&1; then
        printf -v launch '%q ' env "${vars[@]}" bash "$here/run_m771_training.sh" worker "$group" "$@"
        exec tmux new-session -d -s "roban-m771-$group" "$launch"
      fi
      exec setsid -f env "${vars[@]}" bash "$here/run_m771_training.sh" worker "$group" "$@" </dev/null
      ;;
  esac
  envs=()
  for key in TRAIN_GPU GENERATOR_GPU EVAL_GPU M77_GPU_AUTHORIZED M771_SWAN_PYTHON; do
    if [[ -v "$key" ]]; then envs+=(--env "$key"); fi
  done
  if [[ "$command" == worker ]]; then
    exec >>"$host/results/m7_7_1/$name/train.log" 2>&1
    if docker exec --user 1009:1009 --env M77_IN_CONTAINER=1 --env "M77_CONTAINER_WORKSPACE=$workspace" \
        --env "M77_REPO_DIR=$repo" "${envs[@]}" "$container" \
        bash "$repo/online_generator/tools/run_m771_training.sh" "$command" "$group" "$@"; then
      exit 0
    else
      code=$?
      out="$host/results/m7_7_1/$name"
      # 容器在写状态前失败时，由宿主记录退出码。
      [[ -f "$out/train.exitcode" && "$(cat "$out/train.exitcode")" != running ]] ||
        printf '%s\n' "$code" >"$out/train.exitcode"
      exit "$code"
    fi
  fi
  exec docker exec --user 1009:1009 --env M77_IN_CONTAINER=1 --env "M77_CONTAINER_WORKSPACE=$workspace" \
    --env "M77_REPO_DIR=$repo" "${envs[@]}" "$container" \
    bash "$repo/online_generator/tools/run_m771_training.sh" "$command" "$group" "$@"
fi

export M771_OUTPUT_DIR="$workspace/results/m7_7_1"
export M771_HISTORICAL="$workspace/results/m7_7"
export M77_OUTPUT_DIR="$M771_OUTPUT_DIR"
export M77_SERVER_SCRIPT="$here/m77_server_setup.sh"
export M771_EVAL_WRAPPER="$here/run_m771_training.sh"
export M771_GIT_COMMIT="$(git -C "$repo" rev-parse HEAD)"
out="$M771_OUTPUT_DIR/$name"
case "$command" in
  preflight)
    bash "$M77_SERVER_SCRIPT" layout
    bash "$M77_SERVER_SCRIPT" on-gpu train bash "$here/run_m771_preflight.sh" boundary
    bash "$M77_SERVER_SCRIPT" on-gpu train bash "$here/run_m771_preflight.sh" smoke --batch 512
    bash "$M77_SERVER_SCRIPT" on-gpu train bash "$here/run_m771_preflight.sh" integrity --batch 512
    bash "$M77_SERVER_SCRIPT" on-gpu generator bash "$here/run_m771_preflight.sh" lifecycle --batch 8
    ;;
  eval-worker)
    # 独立评估卡由本实验的子进程串行复用。同卡评估沿用训练进程租用。
    if [[ "${EVAL_GPU:-0}" != "${TRAIN_GPU:-0}" ]]; then
      exec flock -w 1800 "$workspace/cache/m77/m771-eval-${EVAL_GPU:-0}.lock" \
        bash "$M77_SERVER_SCRIPT" on-gpu eval "$@"
    fi
    exec bash "$M77_SERVER_SCRIPT" on-gpu eval "$@"
    ;;
  worker)
    mkdir -p "$out"
    exec 9>"$out/.train.lock"
    flock -n 9
    printf 'running\n' >"$out/train.exitcode"
    printf '%s\n' "$$" >"$out/train.pid"
    export M771_SERVER_TRAINING=1
    trap 'code=$?; printf "%s\n" "$code" >"$out/train.exitcode"' EXIT
    bash "$M77_SERVER_SCRIPT" layout
    swan="${M771_SWAN_PYTHON:-$workspace/cache/m77/swan/bin/python}"
    if [[ -x "$swan" ]]; then
      (
        "$swan" "$here/../roban_motion/m73_swanlab.py" "$out" --milestone M7.7.1 --name "M771-$name" ||
        "$swan" "$here/../roban_motion/m73_swanlab.py" "$out" --milestone M7.7.1 --name "M771-$name" --mode offline
      ) >>"$out/swanlab.log" 2>&1 9>&- &
    fi
    bash "$M77_SERVER_SCRIPT" on-gpu train bash "$here/run_m771_preflight.sh" train --batch 512 --experiment "$group" "$@"
    ;;
  finish) exec bash "$M77_SERVER_SCRIPT" on-gpu eval bash "$here/run_m771_preflight.sh" final --batch 32 "$@" ;;
  diagnostics) exec bash "$M77_SERVER_SCRIPT" on-gpu eval bash "$here/run_m771_preflight.sh" diagnostics "$@" ;;
  *) exit 2 ;;
esac
