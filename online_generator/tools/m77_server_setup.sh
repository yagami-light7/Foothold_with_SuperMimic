#!/usr/bin/env bash
# 使用已经运行的 MySuperMimic 容器；容器内直接使用 Python。
set -euo pipefail
here="$(cd "$(dirname -- "$0")" && pwd -P)"
inside="${M77_IN_CONTAINER:-0}"
host="${M77_SERVER_WORKSPACE:-/home/lpz/ljy/workspace}"
workspace="${M77_CONTAINER_WORKSPACE:-/workspace/ljy}"
container="${M77_CONTAINER:-MySuperMimic}"
repo_dir="${M77_REPO_DIR:-$workspace/MySupermimic}"
root="$repo_dir/online_generator"
mode="${1:?请选择 layout、topology、preflight、benchmark、start、status 或 finish}"
shift
variables=(TRAIN_GPU GENERATOR_GPU EVAL_GPU M77_GPU_AUTHORIZED M77_CPUSET M77_NUMA_NODE
           M77_BENCH_TAG M77_SWAN_PYTHON M77_HOST_SWAN_PYTHON M77_OUTPUT_DIR
           M77_CONTAINER M77_SERVER_WORKSPACE M77_CONTAINER_WORKSPACE M77_REPO_DIR M77_PYTHON)
launch_tmux() {
  local key command log_dir
  local context=()
  for key in "${variables[@]}"; do
    if [[ -v "$key" ]]; then context+=("$key=${!key}"); fi
  done
  if command -v tmux >/dev/null 2>&1; then
    printf -v command '%q ' env "${context[@]}" bash "$here/m77_server_setup.sh" worker "$@"
    exec tmux new-session -d -s roban-m77 "$command"
  fi
  log_dir="${M77_OUTPUT_DIR:-$host/results/m7_7}"
  mkdir -p "$log_dir"
  exec setsid -f env "${context[@]}" bash "$here/m77_server_setup.sh" worker "$@" </dev/null >>"$log_dir/launcher.log" 2>&1
}
if [[ "$inside" != 1 ]]; then
  if [[ "$mode" == start ]]; then
    # 宿主机负责 tmux 和可选的 SwanLab 同步，容器只执行计算。
    launch_tmux "$@"
  fi
  sync_pid=
  if [[ "$mode" == worker && -n "${M77_HOST_SWAN_PYTHON:-}" ]]; then
    [[ -x "$M77_HOST_SWAN_PYTHON" ]]
    host_out="$host/results/m7_7"
    mkdir -p "$host_out"
    printf 'running\n' >"$host_out/train.exitcode"
    (
      "$M77_HOST_SWAN_PYTHON" "$here/../roban_motion/m73_swanlab.py" "$host_out" --milestone M7.7 ||
      "$M77_HOST_SWAN_PYTHON" "$here/../roban_motion/m73_swanlab.py" "$host_out" --milestone M7.7 --mode offline
    ) >>"$host_out/swanlab.log" 2>&1 &
    sync_pid=$!
  fi
  vars=()
  for key in "${variables[@]}"; do
    if [[ -v "$key" ]]; then vars+=(--env "$key"); fi
  done
  if [[ "$mode" == layout || "$mode" == topology ]]; then
    docker inspect --format '镜像 {{.Image}}｜共享内存字节 {{.HostConfig.ShmSize}}' "$container"
    df -h "$host" "$(docker info --format '{{.DockerRootDir}}')"
  fi
  code=0
  docker exec --user 1009:1009 --env M77_IN_CONTAINER=1 --env "M77_CONTAINER_WORKSPACE=$workspace" \
    "${vars[@]}" "$container" bash "$root/tools/m77_server_setup.sh" "$mode" "$@" || code=$?
  if [[ -n "$sync_pid" ]]; then
    if [[ "$code" != 0 && "$(cat "$host_out/train.exitcode")" == running ]]; then
      printf '%s\n' "$code" >"$host_out/train.exitcode"
    fi
    wait "$sync_pid" || true
  fi
  exit "$code"
fi

export M77_IN_CONTAINER=1 M77_PYTHON="${M77_PYTHON:-/opt/isaaclab-venv/bin/python}"
export M77_OUTPUT_DIR="${M77_OUTPUT_DIR:-$workspace/results/m7_7}"
export M77_M76_OUTPUT="$workspace/runtime/m7_6"
export M77_TASK_CONTRACT="$workspace/runtime/roban_task_contract.pt"
export PYTHONPATH="$root:$repo_dir"
export SUPERMIMIC_ROBOT=roban ROBAN_REFERENCE_REVISION=F PYTHONDONTWRITEBYTECODE=1
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export CUDA_CACHE_PATH="$workspace/cache/m77/cuda" WARP_CACHE_PATH="$workspace/cache/m77/warp"
export XDG_CACHE_HOME="$workspace/cache/m77/xdg"
export M77_SERVER_SCRIPT="$root/tools/m77_server_setup.sh"
out="$M77_OUTPUT_DIR"

link_asset() {
  local source="$1" dest="$2"
  [[ -e "$source" ]] || { printf '缺少迁移资源 %s\n' "$source" >&2; return 1; }
  if [[ ! -e "$dest" && ! -L "$dest" ]]; then ln -sr "$source" "$dest"; fi
  [[ "$(realpath -e "$source")" == "$(realpath -e "$dest")" ]] ||
    { printf '既有路径与本次迁移资源不一致 %s\n' "$dest" >&2; return 1; }
}

layout() {
  mkdir -p "$out" "$CUDA_CACHE_PATH" "$WARP_CACHE_PATH" "$XDG_CACHE_HOME" "$repo_dir/assets/roban" "$repo_dir/library"
  link_asset "$workspace/runtime/history" "$root/outputs"
  link_asset "$workspace/runtime/PMT" "$repo_dir/PMT"
  link_asset "$workspace/runtime/MySupermimic" "$repo_dir/MySupermimic"
  link_asset "$repo_dir/configs" "$workspace/runtime/MySupermimic/configs"
  link_asset "$workspace/runtime/MySupermimic/assets/roban/usd" "$repo_dir/assets/roban/usd"
  link_asset "$workspace/runtime/MySupermimic/library/model" "$repo_dir/library/model"
  [[ -w "$out" && -w "$HOME" && -r "$M77_TASK_CONTRACT" && -r "$M77_M76_OUTPUT/checkpoints/best_unified_final.pt" ]]
}

on_gpu() {
  local role="$1" gpu uuid tasks compute
  shift
  case "$role" in
    train) gpu="${TRAIN_GPU:-0}" ;;
    generator) gpu="${GENERATOR_GPU:-${TRAIN_GPU:-0}}" ;;
    eval) gpu="${EVAL_GPU:-${TRAIN_GPU:-0}}" ;;
    *) return 2 ;;
  esac
  [[ "${M77_GPU_AUTHORIZED:-0}" == 1 && "$gpu" =~ ^[0-7]$ ]] ||
    { printf '请核对使用权限后显式设置 M77_GPU_AUTHORIZED=1，%s 仅可用物理 GPU 0–7\n' "$role" >&2; return 2; }
  uuid="$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)"
  [[ "$uuid" == GPU-* ]]
  # 同卡周期评估继承训练进程已选的设备；其他设备仍独立检查。
  if [[ "${M77_ACTIVE_GPU:-}" == "$uuid" ]]; then exec "$@"; fi
  tasks="$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits)"
  compute="$(nvidia-smi -i "$gpu" --query-gpu=utilization.gpu --format=csv,noheader,nounits)"
  [[ -z "$tasks" && "$compute" =~ ^[0-9]+$ && "$compute" -lt 5 ]] ||
    { printf '物理 GPU %s 当前有占用，已停止 %s\n' "$gpu" "$role" >&2; return 1; }
  export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$uuid" M77_ACTIVE_GPU="$uuid"
  export MUJOCO_EGL_DEVICE_ID="$gpu" M77_PHYSICAL_GPU="$gpu"
  printf '%s 使用物理 GPU %s｜%s\n' "$role" "$gpu" "$uuid"
  if [[ -n "${M77_NUMA_NODE:-}" ]]; then
    local bind=(numactl --membind="$M77_NUMA_NODE")
    if [[ -n "${M77_CPUSET:-}" ]]; then bind+=(--physcpubind="$M77_CPUSET"); fi
    exec "${bind[@]}" "$@"
  elif [[ -n "${M77_CPUSET:-}" ]]; then
    exec taskset -c "$M77_CPUSET" "$@"
  fi
  exec "$@"
}

case "$mode" in
  layout) layout ;;
  topology)
    lscpu -e=CPU,NODE,SOCKET,CORE,ONLINE
    taskset -pc "$$"
    nvidia-smi topo -m
    if command -v numactl >/dev/null; then numactl --hardware; fi
    df -h "$workspace" /dev/shm
    ;;
  on-gpu) on_gpu "$@" ;;
  preflight|benchmark|finish)
    layout
    case "$mode" in
      preflight) exec bash "$here/m77_server_preflight.sh" "$@" ;;
      benchmark) exec bash "$here/m77_server_benchmark.sh" "$@" ;;
      finish) on_gpu eval bash "$here/run_m77_training.sh" final-worker "$@" ;;
    esac
    ;;
  start)
    layout
    export M77_IN_CONTAINER
    variables+=(M77_IN_CONTAINER)
    launch_tmux "$@"
    ;;
  status)
    if [[ -f "$out/train.exitcode" ]]; then
      cat "$out/train.exitcode"
      tail -n 6 "$out/train.log"
    else
      echo 'M7.7 暂无服务器训练记录'
    fi
    ;;
  worker)
    layout
    exec 9>"$out/.train.lock"
    flock -n 9
    printf 'running\n' >"$out/train.exitcode"
    printf 'M7.7 启动｜%s\n' "$(date -Iseconds)" >>"$out/train.log"
    export M77_SERVER_TRAINING=1
    swan="${M77_SWAN_PYTHON:-$workspace/cache/m77/swan/bin/python}"
    if [[ -z "${M77_HOST_SWAN_PYTHON:-}" && -x "$swan" ]]; then
      (
        "$swan" "$root/roban_motion/m73_swanlab.py" "$out" --milestone M7.7 ||
        "$swan" "$root/roban_motion/m73_swanlab.py" "$out" --milestone M7.7 --mode offline
      ) >>"$out/swanlab.log" 2>&1 9>&- &
    fi
    code=0
    bash "$M77_SERVER_SCRIPT" on-gpu train bash "$here/run_m77_training.sh" train "$@" >>"$out/train.log" 2>&1 || code=$?
    if [[ "$code" == 0 ]]; then
      bash "$here/m77_server_setup.sh" finish >>"$out/train.log" 2>&1 || code=$?
    fi
    printf '%s\n' "$code" >"$out/train.exitcode"
    exit "$code"
    ;;
  *) exit 2 ;;
esac
