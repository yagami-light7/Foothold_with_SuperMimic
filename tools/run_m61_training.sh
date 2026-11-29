#!/usr/bin/env bash
set -euo pipefail

cd "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
repo="$PWD"
launcher=tools/run_m61_training.sh
out=outputs/m6_1
session=roban-m61-training
evaluation=roban-m61-preflight

fail() { printf '%s\n' "$*" >&2; exit 1; }
run_dir() {
    case "$1" in
        online) printf '%s/online_continuous' "$out" ;;
        offline_fixed|offline_continuous|online_paired) printf '%s/%s_control' "$out" "$1" ;;
        *) fail '未知的 M6.1 训练组' ;;
    esac
}

if [[ "${M61_IN_CONTAINER:-0}" == 1 ]]; then
    mkdir -p "$PYTORCH_KERNEL_CACHE_PATH" "$MPLCONFIGDIR"
    case "$1" in
        _worker)
            shift
            group=$1
            shift
            directory="$(run_dir "$group")"
            mkdir -p "$directory"
            marker="$directory/train.exitcode"
            printf 'running\n' > "$marker"
            rc=0
            python -u -m supermimic.integration.m61_training train "$@" --group "$group" --reference-root /reference_data || rc=$?
            printf '%s\n' "$rc" > "$marker"
            exit "$rc" ;;
        _supervise)
            shift
            printf -v command '%q ' bash "$launcher" _worker "$@"
            tmux -f /dev/null -L "$session" new-session -d -s "$session" -e SHELL=/bin/bash "$command"
            trap 'tmux -L "$session" send-keys -t "$session" C-c 2>/dev/null || true' TERM INT
            while tmux -L "$session" has-session -t "$session" 2>/dev/null; do
                sleep 1 & wait "$!" || true
            done
            marker="$(run_dir "$1")/train.exitcode"
            [[ -f "$marker" ]] || exit 1
            exit "$(<"$marker")" ;;
        test)
            python -u tools/test_m61.py
            exec python -u tools/test_m60.py ;;
        *)
            mode=$1
            shift
            exec python -u -m supermimic.integration.m61_training "$mode" --reference-root /reference_data "$@" ;;
    esac
fi

mode=${1:-}
[[ -n "$mode" ]] || fail '请选择 --dry-run、generator-check、baseline、benchmark、smoke、lifecycle、control-check、ready、train、status、attach、stop、resume、evaluate、render 或 plot'
shift
printf -v invocation '%q ' bash "$launcher" "$mode" "$@"
group=online
case "$mode" in
    status)
        running="$(docker ps --filter "name=^/$session$" --format '{{.Names}} {{.Status}}')"
        printf 'M6.1 tmux %s\n' "${running:-inactive}"
        docker ps --filter "name=^/$evaluation$" --format '{{.Names}} {{.Status}}'
        for group in online offline_fixed offline_continuous online_paired; do
            directory="$(run_dir "$group")"
            if [[ -f "$directory/train.exitcode" ]]; then
                printf '%s %s\n' "$group" "$(<"$directory/train.exitcode")"
                [[ ! -s "$directory/train.csv" ]] || tail -n 1 "$directory/train.csv"
            fi
        done
        exit ;;
    attach) exec docker exec -it "$session" tmux -L "$session" attach-session -t "$session" ;;
    stop) exec docker exec "$session" tmux -L "$session" send-keys -t "$session" C-c ;;
    swanlab)
        case "${1:-}" in online|offline_fixed|offline_continuous|online_paired) group=$1; shift ;; esac
        exec "${SWANLAB_PYTHON:-.venv-swanlab/bin/python}" tools/sync_swanlab.py --roban_m60 \
            --run_dir "$(run_dir "$group")" --follow --completion_marker "$@" ;;
    resume)
        case "${1:-}" in online|offline_fixed|offline_continuous|online_paired) group=$1; shift ;; esac
        mode=train
        set -- --resume "$@" ;;
    control-fixed) mode=train; group=offline_fixed ;;
    control-offline-continuous) mode=train; group=offline_continuous ;;
    control-online-paired) mode=train; group=online_paired ;;
    train|--dry-run|generator-check|baseline|benchmark|smoke|lifecycle|control-check|ready|evaluate|render|plot|test) ;;
    *) fail "未知命令 $mode" ;;
esac

image=${DOCKER_IMAGE:-supermimic:latest}
docker image inspect --format '{{.Id}}' "$image" >/dev/null ||
    fail "当前 Docker 环境无法读取本地镜像 $image"
generator="$(realpath -e -- "${M61_GENERATOR_ROOT:-../Humanoid_Online_Motion_Generator}")"
reference="$(realpath -e -- "${M50_REFERENCE_ROOT:-$generator/outputs}")"
model="$(realpath -e -- ../PMT/library/model/roban_s22_0901)"
mkdir -p "$out" "$repo/.cache/roban_warp"
runtime=(--pull never --rm --init --network none --shm-size=2g --user "$(id -u):$(id -g)"
    --mount "type=bind,source=$repo,target=/workspace/supermimic,readonly"
    --mount "type=bind,source=$repo/$out,target=/workspace/supermimic/$out"
    --mount "type=bind,source=$repo/.cache/roban_warp,target=/workspace/supermimic/.cache/roban_warp"
    --mount "type=bind,source=$reference,target=/reference_data,readonly"
    --mount "type=bind,source=$generator,target=/workspace/Humanoid_Online_Motion_Generator,readonly"
    --mount "type=bind,source=$model,target=/workspace/PMT/library/model/roban_s22_0901,readonly"
    --workdir /workspace/supermimic --env M61_IN_CONTAINER=1 --env SUPERMIMIC_ROBOT=roban
    --env PYTHONDONTWRITEBYTECODE=1 --env OPENBLAS_NUM_THREADS=1 --env OMP_NUM_THREADS=1
    --env PYTHONPATH=/workspace/Humanoid_Online_Motion_Generator:/workspace/supermimic
    --env WARP_CACHE_PATH=/workspace/supermimic/.cache/roban_warp --env MPLCONFIGDIR=/tmp/roban_mpl
    --env PYTORCH_KERNEL_CACHE_PATH=/tmp/roban_torch --env MUJOCO_GL=egl
    --env NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics --env "M61_COMMAND=$invocation")
if [[ "$mode" == render || "$mode" == plot ]] && [[ -d /usr/share/fonts/opentype/noto ]]; then
    runtime+=(--mount type=bind,source=/usr/share/fonts/opentype/noto,target=/usr/share/fonts/opentype/noto,readonly)
fi
if [[ "$mode" == --dry-run || "$mode" == train ]]; then
    # 当前 SuperMimic 是 linked worktree，Git 元数据在容器挂载之外。
    capture_git() {
        local worktree=$1 label=$2 commit status
        status="$(GIT_OPTIONAL_LOCKS=0 git -C "$worktree" status --porcelain --untracked-files=normal)" ||
            fail "无法读取工作树状态 $worktree"
        commit="$(GIT_OPTIONAL_LOCKS=0 git -C "$worktree" rev-parse --verify --quiet HEAD || true)"
        runtime+=(--env "${label}_ROOT=$worktree" --env "${label}_COMMIT=$commit" --env "${label}_STATUS=$status")
    }
    capture_git "$repo" M61_SUPERMIMIC
    capture_git "$generator" M61_GENERATOR
fi
case "$mode" in
    --dry-run|test|ready|plot)
        exec docker run "${runtime[@]}" "$image" bash "$launcher" "$mode" "$@" ;;
esac
busy="$(docker ps --filter 'name=roban-m' --format '{{.Names}}' | rg -- '-(training|preflight|recheck)$' || true)"
[[ -z "$busy" ]] || fail "检测到活动的 Roban 会话 $busy"
using_gpu="$(nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader)"
[[ -z "$using_gpu" ]] || fail "检测到 GPU 计算任务 $using_gpu"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
runtime+=(--gpus all)
if [[ "$mode" == train ]]; then
    directory="$(run_dir "$group")"
    if [[ ${1:-} == --resume ]]; then
        [[ -f "$directory/checkpoints/last.pt" ]] || fail '找不到可恢复的检查点'
    elif [[ -f "$directory/checkpoints/last.pt" ]]; then
        fail '本组已有检查点，使用 resume 恢复'
    fi
    docker run "${runtime[@]}" "$image" bash "$launcher" ready
    cid="$(docker create "${runtime[@]}" --name "$session" --stop-timeout 120 "$image" \
        bash "$launcher" _supervise "$group" "$@")"
    nohup setsid docker start --attach "$cid" </dev/null >/dev/null 2>&1 &
    for attempt in {1..100}; do
        if docker exec "$cid" tmux -L "$session" has-session -t "$session" 2>/dev/null; then
            printf 'M6.1 tmux 已启动 %s\n' "$session"
            exit
        fi
        sleep .25
    done
    fail 'M6.1 会话未能确认启动'
fi
exec docker run "${runtime[@]}" --name "$evaluation" "$image" bash "$launcher" "$mode" "$@"
