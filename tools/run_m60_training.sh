#!/usr/bin/env bash
# 沿用固定 Newton 镜像，历史权重和 Generator 按只读挂载。
set -euo pipefail

cd "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
repo="$PWD"
launcher=tools/run_m60_training.sh
out=outputs/m6_0
session=roban-m60-training
eval_container=roban-m60-preflight
fail() { printf '%s\n' "$*" >&2; exit 1; }
group_dir() {
    case "$1" in a) printf '%s/a_c1000_online' "$out" ;; b) printf '%s/b_b500_online' "$out" ;;
        *) fail '请选择 a 或 b' ;; esac
}
git_revision() {
    git -C "$1" rev-parse --verify --quiet 'HEAD^{commit}' 2>/dev/null ||
        printf 'M6.0 未找到可记录的 Git 提交 %s\n' "$1" >&2
}

if [[ "${M60_IN_CONTAINER:-0}" == 1 ]]; then
    mkdir -p "$PYTORCH_KERNEL_CACHE_PATH" "$MPLCONFIGDIR"
    mode=$1
    shift
    case "$mode" in
        baseline|evaluate|render)
            exec python -u -m supermimic.integration.m60_evaluation "$mode" --reference-root /reference_data "$@" ;;
        test)
            python -u tools/test_m60.py
            exec python -u tools/test_m5_selection.py ;;
        --dry-run|preflight|smoke|benchmark|lifecycle|overflow|ready)
            exec python -u -m supermimic.integration.m60_training "$mode" --reference-root /reference_data "$@" ;;
        _worker)
            mode=$1
            target=$2
            shift 2
            groups=("$target")
            [[ "$target" != all ]] || groups=(a b)
            for group in "${groups[@]}"; do
                directory="$(group_dir "$group")"
                mkdir -p "$directory"
                marker="$directory/train.exitcode"
                if [[ "$mode" == start && -s "$marker" && $(<"$marker") == 0 ]]; then
                    printf 'M6.0-%s 已完成\n' "$group"
                    continue
                fi
                printf 'running\n' > "$marker"
                command=(python -u -m supermimic.integration.m60_training train --group "$group" --reference-root /reference_data)
                [[ "$mode" != resume ]] || command+=(--resume)
                rc=0
                faults="$(mktemp)"
                "${command[@]}" "$@" 2> >(tee "$faults" >&2) || rc=$?
                if (( rc != 0 && rc != 75 )) && [[ -s "$faults" ]]; then
                    cp "$faults" "$directory/error.log"
                fi
                rm -f -- "$faults"
                printf '%s\n' "$rc" > "$marker"
                (( rc == 0 )) || exit "$rc"
            done ;;
        _supervise)
            printf -v command '%q ' bash "$launcher" _worker "$@"
            tmux -f /dev/null -L "$session" new-session -d -s "$session" -e SHELL=/bin/bash "$command"
            trap 'tmux -L "$session" send-keys -t "$session" C-c 2>/dev/null || true' TERM INT
            while tmux -L "$session" has-session -t "$session" 2>/dev/null; do
                sleep 1 &
                wait "$!" || true
            done
            targets=("$2")
            [[ "$2" != all ]] || targets=(a b)
            for group in "${targets[@]}"; do
                marker="$(group_dir "$group")/train.exitcode"
                [[ -s "$marker" && $(<"$marker") == 0 ]] || exit 1
            done ;;
        *) fail '未知的容器命令' ;;
    esac
    exit
fi

mode=${1:-}
[[ -n "$mode" ]] || fail '命令为 --dry-run、preflight、baseline、benchmark、smoke、lifecycle、overflow、ready、all、a、b、resume、status、attach、stop、evaluate、render、swanlab'
shift
case "$mode" in
    status)
        active="$(docker ps --filter "name=^/$session$" --format '{{.Names}} {{.Status}}')"
        printf 'M6.0 tmux %s\n' "${active:-inactive}"
        docker ps --filter "name=^/$eval_container$" --format '{{.Names}} {{.Status}}'
        for group in a b; do
            directory="$(group_dir "$group")"
            if [[ -s "$directory/train.exitcode" ]]; then
                printf 'M6.0-%s %s\n' "$group" "$(<"$directory/train.exitcode")"
            fi
            [[ ! -s "$directory/train.csv" ]] || tail -n 1 "$directory/train.csv"
        done
        exit ;;
    attach) exec docker exec -it "$session" tmux -L "$session" attach-session -t "$session" ;;
    stop) exec docker stop --timeout 120 "$session" ;;
    swanlab)
        directory="$(group_dir "${1:-}")"
        shift
        exec "${SWANLAB_PYTHON:-.venv-swanlab/bin/python}" tools/sync_swanlab.py --roban_m60 \
            --run_dir "$directory" --follow --completion_marker "$@" ;;
    all|a|b) target="$mode"; mode=train; action=start ;;
    resume)
        target=${1:-}
        group_dir "$target" >/dev/null
        shift
        mode=train; action=resume ;;
    --dry-run)
        if [[ "${1:-}" == all ]]; then shift; fi ;;
    preflight|baseline|benchmark|smoke|lifecycle|overflow|evaluate|render|test|ready) ;;
    *) fail "未知命令 $mode" ;;
esac

image=${DOCKER_IMAGE:-supermimic:latest}
if ! image_error="$(docker image inspect --format '{{.Id}}' "$image" 2>&1)"; then
    if docker info --format '{{.ServerVersion}}' >/dev/null 2>&1; then
        fail "当前 Docker 环境无法读取本地镜像 $image。请恢复原镜像，或使用 tools/setup.sh 按固定版本重建默认镜像。"
    fi
    fail "$image_error"
fi

generator="$(realpath -e -- "${M60_GENERATOR_ROOT:-../Humanoid_Online_Motion_Generator}")"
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
    --workdir /workspace/supermimic --env M60_IN_CONTAINER=1 --env SUPERMIMIC_ROBOT=roban
    --env PYTHONDONTWRITEBYTECODE=1 --env OPENBLAS_NUM_THREADS=1 --env OMP_NUM_THREADS=1
    --env PYTHONPATH=/workspace/Humanoid_Online_Motion_Generator:/workspace/supermimic
    --env WARP_CACHE_PATH=/workspace/supermimic/.cache/roban_warp --env MPLCONFIGDIR=/tmp/roban_mpl
    --env PYTORCH_KERNEL_CACHE_PATH=/tmp/roban_torch --env MUJOCO_GL=egl
    --env NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics)
if [[ "$mode" == render && -d /usr/share/fonts/opentype/noto ]]; then
    runtime+=(--mount type=bind,source=/usr/share/fonts/opentype/noto,target=/usr/share/fonts/opentype/noto,readonly)
fi
if [[ "$mode" != --dry-run && "$mode" != test && "$mode" != ready ]]; then
    busy="$(docker ps --filter 'name=roban-m' --format '{{.Names}}' | rg -- '-(training|preflight|recheck)$' || true)"
    [[ -z "$busy" ]] || fail "检测到正在运行的 Roban 会话 $busy"
    gpu_busy="$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader)"
    [[ -z "$gpu_busy" ]] || fail "检测到 GPU 计算任务 $gpu_busy"
    nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
fi
if [[ "$mode" == --dry-run || "$mode" == test || "$mode" == ready ]]; then
    exec docker run "${runtime[@]}" "$image" bash "$launcher" "$mode" "$@"
fi
runtime+=(--gpus all)
if [[ "$mode" == train ]]; then
    if [[ "$action" == start && "$target" != all && -s "$(group_dir "$target")/checkpoints/last.pt" ]]; then
        fail '已存在同组进度，使用 resume 恢复'
    fi
    # 提交信息用于记录来源，兼容尚未提交的 Generator 工作区。
    runtime+=(--env "M60_SOURCE_COMMIT=$(git_revision "$repo")"
        --env "M60_GENERATOR_COMMIT=$(git_revision "$generator")")
    if worktree_status="$(GIT_OPTIONAL_LOCKS=0 git -C "$repo" status --porcelain 2>/dev/null)"; then
        worktree_dirty=0
        [[ -z "$worktree_status" ]] || worktree_dirty=1
        runtime+=(--env "M60_WORKTREE_DIRTY=$worktree_dirty")
    fi
    cid="$(docker create "${runtime[@]}" --name "$session" --stop-timeout 120 "$image" \
        bash "$launcher" _supervise "$action" "$target" "$@")"
    nohup setsid docker start --attach "$cid" </dev/null >/dev/null 2>&1 &
    for attempt in {1..60}; do
        if docker exec "$cid" tmux -L "$session" has-session -t "$session" 2>/dev/null; then
            printf 'M6.0 tmux 已启动 %s\n' "$session"
            exit
        fi
        sleep .25
    done
    fail 'M6.0 会话未能确认启动'
fi
exec docker run "${runtime[@]}" --name "$eval_container" "$image" bash "$launcher" "$mode" "$@"
