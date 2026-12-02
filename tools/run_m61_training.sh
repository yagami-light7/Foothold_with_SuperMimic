#!/usr/bin/env bash
set -euo pipefail

cd "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
repo="$PWD"
profile=${ROBAN_TRAIN_PROFILE:-61}
case "$profile" in
    61) milestone=M6.1; out=outputs/m6_1; online=online_continuous ;;
    621) milestone=M6.2.1; out=outputs/m6_2_1; online=online_mixed ;;
    622) milestone=M6.2.2; out=outputs/m6_2_2; online=online_dynamic ;;
    623) milestone=M6.2.3; out=outputs/m6_2_3; online=a ;;
    63) milestone=M6.3; out=outputs/m6_3; online=online_multidirectional ;;
    631) milestone=M6.3.1; out=outputs/m6_3_1; online=online_multidirectional ;;
    64) milestone=M6.4; out=outputs/m6_4; online=online_multidirectional ;;
    *) exit 2 ;;
esac
launcher=tools/run_m${profile}_training.sh
[[ "$profile" != 623 ]] || launcher=tools/run_m623_ablation.sh
module=supermimic.integration.m${profile}_training
session=roban-m${profile}-training
evaluation=roban-m${profile}-preflight

fail() { printf '%s\n' "$*" >&2; exit 1; }
run_dir() {
    case "$1" in
        online) printf '%s/%s' "$out" "$online" ;;
        a|b|c) printf '%s/%s' "$out" "$1" ;;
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
            if [[ "$profile" == 623 ]]; then
                set -- --branch "$group" "$@"
                group=online
            fi
            if [[ "$profile" == 63 || "$profile" == 631 || "$profile" == 64 ]]; then
                python -u -m "$module" train "$@" --group "$group" --reference-root /reference_data \
                    2>&1 | tee -ia "$directory/train.log" || rc=$?
            else
                python -u -m "$module" train "$@" --group "$group" --reference-root /reference_data || rc=$?
            fi
            printf '%s\n' "$rc" > "$marker"
            exit "$rc" ;;
        _queue)
            selection=$2
            resume=${3:-}
            groups=(a b c)
            [[ "$selection" == all ]] || groups=("$selection")
            for branch in "${groups[@]}"; do
                directory="$(run_dir "$branch")"
                marker="$directory/train.exitcode"
                if [[ -f "$marker" && "$(<"$marker")" == 0 ]]; then
                    continue
                fi
                if [[ "$selection" == all && -f "$marker" && "$(<"$marker")" == 76 ]]; then
                    continue
                fi
                options=()
                if [[ -f "$directory/checkpoints/last.pt" ]]; then
                    [[ "$resume" == --resume ]] || fail "$branch 已有检查点，请使用 resume"
                    options+=(--resume)
                fi
                rc=0
                bash "$launcher" _worker "$branch" "${options[@]}" || rc=$?
                if (( rc == 76 )) && [[ "$selection" == all ]]; then
                    printf '%s 严重异常已记录，继续下一组\n' "$branch"
                    continue
                fi
                if (( rc != 0 )); then
                    # 安全停止与运行故障保留当前队列位置。
                    exit "$rc"
                fi
            done ;;
        _supervise)
            shift
            worker=_worker
            [[ "$profile" != 623 ]] || worker=_queue
            printf -v command '%q ' bash "$launcher" "$worker" "$@"
            tmux -f /dev/null -L "$session" new-session -d -s "$session" -e SHELL=/bin/bash "$command"
            trap 'tmux -L "$session" send-keys -t "$session" C-c 2>/dev/null || true' TERM INT
            while tmux -L "$session" has-session -t "$session" 2>/dev/null; do
                sleep 1 & wait "$!" || true
            done
            if [[ "$profile" == 623 ]]; then
                groups=(a b c)
                [[ "$1" == all ]] || groups=("$1")
                for branch in "${groups[@]}"; do
                    marker="$(run_dir "$branch")/train.exitcode"
                    [[ -f "$marker" ]] || exit 1
                    code=$(<"$marker")
                    [[ "$code" == 0 ]] || exit "${code//running/1}"
                done
                exit 0
            fi
            marker="$(run_dir "$1")/train.exitcode"
            [[ -f "$marker" ]] || exit 1
            exit "$(<"$marker")" ;;
        test)
            if [[ "$profile" == 622 || "$profile" == 623 ]]; then
                python -u tools/test_m622.py
            fi
            if [[ "$profile" != 61 ]]; then
                python -u tools/test_m621.py
            fi
            python -u tools/test_m61.py
            exec python -u tools/test_m60.py ;;
        *)
            mode=$1
            shift
            exec python -u -m "$module" "$mode" --reference-root /reference_data "$@" ;;
    esac
fi

mode=${1:-}
[[ -n "$mode" ]] || fail '请选择 --dry-run、preflight、benchmark、train、status、attach、stop、resume、evaluate 或 render'
shift
printf -v invocation '%q ' bash "$launcher" "$mode" "$@"
group=online
case "$mode" in
    status)
        running="$(docker ps --filter "name=^/$session$" --format '{{.Names}} {{.Status}}')"
        printf '%s tmux %s\n' "$milestone" "${running:-inactive}"
        docker ps --filter "name=^/$evaluation$" --format '{{.Names}} {{.Status}}'
        groups=(online)
        [[ "$profile" != 61 ]] || groups+=(offline_fixed offline_continuous online_paired)
        [[ "$profile" != 623 ]] || groups=(a b c)
        for group in "${groups[@]}"; do
            directory="$(run_dir "$group")"
            if [[ -f "$directory/train.exitcode" ]]; then
                printf '%s %s\n' "$group" "$(<"$directory/train.exitcode")"
                if [[ -s "$directory/train.csv" ]]; then
                    if [[ "$profile" == 63 || "$profile" == 631 || "$profile" == 64 ]]; then
                        python3 -c 'import csv,sys; r=list(csv.DictReader(open(sys.argv[1])))[-1]; print(r["stage"], r["stage_iteration"], "curriculum", r["curriculum_stage"], "joint", r["joint_iteration"], "transitions", r["sim_steps"], "effective commands", r["commands/effective"])' \
                            "$directory/train.csv"
                    elif [[ "$profile" == 622 || "$profile" == 623 ]]; then
                        python3 -c 'import csv,sys; r=list(csv.DictReader(open(sys.argv[1])))[-1]; print(r["stage"],r["stage_iteration"],"transitions",r["sim_steps"],"effective commands",r["commands/effective"])' \
                            "$directory/train.csv"
                    else
                        tail -n 1 "$directory/train.csv"
                    fi
                fi
            elif [[ "$profile" == 623 ]]; then
                printf '%s queued\n' "$group"
            fi
            if [[ -s "$directory/swanlab_sync_status.json" ]]; then
                python3 -c 'import json,sys; s=json.load(open(sys.argv[1])); print("SwanLab",s["status"],"step",s.get("last_step",-1))' \
                    "$directory/swanlab_sync_status.json"
            fi
        done
        exit ;;
    attach) exec docker exec -it "$session" tmux -L "$session" attach-session -t "$session" ;;
    stop) exec docker exec "$session" tmux -L "$session" send-keys -t "$session" C-c ;;
    swanlab|swanlab-check)
        if [[ "$mode" == swanlab-check ]]; then
            exec "${SWANLAB_PYTHON:-.venv-swanlab/bin/python}" tools/sync_swanlab.py --check "$@"
        fi
        case "${1:-}" in online|offline_fixed|offline_continuous|online_paired|a|b|c) group=$1; shift ;; esac
        exec "${SWANLAB_PYTHON:-.venv-swanlab/bin/python}" tools/sync_swanlab.py --roban_m60 \
            --run_dir "$(run_dir "$group")" --follow --completion_marker "$@" ;;
    resume)
        if [[ "$profile" == 623 ]]; then
            group=${1:-all}
            case "$group" in all|a|b|c) ;; *) fail '请选择 all、a、b 或 c' ;; esac
            (( $# <= 1 )) || fail 'M6.2.3 恢复沿用冻结训练参数'
            set --
        else
            case "${1:-}" in online|offline_fixed|offline_continuous|online_paired) group=$1; shift ;; esac
        fi
        mode=train
        set -- --resume "$@" ;;
    control-fixed) mode=train; group=offline_fixed ;;
    control-offline-continuous) mode=train; group=offline_continuous ;;
    control-online-paired) mode=train; group=online_paired ;;
    train)
        if [[ "$profile" == 623 ]]; then
            group=all
            (( $# == 0 )) || fail 'M6.2.3 训练使用冻结的 A/B/C 顺序与预算'
        fi ;;
    unified-evaluate|unified-render)
        [[ "$profile" == 631 ]] || fail '统一权重复评入口属于 M6.3.1' ;;
    --dry-run|preflight|generator-check|diagnostics|baseline|benchmark|smoke|lifecycle|control-check|ready|evaluate|render|plot|test) ;;
    *) fail "未知命令 $mode" ;;
esac
[[ "$profile" == 61 || "$profile" == 623 || "$group" == online ]] || fail "$milestone 仅运行在线组"

image=${DOCKER_IMAGE:-supermimic:latest}
docker image inspect "$image" >/dev/null ||
    fail "当前 Docker 环境无法读取本地镜像 $image"
generator_default=../Humanoid_Online_Motion_Generator
data_default="$generator_default/outputs"
if [[ "$profile" == 631 || "$profile" == 64 ]]; then
    # 从 F 的 Git 归档检出源码，参考数据继续只读挂载。
    generator_default="$repo/.cache/roban_m3141"
    if [[ -z "${M61_GENERATOR_ROOT:-}" && ! -d "$generator_default/.git" ]]; then
        bundle="$data_default/m3_14_1/baseline/m3.14.1_source.bundle"
        git clone --single-branch --branch m3.14.1 "$bundle" "$generator_default"
    fi
    [[ -n "${M61_GENERATOR_ROOT:-}" ]] || mkdir -p "$generator_default/outputs"
fi
generator="$(realpath -e -- "${M61_GENERATOR_ROOT:-$generator_default}")"
[[ "$profile" == 631 || "$profile" == 64 ]] || data_default="$generator/outputs"
reference="$(realpath -e -- "${M50_REFERENCE_ROOT:-$data_default}")"
model="$(realpath -e -- ../PMT/library/model/roban_s22_0901)"
mkdir -p "$out" "$repo/.cache/roban_warp"
runtime=(--pull never --rm --init --network none --shm-size=2g --user "$(id -u):$(id -g)"
    --mount "type=bind,source=$repo,target=/workspace/supermimic,readonly"
    --mount "type=bind,source=$repo/$out,target=/workspace/supermimic/$out"
    --mount "type=bind,source=$repo/.cache/roban_warp,target=/workspace/supermimic/.cache/roban_warp"
    --mount "type=bind,source=$reference,target=/reference_data,readonly"
    --mount "type=bind,source=$generator,target=/workspace/Humanoid_Online_Motion_Generator,readonly"
    --mount "type=bind,source=$model,target=/workspace/PMT/library/model/roban_s22_0901,readonly"
    --workdir /workspace/supermimic --env M61_IN_CONTAINER=1 --env "ROBAN_TRAIN_PROFILE=$profile" --env SUPERMIMIC_ROBOT=roban
    --env PYTHONDONTWRITEBYTECODE=1 --env OPENBLAS_NUM_THREADS=1 --env OMP_NUM_THREADS=1
    --env PYTHONPATH=/workspace/Humanoid_Online_Motion_Generator:/workspace/supermimic
    --env WARP_CACHE_PATH=/workspace/supermimic/.cache/roban_warp --env MPLCONFIGDIR=/tmp/roban_mpl
    --env PYTORCH_KERNEL_CACHE_PATH=/tmp/roban_torch --env MUJOCO_GL=egl
    --env NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics --env "M61_COMMAND=$invocation")
if [[ "$profile" == 631 || "$profile" == 64 ]]; then
    commit="$(GIT_OPTIONAL_LOCKS=0 git -C "$generator" rev-parse --verify HEAD)"
    [[ "$commit" == 6abda705a37c077bfa1f306ca082e3d9d5014dde ]] ||
        fail "$milestone 需要 M3.14.1-F 的 6abda70，实际为 $commit"
    GIT_OPTIONAL_LOCKS=0 git -C "$generator" diff-index --quiet HEAD -- roban_motion configs ||
        fail '生成器源码或配置有未提交变更'
    [[ -z "$(GIT_OPTIONAL_LOCKS=0 git -C "$generator" ls-files --others --exclude-standard roban_motion configs)" ]] ||
        fail '生成器源码或配置存在未追踪文件'
    runtime+=(--env ROBAN_REFERENCE_REVISION=F --env "M61_GENERATOR_COMMIT=$commit" --env "M61_GENERATOR_ROOT=$generator"
        --mount "type=bind,source=$reference,target=/workspace/Humanoid_Online_Motion_Generator/outputs,readonly")
fi
if [[ "$mode" == render || "$mode" == unified-render || "$mode" == plot ]] && [[ -d /usr/share/fonts/opentype/noto ]]; then
    runtime+=(--mount type=bind,source=/usr/share/fonts/opentype/noto,target=/usr/share/fonts/opentype/noto,readonly)
fi
if [[ "$mode" == --dry-run || "$mode" == train || ( ( "$profile" == 623 || "$profile" == 63 || "$profile" == 631 || "$profile" == 64 ) && "$mode" == preflight ) ]]; then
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
    if [[ "$profile" == 623 ]]; then
        groups=(a b c)
        [[ "$group" == all ]] || groups=("$group")
        for branch in "${groups[@]}"; do
            directory="$(run_dir "$branch")"
            if [[ ${1:-} != --resume && -f "$directory/checkpoints/last.pt" ]]; then
                fail "$branch 已有检查点，请使用 resume"
            fi
            mkdir -p "$directory"
        done
    elif [[ ${1:-} == --resume ]]; then
        directory="$(run_dir "$group")"
        [[ -f "$directory/checkpoints/last.pt" ]] || fail '找不到可恢复的检查点'
    else
        directory="$(run_dir "$group")"
        [[ ! -f "$directory/checkpoints/last.pt" ]] || fail '本组已有检查点，使用 resume 恢复'
    fi
    docker run "${runtime[@]}" "$image" bash "$launcher" ready
    cid="$(docker create "${runtime[@]}" --name "$session" --stop-timeout 120 "$image" \
        bash "$launcher" _supervise "$group" "$@")"
    nohup setsid docker start --attach "$cid" </dev/null >/dev/null 2>&1 &
    for attempt in {1..100}; do
        if docker exec "$cid" tmux -L "$session" has-session -t "$session" 2>/dev/null; then
            printf '%s tmux 已启动 %s\n' "$milestone" "$session"
            if [[ "$profile" == 623 ]]; then
                for branch in "${groups[@]}"; do
                    directory="$(run_dir "$branch")"
                    marker="$directory/train.exitcode"
                    if [[ -f "$marker" && "$(<"$marker")" == 0 ]]; then
                        continue
                    fi
                    if [[ ! -s "$directory/swanlab_sync.pid" ]] ||
                        ! kill -0 "$(<"$directory/swanlab_sync.pid")" 2>/dev/null; then
                        nohup setsid bash "$launcher" swanlab "$branch" --container "$session" --session "$session" \
                            --tmux_socket "$session" --startup_timeout 28800 --experiment_name "$milestone-${branch^^}" \
                            </dev/null >/dev/null 2>&1 &
                    fi
                done
            elif [[ "$profile" != 61 ]]; then
                # 独立的宿主进程上传指标，训练容器继续使用本地 CSV。
                if [[ ! -s "$directory/swanlab_sync.pid" ]] ||
                    ! kill -0 "$(<"$directory/swanlab_sync.pid")" 2>/dev/null; then
                    swan=(bash "$launcher" swanlab --container "$session" --session "$session"
                        --tmux_socket "$session" --experiment_name "$milestone-${online//_/-}")
                    if [[ "$profile" == 631 || "$profile" == 64 ]] && systemd-run --user --collect --unit="roban-m${profile}-swanlab" \
                            --working-directory="$repo" "${swan[@]}" >/dev/null 2>&1; then
                        printf 'SwanLab 已启动宿主同步服务\n'
                    else
                        nohup setsid "${swan[@]}" </dev/null >/dev/null 2>&1 &
                    fi
                fi
            fi
            exit
        fi
        sleep .25
    done
    fail "$milestone 会话未能确认启动"
fi
exec docker run "${runtime[@]}" --name "$evaluation" "$image" bash "$launcher" "$mode" "$@"
