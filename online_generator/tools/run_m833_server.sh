#!/usr/bin/env bash
# 仅允许指定的两张物理卡。容器内的每个进程按 UUID 绑定自己的设备。
set -euo pipefail
mode="${1:?使用 initial、physics、bench、start、resume、status、pause 或 eval}"
shift
base=/home/lpz/ljy/workspace
repo="$base/MySupermimic"
out="$base/results/m8_3_3"
container=MySuperMimic
session=roban-m833
dest=/workspace/ljy/results/m8_3_3
src=/workspace/ljy/MySupermimic
runtime=/workspace/ljy/runtime
python=/opt/isaaclab-venv/bin/python
case "$mode" in
  status)
    docker exec "$container" tmux has-session -t "=$session" 2>/dev/null && echo "$session 运行中" || echo "没有训练会话"
    if [[ -f "$out/train.exitcode" ]]; then cat "$out/train.exitcode"; fi
    if [[ -f "$out/train.log" ]]; then tail -n 6 "$out/train.log"; fi
    exit 0 ;;
  pause)
    docker exec "$container" tmux has-session -t "=$session"
    touch "$out/training/pause"
    exit 0 ;;
  initial|physics|eval) cards=1 ;;
  bench) cards="${1:?需要卡数}"; shift ;;
  start|resume) cards=2 ;;
  *) exit 2 ;;
esac
[[ "$cards" == 1 || "$cards" == 2 ]]
[[ "$(git -C "$repo" branch --show-current)" == feature-m8.3 ]]
git -C "$repo" diff --quiet
git -C "$repo" diff --cached --quiet
commit="$(git -C "$repo" rev-parse HEAD)"
if docker exec "$container" tmux has-session -t "=$session" 2>/dev/null; then
  echo '已有训练会话，不启动第二个任务'; exit 2
fi
uuids=()
for i in 0 1; do
  uuid="$(nvidia-smi -i "$i" --query-gpu=uuid --format=csv,noheader)"
  [[ "$uuid" == GPU-* ]]
  apps="$(nvidia-smi -i "$i" --query-compute-apps=pid --format=csv,noheader)"
  used="$(nvidia-smi -i "$i" --query-gpu=memory.used --format=csv,noheader,nounits)"
  if [[ -n "$apps" || "$used" -gt 512 ]]; then echo "GPU $i 正被占用，停止启动"; exit 2; fi
  uuids+=("$uuid")
done
devices="${uuids[0]}"
if [[ "$cards" == 2 ]]; then devices+=",${uuids[1]}"; fi
for file in "$base/results/m8_3_2/training/A_dense/final.pt" "$base/runtime/roban_task_contract.pt" \
            "$base/results/m8_3_2/inputs/wm_validation/fixed_windows.pt" \
            "$repo/online_generator/assets/motion_priors/roban/neutral_fw_arm_prior.npz"; do
  test -r "$file" || { echo "缺少 $file"; exit 2; }
done
mkdir -p "$out"/{initialization,dual_gpu_preflight,training,evaluation,profiling,perf_benchmark}
vars=("CUDA_VISIBLE_DEVICES=$devices" "M832_PERF=reuse,ticket,async,wm,fk,contacts,dirty,graph"
      "M832_COMMIT=$commit" "TORCHINDUCTOR_COMPILE_THREADS=2" "NCCL_P2P_DISABLE=1" "NCCL_IB_DISABLE=1"
      "PYTHONPATH=$src/online_generator:$src:$runtime/MySupermimic" "M77_M76_OUTPUT=$runtime/m7_6"
      "M77_TASK_CONTRACT=$runtime/roban_task_contract.pt" "SUPERMIMIC_ROBOT=roban" "ROBAN_REFERENCE_REVISION=F"
      "PYTHONDONTWRITEBYTECODE=1" "OMP_NUM_THREADS=1" "MKL_NUM_THREADS=1" "OPENBLAS_NUM_THREADS=1" "MUJOCO_GL=egl"
      "XDG_CACHE_HOME=/workspace/ljy/cache/m832" "WARP_CACHE_PATH=/workspace/ljy/cache/m832/warp")
run=(docker exec -i --workdir "$src/online_generator" "$container" env "${vars[@]}")
echo "$mode $commit GPU $devices"
cmd=("$python" -u -m torch.distributed.run --standalone --nproc-per-node="$cards" -m roban_motion.m833_training
     --output "$dest")
case "$mode" in
  initial|eval)
    extra=()
    if [[ "$mode" == initial ]]; then extra+=(--initial); fi
    exec "${run[@]}" taskset -c 0-7 "$python" -u -m roban_motion.m833_eval --output "$dest" "${extra[@]}" ;;
  physics)
    exec "${run[@]}" taskset -c 0-7 "$python" -u -m roban_motion.m833_training --output "$dest" --physics ;;
  bench) exec "${run[@]}" "${cmd[@]}" --bench --batch "${1:?需要每卡环境数}" ;;
  start|resume)
    batch="${1:?需要预检通过的每卡环境数}"
    [[ "$batch" == 512 || "$batch" == 1024 ]]
    test -s "$out/initialization/frozen.csv"
    test -s "$out/dual_gpu_preflight/physics.csv"
    test -s "$out/dual_gpu_preflight/2x$batch.csv"
    [[ ! -e "$out/training/final.pt" ]] || { echo "正式训练已结束"; exit 2; }
    cmd+=(--batch "$batch")
    if [[ "$mode" == resume ]]; then
      test -s "$out/training/last.pt"
      cmd+=(--resume)
    else
      [[ ! -e "$out/training/last.pt" && ! -e "$out/training/metrics.csv" ]] || { echo "已有训练数据，请使用 resume"; exit 2; }
    fi
    printf -v line '%q ' env "${vars[@]}" "${cmd[@]}"
    printf -v launch 'cd %q && %s >>%q 2>&1; rc=$?; printf "%%s\\n" "$rc" >%q; exit "$rc"' \
       "$src/online_generator" "$line" "$dest/train.log" "$dest/train.exitcode"
    echo running > "$out/train.exitcode"
    docker exec "$container" tmux new-session -d -s "$session" "$launch"
    echo "$session $out/train.log" ;;
esac
