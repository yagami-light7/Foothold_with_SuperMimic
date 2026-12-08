#!/usr/bin/env bash
# M8.3 Phase 7 一键 A/B/C 配对联合强化学习训练启动脚本（支持本地 RTX 4060 与服务器大预算预设，及可选 tmux 后台会话）。
#
# 用法示例：
#   1) 本地 RTX 4060 8 GB 一键顺序跑完 A/B/C 三组（默认 B128 × 160 iters）：
#        bash online_generator/tools/run_m83_train.sh
#   2) 服务器完整正式训练（B256 × 3000 iters，自动按序跑 A/B/C）：
#        M83_PRESET=server bash online_generator/tools/run_m83_train.sh
#   3) 在独立 tmux 会话中后台启动并在训练结束后自动运行 Holdout 评估与视频渲染：
#        M83_TMUX=m83_train M83_AUTO_EVAL=1 M83_PRESET=server bash online_generator/tools/run_m83_train.sh
#   4) 自定义单组 / 种子 / GPU / 轮数：
#        M83_GPU=0 bash online_generator/tools/run_m83_train.sh --groups C_sparse_cut --num-envs 256 --iters 3000 --seed 183
set -euo pipefail

script_path="$(cd "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)/$(basename -- "${BASH_SOURCE[0]}")"
root="$(cd "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
workspace="$(cd "$root/.." && pwd -P)"
foothold="$(dirname -- "$workspace")"
output="${M83_OUTPUT_DIR:-$root/outputs/m8_3}"
peer="${M77_PEER_DIR:-$foothold/MySupermimic}"
history="${M77_HISTORY_OUTPUTS:-$foothold/Humanoid_Online_Motion_Generator/outputs}"
assets="${M77_PMT_ASSETS:-$foothold/PMT/library/model/roban_s22_0901}"
cache="${M83_CACHE_DIR:-${TMPDIR:-/tmp}/roban-m82-cache}"

# 若指定 M83_TMUX 且当前不在目标 tmux 会话中，自动创建独立后台 tmux 会话执行完整训练
if [[ -n "${M83_TMUX:-}" && -z "${M83_IN_TMUX:-}" ]]; then
  if ! command -v tmux >/dev/null 2>&1; then
    echo "[ERROR] 未检测到 tmux，请去掉 M83_TMUX 直接前台运行或安装 tmux。" >&2
    exit 1
  fi
  mkdir -p "$output/training"
  log_file="$output/training/${M83_TMUX}.log"
  printf -v escaped_args '%q ' "$@"
  cmd="M83_IN_TMUX=1 M83_PRESET=${M83_PRESET:-local} M83_GPU=${M83_GPU:-0} M83_AUTO_EVAL=${M83_AUTO_EVAL:-0} M83_OUTPUT_DIR=${output} bash $(printf '%q' "$script_path") ${escaped_args} 2>&1 | tee -a $(printf '%q' "$log_file")"
  tmux new-session -d -s "$M83_TMUX" "$cmd"
  echo "[M8.3] 已在独立 tmux 会话 '${M83_TMUX}' 中启动训练"
  echo "  查看实时日志: tmux attach -t ${M83_TMUX}  或  tail -f ${log_file}"
  exit 0
fi

# 检查前置 WM 预训练权重是否就绪（未就绪时自动先完成 Phase 3 预训练，真正实现一键端到端启动）
if [[ ! -f "$output/wm_pretraining/wm_a_dense.pt" || ! -f "$output/wm_pretraining/wm_b_sparse.pt" ]]; then
  echo "[M8.3] 未检测到预训练 WM checkpoint，自动先执行 Phase 3 公共预训练..."
  M83_GPU="${M83_GPU:-0}" M83_OUTPUT_DIR="$output" bash "$root/tools/run_m83_wm_pretrain.sh"
fi

# 预设参数（命令行显式传参可覆盖预设）
preset="${M83_PRESET:-local}"
preset_args=()
if [[ "$preset" == "server" ]]; then
  preset_args=(--num-envs 256 --iters 3000)
elif [[ "$preset" == "smoke" ]]; then
  preset_args=(--num-envs 128 --iters 100)
else
  preset_args=(--num-envs 128 --iters 160)
fi

mkdir -p "$output" "$cache/warp" "$cache/cuda" "$cache/triton" "$cache/inductor"
project=/workspace/Foothold/Humanoid_Online_Motion_Generator
mimic=/workspace/Foothold/MySupermimic

echo "[M8.3] 启动 A/B/C 配对联合强化学习 | preset=${preset} | gpu=${M83_GPU:-0} | output=${output}"
docker run --rm --network none --gpus "device=${M83_GPU:-0}" --shm-size=2g --user "$(id -u):$(id -g)" \
  --mount "type=bind,src=$root,dst=$project,readonly" \
  --mount "type=bind,src=$peer,dst=$mimic,readonly" \
  --mount "type=bind,src=$workspace/supermimic,dst=$mimic/supermimic,readonly" \
  --mount "type=bind,src=$workspace/configs,dst=$mimic/configs,readonly" \
  --mount "type=bind,src=$assets,dst=/workspace/Foothold/PMT/library/model/roban_s22_0901,readonly" \
  --mount "type=bind,src=$history,dst=$project/outputs,readonly" \
  --mount "type=bind,src=$root/outputs/m7_6,dst=/m76,readonly" \
  --mount "type=bind,src=$root/outputs/m7_7,dst=/m77,readonly" \
  --mount "type=bind,src=$output,dst=/m83_out" \
  --mount "type=bind,src=$cache,dst=/cache" \
  --env "PYTHONPATH=$project:$mimic" \
  --env SUPERMIMIC_ROBOT=roban --env ROBAN_REFERENCE_REVISION=F \
  --env M77_M76_OUTPUT=/m76 \
  --env M77_TASK_CONTRACT=/m77/deployment/roban_task_contract.pt \
  --env PYTHONDONTWRITEBYTECODE=1 \
  --env "MUJOCO_GL=${M83_RENDER_GL:-egl}" --env NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics \
  --env OMP_NUM_THREADS=1 --env OPENBLAS_NUM_THREADS=1 --env MKL_NUM_THREADS=1 \
  --env XDG_CACHE_HOME=/cache --env WARP_CACHE_PATH=/cache/warp \
  --env TORCHINDUCTOR_CACHE_DIR=/cache/inductor --env CUDA_CACHE_PATH=/cache/cuda \
  --env TRITON_CACHE_DIR=/cache/triton --env HOME=/cache \
  --workdir "$project" --entrypoint python \
  "${M83_IMAGE:-supermimic:latest}" -u -m roban_motion.m83_trainer train --output /m83_out "${preset_args[@]}" "$@"

if [[ "${M83_AUTO_EVAL:-0}" == "1" ]]; then
  echo "[M8.3] 训练完成，自动执行 Phase 8 独立 Holdout 评估与 1080p 视频/图表渲染..."
  M83_GPU="${M83_GPU:-0}" M83_OUTPUT_DIR="$output" bash "$root/tools/run_m83_eval.sh"
fi
