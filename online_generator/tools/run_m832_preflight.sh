#!/usr/bin/env bash
# 本地小批次走完冻结适配、联合更新和分叉恢复，独立于正式结果。
set -euo pipefail
root="$(cd "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
scratch="$(mktemp -d "${TMPDIR:-/tmp}/m832-smoke.XXXXXX")"
trap 'rm -rf -- "$scratch"' EXIT
mkdir -p "$scratch/wm_validation" "$scratch/wm_pretraining" "$scratch/results"
fixture="$root/outputs/m8_3_2/wm_validation/fixed_windows.pt"
for name in wm_a_dense.pt wm_b_sparse.pt; do
  ln -- "$root/outputs/m8_3_1/wm_pretraining/$name" "$scratch/wm_pretraining/$name" ||
    cp -- "$root/outputs/m8_3_1/wm_pretraining/$name" "$scratch/wm_pretraining/$name"
done
cp -- "$fixture" "$scratch/wm_validation/fixed_windows.pt"
M832_INPUT_DIR="$scratch" M83_OUTPUT_DIR="$scratch/results" bash "$root/tools/run_m83_preflight.sh" m832 --smoke --batch 4 "$@"
mkdir -p "$root/outputs/m8_3_2/gradient_validation" "$root/outputs/m8_3_2/infrastructure_validation"
cp -- "$scratch/results/gradient_validation/paired_cut.csv" "$root/outputs/m8_3_2/gradient_validation/"
cp -- "$scratch/results/training/protocol.csv" "$root/outputs/m8_3_2/infrastructure_validation/smoke.csv"
