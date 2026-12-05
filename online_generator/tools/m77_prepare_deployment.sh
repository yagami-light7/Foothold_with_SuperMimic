#!/usr/bin/env bash
# 生成体积清单和少量关键文件校验。只有执行 transfer 或 dry-run 才会连接目标地址。
set -euo pipefail
gen="$(cd "$(dirname -- "$0")/.." && pwd -P)"
repo="$(dirname -- "$gen")"
home_repo="$(dirname -- "$repo")"
peer="${M77_PEER_DIR:-$home_repo/MySupermimic}"
history="${M77_HISTORY_OUTPUTS:-$home_repo/Humanoid_Online_Motion_Generator/outputs}"
pmt="${M77_PMT_ASSETS:-$home_repo/PMT/library/model/roban_s22_0901}"
output="${M77_OUTPUT_DIR:-$gen/outputs/m7_7}"
manifest="$output/deployment"
action="${1:-manifest}"
dest="${M77_SERVER_DEST:-cluster_4090_ext:/home/lpz/ljy/workspace}"
case "$action" in
  manifest|inventory)
    mkdir -p "$manifest"
    "${M77_PACK_PYTHON:-$gen/.venv/bin/python}" - "$repo" "$peer" "$history" "$pmt" "$output" "$action" <<'PY'
from hashlib import sha256
from pathlib import Path
import sys
import torch

repo,peer,history,pmt,output=map(Path,sys.argv[1:6])
checks_requested=sys.argv[6]=="manifest"
gen=repo/"online_generator"
manifest=output/"deployment"
legacy=peer/"outputs/m6_4/online_multidirectional"
contract=manifest/"roban_task_contract.pt"
if checks_requested:
    checkpoint=torch.load(legacy/"checkpoints/last.pt",map_location="cpu",weights_only=False,mmap=True)
    torch.save({k:checkpoint[k] for k in ("args","progress","task_contract","goal_contract","physical_contract")},contract)
elif not (manifest/"SHA256SUMS").is_file():
    raise ValueError("首次清单须用 manifest 生成关键资产清单")
sources=[
    (repo/"supermimic","MySupermimic/supermimic"),(repo/"configs","MySupermimic/configs"),
    *((gen/name,f"MySupermimic/online_generator/{name}") for name in
      ("roban_motion","roban_newton_validation","configs","tools","pyproject.toml")),
    (gen/"docs/deployment/m7.7_server_deployment.md","MySupermimic/online_generator/docs/deployment/m7.7_server_deployment.md"),
    (legacy/"config.json","runtime/MySupermimic/outputs/m6_4/online_multidirectional/config.json"),
    (contract,"runtime/roban_task_contract.pt"),
    (peer/"assets/roban/usd","runtime/MySupermimic/assets/roban/usd"),
    (peer/"library/model/roban_s22_0901","runtime/MySupermimic/library/model/roban_s22_0901"),
    (pmt,"runtime/PMT/library/model/roban_s22_0901"),
    *((history/name,f"runtime/history/{name}") for name in ("m3_10/fixed_prior/periodic_prior.npz",
        "m3_7_1/forward/F1/reference.npz","m3_7_1/forward/F2/reference.npz","m3_7_1/forward/F3/reference.npz",
        "m7_4/generator.csv","m7_4/wm_validation.pt")),
    (gen/"outputs/m7_6/checkpoints/best_unified_final.pt","runtime/m7_6/checkpoints/best_unified_final.pt"),
    *((output/"preflight"/name,f"results/m7_7/preflight/{name}") for name in
      ("feasible_domain.json","stress.csv","smoke.csv","zero_shot.csv")),
]
missing=[p for p,_ in sources if not p.exists()]
if missing:
    raise FileNotFoundError("缺少迁移依赖\n"+"\n".join(str(p) for p in missing))
rows=[]
checks=[]
def excluded(file):
    return any(part in ("__pycache__",".pytest_cache",".git",".venv",".aws",".ssh") for part in file.parts) or file.suffix==".pyc"

for file,target in sources:
    if file.is_dir():
        size=sum(p.stat().st_size for p in file.rglob("*") if p.is_file() and not excluded(p.relative_to(file)))
        for p in file.rglob("*"):
            if p.is_symlink() and not excluded(p.relative_to(file)) and not p.resolve().is_relative_to(file.resolve()):
                raise ValueError(f"迁移目录存在外部符号链接，请先明确实际来源：{p}")
    else:
        size=file.stat().st_size
    rows.append(f"{file}\t{target}\t{size}\n")
    if checks_requested and file.name in ("best_unified_final.pt","roban_task_contract.pt","periodic_prior.npz","feasible_domain.json",
                     "reference.npz","wm_validation.pt"):
        with file.open("rb") as stream:
            from hashlib import file_digest
            digest=file_digest(stream,sha256).hexdigest()
        checks.append(f"{digest}  {target}\n")
    if checks_requested and file.name in ("roban_s22_0901","usd"):
        keys=(*sorted(file.glob("xml/*fixedhead.xml")),*sorted(file.glob("urdf/*fixedhead.urdf")),
              *sorted(file.glob("**/*fixedhead.usda")))
        for p in keys:
            from hashlib import file_digest
            with p.open("rb") as stream:
                digest=file_digest(stream,sha256).hexdigest()
            checks.append(f"{digest}  {target}/{p.relative_to(file)}\n")

(manifest/"resources.tsv").write_text("local_path\tserver_relative_path\tbytes\n"+"".join(rows))
if checks_requested:
    (manifest/"SHA256SUMS").write_text("".join(checks))
print(f"文件清单共 {len(rows)} 项，合计 {sum(int(r.rstrip().rsplit(chr(9),1)[-1]) for r in rows)/2**20:.1f} MiB")
PY
    ;;
  dry-run|transfer)
    if [[ $# -gt 2 || ( -n "${2:-}" && "$2" != --assets-only ) ]]; then
      printf '用法：%s %s [--assets-only]\n' "${0##*/}" "$action" >&2
      exit 2
    fi
    mode=()
    [[ "$action" != dry-run ]] || mode+=(--dry-run)
    # 用临时链接映射远端相对路径，交由 rsync 创建缺失的父目录。
    # 目录入口用尾斜杠展开，模型内部的相对链接仍按归档模式传输。
    stage="$(mktemp -d "${TMPDIR:-/tmp}/m77-rsync.XXXXXX")"
    trap 'rm -rf -- "$stage"' EXIT
    paths=()
    while IFS=$'\t' read -r source target bytes; do
      [[ "$source" != local_path ]] || continue
      if [[ "${2:-}" == --assets-only && "$target" == MySupermimic/* ]]; then
        continue
      fi
      slot="$stage/${#paths[@]}"
      parent="$(dirname -- "$target")"
      if [[ -d "$source" ]]; then
        mkdir -p -- "$slot/$parent"
        ln -s -- "$(realpath -e -- "$source")" "$slot/$target"
        paths+=("$slot/./$target/")
      else
        if [[ ! -f "$source" || "${source##*/}" != "${target##*/}" ]]; then
          printf '迁移文件缺失或目标文件名不匹配：%s -> %s\n' "$source" "$target" >&2
          exit 1
        fi
        mkdir -p -- "$(dirname -- "$slot/$parent")"
        ln -s -- "$(realpath -e -- "$(dirname -- "$source")")" "$slot/$parent"
        paths+=("$slot/./$target")
      fi
    done <"$manifest/resources.tsv"
    rsync -avhPR --no-implied-dirs "${mode[@]}" \
      --exclude=__pycache__/ --exclude=.pytest_cache/ --exclude=.git/ \
      --exclude=.venv/ --exclude=.aws/ --exclude=.ssh/ --exclude='*.pyc' \
      "${paths[@]}" "$manifest/./SHA256SUMS" "${dest%/}/"
    ;;
  *) exit 2 ;;
esac
