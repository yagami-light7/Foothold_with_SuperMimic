#!/usr/bin/env bash
# 由已运行的服务器容器复核关键资产、短窗和冻结策略。
set -euo pipefail
here="$(cd "$(dirname -- "$0")" && pwd -P)"
if [[ "${1:-}" == --runtime ]]; then
  "$M77_PYTHON" - <<'PY'
import torch,importlib.metadata as m,importlib.util

assert torch.cuda.device_count()==1, "选定进程应只看见一张 GPU"
assert torch.version.cuda=="13.0" and "4090" in torch.cuda.get_device_name(0)
expected={"torch":"2.11.0+cu130","isaaclab":"41.0.0","newton":"1.8.0.dev0","mujoco":"3.15.0",
          "mujoco-warp":"3.15.0","warp-lang":"1.17.0","scipy":"1.17.0","numpy":"2.5.1"}
for package,version in expected.items():
    actual=m.version(package)
    print(package,actual)
    assert actual==version, (package,version,actual)
module=importlib.util.find_spec("isaaclab_newton")
assert module is not None
print("Isaac Lab Newton",module.origin)
PY
  exit
fi
if [[ "${M77_IN_CONTAINER:-0}" != 1 ]]; then exec bash "$here/m77_server_setup.sh" preflight "$@"; fi
cd "${M77_CONTAINER_WORKSPACE:-/workspace/ljy}"
sha256sum --check SHA256SUMS
bash "$here/m77_server_setup.sh" on-gpu train bash "$here/m77_server_preflight.sh" --runtime
bash "$here/m77_server_setup.sh" on-gpu generator bash "$here/run_m77_training.sh" preflight --batch 256
bash "$here/m77_server_setup.sh" on-gpu generator bash "$here/run_m77_training.sh" stress --batch 1 --steps 200
bash "$here/m77_server_setup.sh" on-gpu generator bash "$here/run_m77_training.sh" stress --batch 32 --steps 160
bash "$here/m77_server_setup.sh" on-gpu eval bash "$here/run_m77_training.sh" zero-shot --batch 16
bash "$here/m77_server_setup.sh" on-gpu train bash "$here/run_m77_training.sh" preflight --batch 256
