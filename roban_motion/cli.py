"""通过同一入口运行检查，避免重复脚本和中间报告。"""

from __future__ import annotations

import argparse
import importlib.metadata
import sys
from pathlib import Path

from .robot import RobanModel


def main() -> None:
    """运行模型检查或指定 GPU 实验。"""
    parser = argparse.ArgumentParser(description="Roban M0–M1 模型与 GPU IK 验证")
    parser.add_argument(
        "task", choices=["inspect", "fk", "ik", "com", "benchmark", "all"]
    )
    parser.add_argument("--asset-root", type=Path)
    parser.add_argument(
        "--floating", action="store_true", help="启用自定义六标量根关节运动学参数化"
    )
    parser.add_argument("--figure", type=Path, help="显式要求时导出一张 FK 骨架图")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 32, 128, 512])
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    model = RobanModel(asset_root=args.asset_root)
    if args.task == "inspect":
        print(f"Python {sys.version.split()[0]}; URDF={model.urdf}; MJCF={model.mjcf}")
        print(
            f"驱动关节={len(model.joint_names)}; URDF links={len(model.links)}; mass={model.mass:.8f}kg; 落地胸根高度={model.standing_height:.6f}m"
        )
        print("index | joint | lower_rad | upper_rad | velocity_rad_s")
        for i, (n, limits, velocity) in enumerate(
            zip(model.joint_names, model.limits, model.velocity_limits)
        ):
            print(f"{i} | {n} | {limits[0]} | {limits[1]} | {velocity}")
        for package in (
            "torch",
            "warp-lang",
            "mujoco",
            "cuda-core",
            "yourdfpy",
            "numpy",
            "scipy",
        ):
            try:
                print(f"{package}={importlib.metadata.version(package)}")
            except importlib.metadata.PackageNotFoundError:
                print(f"{package}=未安装")
        return
    from .backend import CuroboBackend
    from .experiments import benchmark, validate_com, validate_fk, validate_ik

    backend = CuroboBackend(model, args.floating)
    try:
        if args.task in ("fk", "all"):
            validate_fk(backend, args.figure)
        if args.task in ("ik", "all"):
            validate_ik(backend)
        if args.task in ("com", "all"):
            validate_com(backend)
        if args.task in ("benchmark", "all"):
            benchmark(backend, args.batch_sizes, args.repeats)
    finally:
        backend.close()


if __name__ == "__main__":
    main()
