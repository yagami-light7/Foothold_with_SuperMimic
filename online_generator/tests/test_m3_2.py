"""M3.2 入口的 CPU 契约测试，只读已有 M2/M3.1 数值。"""

import csv
import sys
from dataclasses import fields, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from roban_motion import m3_2
from roban_motion.reference import MotionReference
from roban_motion.robot import PROJECT_ROOT, RobanModel
from roban_motion.root import NominalReference


@pytest.fixture(scope="module")
def source_setup():
    """反转实际求解器顺序，迫使入口按名称重排而非假定前六列。"""
    config = yaml.safe_load((PROJECT_ROOT/"configs/m3_2.yaml").read_text())
    config["reference_directory"] = str(PROJECT_ROOT/"outputs/m2")
    config["com_directory"] = str(PROJECT_ROOT/"outputs/m3_1")
    source = MotionReference.load(PROJECT_ROOT/"outputs/m2/S1.npz")
    names = list(source.metadata["solver_joint_names"])[::-1]
    backend = SimpleNamespace(joint_names=names, model=RobanModel())
    return config, backend


@pytest.mark.parametrize("name", ["E0", "E1", "E2"])
def test_load_case_uses_named_native_ik_and_independent_targets(source_setup, name):
    config, backend = source_setup
    case = m3_2.load_case(name, config, backend)
    source, m31 = case["source"], case["m31"]
    source_names = list(source.metadata["solver_joint_names"])
    order = [source_names.index(joint) for joint in backend.joint_names]
    index = m31["baseline_source_index"].astype(int)
    np.testing.assert_array_equal(case["native_q"], source.diagnostics["solver_joint_position"][:, order][index])
    assert case["native_q"].shape == (len(m31["time"]), 27)
    raw = NominalReference.from_model(backend.model)
    for frame in (0, len(index)//2, len(index)-1):
        target = case["targets"][frame]
        np.testing.assert_array_equal(target.com, m31["position"][frame])
        np.testing.assert_array_equal(target.root_position, m31["root_position"][frame])
        np.testing.assert_array_equal(target.root_quaternion, source.diagnostics["root_prior_quaternion"][index[frame]])
        np.testing.assert_array_equal(target.posture, case["native_q"][frame])
        for foot in range(2):
            np.testing.assert_allclose(
                raw.sole_positions(target.foot_position[foot], target.foot_quaternion[foot], foot),
                m31["foot_position"][frame, foot], atol=1e-14,
            )
    # 原 IK 实际值含数值残差，不能被规划目标覆盖；新入口只创建目标与初值。
    actual_root = source.root_position[index]
    assert np.max(abs(actual_root-m31["root_position"])) > 1e-8
    assert "achieved" not in case
    if name != "E0":
        assert np.linalg.norm(case["targets"][82].com-source.com_position[0]) > .10
        np.testing.assert_array_equal(case["native_q"][0], case["native_q"][82])


def test_load_case_rejects_infeasible_planner_and_wrong_names(source_setup, tmp_path):
    config, backend = source_setup
    with np.load(PROJECT_ROOT/"outputs/m3_1/E1.npz", allow_pickle=False) as saved:
        values = {key: saved[key].copy() for key in saved.files}
    values["feasible"][50] = False
    np.savez_compressed(tmp_path/"E1.npz", **values)
    with pytest.raises(ValueError, match="已通过 M3.1"):
        m3_2.load_case("E1", config | {"com_directory": str(tmp_path)}, backend)
    bad_names = backend.joint_names.copy()
    bad_names[0] = "incorrect_joint_name"
    with pytest.raises(ValueError, match="名称不一致"):
        m3_2.load_case("E1", config, SimpleNamespace(joint_names=bad_names, model=backend.model))


def test_ragged_history_keeps_numeric_arrays_and_original_residuals():
    histories = [[], [dict(iteration=0, objective=2., qp_objective=-.1, qp_status="optimal",
                           particular_residual=1e-9, nullspace_residual=2e-10)],
                 [dict(iteration=0, objective=3., particular_residual=4e-9, nullspace_residual=5e-10),
                  dict(iteration=1, objective=1., qp_objective=-.2, qp_status="optimal",
                       particular_residual=6e-9, nullspace_residual=7e-10)]]
    arrays = m3_2._history_arrays(histories)
    assert all(value.dtype.kind != "O" for value in arrays.values())
    np.testing.assert_array_equal(arrays["history_frame"], [1, 2, 2])
    np.testing.assert_array_equal(arrays["history_iteration"], [0, 0, 1])
    np.testing.assert_array_equal(arrays["history_linear_constraint_residual"], arrays["history_particular_residual"])
    np.testing.assert_array_equal(arrays["history_jz_residual"], arrays["history_nullspace_residual"])
    assert np.isnan(arrays["history_qp_objective"][1])
    assert arrays["history_qp_status"].tolist() == ["optimal", "", "optimal"]
    endpoint = m3_2._history_arrays(histories, "case")
    np.testing.assert_array_equal(endpoint["history_case"], [1, 2, 2])
    assert m3_2._history_arrays([[], []])["history_frame"].shape == (0,)


def _saved_case(case, path):
    """仅构造汇总函数所需的兼容数值，不运行优化或复制目标作为实际值。"""
    source, plan = case["source"], case["m31"]
    index = plan["baseline_source_index"].astype(int)
    arrays = {
        item.name: np.asarray(getattr(source, item.name))[index].copy()
        for item in fields(source) if item.name not in ("time", "metadata", "diagnostics")
    }
    n = len(index)
    success = np.ones(n, dtype=bool)
    prep = float(plan["meta__pre_shift_duration_s"])
    if prep:
        success[[40, 100]] = False
    error = np.linspace(.001, .005, n)
    metadata = {key: source.metadata[key] for key in ("frame", "quaternion_order", "joint_names", "sample_rate_hz")}
    metadata.update(pre_shift_duration_s=prep, metric_reference_success_rate=float(success.mean()),
                    metric_com_error_rmse_m=float(np.sqrt(np.mean(error**2))))
    prep_mask = plan["time"] <= prep+1e-10
    if prep:
        metadata.update(metric_pre_shift_reference_success_rate=float(success[prep_mask].mean()),
                        metric_pre_shift_com_error_rmse_m=float(np.sqrt(np.mean(error[prep_mask]**2))),
                        metric_pre_shift_frames=int(prep_mask.sum()))
    diag = dict(ik_success=success.copy(), reference_success=success,
                iterations=np.arange(n) % 3, frame_total_s=(np.arange(n)+1)/1000)
    reference = replace(source, time=plan["time"].copy(), **arrays, metadata=metadata, diagnostics=diag)
    reference.save(path, allow_failures=True)
    return reference


def test_comparison_keeps_endpoint_full_sequence_and_complete_pre_shift_distinct(source_setup, tmp_path):
    config, backend = source_setup
    np.savez_compressed(tmp_path/"A.npz", summary__stage=np.array(["A", "A"]),
                        summary__experiment=np.array(["E1", "E2"]),
                        summary__outcome=np.array(["best_candidate", "tracking_valid"]),
                        summary__root_weight_scale=np.array([.1, 1.]))
    full = {}
    for name in ("E0", "E1"):
        full[name] = _saved_case(m3_2.load_case(name, config, backend), tmp_path/f"{name}.npz")
    m3_2.write_comparison(tmp_path)
    with (tmp_path/"comparison.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 5
    grouped = {(row["stage"], row["experiment"]): row for row in rows}
    assert set(grouped) == {("A", "E1"), ("A", "E2"), ("B", "E1"), ("C", "E0"), ("C", "E1")}
    assert grouped["A", "E1"]["root_weight_scale"] == "0.1"
    assert grouped["C", "E0"]["outcome"] == "tracking_valid"
    assert grouped["B", "E1"]["outcome"] == "diagnostic_failure"
    assert grouped["C", "E1"]["first_failed_frame"] == "40"
    assert grouped["B", "E1"]["first_failed_frame"] == "40"
    for stage, mask in (("C", np.ones(len(full["E1"].time), dtype=bool)), ("B", full["E1"].time <= 1.64+1e-10)):
        row = grouped[stage, "E1"]
        prefix = "pre_shift_" if stage == "B" else ""
        assert float(row["com_error_rmse_m"]) == pytest.approx(full["E1"].metadata["metric_"+prefix+"com_error_rmse_m"])
        assert float(row["generation_s"]) == pytest.approx(full["E1"].diagnostics["frame_total_s"][mask].sum())
        assert int(row["sqp_iterations"]) == full["E1"].diagnostics["iterations"][mask].sum()
    assert grouped["B", "E1"]["frames"] == "83"
    assert {path.name for path in tmp_path.iterdir()} == {"A.npz", "E0.npz", "E1.npz", "comparison.csv"}


@pytest.mark.parametrize("protection", ["m2_directory", "m31_directory", "existing_result", "wrong_qp_backend"])
def test_runner_refuses_unsafe_output_before_gpu_initialization(source_setup, tmp_path, monkeypatch, protection):
    base, _ = source_setup
    config = dict(base)
    output = tmp_path/"result"
    if protection == "m2_directory":
        output = Path(config["reference_directory"])
    elif protection == "m31_directory":
        output = Path(config["com_directory"])
    elif protection == "existing_result":
        output.mkdir()
        (output/"E1.npz").write_bytes(b"preserved result")
    else:
        config["qp_backend"] = "unconstrained_substitute"
    config_path = tmp_path/"config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    calls = []

    def forbidden_backend(*args, **kwargs):
        calls.append(True)
        raise AssertionError("保护检查必须先于 GPU 初始化")

    monkeypatch.setitem(sys.modules, "roban_motion.backend", SimpleNamespace(CuroboBackend=forbidden_backend))
    monkeypatch.setattr(sys, "argv", ["m3_2", "--config", str(config_path), "--output", str(output), "--stage", "full", "--experiments", "E1"])
    with pytest.raises(SystemExit) as error:
        m3_2.main()
    assert error.value.code == 2
    assert calls == []
    if protection == "existing_result":
        assert (output/"E1.npz").read_bytes() == b"preserved result"
