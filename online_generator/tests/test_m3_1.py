"""批量入口的 CPU 故障隔离测试；不替代正式 GPU 初始质心实验。"""

import csv
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from roban_motion import com_fk, com_visualization, m3_1
from roban_motion.robot import PROJECT_ROOT, RobanModel


@pytest.fixture
def runner(monkeypatch, tmp_path):
    """只替换 GPU 查询与绘图，保留实际 M2 读入、几何、时序和规划。"""
    calls = []
    initializations = []

    class CPUFK:
        def __init__(self):
            initializations.append(True)
            self.model = RobanModel()
            self.nominal_root = np.array([0.0, 0.0, self.model.standing_height])
            data = self.model.reference(self.model.nominal, self.nominal_root)
            self.nominal_com = data.subtree_com[self.model.mj.body(self.model.base).id].copy()
            self.vertical_offset = self.nominal_com[2] - self.nominal_root[2]
            self.timings = dict(initialization_s=0.0, warmup_s=0.0)
            self.measurements = []

        def initial_com(self, reference):
            calls.append(reference.metadata["scenario"])
            self.measurements.append(dict(cpu_error_m=0.0, gpu_fk_s=0.0))
            return reference.com_position[0].copy()

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return None

    monkeypatch.setattr(com_fk, "InitialCoMFK", CPUFK)
    monkeypatch.setattr(com_visualization, "plot_com_diagnostics", lambda *args: None)
    config = yaml.safe_load((PROJECT_ROOT / "configs/m3_1.yaml").read_text())
    config["reference_directory"] = str(PROJECT_ROOT / "outputs/m2")
    output = tmp_path / "results"
    config["output_directory"] = str(output)

    def run(experiments, **overrides):
        settings = config | overrides
        path = tmp_path / "config.yaml"
        path.write_text(yaml.safe_dump(settings), encoding="utf-8")
        monkeypatch.setattr(sys, "argv", ["roban-plan-com", "--config", str(path), "--experiments", *experiments])
        m3_1.main()

    return SimpleNamespace(run=run, output=output, calls=calls, initializations=initializations, fk_class=CPUFK)


def _rows(output):
    with (output / "comparison.csv").open(newline="") as stream:
        return {row["experiment"]: row for row in csv.DictReader(stream)}


def test_empty_safe_regions_save_compact_failure_and_continue(runner):
    """真实空安全域分别在首摆目标与站立规划处失败，两案都应保存原因。"""
    runner.run(["E1", "E0"], safety_margin_m=0.05)
    assert runner.calls == ["S1", "S0"]
    for name, stage in (("E1", "preparation"), ("E0", "com_planning")):
        with np.load(runner.output / f"{name}.npz", allow_pickle=False) as data:
            assert data["outcome"].item() == "geometry_infeasible"
            assert data["summary__failure_stage"].item() == stage
            assert "为空或退化" in data["error"].item()
            assert data["initial_com"].shape == (3,)
            assert data["reference_path"].item().endswith(("S1.npz", "S0.npz"))
            assert len(data.files) <= 10
            assert all(data[key].dtype.kind != "O" for key in data.files)
    rows = _rows(runner.output)
    assert set(rows) == {"E0", "E1"}
    assert all("为空或退化" in row["error"] for row in rows.values())
    assert {path.name for path in runner.output.iterdir()} == {"E0.npz", "E1.npz", "comparison.csv"}


def test_invalid_plan_records_reason_and_next_case_succeeds(monkeypatch, runner):
    """首案的 ValueError 不应阻止后续案例完成原规划与导出。"""
    original = m3_1.plan_com

    def plan(schedule, *args, **kwargs):
        if not schedule.steps:
            raise ValueError("测试不连续输入")
        return original(schedule, *args, **kwargs)

    monkeypatch.setattr(m3_1, "plan_com", plan)
    runner.run(["E0", "E1"])
    rows = _rows(runner.output)
    assert rows["E0"]["outcome"] == "planning_invalid"
    assert rows["E0"]["failure_stage"] == "com_planning"
    assert rows["E0"]["error"] == "测试不连续输入"
    assert rows["E1"]["outcome"] == "planning_valid"
    with np.load(runner.output / "E1.npz", allow_pickle=False) as data:
        assert data["feasible"].all()
        assert data["schema_version"].item() == "roban_com_plan_m3_1"


def test_preparation_limit_failure_preserves_known_target(runner):
    """准备时长不足时保留已计算目标，不通过更改边距或目标伪造成功。"""
    runner.run(["E1", "E0"], maximum_preparation_duration_s=0.2)
    with np.load(runner.output / "E1.npz", allow_pickle=False) as data:
        assert data["outcome"].item() == "preparation_infeasible"
        assert data["requested_target"].shape == (3,)
        assert data["requested_target"][1] < 0
        assert "超过上限" in data["error"].item()
    assert _rows(runner.output)["E0"]["outcome"] == "planning_valid"


def test_gpu_runtime_error_is_not_reclassified(monkeypatch, runner):
    """GPU 错误须交给调用者处理，不能伪装成几何或准备不可行。"""
    def fail(self, reference):
        raise RuntimeError("测试 GPU 查询失败")

    monkeypatch.setattr(runner.fk_class, "initial_com", fail)
    with pytest.raises(RuntimeError, match="GPU 查询失败"):
        runner.run(["E0", "E1"])
    assert not list(runner.output.glob("*.npz"))


def test_existing_case_is_preserved_before_fk_starts(runner):
    """已有正式或失败案例都拒绝覆盖，且拒绝发生在 GPU 初始化之前。"""
    runner.output.mkdir()
    path = runner.output / "E0.npz"
    path.write_bytes(b"existing result")
    with pytest.raises(SystemExit) as error:
        runner.run(["E0"])
    assert error.value.code == 2
    assert path.read_bytes() == b"existing result"
    assert runner.calls == []
    assert runner.initializations == []
