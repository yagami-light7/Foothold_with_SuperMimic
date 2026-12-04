"""在 CPU 上验证独立导入、连续关节插值和 Newton 坐标适配。"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from roban_newton_validation.reference import (
    JOINT_NAMES,
    SCENARIOS,
    BaselineReference,
    JointCoordinateAdapter,
    RootCoordinateAdapter,
    link_from_sole,
    sole_from_link,
    wxyz_to_xyzw,
    xyzw_to_wxyz,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def reference():
    """使用现有成功参考，不重新生成或修改 M2 文件。"""
    return BaselineReference.load(ROOT / "outputs/m2/S7.npz")


def test_all_formal_references_have_exact_knots():
    for scenario in SCENARIOS:
        ref = BaselineReference.load(ROOT / "outputs/m2" / (scenario + ".npz"))
        sample = ref.sample(ref.time)
        for name in ref.arrays:
            if name.endswith("quaternion"):
                a, b = sample[name], ref.arrays[name]
                assert np.allclose(abs(np.sum(a * b, axis=-1)), 1, atol=2e-6)
            elif name in sample:
                assert np.allclose(sample[name], ref.arrays[name], atol=1e-12)
        assert sample["is_reference_knot"].all()
        assert not sample["clamped"].any()


def test_hermite_derivative_and_endpoint(reference):
    time = np.array([0.013, 1.117, reference.time[-1] - 0.013])
    epsilon = 1e-7
    sample = reference.sample(time)
    plus, minus = reference.sample(time + epsilon), reference.sample(time - epsilon)
    assert np.allclose(
        (plus["joint_position"] - minus["joint_position"]) / (2 * epsilon),
        sample["joint_velocity"],
        atol=1e-7,
    )
    assert np.allclose(
        (plus["root_position"] - minus["root_position"]) / (2 * epsilon),
        sample["root_linear_velocity"],
        atol=1e-7,
    )
    for knot in reference.time[1:-1:17]:
        assert np.allclose(
            reference.sample(knot - 1e-9)["joint_velocity"],
            reference.sample(knot + 1e-9)["joint_velocity"],
            atol=2e-6,
        )
    outside = reference.sample([-1.0, reference.time[-1] + 1])
    assert outside["clamped"].all()
    assert np.array_equal(outside["time"], reference.time[[0, -1]])
    assert np.allclose(
        outside["joint_velocity"], reference.arrays["joint_velocity"][[0, -1]]
    )
    assert reference.sample(0.5)["joint_position"].shape == (21,)
    with pytest.raises(ValueError, match="有限"):
        reference.sample(np.nan)


def test_slerp_spatial_angular_velocity_and_quaternion_adapters(reference):
    time = np.array([0.013, 1.117, 2.373, 3.777])
    epsilon = 1e-7
    plus = Rotation.from_quat(
        wxyz_to_xyzw(reference.sample(time + epsilon)["root_quaternion"])
    )
    minus = Rotation.from_quat(
        wxyz_to_xyzw(reference.sample(time - epsilon)["root_quaternion"])
    )
    omega = (plus * minus.inv()).as_rotvec() / (2 * epsilon)
    assert np.allclose(
        omega, reference.sample(time)["root_angular_velocity"], atol=1e-8
    )
    quaternion = np.array([0.5, 0.5, -0.5, 0.5])
    assert np.array_equal(xyzw_to_wxyz(wxyz_to_xyzw(quaternion)), quaternion)
    frame = RootCoordinateAdapter("base_link")
    pose = frame.pose_to_sim([1, 2, 3], quaternion)
    position, rotation = frame.pose_from_sim(pose)
    assert np.array_equal(position, [1, 2, 3])
    assert np.array_equal(rotation, quaternion)
    with pytest.raises(ValueError, match="胸根"):
        RootCoordinateAdapter("waist_yaw_link")


def test_joint_name_mapping_and_rotated_sole_offset(reference):
    names = tuple(reversed(reference.joint_names))
    adapter = JointCoordinateAdapter(names, reference.joint_names)
    q = np.arange(42).reshape(2, 21)
    assert np.array_equal(adapter.from_sim(adapter.to_sim(q)), q)
    assert np.array_equal(adapter.to_sim(q), q[:, ::-1])
    with pytest.raises(ValueError, match="21"):
        JointCoordinateAdapter((*JOINT_NAMES, "root_x"))
    with pytest.raises(ValueError, match="21"):
        JointCoordinateAdapter(("root_x", *JOINT_NAMES[1:]))
    rotation = Rotation.from_euler("x", np.pi / 2).as_quat()
    sole = sole_from_link([0, 0, 1], rotation, [0, 0, -0.04])
    assert np.allclose(sole, [0, 0.04, 1])
    assert np.allclose(
        link_from_sole(sole, rotation, [0, 0, -0.04], quaternion_order="xyzw"),
        [0, 0, 1],
    )


def test_failure_files_and_invalid_metadata_rejected(reference, tmp_path):
    with pytest.raises(ValueError, match="失败文件"):
        BaselineReference.load(ROOT / "outputs/m2/S1_failed_initialization.npz")
    arrays = {name: value.copy() for name, value in reference.arrays.items()}
    metadata = reference.metadata.copy()
    metadata["quaternion_order"] = "xyzw"
    with pytest.raises(ValueError, match="quaternion_order"):
        BaselineReference(arrays, metadata, reference.path)
    metadata = reference.metadata.copy()
    arrays["joint_position"][1, 0] = np.nan
    with pytest.raises(ValueError, match="有限性"):
        BaselineReference(arrays, metadata, reference.path)
    # 即使开发失败记录被改名成正式场景，也必须按数据和逐帧成功掩码拒绝。
    source = ROOT / "outputs/m2/S1_failed_initialization.npz"
    copied = tmp_path / "S1.npz"
    copied.write_bytes(source.read_bytes())
    with pytest.raises(ValueError, match="IK"):
        BaselineReference.load(copied)


def test_reference_contact_weights_and_phase_are_separate(reference):
    sample = reference.sample(np.arange(0, reference.duration + 0.001, 0.001))
    assert np.all(sample["left_contact"] | sample["right_contact"])
    for side in ("left", "right"):
        weight = sample[side + "_support_weight"]
        assert np.all(weight[~sample[side + "_contact"]] == 0)
        assert np.all((weight >= 0) & (weight <= 1))
    assert np.all((sample["gait_phase"] >= 0) & (sample["gait_phase"] < 1))
    assert np.allclose((sample["right_phase"] - sample["left_phase"]) % 1, 0.5)
    perturbed = reference.sample(reference.time + 1e-14)
    assert np.array_equal(perturbed["left_contact"], reference.arrays["left_contact"])
    assert np.array_equal(perturbed["right_contact"], reference.arrays["right_contact"])
    with pytest.raises(ValueError):
        reference.arrays["joint_position"][0, 0] = 42


def test_registered_variant_uses_real_directory_and_rejects_unknown():
    """测试只复用现有真实参考，不创建或声称存在 M3 结果。"""
    from roban_newton_validation.runner import load_references

    directory = ROOT / "outputs/m2"
    config = {"variant": "baseline_m2", "reference_variants": {"baseline_m2": directory}}
    assert load_references(config, ["S0"])["S0"].scenario == "S0"
    config["variant"] = "future_registered_reference"
    with pytest.raises(ValueError, match="未注册"):
        load_references(config, ["S0"])
    # 注册接口测试使用同一真实目录；不生成虚构的优化参考文件。
    config["reference_variants"][config["variant"]] = directory
    assert load_references(config, ["S0"])["S0"].path == directory / "S0.npz"


@pytest.mark.parametrize("field", [
    "joint_position", "joint_velocity", "root_position", "root_quaternion",
    "root_linear_velocity", "root_angular_velocity",
])
def test_future_variant_initial_condition_mismatch_rejected(reference, field):
    from roban_newton_validation.runner import validate_initial_conditions

    arrays = {name: value.copy() for name, value in reference.arrays.items()}
    if field in ("joint_position", "joint_velocity", "root_position"):
        arrays[field][0, 0] += .001
    elif field == "root_linear_velocity":
        # 初始位置保持一致，只改变相邻节点推导出的初始速度。
        arrays["root_position"][1, 0] += .001
    else:
        index = 0 if field == "root_quaternion" else 1
        q = Rotation.from_quat(wxyz_to_xyzw(arrays["root_quaternion"][index]))
        changed = Rotation.from_rotvec([0., 0., .001]) * q
        arrays["root_quaternion"][index] = xyzw_to_wxyz(changed.as_quat())
    candidate = BaselineReference(arrays, reference.metadata.copy(), reference.path)
    with pytest.raises(ValueError, match=field):
        validate_initial_conditions(reference, candidate)


def test_initial_condition_check_uses_joint_names_and_quaternion_sign(reference):
    from roban_newton_validation.runner import validate_initial_conditions

    arrays = {name: value.copy() for name, value in reference.arrays.items()}
    metadata = reference.metadata.copy()
    metadata["joint_names"] = tuple(reversed(reference.joint_names))
    for name in ("joint_position", "joint_velocity"):
        arrays[name] = arrays[name][:, ::-1].copy()
    arrays["root_quaternion"] *= -1
    candidate = BaselineReference(arrays, metadata, reference.path)
    validate_initial_conditions(reference, candidate)


@pytest.mark.parametrize("failure_stage", ["audit", "evaluation", "plotting", "none"])
def test_case_preserves_collected_evidence_and_writes_once(reference, tmp_path, monkeypatch, failure_stage):
    """CPU 替身只测试异常保存流程，不冒充 Newton 动力学实验。"""
    import sys
    from roban_newton_validation import metrics, plotting, runner

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda: None)))
    parameters = {name: dict(effort=10., kp=1., kd=1., velocity=2., lower=-2., upper=2.)
                  for name in reference.joint_names}

    class SimulationStub:
        def __init__(self):
            self.contract = SimpleNamespace(parameters=parameters, mjcf=Path("original.xml"),
                                            usd=Path("original.usda"), urdf=Path("original.urdf"),
                                            ground=Path("ground.usda"))
            self.robot = SimpleNamespace(data=SimpleNamespace())
            self.c2s = np.arange(21)

        def initialize(self, sample):
            self.current = sample
            self.root_writes = 2 if failure_stage == "audit" else 1
            self.joint_writes = 1
            self.elapsed = 0.
            self.robot.data.joint_pos = sample["joint_position"]
            self.robot.data.joint_vel = sample["joint_velocity"]

        def write_root(self, sample):
            self.current = sample
            self.root_writes += 1

        def write_joints(self, sample):
            self.joint_writes += 1

        def forward(self):
            pass

        @staticmethod
        def array(value):
            return np.asarray(value)

        def command(self, *args, **kwargs):
            pass

        def step(self):
            self.elapsed += .02
            self.current = reference.sample(self.elapsed)

        def sample(self, physical):
            return {key: self.current[key] for key in (
                "joint_position", "joint_velocity", "root_position", "root_quaternion")}

    def evaluation(trajectory, mode, **kwargs):
        if failure_stage == "evaluation":
            raise RuntimeError("evaluation failure evidence")
        return dict(mode=mode, scenario=reference.scenario, duration_s=.1,
                    joint_position_max_error_rad=0., root_position_max_error_m=0.,
                    root_orientation_max_error_rad=0., foot_position_max_error_m=0.,
                    foot_orientation_max_error_rad=0., fall_observed=False), {}

    def plot(*args, **kwargs):
        if failure_stage == "plotting":
            raise RuntimeError("plotting failure evidence")

    monkeypatch.setattr(metrics, "evaluate_trajectory", evaluation)
    monkeypatch.setattr(plotting, "plot_diagnostics", plot)
    original_save = np.savez_compressed
    saves = []

    def save(*args, **kwargs):
        saves.append(args[0])
        return original_save(*args, **kwargs)

    monkeypatch.setattr(np, "savez_compressed", save)
    mode = "B2" if failure_stage == "audit" else "A"
    output = tmp_path / f"{mode}_S7.npz"
    config = dict(control_dt=.02, physics_substeps=1, variant="baseline_m2",
                  gravity=[0., 0., -9.81], contact_threshold_n=1.)
    succeeded = runner.run_case(SimulationStub(), reference, mode, config, output, smoke=True)
    assert succeeded == (failure_stage == "none")
    assert saves == [output]
    with np.load(output, allow_pickle=False) as data:
        assert data["joint_position"].shape == (6, 21)
        assert np.allclose(data["time"], np.arange(6) * .02)
        if failure_stage == "none":
            assert data["summary__outcome"].item() == "import_pass"
            assert data["error"].item() == ""
        else:
            assert data["summary__outcome"].item() == "runtime_error"
            assert data["error"].item()
    # 部分评估失败也必须能生成对照表，缺失指标不能阻断后续案例。
    runner.write_comparison(tmp_path)
    comparison = (tmp_path / "comparison.csv").read_text()
    assert "variant,control_dt,physics_dt,reference_dt,mode" in comparison
    assert "runtime_error" in comparison or succeeded
