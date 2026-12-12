"""物理接触与柱池更新的离线守卫，用小型 CPU 张量覆盖极端输入。"""

from types import SimpleNamespace

import pytest
import torch

wp = pytest.importorskip("warp")

from roban_motion.m832_contacts import ContactAccumulator


def test_contact_masks_and_substeps():
    wp.init()
    # 0、1 是地形，2、3 是左右足，4 是非足部，最后一行故意保留失效索引。
    bridge = SimpleNamespace(device="cpu", num_envs=1, capacity=2,
        shape_body=torch.tensor([-1, -1, 0, 1, 2]), shape_kind=torch.tensor([1, 2, 0, 0, 0]),
        shape_env=torch.tensor([0, 0, -1, -1, -1]), shape_slot=torch.tensor([1, -1, -1, -1, -1]),
        body_env=torch.tensor([0, 0, -1]), body_foot=torch.tensor([0, 1, -1]),
        solver=SimpleNamespace(update_contacts=lambda *_: None), force_thresh=10., top_nz_min=.7, side_nxy_min=.5)
    def array(values, dtype=wp.int32):
        return wp.array(values, dtype=dtype, device="cpu")
    c = SimpleNamespace(rigid_contact_count=array([6]), rigid_contact_shape0=array([0, 2, 0, 3, 4, 2, 999]),
                        rigid_contact_shape1=array([2, 0, 3, 1, 0, 3, -1]),
                        rigid_contact_normal=array([[0, 0, 1]] * 2 + [[1, 0, 0]] + [[0, 0, 1]] * 4, wp.vec3),
                        force=array([[9, 0, f, 0, 0, 0] for f in (6, -5, 19, -12, 2, 400, 100)], wp.spatial_vector))
    acc = ContactAccumulator(bridge, c)
    for step in range(8):
        acc.observe(None, step)
        wp.to_torch(c.rigid_contact_count).zero_()
    top, side, floor, real, slots = acc.result()
    assert top.tolist() == [[11, 0]] and side.tolist() == [[0, 9]]
    assert floor.tolist() == [[0, 12]] and real.tolist() == [[True, False]]
    assert slots.tolist() == [[False, True]]
    acc.clear()
    wp.to_torch(c.rigid_contact_shape0)[0] = 4
    wp.to_torch(c.rigid_contact_shape1)[0] = 0
    wp.to_torch(c.rigid_contact_count).fill_(1)
    for step in range(8):
        acc.observe(None, step)
    assert acc.result()[-1][0, 1] and not acc.result()[3].any()
    for n in (8, 7, -1):
        acc.clear()
        wp.to_torch(c.rigid_contact_count).fill_(n)
        for step in range(8):
            acc.observe(None, step)
        with pytest.raises(RuntimeError, match="接触缓冲"):
            acc.result()
    acc.clear()
    with pytest.raises(RuntimeError, match="子步"):
        acc.result()
    with pytest.raises(RuntimeError, match="子步"):
        acc.observe(None, 8)
    c.rigid_contact_shape0 = array([0])
    with pytest.raises(RuntimeError, match="布局"):
        acc.clear()


def test_dirty_geometry_and_contact_lock():
    pytest.importorskip("newton")
    from roban_motion.m82_runtime import NewtonCylinderBridge

    b = NewtonCylinderBridge.__new__(NewtonCylinderBridge)
    b.wp = SimpleNamespace(to_torch=lambda t: t)
    b.model = SimpleNamespace(shape_transform=torch.zeros(4, 7), shape_scale=torch.zeros(4, 3))
    changes = []
    b.solver = SimpleNamespace(notify_model_changed=changes.append,
                               mjw_model=SimpleNamespace(geom_rbound=torch.zeros(2, 2)))
    b.cyl_shape_idx = torch.arange(4).reshape(2, 2)
    b.cyl_mjw_geom = torch.tensor([[0, 1], [0, 1]])
    b.dirty_check = True
    b.prev_pos = b.last_geometry = None
    b.teleport_violations = b.geometry_updates = 0
    p = SimpleNamespace(center_x=torch.zeros(2, 2), center_y=torch.zeros(2, 2), top_z=torch.zeros(2, 2),
                        bottom_z=torch.full((2, 2), -.5), radius=torch.full((2, 2), .15),
                        in_contact=torch.zeros(2, 2, dtype=torch.bool))
    origins = torch.zeros(2, 3)
    b.sync_from_pool(p, origins)
    b.sync_from_pool(p, origins)
    assert len(changes) == 1
    # 改令变半径，回收停车，再激活并只复位第二个世界的原点。
    p.radius[0, 0] = .18
    b.sync_from_pool(p, origins)
    torch.testing.assert_close(b.solver.mjw_model.geom_rbound, torch.hypot(p.radius, torch.tensor(.25)))
    p.top_z[0, 0], p.bottom_z[0, 0] = -10., -10.5
    b.sync_from_pool(p, origins)
    assert b.model.shape_transform[0, 2] == -10.25
    p.top_z[0, 0], p.bottom_z[0, 0] = .1, -.4
    origins[1, 0] = 3
    b.sync_from_pool(p, origins)
    assert b.model.shape_transform[2, 0] == 3 and len(changes) == 4
    p.in_contact[0, 0] = True
    p.center_x[0, 0] = 1
    b.sync_from_pool(p, origins)
    assert b.model.shape_transform[0, 0] == 0 and b.teleport_violations == 1
    p.in_contact.zero_()
    b.sync_from_pool(p, origins)
    assert b.model.shape_transform[0, 0] == 1


def test_graph_clock_and_recapture(monkeypatch):
    from roban_motion.m832_contacts import SubstepGraph

    solver = SimpleNamespace(_step=0, update_data_interval=1)

    def advance(_):
        solver._step += 8

    def capture(run):
        run()
        return object()

    manager = SimpleNamespace(_num_substeps=8, _solver_dt=.0025, _solver=solver,
                              _state_force_callbacks=[], _needs_collision_pipeline=False,
                              _run_solver_substeps=advance, _capture_graph=capture)
    graph = SubstepGraph(manager, None)
    addresses = [1]
    graph.buffers = lambda: tuple(addresses)
    monkeypatch.setattr(wp, "capture_launch", lambda _: None)
    # 预热、首次捕获和后续重放都只计八个子步。
    for step in range(1, 4):
        graph(None)
        assert solver._step == 8 * step and graph.launches == step - 1
    addresses[0] = 2
    graph(None)
    assert graph.graph is None and solver._step == 32
    graph(None)
    assert graph.launches == 3 and solver._step == 40
    solver.update_data_interval = 3
    graph(None)
    assert graph.launches == 3 and solver._step == 48
    manager._num_substeps = 7
    with pytest.raises(RuntimeError, match="时钟"):
        graph(None)
