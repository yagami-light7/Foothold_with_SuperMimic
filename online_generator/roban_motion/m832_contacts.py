"""Newton 固定容量接触归约。子步中只发射 Warp 核，不读取主机计数。"""

import torch
import warp as wp


@wp.kernel(enable_backward=False)
def _reduce(count: wp.array[int], a: wp.array[int], b: wp.array[int],
            normal: wp.array[wp.vec3], force: wp.array[wp.spatial_vector],
            shapes: wp.array2d[int], bodies: wp.array[int],
            top_z: float, side_xy: float, step: int,
            loads: wp.array3d[float], slots: wp.array2d[int], status: wp.array[int]):
    i = wp.tid()
    n = count[0]
    if i == 0:
        wp.atomic_add(status, 0, 1)
        if n < 0 or n > a.shape[0]:
            wp.atomic_max(status, 1, 1)
    # 失效尾部即使有上一次的形状编号或 NaN 也不能参与查表。
    if i >= n:
        return
    s0 = a[i]
    s1 = b[i]
    if s0 < 0 or s1 < 0 or s0 >= shapes.shape[0] or s1 >= shapes.shape[0]:
        wp.atomic_max(status, 1, 2)
        return
    b0 = shapes[s0, 0]
    b1 = shapes[s1, 0]
    if (b0 < 0) == (b1 < 0):
        return
    ground = wp.where(b0 < 0, s0, s1)
    body = wp.max(b0, b1)
    if body >= bodies.shape[0]:
        wp.atomic_max(status, 1, 3)
        return
    kind = shapes[ground, 1]
    slot = shapes[ground, 2]
    v = force[i]
    f = wp.vec3(v[0], v[1], v[2])
    # 非足部碰撞也要保护对应槽位，承重阈值只用于足部标签。
    if kind == 1 and slot >= 0 and wp.length(f) > 1.0:
        wp.atomic_max(slots, step, slot, 1)
    foot = bodies[body]
    if foot < 0:
        return
    nz = normal[i]
    if kind == 2:
        wp.atomic_add(loads, step, 2, foot, wp.abs(f[2]))
    elif kind == 1:
        if wp.abs(nz[2]) >= top_z:
            wp.atomic_add(loads, step, 0, foot, wp.abs(f[2]))
        elif wp.sqrt(nz[0] * nz[0] + nz[1] * nz[1]) >= side_xy:
            wp.atomic_add(loads, step, 1, foot, wp.abs(wp.dot(f, nz)))


class ContactAccumulator:
    def __init__(self, bridge, contacts):
        self.bridge = bridge
        self.contacts = contacts
        n, k = bridge.num_envs, bridge.capacity
        env, slot = bridge.shape_env, bridge.shape_slot
        slot_id = torch.where((env >= 0) & (env < n) & (slot >= 0) & (slot < k), env * k + slot, -1)
        shapes = torch.stack((bridge.shape_body, bridge.shape_kind, slot_id), dim=1)
        env, foot = bridge.body_env, bridge.body_foot
        feet = torch.where((env >= 0) & (env < n) & (foot >= 0) & (foot < 2), env * 2 + foot, -1)
        self.shapes = wp.from_torch(shapes.int())
        self.feet = wp.from_torch(feet.int())
        device = str(bridge.device)
        self.loads = wp.zeros((8, 3, 2 * n), dtype=float, device=device)
        self.slots = wp.zeros((8, n * k), dtype=int, device=device)
        self.status = wp.zeros(2, dtype=int, device=device)
        self.capacity = contacts.rigid_contact_shape0.shape[0]
        self.check_layout()
        self.sub_forces = wp.to_torch(self.loads).view(8, 3, n, 2)
        self.sub_slots = wp.to_torch(self.slots).view(8, n, k)
        self.checks = wp.to_torch(self.status)

    def check_layout(self):
        contacts = self.contacts
        if (self.capacity <= 0 or contacts.rigid_contact_count.shape != (1,) or contacts.force is None
                or any(x.shape[0] != self.capacity for x in
                       (contacts.rigid_contact_shape0, contacts.rigid_contact_shape1,
                        contacts.rigid_contact_normal, contacts.force))):
            raise RuntimeError("Newton 接触缓冲布局不兼容")

    def clear(self):
        self.check_layout()
        self.loads.zero_()
        self.slots.zero_()
        self.status.zero_()

    def observe(self, state, step):
        if not 0 <= step < 8:
            raise RuntimeError("Newton 子步编号越界")
        c, bridge = self.contacts, self.bridge
        bridge.solver.update_contacts(c, state)
        wp.launch(_reduce, dim=self.capacity, device=str(bridge.device),
                  inputs=[c.rigid_contact_count, c.rigid_contact_shape0, c.rigid_contact_shape1,
                          c.rigid_contact_normal, c.force, self.shapes, self.feet, bridge.top_nz_min,
                          bridge.side_nxy_min, step, self.loads, self.slots, self.status])

    def result(self):
        # 每次控制只读一次状态，出错时在写 Replay 和更新回收锁之前停止。
        steps, error = self.checks.tolist()
        if steps != 8 or error:
            raise RuntimeError(f"Newton 子步或接触缓冲异常，子步数 {steps}，溢出或索引错误码 {error}")
        top, side, floor = self.sub_forces.amax(0).unbind()
        return top, side, floor, top > self.bridge.force_thresh, self.sub_slots.any(0)


class SubstepGraph:
    """只捕获管理器内部的八次求解和接触核，保留原先控制时钟、复位和物理检查。"""

    def __init__(self, manager, accumulator):
        self.manager = manager
        self.acc = accumulator
        self.graph = self.addresses = None
        self.launches = 0
        self.warm = False
        self.run = manager._run_solver_substeps

    def buffers(self):
        m, a = self.manager, self.acc
        backend, solver, c = m.backend, m._solver, a.contacts
        model, data = solver.mjw_model, solver.mjw_data
        arrays = (backend.state_0.body_q, backend.state_1.body_q, backend.control.joint_f,
                  solver.model.shape_transform, solver.model.shape_scale,
                  model.geom_pos, model.geom_size, model.geom_rbound, data.qpos, data.qvel,
                  data.qacc_warmstart, data.time, data.nacon, data.contact.pos, data.efc.force, c.rigid_contact_count,
                  c.rigid_contact_shape0, c.rigid_contact_shape1, c.rigid_contact_normal, c.force,
                  a.loads, a.slots, a.status)
        return tuple(x.ptr for x in arrays)

    def __call__(self, contacts):
        m = self.manager
        if m._num_substeps != 8 or abs(m._solver_dt - .0025) > 1e-10:
            raise RuntimeError("Newton 子步时钟与捕获契约不一致")
        # 回调、额外碰撞管线及按步数间隔更新的求解器依赖动态主机状态。
        solver = m._solver
        if (contacts is not None or m._state_force_callbacks or m._needs_collision_pipeline
                or solver.update_data_interval != 1):
            return self.run(contacts)
        addresses = self.buffers()
        if not self.warm or self.addresses != addresses:
            self.graph = None
            self.run(contacts)
            self.addresses = self.buffers()
            self.warm = True
            return
        start_step = solver._step
        if self.graph is None:
            self.graph = m._capture_graph(lambda: self.run(contacts))
            if self.buffers() != addresses:
                raise RuntimeError("捕获期间 Newton 缓冲地址改变")
        wp.capture_launch(self.graph)
        # 首次捕获已执行 Python 自增，后续重放只执行设备核。两者都只能累计八次。
        solver._step = start_step + m._num_substeps
        self.launches += 1
