"""Roban 腿链的设备融合 DLS，按环境和腿分配线程。"""

import torch
import warp as wp


Vec6 = wp.types.vector(length=6, dtype=wp.float32)
Mat6 = wp.types.matrix(shape=(6, 6), dtype=wp.float32)


@wp.struct
class LegValue:
    error: Vec6
    jac: Mat6


@wp.func
def evaluate(q: Vec6, goal_p: wp.vec3, goal_r: wp.quat, side: int,
             offsets: wp.array2d(dtype=wp.vec3), axes: wp.array2d(dtype=wp.vec3),
             sole: wp.vec3) -> LegValue:
    p = wp.vec3()
    r = wp.quat_identity()
    anchors = Mat6()
    directions = Mat6()
    for i in range(6):
        p = p+wp.quat_rotate(r, offsets[side, i])
        axis = wp.quat_rotate(r, axes[side, i])
        for j in range(3):
            anchors[i, j] = p[j]
            directions[i, j] = axis[j]
        r = r*wp.quat_from_axis_angle(axes[side, i], q[i])
    p = p+wp.quat_rotate(r, sole)
    out = LegValue()
    relative = r*wp.quat_inverse(goal_r)
    if relative[3] < 0.0:
        relative = -relative
    vector = wp.vec3(relative[0], relative[1], relative[2])
    magnitude = wp.length(vector)
    angle = vector*2.0
    if magnitude > 1e-12:
        angle = vector*(2.0*wp.atan2(magnitude, relative[3])/magnitude)
    theta = wp.length(angle)
    half = 0.5*theta
    factor = 1.0/12.0+theta*theta/720.0
    if theta >= 0.01:
        factor = (1.0-half/wp.tan(half))/(4.0*half*half)
    for j in range(3):
        out.error[j] = p[j]-goal_p[j]
        out.error[j+3] = angle[j]
    for i in range(6):
        anchor = wp.vec3(anchors[i, 0], anchors[i, 1], anchors[i, 2])
        axis = wp.vec3(directions[i, 0], directions[i, 1], directions[i, 2])
        linear = wp.cross(axis, p-anchor)
        cross = wp.cross(angle, axis)
        angular = axis-0.5*cross+factor*wp.cross(angle, cross)
        for j in range(3):
            out.jac[j, i] = linear[j]
            out.jac[j+3, i] = 0.2*angular[j]
    return out


@wp.func
def factor_solve(jac: Mat6, error: Vec6, damping: float) -> Vec6:
    # 对称正定的阻尼对偶系统用小矩阵 Cholesky 分解。
    factor = Mat6()
    rhs = Vec6()
    for i in range(6):
        for j in range(i+1):
            value = float(0.0)
            if i == j:
                value = damping*damping
            for k in range(6):
                value += jac[i, k]*jac[j, k]
            for k in range(j):
                value -= factor[i, k]*factor[j, k]
            if i == j:
                factor[i, j] = wp.sqrt(wp.max(value, 1e-12))
            else:
                factor[i, j] = value/factor[j, j]
        value = -error[i]
        if i >= 3:
            value *= 0.2
        for j in range(i):
            value -= factor[i, j]*rhs[j]
        rhs[i] = value/factor[i, i]
    dual = Vec6()
    for k in range(6):
        i = 5-k
        value = rhs[i]
        for j in range(i+1, 6):
            value -= factor[j, i]*dual[j]
        dual[i] = value/factor[i, i]
    step = Vec6()
    for i in range(6):
        for j in range(6):
            step[i] += jac[j, i]*dual[j]
    return step


@wp.kernel
def solve_legs(seed: wp.array2d(dtype=Vec6), lower: wp.array2d(dtype=Vec6), upper: wp.array2d(dtype=Vec6),
               goal_p: wp.array2d(dtype=wp.vec3), goal_r: wp.array2d(dtype=wp.vec4),
               offsets: wp.array2d(dtype=wp.vec3), axes: wp.array2d(dtype=wp.vec3), sole: wp.array(dtype=wp.vec3),
               rounds: int, limit_m: float, limit_rad: float, damping: float, maximum_step: float,
               result: wp.array2d(dtype=Vec6), iterations: wp.array2d(dtype=wp.int32)):
    b, side = wp.tid()
    lo, hi = lower[b, side], upper[b, side]
    q = seed[b, side]
    for j in range(6):
        q[j] = wp.clamp(q[j], lo[j], hi[j])
    x = goal_r[b, side]
    orientation = wp.quat(x[1], x[2], x[3], x[0])
    count = int(0)
    for step_index in range(rounds):
        pair = evaluate(q, goal_p[b, side], orientation, side, offsets, axes, sole[side])
        e = pair.error
        pe = wp.vec3(e[0], e[1], e[2])
        re = wp.vec3(e[3], e[4], e[5])
        if wp.dot(pe, pe) <= limit_m*limit_m and wp.dot(re, re) <= limit_rad*limit_rad:
            break
        delta = factor_solve(pair.jac, e, damping)
        restricted = pair.jac
        hit = bool(False)
        for i in range(6):
            if (q[i] <= lo[i]+1e-7 and delta[i] < 0.0) or (q[i] >= hi[i]-1e-7 and delta[i] > 0.0):
                hit = True
                for j in range(6):
                    restricted[j, i] = 0.0
        if hit:
            delta = factor_solve(restricted, e, damping)
        valid = bool(True)
        for i in range(6):
            valid = valid and wp.isfinite(delta[i])
        if valid:
            for i in range(6):
                q[i] = wp.clamp(q[i]+wp.clamp(delta[i], -maximum_step, maximum_step), lo[i], hi[i])
        count += 1
    result[b, side] = q
    iterations[b, side] = count


class WarpLegIK:
    def __init__(self, chains):
        wp.init()
        self.device = chains.fk.device
        self.offsets, self.axes, self.sole = (x.float().contiguous() for x in (chains.offsets, chains.axes, chains.sole))
        self.model = tuple(wp.from_torch(x, dtype=wp.vec3) for x in (self.offsets, self.axes, self.sole))

    def __call__(self, seed, goal_p, goal_r, low, high, settings):
        if settings.dtype != torch.float32:
            raise ValueError("融合腿 IK 仅接受局部 FP32，完整验收继续使用 FP64")
        q = torch.empty_like(seed, dtype=torch.float32, memory_format=torch.contiguous_format)
        count = torch.empty(q.shape[:-1], device=q.device, dtype=torch.int32)
        values = (seed.float().contiguous(), low.float().contiguous(), high.float().contiguous(),
                  goal_p.contiguous(), goal_r.contiguous())
        arrays = tuple(wp.from_torch(x, dtype=t) for x, t in zip(values, (Vec6, Vec6, Vec6, wp.vec3, wp.vec4), strict=True))
        args = (*arrays, *self.model, settings.iterations, settings.position_m, settings.orientation_rad,
                settings.damping, settings.joint_step)
        stream = wp.stream_from_torch(torch.cuda.current_stream(self.device)) if self.device.type == "cuda" else None
        wp.launch(solve_legs, dim=(len(q), 2), inputs=args, outputs=(wp.from_torch(q, dtype=Vec6), wp.from_torch(count)),
                  device=str(self.device), stream=stream, record_tape=False)
        return q, count.to(torch.long)


@wp.func
def xyzw(value: wp.vec4d) -> wp.quatd:
    return wp.quatd(value[1], value[2], value[3], value[0])


@wp.kernel
def geometry_pose(link_p: wp.array2d(dtype=wp.vec3d), link_q: wp.array2d(dtype=wp.vec4d),
                  bodies: wp.array(dtype=wp.int32), position: wp.array(dtype=wp.vec3d),
                  quat: wp.array(dtype=wp.vec4d), p: wp.array2d(dtype=wp.vec3d), r: wp.array2d(dtype=wp.quatd)):
    env, geom = wp.tid()
    body = bodies[geom]
    orient = xyzw(link_q[env, body])
    p[env, geom] = link_p[env, body]+wp.quat_rotate(orient, position[geom])
    r[env, geom] = orient*xyzw(quat[geom])


@wp.func
def shape_radius(axis: wp.vec3d, size: wp.vec3d, kind: int, rotation: wp.quatd) -> wp.float64:
    v = wp.quat_rotate_inv(rotation, axis)
    along = wp.abs(v[2])
    if kind == 6:
        return wp.abs(v[0])*size[0]+wp.abs(v[1])*size[1]+along*size[2]
    if kind == 5:
        lateral = wp.sqrt(v[0]*v[0]+v[1]*v[1])
        return size[0]*lateral+size[1]*along
    radius = size[0]*wp.length(v)
    if kind == 3:
        return radius+size[1]*along
    return radius


@wp.kernel
def minimum_z(p: wp.array2d(dtype=wp.vec3d), r: wp.array2d(dtype=wp.quatd),
              feet: wp.array2d(dtype=wp.int32), sizes: wp.array(dtype=wp.vec3d), kinds: wp.array(dtype=wp.int32),
              result: wp.array3d(dtype=wp.float64)):
    env, foot, geom = wp.tid()
    g = feet[foot, geom]
    z = wp.vec3d(wp.float64(0.0), wp.float64(0.0), wp.float64(1.0))
    result[env, foot, geom] = p[env, g][2]-shape_radius(z, sizes[g], kinds[g], r[env, g])


@wp.func
def separation(raw: wp.vec3d, delta: wp.vec3d, a: wp.quatd, b: wp.quatd,
               sa: wp.vec3d, sb: wp.vec3d, ka: int, kb: int) -> wp.float64:
    length = wp.length(raw)
    if length <= wp.float64(1e-9):
        return wp.float64(-1e10)
    axis = raw/length
    return wp.abs(wp.dot(axis, delta))-shape_radius(axis, sa, ka, a)-shape_radius(axis, sb, kb, b)


@wp.func
def basis_axis(i: int) -> wp.vec3d:
    axis = wp.vec3d()
    axis[i] = wp.float64(1.0)
    return axis


@wp.kernel
def collision_depth(p: wp.array2d(dtype=wp.vec3d), r: wp.array2d(dtype=wp.quatd),
                    pairs: wp.array2d(dtype=wp.int32), sizes: wp.array(dtype=wp.vec3d), kinds: wp.array(dtype=wp.int32),
                    result: wp.array2d(dtype=wp.float64)):
    env, index = wp.tid()
    ia, ib = pairs[index, 0], pairs[index, 1]
    a, b, sa, sb, ka, kb = r[env, ia], r[env, ib], sizes[ia], sizes[ib], kinds[ia], kinds[ib]
    delta = p[env, ib]-p[env, ia]
    value = separation(delta, delta, a, b, sa, sb, ka, kb)
    # 轴集合与原 Torch 验收完全相同，找到严格分离证据后该对深度为零。
    if value < wp.float64(0.0):
        for i in range(3):
            aa = wp.quat_rotate(a, basis_axis(i))
            bb = wp.quat_rotate(b, basis_axis(i))
            value = wp.max(value, separation(aa, delta, a, b, sa, sb, ka, kb))
            value = wp.max(value, separation(bb, delta, a, b, sa, sb, ka, kb))
            if value >= wp.float64(0.0):
                break
    if value < wp.float64(0.0):
        for i in range(3):
            aa = wp.quat_rotate(a, basis_axis(i))
            for j in range(3):
                bb = wp.quat_rotate(b, basis_axis(j))
                value = wp.max(value, separation(wp.cross(aa, bb), delta, a, b, sa, sb, ka, kb))
    result[env, index] = wp.max(wp.float64(0.0), -value)


class WarpGeometry:
    """保留全部原碰撞对及全部分离轴，融合每对几何的局部投影。"""

    def __init__(self, original):
        wp.init()
        self.fk = original.fk
        self.depth_tolerance = original.depth_tolerance
        self.geom_count = len(original.body)
        self.foot_shape = tuple(original.feet.shape)
        self.pair_count = len(original.pairs)
        self.model_tensors = (original.body.int(), original.position, original.quat, original.size,
                              original.kind.int(), original.feet.int(), original.pairs.int())
        types = (wp.int32, wp.vec3d, wp.vec4d, wp.vec3d, wp.int32, wp.int32, wp.int32)
        self.model = tuple(wp.from_torch(x, dtype=k) for x, k in zip(self.model_tensors, types, strict=True))

    def clearance(self, pose):
        ref = pose.link_position
        b = len(ref)
        p, r = ref.new_empty((b, self.geom_count, 3)), ref.new_empty((b, self.geom_count, 4))
        z, depth = ref.new_empty((b, *self.foot_shape)), ref.new_empty((b, self.pair_count))
        p_dev, r_dev = wp.from_torch(p, dtype=wp.vec3d), wp.from_torch(r, dtype=wp.quatd)
        body, local, quat, sizes, kinds, feet, pairs = self.model
        device = self.fk.device
        stream = wp.stream_from_torch(torch.cuda.current_stream(device)) if device.type == "cuda" else None
        options = dict(device=str(device), stream=stream, record_tape=False)
        wp.launch(geometry_pose, dim=(b, self.geom_count),
                  inputs=(wp.from_torch(ref, dtype=wp.vec3d), wp.from_torch(pose.link_orientation, dtype=wp.vec4d),
                          body, local, quat), outputs=(p_dev, r_dev), **options)
        wp.launch(minimum_z, dim=(b, *self.foot_shape), inputs=(p_dev, r_dev, feet, sizes, kinds),
                  outputs=(wp.from_torch(z),), **options)
        wp.launch(collision_depth, dim=(b, self.pair_count), inputs=(p_dev, r_dev, pairs, sizes, kinds),
                  outputs=(wp.from_torch(depth),), **options)
        return z.amin(-1), depth.amax(-1)
