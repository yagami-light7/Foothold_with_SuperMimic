"""双边线性约束凸 QP。解析无活动约束时直接解，其余用批量原始-对偶内点迭代。"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .m311_kinematics import choose


@dataclass(slots=True)
class QPBatch:
    solution: torch.Tensor
    success: torch.Tensor
    primal_error: torch.Tensor
    iterations: torch.Tensor
    kkt_error: torch.Tensor | None = None
    regularization: torch.Tensor | None = None


def matvec(matrix, vector):
    return (matrix @ vector.unsqueeze(-1)).squeeze(-1)


def _primal_violation(matrix, lower, upper, x):
    """计算原始约束盒 lower <= matrix @ x <= upper 的最大违反量。"""
    y = matvec(matrix, x)
    return torch.maximum(lower-y, y-upper).clamp_min(0.).amax(-1)


def _kkt_residual(H, g, A, At, bound, x, s, z, *, normalize_kkt=False):
    """基于原始未正则化 (H, g, A, bound) 计算 KKT 残差。"""
    r_primal = matvec(A, x)+s-bound
    hx = matvec(H, x)
    atz = matvec(At, z)
    r_dual = hx+g+atz
    product = s*z
    rp_max = r_primal.abs().amax(-1)
    rd_max = r_dual.abs().amax(-1)
    comp_max = product.amax(-1)
    if normalize_kkt:
        # 对偶残差按 max(1, ||g||_inf, ||Hx||_inf, ||A^T z||_inf) 归一化，避免大梯度或大乘子压垮 FP64 舍入底。
        rp_scale = bound.abs().amax(-1).clamp_min(1.)
        dual_scale = torch.maximum(g.abs().amax(-1), torch.maximum(hx.abs().amax(-1), atz.abs().amax(-1))).clamp_min(1.)
        kkt_err = torch.maximum(torch.maximum(rp_max/rp_scale, rd_max/dual_scale), comp_max/dual_scale)
    else:
        kkt_err = torch.maximum(torch.maximum(rp_max, rd_max), comp_max)
    return r_primal, r_dual, product, kkt_err


def _run_ipm(H, g, matrix, lower, upper, A, At, bound, x0, active_init, *,
             budget, primal_tolerance, kkt_tolerance, normalize_kkt, reg=0.):
    """执行一次批量原始-对偶内点迭代；reg>0 时仅对牛顿矩阵做原始-对偶对角正则，残差始终用原始 H 评估。"""
    batch, dim = g.shape
    eye = torch.eye(dim, device=g.device, dtype=g.dtype)
    x = x0.clone()
    active = active_init.clone()
    s = (bound-matvec(A, x)).clamp_min(.25)
    z = torch.ones_like(s)
    tiny, infinity = 1e-18, torch.inf
    ones = torch.ones_like(x)
    count = torch.zeros(batch, dtype=torch.long, device=g.device)
    success = torch.zeros(batch, dtype=torch.bool, device=g.device)
    chol_failed = torch.zeros(batch, dtype=torch.bool, device=g.device)
    residual = _primal_violation(matrix, lower, upper, x)
    final_kkt = torch.full((batch,), infinity, device=g.device, dtype=g.dtype)

    def step_length(values, increments, fraction):
        ratios = torch.where(increments < 0., -values/increments, infinity).amin(-1)
        return (fraction*ratios).clamp(max=1.)

    for _ in range(budget):
        r_primal, r_dual, product, kkt_err = _kkt_residual(
            H, g, A, At, bound, x, s, z, normalize_kkt=normalize_kkt)
        residual = _primal_violation(matrix, lower, upper, x)
        reached = active & torch.isfinite(x).all(-1) & (residual <= primal_tolerance) & (kkt_err <= kkt_tolerance)
        final_kkt = torch.where(reached | active, kkt_err, final_kkt)
        success |= reached
        active &= ~reached
        if not bool(active.any()):
            break
        count += active
        if reg > 0.:
            # 原始-对偶对角正则限制 z/(s + reg*z) <= 1/reg，防止接近边界时法方程条件数溢出导致 Cholesky 崩溃。
            denom = (s+reg*z).clamp_min(tiny)
            ratio = z/denom
            K = H+reg*eye+At @ (ratio[..., None]*A)
        else:
            ratio = z/s
            K = H+At @ (ratio[..., None]*A)
        K = choose(active, K, eye.expand_as(K))
        factor, chol_info = torch.linalg.cholesky_ex(K, check_errors=False)
        chol_failed |= active & ~chol_info.eq(0)
        active &= chol_info.eq(0)
        if not bool(active.any()):
            break
        factor = choose(active, factor, eye.expand_as(factor))

        def direction(center):
            if reg > 0.:
                rhs = -r_dual+matvec(At, (center-z*r_primal)/denom)
                dx = torch.cholesky_solve(choose(active, rhs, 0.*ones).unsqueeze(-1), factor).squeeze(-1)
                dz = (z*matvec(A, dx)-(center-z*r_primal))/denom
                ds = -r_primal-matvec(A, dx)+reg*dz
            else:
                rhs = -r_dual+matvec(At, (center-z*r_primal)/s)
                dx = torch.cholesky_solve(choose(active, rhs, 0.*ones).unsqueeze(-1), factor).squeeze(-1)
                ds = -r_primal-matvec(A, dx)
                dz = -(center+z*ds)/s
            return dx, ds, dz

        _, ds_aff, dz_aff = direction(product)
        ap, ad = step_length(s, ds_aff, 1.), step_length(z, dz_aff, 1.)
        mu = product.mean(-1).clamp_min(tiny)
        mu_aff = ((s+ap[:, None]*ds_aff)*(z+ad[:, None]*dz_aff)).mean(-1).clamp_min(0.)
        center = product+ds_aff*dz_aff-((mu_aff/mu).clamp(0., 1.)**3*mu)[:, None]
        dx, ds, dz = direction(center)
        active &= torch.isfinite(dx).all(-1) & torch.isfinite(ds).all(-1) & torch.isfinite(dz).all(-1)
        ap, ad = step_length(s, ds, .995), step_length(z, dz, .995)
        x = choose(active, x+ap[:, None]*dx, x)
        s = choose(active, (s+ap[:, None]*ds).clamp_min(tiny), s)
        z = choose(active, (z+ad[:, None]*dz).clamp_min(tiny), z)

    # 退出循环后始终按原始未正则化 QP 复核最终解的可行性与 KKT 残差。
    _, _, _, kkt_err = _kkt_residual(H, g, A, At, bound, x, s, z, normalize_kkt=normalize_kkt)
    residual = _primal_violation(matrix, lower, upper, x)
    reached = active & torch.isfinite(x).all(-1) & (residual <= primal_tolerance) & (kkt_err <= kkt_tolerance)
    final_kkt = torch.where(reached | active, kkt_err, final_kkt)
    success |= reached
    exhausted = active & ~reached
    return x, success, residual, count, final_kkt, chol_failed, exhausted


def qp_batch(hessian, gradient, matrix, lower, upper, mask, *, budget=28, primal_tolerance=1e-8,
             kkt_tolerance=5e-10, normalize_kkt=False, regularization_retries=(), retry_budget=None):
    """在每个环境独立检查可行性及 KKT。不可行或数值失败时保留失败标志。"""
    batch, dim = gradient.shape
    eye = torch.eye(dim, device=gradient.device, dtype=gradient.dtype)
    valid = ((lower <= upper).all(-1) & torch.isfinite(gradient).all(-1)
             & torch.isfinite(hessian).flatten(1).all(-1) & torch.isfinite(matrix).flatten(1).all(-1))
    requested = valid & mask
    hessian = choose(requested, (hessian+hessian.mT)*.5, eye.expand_as(hessian))
    gradient = choose(requested, gradient, torch.zeros_like(gradient))
    h_scale = hessian.abs().amax(dim=(1, 2))
    if normalize_kkt:
        # 联合 Hessian 与梯度尺度归一化，避免 H=I 且梯度较大时内点对偶乘子过大。
        scale = torch.maximum(h_scale, gradient.abs().amax(-1)).clamp_min(1.)
    else:
        scale = h_scale.clamp_min(1.)
    H, g = hessian/scale[:, None, None], gradient/scale[:, None]
    x, info = torch.linalg.solve_ex(H, -g.unsqueeze(-1))
    x = x.squeeze(-1)
    numerical = info.eq(0) & torch.isfinite(x).all(-1)
    x = choose(numerical, x, torch.zeros_like(x))

    count = torch.zeros(batch, dtype=torch.long, device=gradient.device)
    residual = _primal_violation(matrix, lower, upper, x)
    unconstrained_dual = (matvec(H, x)+g).abs().amax(-1)
    kkt_error = torch.where(requested & numerical, unconstrained_dual, torch.full_like(residual, torch.inf))
    reg_used = torch.zeros_like(residual)
    success = requested & numerical & (residual <= primal_tolerance)
    if regularization_retries or normalize_kkt:
        success &= kkt_error <= kkt_tolerance
    active = requested & numerical & ~success
    if not bool(active.any()) and not (regularization_retries and bool((requested & ~numerical).any())):
        return QPBatch(x, success, residual, count, kkt_error, reg_used)

    bound = torch.cat((upper, -lower), dim=-1)
    A = torch.cat((matrix, -matrix), dim=1)
    keep = torch.isfinite(bound) & (requested & ~success)[:, None]
    A = torch.where(keep[..., None], A, 0.)
    bound = torch.where(keep, bound, 1.)
    At = A.mT

    chol_failed = torch.zeros(batch, dtype=torch.bool, device=gradient.device)
    exhausted = torch.zeros(batch, dtype=torch.bool, device=gradient.device)
    if bool(active.any()):
        x_ipm, ok_ipm, res_ipm, cnt_ipm, kkt_ipm, chol_failed, exhausted = _run_ipm(
            H, g, matrix, lower, upper, A, At, bound, x, active,
            budget=budget, primal_tolerance=primal_tolerance, kkt_tolerance=kkt_tolerance,
            normalize_kkt=normalize_kkt, reg=0.)
        x = choose(active, x_ipm, x)
        success |= ok_ipm
        residual = torch.where(active, res_ipm, residual)
        count = count+cnt_ipm
        kkt_error = torch.where(active, kkt_ipm, kkt_error)

    if regularization_retries:
        # 仅对确认为 Cholesky 分解失败、线性初解数值失败或 IPM 迭代耗尽的失败行做有限局部对角正则重试。
        need_retry = requested & ~success & (chol_failed | exhausted | ~numerical)
        r_budget = max(budget, 48) if retry_budget is None else retry_budget
        for reg in regularization_retries:
            if not bool(need_retry.any()):
                break
            ids = need_retry.nonzero(as_tuple=True)[0]
            H_sub, g_sub = H[ids], g[ids]
            M_sub, lo_sub, hi_sub = matrix[ids], lower[ids], upper[ids]
            A_sub, At_sub, b_sub = A[ids], At[ids], bound[ids]
            # 用正则化 Hessian 生成稳定初值，但所有可行性与 KKT 判据仍严格基于原始未正则化 H_sub。
            x0_sub, info_sub = torch.linalg.solve_ex(H_sub+reg*eye, -g_sub.unsqueeze(-1))
            x0_sub = x0_sub.squeeze(-1)
            ok0 = info_sub.eq(0) & torch.isfinite(x0_sub).all(-1)
            x0_sub = choose(ok0, x0_sub, torch.zeros_like(g_sub))
            sub_res0 = _primal_violation(M_sub, lo_sub, hi_sub, x0_sub)
            hx0 = matvec(H_sub, x0_sub)
            dual0 = (hx0+g_sub).abs().amax(-1)
            if normalize_kkt:
                scale0 = torch.maximum(g_sub.abs().amax(-1), hx0.abs().amax(-1)).clamp_min(1.)
                kkt0 = dual0/scale0
            else:
                kkt0 = dual0
            direct_ok = ok0 & (sub_res0 <= primal_tolerance) & (kkt0 <= kkt_tolerance)
            run_mask = ~direct_ok
            sub_x = x0_sub
            sub_ok = direct_ok
            sub_res = sub_res0
            sub_cnt = torch.zeros(len(ids), dtype=torch.long, device=gradient.device)
            sub_kkt = kkt0
            if bool(run_mask.any()):
                x_r, ok_r, res_r, cnt_r, kkt_r, _, _ = _run_ipm(
                    H_sub, g_sub, M_sub, lo_sub, hi_sub, A_sub, At_sub, b_sub, x0_sub, run_mask,
                    budget=r_budget, primal_tolerance=primal_tolerance, kkt_tolerance=kkt_tolerance,
                    normalize_kkt=normalize_kkt, reg=reg)
                sub_x = choose(run_mask, x_r, sub_x)
                sub_ok = sub_ok | ok_r
                sub_res = torch.where(run_mask, res_r, sub_res)
                sub_cnt = sub_cnt+cnt_r
                sub_kkt = torch.where(run_mask, kkt_r, sub_kkt)
            x[ids] = choose(sub_ok, sub_x, x[ids])
            success[ids] |= sub_ok
            residual[ids] = torch.where(sub_ok, sub_res, residual[ids])
            kkt_error[ids] = torch.where(sub_ok, sub_kkt, kkt_error[ids])
            count[ids] = count[ids]+sub_cnt
            reg_used[ids] = torch.where(sub_ok, float(reg), reg_used[ids])
            need_retry = need_retry & ~success

    return QPBatch(x, success, residual, count, kkt_error, reg_used)
