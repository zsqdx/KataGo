"""Fused Z2-equivariant Hadamard-Add + RMSNorm / FixScale-SiLU + Hadamard-Split Triton kernels.

Uses torch.library.triton_op + wrap_triton so torch.compile lowers kernel launches directly into
Inductor's wrapper (~4x lower CPU dispatch overhead than opaque custom_op).
All normalization, residual merge, SiLU, and Hadamard math runs in FP32 with a single rounding to
the activation dtype (fp16/bf16). Backward reductions use deterministic persistent split-K
(4 * num_sm CTAs, zero atomics).
"""

from __future__ import annotations

import torch
from torch.library import triton_op, wrap_triton
import triton
import triton.language as tl

_SM_COUNT_CACHE: dict[int, int] = {}


def _get_num_sm(device: torch.device) -> int:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    n = _SM_COUNT_CACHE.get(idx)
    if n is None:
        n = torch.cuda.get_device_properties(idx).multi_processor_count
        _SM_COUNT_CACHE[idx] = n
    return n


def _tile_cfg(C: int) -> tuple[int, int, int]:
    block_c = max(16, triton.next_power_of_2(C))
    # Swept on RTX 5090 sm_120: C=128 peaks at bm=4, nw=2 (~21us fwd/bwd, L2 resident);
    # C=256 peaks at bm=16, nw=4 (~113us fwd, ~118us bwd, 1.55 TB/s DRAM).
    if block_c == 128:
        return 4, 128, 2
    if block_c == 256:
        return 16, 256, 4
    block_m = max(1, min(16, 1024 // block_c))
    num_warps = 4 if block_c <= 512 else 8
    return block_m, block_c, num_warps


# ================================================================================================
# 1. Fused Z2 (Optional Hadamard-Merge Residual Add) + RMSNorm + Hadamard-Split
# ================================================================================================

@triton.jit
def _z2_rmsnorm_split_fwd_kernel(
    X, RES_EO, W, EO_OUT, X_OUT, M, EPS,
    C: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_C: tl.constexpr, HAS_RES: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_c = tl.arange(0, BLOCK_C)
    mask = (offs_m < M)[:, None] & (offs_c < C)[None, :]
    m64 = offs_m.to(tl.int64)
    stride_half = tl.cast(M, tl.int64) * C
    offs_u = m64[:, None] * C + offs_c[None, :]
    offs_v = stride_half + offs_u

    inv_s2 = 0.7071067811865475
    xu = tl.load(X + offs_u, mask=mask, other=0.0).to(tl.float32)
    xv = tl.load(X + offs_v, mask=mask, other=0.0).to(tl.float32)

    if HAS_RES:
        re = tl.load(RES_EO + offs_u, mask=mask, other=0.0).to(tl.float32)
        ro = tl.load(RES_EO + offs_v, mask=mask, other=0.0).to(tl.float32)
        xu_lo = (xu + (re + ro) * inv_s2).to(X_OUT.dtype.element_ty)
        xv_lo = (xv + (re - ro) * inv_s2).to(X_OUT.dtype.element_ty)
        tl.store(X_OUT + offs_u, xu_lo, mask=mask)
        tl.store(X_OUT + offs_v, xv_lo, mask=mask)
        xu = xu_lo.to(tl.float32)
        xv = xv_lo.to(tl.float32)

    w = tl.load(W + offs_c, mask=offs_c < C, other=0.0).to(tl.float32)
    inv_c = 1.0 / C
    rstd_u = tl.rsqrt(tl.sum(xu * xu, axis=1) * inv_c + EPS)
    rstd_v = tl.rsqrt(tl.sum(xv * xv, axis=1) * inv_c + EPS)
    yu = xu * rstd_u[:, None] * w[None, :]
    yv = xv * rstd_v[:, None] * w[None, :]

    e = (yu + yv) * inv_s2
    o = (yu - yv) * inv_s2
    tl.store(EO_OUT + offs_u, e.to(EO_OUT.dtype.element_ty), mask=mask)
    tl.store(EO_OUT + offs_v, o.to(EO_OUT.dtype.element_ty), mask=mask)


@triton.jit
def _z2_rmsnorm_split_bwd_stage1_kernel(
    DEO, DX_RES, X, W, DX, DRES_EO, PARTIALS_DW, M, EPS,
    C: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_C: tl.constexpr,
    HAS_DX_RES: tl.constexpr, WRITE_DRES_EO: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    num_tiles = tl.cdiv(M, BLOCK_M)
    base_tiles = num_tiles // num_progs
    rem = num_tiles % num_progs
    tile_start = pid * base_tiles + tl.minimum(pid, rem)
    tile_end = tile_start + base_tiles + tl.where(pid < rem, 1, 0)

    offs_c = tl.arange(0, BLOCK_C)
    mask_c = offs_c < C
    w = tl.load(W + offs_c, mask=mask_c, other=0.0).to(tl.float32)
    dw_acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
    inv_c = 1.0 / C
    inv_s2 = 0.7071067811865475
    stride_half = tl.cast(M, tl.int64) * C

    for tile_id in range(tile_start, tile_end):
        offs_m = tile_id * BLOCK_M + tl.arange(0, BLOCK_M)
        mask = (offs_m < M)[:, None] & mask_c[None, :]
        offs_u = offs_m.to(tl.int64)[:, None] * C + offs_c[None, :]
        offs_v = stride_half + offs_u

        xu = tl.load(X + offs_u, mask=mask, other=0.0).to(tl.float32)
        xv = tl.load(X + offs_v, mask=mask, other=0.0).to(tl.float32)
        de = tl.load(DEO + offs_u, mask=mask, other=0.0).to(tl.float32)
        do = tl.load(DEO + offs_v, mask=mask, other=0.0).to(tl.float32)

        dyu = (de + do) * inv_s2
        dyv = (de - do) * inv_s2

        rstd_u = tl.rsqrt(tl.sum(xu * xu, axis=1) * inv_c + EPS)
        rstd_v = tl.rsqrt(tl.sum(xv * xv, axis=1) * inv_c + EPS)
        xhu = xu * rstd_u[:, None]
        xhv = xv * rstd_v[:, None]
        dw_acc += tl.sum(dyu * xhu + dyv * xhv, axis=0)

        dywu = dyu * w[None, :]
        dywv = dyv * w[None, :]
        dot_u = tl.sum(dywu * xhu, axis=1) * inv_c
        dot_v = tl.sum(dywv * xhv, axis=1) * inv_c
        dxu = (dywu - xhu * dot_u[:, None]) * rstd_u[:, None]
        dxv = (dywv - xhv * dot_v[:, None]) * rstd_v[:, None]

        if HAS_DX_RES:
            dxu += tl.load(DX_RES + offs_u, mask=mask, other=0.0).to(tl.float32)
            dxv += tl.load(DX_RES + offs_v, mask=mask, other=0.0).to(tl.float32)

        tl.store(DX + offs_u, dxu.to(DX.dtype.element_ty), mask=mask)
        tl.store(DX + offs_v, dxv.to(DX.dtype.element_ty), mask=mask)

        if WRITE_DRES_EO:
            dre = (dxu + dxv) * inv_s2
            dro = (dxu - dxv) * inv_s2
            tl.store(DRES_EO + offs_u, dre.to(DRES_EO.dtype.element_ty), mask=mask)
            tl.store(DRES_EO + offs_v, dro.to(DRES_EO.dtype.element_ty), mask=mask)

    tl.store(PARTIALS_DW + pid.to(tl.int64) * C + offs_c, dw_acc, mask=mask_c)


@triton.jit
def _stage2_reduce_1vec_kernel(
    PARTIALS, OUT, P, C: tl.constexpr, BLOCK_P: tl.constexpr, BLOCK_C: tl.constexpr,
):
    offs_c = tl.arange(0, BLOCK_C)
    mask_c = offs_c < C
    acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
    for p0 in range(0, P, BLOCK_P):
        offs_p = p0 + tl.arange(0, BLOCK_P)
        mask = (offs_p < P)[:, None] & mask_c[None, :]
        acc += tl.sum(
            tl.load(PARTIALS + offs_p.to(tl.int64)[:, None] * C + offs_c[None, :], mask=mask, other=0.0),
            axis=0,
        )
    tl.store(OUT + offs_c, acc.to(OUT.dtype.element_ty), mask=mask_c)


@triton_op("katago::fused_z2_rmsnorm_split_bwd_nores", mutates_args={})
def fused_z2_rmsnorm_split_bwd_nores(
    deo: torch.Tensor, x: torch.Tensor, weight: torch.Tensor, eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    x = x.contiguous()
    deo = deo.contiguous()
    weight_c = weight.contiguous()
    C = x.shape[-1]
    M = (x.numel() // C) // 2
    dx = torch.empty_like(x)
    num_progs = 4 * _get_num_sm(x.device)
    block_m, block_c, num_warps = _tile_cfg(C)
    partials = torch.empty((num_progs, C), dtype=torch.float32, device=x.device)
    dummy_dxres = x.new_empty((0,))
    dummy_dres = x.new_empty((0,))
    wrap_triton(_z2_rmsnorm_split_bwd_stage1_kernel)[(num_progs,)](
        deo, dummy_dxres, x, weight_c, dx, dummy_dres, partials,
        M, float(eps), C=C, BLOCK_M=block_m, BLOCK_C=block_c,
        HAS_DX_RES=False, WRITE_DRES_EO=False, num_warps=num_warps,
    )
    dw = torch.empty_like(weight)
    wrap_triton(_stage2_reduce_1vec_kernel)[(1,)](
        partials, dw, num_progs, C=C, BLOCK_P=64, BLOCK_C=block_c, num_warps=num_warps,
    )
    return dx, dw


@triton_op("katago::fused_z2_rmsnorm_split_bwd_res", mutates_args={})
def fused_z2_rmsnorm_split_bwd_res(
    deo: torch.Tensor, dx_res: torch.Tensor, x: torch.Tensor, weight: torch.Tensor, eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x = x.contiguous()
    deo = deo.contiguous()
    dx_res = dx_res.contiguous()
    weight_c = weight.contiguous()
    C = x.shape[-1]
    M = (x.numel() // C) // 2
    dx = torch.empty_like(x)
    dres_eo = torch.empty((2, M, C), dtype=x.dtype, device=x.device)
    num_progs = 4 * _get_num_sm(x.device)
    block_m, block_c, num_warps = _tile_cfg(C)
    partials = torch.empty((num_progs, C), dtype=torch.float32, device=x.device)
    wrap_triton(_z2_rmsnorm_split_bwd_stage1_kernel)[(num_progs,)](
        deo, dx_res, x, weight_c, dx, dres_eo, partials,
        M, float(eps), C=C, BLOCK_M=block_m, BLOCK_C=block_c,
        HAS_DX_RES=True, WRITE_DRES_EO=True, num_warps=num_warps,
    )
    dw = torch.empty_like(weight)
    wrap_triton(_stage2_reduce_1vec_kernel)[(1,)](
        partials, dw, num_progs, C=C, BLOCK_P=64, BLOCK_C=block_c, num_warps=num_warps,
    )
    return dx, dres_eo, dw


@triton_op("katago::fused_z2_rmsnorm_split_bwd_res_nodx", mutates_args={})
def fused_z2_rmsnorm_split_bwd_res_nodx(
    deo: torch.Tensor, x: torch.Tensor, weight: torch.Tensor, eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x = x.contiguous()
    deo = deo.contiguous()
    weight_c = weight.contiguous()
    C = x.shape[-1]
    M = (x.numel() // C) // 2
    dx = torch.empty_like(x)
    dres_eo = torch.empty((2, M, C), dtype=x.dtype, device=x.device)
    num_progs = 4 * _get_num_sm(x.device)
    block_m, block_c, num_warps = _tile_cfg(C)
    partials = torch.empty((num_progs, C), dtype=torch.float32, device=x.device)
    dummy_dxres = x.new_empty((0,))
    wrap_triton(_z2_rmsnorm_split_bwd_stage1_kernel)[(num_progs,)](
        deo, dummy_dxres, x, weight_c, dx, dres_eo, partials,
        M, float(eps), C=C, BLOCK_M=block_m, BLOCK_C=block_c,
        HAS_DX_RES=False, WRITE_DRES_EO=True, num_warps=num_warps,
    )
    dw = torch.empty_like(weight)
    wrap_triton(_stage2_reduce_1vec_kernel)[(1,)](
        partials, dw, num_progs, C=C, BLOCK_P=64, BLOCK_C=block_c, num_warps=num_warps,
    )
    return dx, dres_eo, dw


@triton_op("katago::fused_z2_rmsnorm_split_fwd", mutates_args={})
def fused_z2_rmsnorm_split_fwd(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    x = x.contiguous()
    weight_c = weight.contiguous()
    C = x.shape[-1]
    M = (x.numel() // C) // 2
    eo = torch.empty((2, M, C), dtype=x.dtype, device=x.device)
    block_m, block_c, num_warps = _tile_cfg(C)
    dummy_res = x.new_empty((0,))
    dummy_xout = x.new_empty((0,))
    wrap_triton(_z2_rmsnorm_split_fwd_kernel)[lambda meta: (triton.cdiv(M, meta["BLOCK_M"]),)](
        x, dummy_res, weight_c, eo, dummy_xout, M, float(eps),
        C=C, BLOCK_M=block_m, BLOCK_C=block_c, HAS_RES=False, num_warps=num_warps,
    )
    return eo


def _rmsnorm_setup_ctx(ctx, inputs, output):
    x, weight, eps = inputs
    ctx.save_for_backward(x, weight)
    ctx.eps = eps


def _rmsnorm_bwd(ctx, deo):
    x, weight = ctx.saved_tensors
    dx, dw = fused_z2_rmsnorm_split_bwd_nores(deo, x, weight, ctx.eps)
    return dx, dw, None


fused_z2_rmsnorm_split_fwd.register_autograd(_rmsnorm_bwd, setup_context=_rmsnorm_setup_ctx)


@triton_op("katago::fused_z2_add_rmsnorm_split_fwd", mutates_args={})
def fused_z2_add_rmsnorm_split_fwd(
    x: torch.Tensor, res_eo: torch.Tensor, weight: torch.Tensor, eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    x = x.contiguous()
    res_eo = res_eo.contiguous()
    weight_c = weight.contiguous()
    C = x.shape[-1]
    M = (x.numel() // C) // 2
    eo = torch.empty((2, M, C), dtype=x.dtype, device=x.device)
    x_out = torch.empty_like(x)
    block_m, block_c, num_warps = _tile_cfg(C)
    wrap_triton(_z2_rmsnorm_split_fwd_kernel)[lambda meta: (triton.cdiv(M, meta["BLOCK_M"]),)](
        x, res_eo, weight_c, eo, x_out, M, float(eps),
        C=C, BLOCK_M=block_m, BLOCK_C=block_c, HAS_RES=True, num_warps=num_warps,
    )
    return eo, x_out


def _add_rmsnorm_setup_ctx(ctx, inputs, output):
    _x, _res_eo, weight, eps = inputs
    _eo, x_out = output
    ctx.save_for_backward(x_out, weight)
    ctx.eps = eps


def _add_rmsnorm_bwd(ctx, deo, dx_sum):
    x_out, weight = ctx.saved_tensors
    if deo is None:
        C = x_out.shape[-1]
        M = (x_out.numel() // C) // 2
        d2 = dx_sum.reshape(2, M, C)
        inv_s2 = 0.7071067811865475
        dres_eo = torch.stack(((d2[0] + d2[1]) * inv_s2, (d2[0] - d2[1]) * inv_s2), dim=0)
        return dx_sum, dres_eo, None, None
    if dx_sum is None:
        dx, dres_eo, dw = fused_z2_rmsnorm_split_bwd_res_nodx(deo, x_out, weight, ctx.eps)
    else:
        dx, dres_eo, dw = fused_z2_rmsnorm_split_bwd_res(deo, dx_sum, x_out, weight, ctx.eps)
    return dx, dres_eo, dw, None


fused_z2_add_rmsnorm_split_fwd.register_autograd(_add_rmsnorm_bwd, setup_context=_add_rmsnorm_setup_ctx)


# ================================================================================================
# 2. Fused Z2 (Optional Hadamard-Merge Residual Add) + FixScale + SiLU + Hadamard-Split
# ================================================================================================

@triton.jit
def _z2_fixscale_silu_split_fwd_kernel(
    X, RES_EO, GAMMA, BETA, EO_OUT, X_OUT, M, SCALE,
    C: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_C: tl.constexpr,
    HAS_RES: tl.constexpr, CENTER_1: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_c = tl.arange(0, BLOCK_C)
    mask = (offs_m < M)[:, None] & (offs_c < C)[None, :]
    m64 = offs_m.to(tl.int64)
    stride_half = tl.cast(M, tl.int64) * C
    offs_u = m64[:, None] * C + offs_c[None, :]
    offs_v = stride_half + offs_u

    inv_s2 = 0.7071067811865475
    xu = tl.load(X + offs_u, mask=mask, other=0.0).to(tl.float32)
    xv = tl.load(X + offs_v, mask=mask, other=0.0).to(tl.float32)

    if HAS_RES:
        re = tl.load(RES_EO + offs_u, mask=mask, other=0.0).to(tl.float32)
        ro = tl.load(RES_EO + offs_v, mask=mask, other=0.0).to(tl.float32)
        xu_lo = (xu + (re + ro) * inv_s2).to(X_OUT.dtype.element_ty)
        xv_lo = (xv + (re - ro) * inv_s2).to(X_OUT.dtype.element_ty)
        tl.store(X_OUT + offs_u, xu_lo, mask=mask)
        tl.store(X_OUT + offs_v, xv_lo, mask=mask)
        xu = xu_lo.to(tl.float32)
        xv = xv_lo.to(tl.float32)

    g = tl.load(GAMMA + offs_c, mask=offs_c < C, other=0.0).to(tl.float32)
    b = tl.load(BETA + offs_c, mask=offs_c < C, other=0.0).to(tl.float32)
    g_eff = ((g + 1.0) * SCALE) if CENTER_1 else (g * SCALE)

    zu = xu * g_eff[None, :] + b[None, :]
    zv = xv * g_eff[None, :] + b[None, :]
    yu = zu * tl.sigmoid(zu)
    yv = zv * tl.sigmoid(zv)

    e = (yu + yv) * inv_s2
    o = (yu - yv) * inv_s2
    tl.store(EO_OUT + offs_u, e.to(EO_OUT.dtype.element_ty), mask=mask)
    tl.store(EO_OUT + offs_v, o.to(EO_OUT.dtype.element_ty), mask=mask)


@triton.jit
def _z2_fixscale_silu_split_bwd_stage1_kernel(
    DEO, DX_RES, X, GAMMA, BETA, DX, DRES_EO, PARTIALS_DG, PARTIALS_DB, M, SCALE,
    C: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_C: tl.constexpr,
    HAS_DX_RES: tl.constexpr, WRITE_DRES_EO: tl.constexpr, CENTER_1: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    num_tiles = tl.cdiv(M, BLOCK_M)
    base_tiles = num_tiles // num_progs
    rem = num_tiles % num_progs
    tile_start = pid * base_tiles + tl.minimum(pid, rem)
    tile_end = tile_start + base_tiles + tl.where(pid < rem, 1, 0)

    offs_c = tl.arange(0, BLOCK_C)
    mask_c = offs_c < C
    g = tl.load(GAMMA + offs_c, mask=mask_c, other=0.0).to(tl.float32)
    b = tl.load(BETA + offs_c, mask=mask_c, other=0.0).to(tl.float32)
    g_eff = ((g + 1.0) * SCALE) if CENTER_1 else (g * SCALE)

    dg_acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
    db_acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
    inv_s2 = 0.7071067811865475
    stride_half = tl.cast(M, tl.int64) * C

    for tile_id in range(tile_start, tile_end):
        offs_m = tile_id * BLOCK_M + tl.arange(0, BLOCK_M)
        mask = (offs_m < M)[:, None] & mask_c[None, :]
        offs_u = offs_m.to(tl.int64)[:, None] * C + offs_c[None, :]
        offs_v = stride_half + offs_u

        xu = tl.load(X + offs_u, mask=mask, other=0.0).to(tl.float32)
        xv = tl.load(X + offs_v, mask=mask, other=0.0).to(tl.float32)
        de = tl.load(DEO + offs_u, mask=mask, other=0.0).to(tl.float32)
        do = tl.load(DEO + offs_v, mask=mask, other=0.0).to(tl.float32)

        dyu = (de + do) * inv_s2
        dyv = (de - do) * inv_s2

        zu = xu * g_eff[None, :] + b[None, :]
        zv = xv * g_eff[None, :] + b[None, :]
        su = tl.sigmoid(zu)
        sv = tl.sigmoid(zv)
        dzu = dyu * (su * (1.0 + zu * (1.0 - su)))
        dzv = dyv * (sv * (1.0 + zv * (1.0 - sv)))

        db_acc += tl.sum(dzu + dzv, axis=0)
        dg_acc += tl.sum(dzu * xu + dzv * xv, axis=0)

        dxu = dzu * g_eff[None, :]
        dxv = dzv * g_eff[None, :]
        if HAS_DX_RES:
            dxu += tl.load(DX_RES + offs_u, mask=mask, other=0.0).to(tl.float32)
            dxv += tl.load(DX_RES + offs_v, mask=mask, other=0.0).to(tl.float32)

        tl.store(DX + offs_u, dxu.to(DX.dtype.element_ty), mask=mask)
        tl.store(DX + offs_v, dxv.to(DX.dtype.element_ty), mask=mask)

        if WRITE_DRES_EO:
            dre = (dxu + dxv) * inv_s2
            dro = (dxu - dxv) * inv_s2
            tl.store(DRES_EO + offs_u, dre.to(DRES_EO.dtype.element_ty), mask=mask)
            tl.store(DRES_EO + offs_v, dro.to(DRES_EO.dtype.element_ty), mask=mask)

    p_off = pid.to(tl.int64) * C + offs_c
    tl.store(PARTIALS_DG + p_off, dg_acc * SCALE, mask=mask_c)
    tl.store(PARTIALS_DB + p_off, db_acc, mask=mask_c)


@triton.jit
def _stage2_reduce_2vec_kernel(
    P1, P2, O1, O2, P, C: tl.constexpr, BLOCK_P: tl.constexpr, BLOCK_C: tl.constexpr,
):
    offs_c = tl.arange(0, BLOCK_C)
    mask_c = offs_c < C
    a1 = tl.zeros((BLOCK_C,), dtype=tl.float32)
    a2 = tl.zeros((BLOCK_C,), dtype=tl.float32)
    for p0 in range(0, P, BLOCK_P):
        offs_p = p0 + tl.arange(0, BLOCK_P)
        mask = (offs_p < P)[:, None] & mask_c[None, :]
        offs = offs_p.to(tl.int64)[:, None] * C + offs_c[None, :]
        a1 += tl.sum(tl.load(P1 + offs, mask=mask, other=0.0), axis=0)
        a2 += tl.sum(tl.load(P2 + offs, mask=mask, other=0.0), axis=0)
    tl.store(O1 + offs_c, a1.to(O1.dtype.element_ty), mask=mask_c)
    tl.store(O2 + offs_c, a2.to(O2.dtype.element_ty), mask=mask_c)


@triton_op("katago::fused_z2_fixscale_silu_split_bwd_nores", mutates_args={})
def fused_z2_fixscale_silu_split_bwd_nores(
    deo: torch.Tensor, x: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor, scale: float, center_1: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x = x.contiguous()
    deo = deo.contiguous()
    g_flat = gamma.reshape(-1).contiguous()
    b_flat = beta.reshape(-1).contiguous()
    C = x.shape[-1]
    M = (x.numel() // C) // 2
    dx = torch.empty_like(x)
    num_progs = 4 * _get_num_sm(x.device)
    block_m, block_c, num_warps = _tile_cfg(C)
    p_dg = torch.empty((num_progs, C), dtype=torch.float32, device=x.device)
    p_db = torch.empty((num_progs, C), dtype=torch.float32, device=x.device)
    dummy_dxres = x.new_empty((0,))
    dummy_dres = x.new_empty((0,))
    wrap_triton(_z2_fixscale_silu_split_bwd_stage1_kernel)[(num_progs,)](
        deo, dummy_dxres, x, g_flat, b_flat, dx, dummy_dres, p_dg, p_db, M, float(scale),
        C=C, BLOCK_M=block_m, BLOCK_C=block_c,
        HAS_DX_RES=False, WRITE_DRES_EO=False, CENTER_1=center_1, num_warps=num_warps,
    )
    dg = torch.empty_like(g_flat)
    db = torch.empty_like(b_flat)
    wrap_triton(_stage2_reduce_2vec_kernel)[(1,)](
        p_dg, p_db, dg, db, num_progs, C=C, BLOCK_P=64, BLOCK_C=block_c, num_warps=num_warps,
    )
    return dx, dg.view_as(gamma), db.view_as(beta)


@triton_op("katago::fused_z2_fixscale_silu_split_bwd_res", mutates_args={})
def fused_z2_fixscale_silu_split_bwd_res(
    deo: torch.Tensor, dx_res: torch.Tensor, x: torch.Tensor,
    gamma: torch.Tensor, beta: torch.Tensor, scale: float, center_1: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    x = x.contiguous()
    deo = deo.contiguous()
    dx_res = dx_res.contiguous()
    g_flat = gamma.reshape(-1).contiguous()
    b_flat = beta.reshape(-1).contiguous()
    C = x.shape[-1]
    M = (x.numel() // C) // 2
    dx = torch.empty_like(x)
    dres_eo = torch.empty((2, M, C), dtype=x.dtype, device=x.device)
    num_progs = 4 * _get_num_sm(x.device)
    block_m, block_c, num_warps = _tile_cfg(C)
    p_dg = torch.empty((num_progs, C), dtype=torch.float32, device=x.device)
    p_db = torch.empty((num_progs, C), dtype=torch.float32, device=x.device)
    wrap_triton(_z2_fixscale_silu_split_bwd_stage1_kernel)[(num_progs,)](
        deo, dx_res, x, g_flat, b_flat, dx, dres_eo, p_dg, p_db, M, float(scale),
        C=C, BLOCK_M=block_m, BLOCK_C=block_c,
        HAS_DX_RES=True, WRITE_DRES_EO=True, CENTER_1=center_1, num_warps=num_warps,
    )
    dg = torch.empty_like(g_flat)
    db = torch.empty_like(b_flat)
    wrap_triton(_stage2_reduce_2vec_kernel)[(1,)](
        p_dg, p_db, dg, db, num_progs, C=C, BLOCK_P=64, BLOCK_C=block_c, num_warps=num_warps,
    )
    return dx, dres_eo, dg.view_as(gamma), db.view_as(beta)


@triton_op("katago::fused_z2_fixscale_silu_split_bwd_res_nodx", mutates_args={})
def fused_z2_fixscale_silu_split_bwd_res_nodx(
    deo: torch.Tensor, x: torch.Tensor,
    gamma: torch.Tensor, beta: torch.Tensor, scale: float, center_1: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    x = x.contiguous()
    deo = deo.contiguous()
    g_flat = gamma.reshape(-1).contiguous()
    b_flat = beta.reshape(-1).contiguous()
    C = x.shape[-1]
    M = (x.numel() // C) // 2
    dx = torch.empty_like(x)
    dres_eo = torch.empty((2, M, C), dtype=x.dtype, device=x.device)
    num_progs = 4 * _get_num_sm(x.device)
    block_m, block_c, num_warps = _tile_cfg(C)
    p_dg = torch.empty((num_progs, C), dtype=torch.float32, device=x.device)
    p_db = torch.empty((num_progs, C), dtype=torch.float32, device=x.device)
    dummy_dxres = x.new_empty((0,))
    wrap_triton(_z2_fixscale_silu_split_bwd_stage1_kernel)[(num_progs,)](
        deo, dummy_dxres, x, g_flat, b_flat, dx, dres_eo, p_dg, p_db, M, float(scale),
        C=C, BLOCK_M=block_m, BLOCK_C=block_c,
        HAS_DX_RES=False, WRITE_DRES_EO=True, CENTER_1=center_1, num_warps=num_warps,
    )
    dg = torch.empty_like(g_flat)
    db = torch.empty_like(b_flat)
    wrap_triton(_stage2_reduce_2vec_kernel)[(1,)](
        p_dg, p_db, dg, db, num_progs, C=C, BLOCK_P=64, BLOCK_C=block_c, num_warps=num_warps,
    )
    return dx, dres_eo, dg.view_as(gamma), db.view_as(beta)


@triton_op("katago::fused_z2_fixscale_silu_split_fwd", mutates_args={})
def fused_z2_fixscale_silu_split_fwd(
    x: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor, scale: float, center_1: bool,
) -> torch.Tensor:
    x = x.contiguous()
    g_flat = gamma.reshape(-1).contiguous()
    b_flat = beta.reshape(-1).contiguous()
    C = x.shape[-1]
    M = (x.numel() // C) // 2
    eo = torch.empty((2, M, C), dtype=x.dtype, device=x.device)
    block_m, block_c, num_warps = _tile_cfg(C)
    dummy_res = x.new_empty((0,))
    dummy_xout = x.new_empty((0,))
    wrap_triton(_z2_fixscale_silu_split_fwd_kernel)[lambda meta: (triton.cdiv(M, meta["BLOCK_M"]),)](
        x, dummy_res, g_flat, b_flat, eo, dummy_xout, M, float(scale),
        C=C, BLOCK_M=block_m, BLOCK_C=block_c, HAS_RES=False, CENTER_1=center_1, num_warps=num_warps,
    )
    return eo


def _fixscale_setup_ctx(ctx, inputs, output):
    x, gamma, beta, scale, center_1 = inputs
    ctx.save_for_backward(x, gamma, beta)
    ctx.scale = scale
    ctx.center_1 = center_1


def _fixscale_bwd(ctx, deo):
    x, gamma, beta = ctx.saved_tensors
    dx, dg, db = fused_z2_fixscale_silu_split_bwd_nores(deo, x, gamma, beta, ctx.scale, ctx.center_1)
    return dx, dg, db, None, None


fused_z2_fixscale_silu_split_fwd.register_autograd(_fixscale_bwd, setup_context=_fixscale_setup_ctx)


@triton_op("katago::fused_z2_add_fixscale_silu_split_fwd", mutates_args={})
def fused_z2_add_fixscale_silu_split_fwd(
    x: torch.Tensor, res_eo: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor, scale: float, center_1: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    x = x.contiguous()
    res_eo = res_eo.contiguous()
    g_flat = gamma.reshape(-1).contiguous()
    b_flat = beta.reshape(-1).contiguous()
    C = x.shape[-1]
    M = (x.numel() // C) // 2
    eo = torch.empty((2, M, C), dtype=x.dtype, device=x.device)
    x_out = torch.empty_like(x)
    block_m, block_c, num_warps = _tile_cfg(C)
    wrap_triton(_z2_fixscale_silu_split_fwd_kernel)[lambda meta: (triton.cdiv(M, meta["BLOCK_M"]),)](
        x, res_eo, g_flat, b_flat, eo, x_out, M, float(scale),
        C=C, BLOCK_M=block_m, BLOCK_C=block_c, HAS_RES=True, CENTER_1=center_1, num_warps=num_warps,
    )
    return eo, x_out


def _add_fixscale_setup_ctx(ctx, inputs, output):
    _x, _res_eo, gamma, beta, scale, center_1 = inputs
    _eo, x_out = output
    ctx.save_for_backward(x_out, gamma, beta)
    ctx.scale = scale
    ctx.center_1 = center_1


def _add_fixscale_bwd(ctx, deo, dx_sum):
    x_out, gamma, beta = ctx.saved_tensors
    if deo is None:
        C = x_out.shape[-1]
        M = (x_out.numel() // C) // 2
        d2 = dx_sum.reshape(2, M, C)
        inv_s2 = 0.7071067811865475
        dres_eo = torch.stack(((d2[0] + d2[1]) * inv_s2, (d2[0] - d2[1]) * inv_s2), dim=0)
        return dx_sum, dres_eo, None, None, None, None
    if dx_sum is None:
        dx, dres_eo, dg, db = fused_z2_fixscale_silu_split_bwd_res_nodx(
            deo, x_out, gamma, beta, ctx.scale, ctx.center_1,
        )
    else:
        dx, dres_eo, dg, db = fused_z2_fixscale_silu_split_bwd_res(
            deo, dx_sum, x_out, gamma, beta, ctx.scale, ctx.center_1,
        )
    return dx, dres_eo, dg, db, None, None


fused_z2_add_fixscale_silu_split_fwd.register_autograd(_add_fixscale_bwd, setup_context=_add_fixscale_setup_ctx)
