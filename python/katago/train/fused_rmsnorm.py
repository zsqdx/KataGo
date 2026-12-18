"""Fused 2-stage split-K Triton RMSNorm (+ optional fused residual add) custom ops.

PyTorch Inductor can choose num_splits=1 for outer dW reductions when the token count M is a
dynamic SymInt (packed tokens), launching only C/XBLOCK CTAs (e.g., 12 CTAs across 148 B200 SMs)
and leaving >90% of the GPU idle. These kernels:
- Keep weight and normalization math in fp32 while reading/writing activations in their autocast dtype.
- Recompute rstd in backward from saved x (zero extra activation memory or HBM traffic for rstd).
- Compute dX and partial dW in a single persistent split-K pass (4 * num_sm CTAs, zero atomics,
  deterministic), followed by a 1-CTA L2 reduction for dW.
- Optionally fuse `x_sum = x + residual` before RMSNorm in forward and `dx_total = dx_norm + dx_sum`
  in backward (`fused_add_rmsnorm_fwd`), eliminating standalone residual-add kernels.
"""

from typing import Optional

import torch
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


@triton.jit
def _rmsnorm_fwd_kernel(
    X, RES, W, Y, X_OUT, M, EPS,
    C: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_C: tl.constexpr, HAS_RES: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_c = tl.arange(0, BLOCK_C)
    mask = (offs_m < M)[:, None] & (offs_c < C)[None, :]
    offs = offs_m.to(tl.int64)[:, None] * C + offs_c[None, :]

    x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
    if HAS_RES:
        r = tl.load(RES + offs, mask=mask, other=0.0).to(tl.float32)
        # Round x + r once to X_OUT dtype so backward recomputes bit-exact rstd from X_OUT.
        x_lo = (x + r).to(X_OUT.dtype.element_ty)
        tl.store(X_OUT + offs, x_lo, mask=mask)
        x = x_lo.to(tl.float32)

    w = tl.load(W + offs_c, mask=offs_c < C, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=1) * (1.0 / C) + EPS)
    y = x * rstd[:, None] * w[None, :]
    tl.store(Y + offs, y.to(Y.dtype.element_ty), mask=mask)


@triton.jit
def _rmsnorm_bwd_stage1_kernel(
    DY, DX_RES, X, W, DX, PARTIALS_DW, M, EPS,
    C: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_C: tl.constexpr, HAS_DX_RES: tl.constexpr,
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

    for tile_id in range(tile_start, tile_end):
        offs_m = tile_id * BLOCK_M + tl.arange(0, BLOCK_M)
        mask = (offs_m < M)[:, None] & mask_c[None, :]
        offs = offs_m.to(tl.int64)[:, None] * C + offs_c[None, :]

        x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(DY + offs, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.rsqrt(tl.sum(x * x, axis=1) * inv_c + EPS)
        x_hat = x * rstd[:, None]
        dw_acc += tl.sum(dy * x_hat, axis=0)

        dy_w = dy * w[None, :]
        dot = tl.sum(dy_w * x_hat, axis=1) * inv_c
        dx = (dy_w - x_hat * dot[:, None]) * rstd[:, None]
        if HAS_DX_RES:
            dx += tl.load(DX_RES + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(DX + offs, dx.to(DX.dtype.element_ty), mask=mask)

    tl.store(PARTIALS_DW + pid.to(tl.int64) * C + offs_c, dw_acc, mask=mask_c)


@triton.jit
def _rmsnorm_bwd_stage2_kernel(
    PARTIALS_DW, DW, P, C: tl.constexpr, BLOCK_P: tl.constexpr, BLOCK_C: tl.constexpr,
):
    offs_c = tl.arange(0, BLOCK_C)
    mask_c = offs_c < C
    acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
    for p0 in range(0, P, BLOCK_P):
        offs_p = p0 + tl.arange(0, BLOCK_P)
        mask = (offs_p < P)[:, None] & mask_c[None, :]
        acc += tl.sum(
            tl.load(PARTIALS_DW + offs_p.to(tl.int64)[:, None] * C + offs_c[None, :], mask=mask, other=0.0),
            axis=0,
        )
    tl.store(DW + offs_c, acc.to(DW.dtype.element_ty), mask=mask_c)


def _tile_cfg(C: int) -> tuple[int, int, int]:
    block_c = max(16, triton.next_power_of_2(C))
    # Keep BLOCK_M * BLOCK_C <= 2048 so register usage stays low (~64 regs/thread at 4 warps).
    block_m = max(1, min(16, 2048 // block_c))
    num_warps = 4 if block_c <= 1024 else 8
    return block_m, block_c, num_warps


def _bwd_impl(
    dy: torch.Tensor, dx_res: Optional[torch.Tensor], x: torch.Tensor, weight: torch.Tensor, eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    x = x.contiguous()
    dy = dy.contiguous()
    if dx_res is not None:
        dx_res = dx_res.contiguous()
    weight_c = weight.contiguous()
    C = x.shape[-1]
    M = x.numel() // C
    dx = torch.empty_like(x)
    if M == 0:
        return dx, torch.zeros_like(weight)
    block_m, block_c, num_warps = _tile_cfg(C)
    num_sm = _get_num_sm(x.device)
    num_progs = min(triton.cdiv(M, block_m), 4 * num_sm)
    partials = torch.empty((num_progs, C), dtype=torch.float32, device=x.device)
    _rmsnorm_bwd_stage1_kernel[(num_progs,)](
        dy, dx_res if dx_res is not None else dy, x, weight_c, dx, partials,
        M, float(eps), C=C, BLOCK_M=block_m, BLOCK_C=block_c,
        HAS_DX_RES=dx_res is not None, num_warps=num_warps,
    )
    dw = torch.empty_like(weight)
    _rmsnorm_bwd_stage2_kernel[(1,)](
        partials, dw, num_progs, C=C, BLOCK_P=64, BLOCK_C=block_c, num_warps=num_warps,
    )
    return dx, dw


@torch.library.custom_op("katago::fused_rmsnorm_bwd", mutates_args=())
def fused_rmsnorm_bwd(
    dy: torch.Tensor, dx_res: Optional[torch.Tensor], x: torch.Tensor, weight: torch.Tensor, eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _bwd_impl(dy, dx_res, x, weight, eps)


@fused_rmsnorm_bwd.register_fake
def _(dy, dx_res, x, weight, eps):
    return torch.empty_like(x, memory_format=torch.contiguous_format), torch.empty_like(weight)


@torch.library.custom_op("katago::fused_rmsnorm_fwd", mutates_args=())
def fused_rmsnorm_fwd(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    x = x.contiguous()
    weight_c = weight.contiguous()
    C = x.shape[-1]
    M = x.numel() // C
    y = torch.empty_like(x)
    if M > 0:
        block_m, block_c, num_warps = _tile_cfg(C)
        _rmsnorm_fwd_kernel[(triton.cdiv(M, block_m),)](
            x, x, weight_c, y, y, M, float(eps),
            C=C, BLOCK_M=block_m, BLOCK_C=block_c, HAS_RES=False, num_warps=num_warps,
        )
    return y


@fused_rmsnorm_fwd.register_fake
def _(x, weight, eps):
    return torch.empty_like(x, memory_format=torch.contiguous_format)


def _setup_ctx(ctx, inputs, output):
    x, weight, eps = inputs
    ctx.save_for_backward(x, weight)
    ctx.eps = eps


def _bwd(ctx, dy):
    x, weight = ctx.saved_tensors
    dx, dw = fused_rmsnorm_bwd(dy, None, x, weight, ctx.eps)
    return dx, dw, None


fused_rmsnorm_fwd.register_autograd(_bwd, setup_context=_setup_ctx)


@torch.library.custom_op("katago::fused_add_rmsnorm_fwd", mutates_args=())
def fused_add_rmsnorm_fwd(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    x = x.contiguous()
    residual = residual.contiguous()
    weight_c = weight.contiguous()
    C = x.shape[-1]
    M = x.numel() // C
    y = torch.empty_like(x)
    x_sum = torch.empty_like(x)
    if M > 0:
        block_m, block_c, num_warps = _tile_cfg(C)
        _rmsnorm_fwd_kernel[(triton.cdiv(M, block_m),)](
            x, residual, weight_c, y, x_sum, M, float(eps),
            C=C, BLOCK_M=block_m, BLOCK_C=block_c, HAS_RES=True, num_warps=num_warps,
        )
    return y, x_sum


@fused_add_rmsnorm_fwd.register_fake
def _(x, residual, weight, eps):
    return (
        torch.empty_like(x, memory_format=torch.contiguous_format),
        torch.empty_like(x, memory_format=torch.contiguous_format),
    )


def _add_setup_ctx(ctx, inputs, output):
    _x, _residual, weight, eps = inputs
    _y, x_sum = output
    ctx.save_for_backward(x_sum, weight)
    ctx.eps = eps


def _add_bwd(ctx, dy, dx_sum):
    x_sum, weight = ctx.saved_tensors
    if dy is None:
        return dx_sum, dx_sum, None, None
    dx, dw = fused_rmsnorm_bwd(dy, dx_sum, x_sum, weight, ctx.eps)
    return dx, dx, dw, None


fused_add_rmsnorm_fwd.register_autograd(_add_bwd, setup_context=_add_setup_ctx)
