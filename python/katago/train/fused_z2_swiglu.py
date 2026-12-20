"""Fused Z2-equivariant Dual-GEMM + Hadamard + SwiGLU Triton kernels (triton_op with autograd).

In Z2TransformerFFNBlock, the input projection takes Hadamard-basis twin streams (e, o) of shape
(2, T, K) and weights (W1_e, W2_e, W1_o, W2_o) of shape (N, K), and computes:
    a1_e = e @ W1_e^T,  a2_e = e @ W2_e^T,  a1_o = o @ W1_o^T,  a2_o = o @ W2_o^T
    x1_u = (a1_e + a1_o) / sqrt(2),  x1_v = (a1_e - a1_o) / sqrt(2)
    g_u  = (a2_e + a2_o) / sqrt(2),  g_v  = (a2_e - a2_o) / sqrt(2)
    h_u  = silu(x1_u) * g_u,         h_v  = silu(x1_v) * g_v
    h_e  = (h_u + h_v) / sqrt(2),    h_o  = (h_u - h_v) / sqrt(2)

Uses torch.library.triton_op + wrap_triton with single non-aliasing base pointers for
H_EO and D13_EO so AOTAutograd auto_functionalize never emits clone/scatter copies.
"""

from __future__ import annotations

import torch
from torch.library import triton_op, wrap_triton
import triton
import triton.language as tl


@triton.jit
def _z2_dual_gemm_swiglu_fwd_kernel(
    EO, W13_EO, H_EO,
    T, N, K,
    stride_eb, stride_em, stride_ek,
    stride_wb, stride_wn, stride_wk,
    stride_hb, stride_hm, stride_hn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(T, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    mask_m = offs_m < T

    m64 = offs_m.to(tl.int64)
    n64 = offs_n.to(tl.int64)
    k64 = offs_k.to(tl.int64)

    e_ptrs = EO + m64[:, None] * stride_em + k64[None, :] * stride_ek
    o_ptrs = e_ptrs + stride_eb
    w1e_ptrs = W13_EO + k64[:, None] * stride_wk + n64[None, :] * stride_wn
    w2e_ptrs = w1e_ptrs + tl.cast(N, tl.int64) * stride_wn
    w1o_ptrs = w1e_ptrs + stride_wb
    w2o_ptrs = w2e_ptrs + stride_wb

    a1e = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    a2e = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    a1o = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    a2o = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for _ in range(0, tl.cdiv(K, BLOCK_K)):
        ee = tl.load(e_ptrs, mask=mask_m[:, None], other=0.0)
        w1e = tl.load(w1e_ptrs)
        w2e = tl.load(w2e_ptrs)
        a1e = tl.dot(ee, w1e, a1e)
        a2e = tl.dot(ee, w2e, a2e)

        oo = tl.load(o_ptrs, mask=mask_m[:, None], other=0.0)
        w1o = tl.load(w1o_ptrs)
        w2o = tl.load(w2o_ptrs)
        a1o = tl.dot(oo, w1o, a1o)
        a2o = tl.dot(oo, w2o, a2o)

        e_ptrs += BLOCK_K * stride_ek
        o_ptrs += BLOCK_K * stride_ek
        w1e_ptrs += BLOCK_K * stride_wk
        w2e_ptrs += BLOCK_K * stride_wk
        w1o_ptrs += BLOCK_K * stride_wk
        w2o_ptrs += BLOCK_K * stride_wk

    inv_s2 = 0.7071067811865475
    x1u = (a1e + a1o) * inv_s2
    x1v = (a1e - a1o) * inv_s2
    gu = (a2e + a2o) * inv_s2
    gv = (a2e - a2o) * inv_s2

    hu = x1u * tl.sigmoid(x1u) * gu
    hv = x1v * tl.sigmoid(x1v) * gv

    he = (hu + hv) * inv_s2
    ho = (hu - hv) * inv_s2

    he_ptrs = H_EO + m64[:, None] * stride_hm + n64[None, :] * stride_hn
    ho_ptrs = he_ptrs + stride_hb
    tl.store(he_ptrs, he.to(H_EO.dtype.element_ty), mask=mask_m[:, None])
    tl.store(ho_ptrs, ho.to(H_EO.dtype.element_ty), mask=mask_m[:, None])


@triton.jit
def _z2_dual_gemm_swiglu_bwd_kernel(
    EO, W13_EO, DH_EO, D13_EO,
    T, N, K,
    stride_eb, stride_em, stride_ek,
    stride_wb, stride_wn, stride_wk,
    stride_dhb, stride_dhm, stride_dhn,
    stride_db, stride_dm, stride_dn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(T, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    mask_m = offs_m < T

    m64 = offs_m.to(tl.int64)
    n64 = offs_n.to(tl.int64)
    k64 = offs_k.to(tl.int64)

    e_ptrs = EO + m64[:, None] * stride_em + k64[None, :] * stride_ek
    o_ptrs = e_ptrs + stride_eb
    w1e_ptrs = W13_EO + k64[:, None] * stride_wk + n64[None, :] * stride_wn
    w2e_ptrs = w1e_ptrs + tl.cast(N, tl.int64) * stride_wn
    w1o_ptrs = w1e_ptrs + stride_wb
    w2o_ptrs = w2e_ptrs + stride_wb

    a1e = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    a2e = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    a1o = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    a2o = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for _ in range(0, tl.cdiv(K, BLOCK_K)):
        ee = tl.load(e_ptrs, mask=mask_m[:, None], other=0.0)
        w1e = tl.load(w1e_ptrs)
        w2e = tl.load(w2e_ptrs)
        a1e = tl.dot(ee, w1e, a1e)
        a2e = tl.dot(ee, w2e, a2e)

        oo = tl.load(o_ptrs, mask=mask_m[:, None], other=0.0)
        w1o = tl.load(w1o_ptrs)
        w2o = tl.load(w2o_ptrs)
        a1o = tl.dot(oo, w1o, a1o)
        a2o = tl.dot(oo, w2o, a2o)

        e_ptrs += BLOCK_K * stride_ek
        o_ptrs += BLOCK_K * stride_ek
        w1e_ptrs += BLOCK_K * stride_wk
        w2e_ptrs += BLOCK_K * stride_wk
        w1o_ptrs += BLOCK_K * stride_wk
        w2o_ptrs += BLOCK_K * stride_wk

    inv_s2 = 0.7071067811865475
    x1u = (a1e + a1o) * inv_s2
    x1v = (a1e - a1o) * inv_s2
    gu = (a2e + a2o) * inv_s2
    gv = (a2e - a2o) * inv_s2

    dhe_ptrs = DH_EO + m64[:, None] * stride_dhm + n64[None, :] * stride_dhn
    dho_ptrs = dhe_ptrs + stride_dhb
    dhe = tl.load(dhe_ptrs, mask=mask_m[:, None], other=0.0).to(tl.float32)
    dho = tl.load(dho_ptrs, mask=mask_m[:, None], other=0.0).to(tl.float32)
    dhu = (dhe + dho) * inv_s2
    dhv = (dhe - dho) * inv_s2

    su = tl.sigmoid(x1u)
    silu_u = x1u * su
    dsilu_u = su * (1.0 + x1u * (1.0 - su))
    dx1u = dhu * gu * dsilu_u
    dgu = dhu * silu_u

    sv = tl.sigmoid(x1v)
    silu_v = x1v * sv
    dsilu_v = sv * (1.0 + x1v * (1.0 - sv))
    dx1v = dhv * gv * dsilu_v
    dgv = dhv * silu_v

    dx1e = (dx1u + dx1v) * inv_s2
    dx1o = (dx1u - dx1v) * inv_s2
    dge = (dgu + dgv) * inv_s2
    dgo = (dgu - dgv) * inv_s2

    d1e_ptrs = D13_EO + m64[:, None] * stride_dm + n64[None, :] * stride_dn
    d2e_ptrs = d1e_ptrs + tl.cast(N, tl.int64) * stride_dn
    d1o_ptrs = d1e_ptrs + stride_db
    d2o_ptrs = d2e_ptrs + stride_db
    tl.store(d1e_ptrs, dx1e.to(D13_EO.dtype.element_ty), mask=mask_m[:, None])
    tl.store(d2e_ptrs, dge.to(D13_EO.dtype.element_ty), mask=mask_m[:, None])
    tl.store(d1o_ptrs, dx1o.to(D13_EO.dtype.element_ty), mask=mask_m[:, None])
    tl.store(d2o_ptrs, dgo.to(D13_EO.dtype.element_ty), mask=mask_m[:, None])


# Swept on RTX 5090 sm_120 at T=42013, K=128, N=384:
# fwd 137.2us vs 997.6us unfused, bwd_inter 156.2us.
_FWD_CONFIG = dict(BLOCK_M=128, BLOCK_N=64, BLOCK_K=32, GROUP_M=8, num_warps=8, num_stages=3)
_BWD_CONFIG = dict(BLOCK_M=128, BLOCK_N=32, BLOCK_K=32, GROUP_M=8, num_warps=4, num_stages=3)

REQUIRED_K_MULTIPLE = max(_FWD_CONFIG["BLOCK_K"], _BWD_CONFIG["BLOCK_K"])
REQUIRED_N_MULTIPLE = max(_FWD_CONFIG["BLOCK_N"], _BWD_CONFIG["BLOCK_N"])


def is_supported_shape(in_channels: int, ffn_channels: int) -> bool:
    return in_channels % REQUIRED_K_MULTIPLE == 0 and ffn_channels % REQUIRED_N_MULTIPLE == 0


@triton_op("katago::fused_z2_swiglu_fwd", mutates_args={})
def fused_z2_swiglu_fwd(eo: torch.Tensor, w13_eo: torch.Tensor) -> torch.Tensor:
    eo = eo.contiguous()
    w13_eo = w13_eo.contiguous()
    t, k = eo.shape[1], eo.shape[2]
    n = w13_eo.shape[1] // 2
    h_eo = torch.empty((2, t, n), dtype=eo.dtype, device=eo.device)
    cfg = _FWD_CONFIG
    grid = lambda meta: (triton.cdiv(t, meta["BLOCK_M"]) * triton.cdiv(n, meta["BLOCK_N"]),)
    wrap_triton(_z2_dual_gemm_swiglu_fwd_kernel)[grid](
        eo, w13_eo, h_eo,
        t, n, k,
        eo.stride(0), eo.stride(1), eo.stride(2),
        w13_eo.stride(0), w13_eo.stride(1), w13_eo.stride(2),
        h_eo.stride(0), h_eo.stride(1), h_eo.stride(2),
        **cfg,
    )
    return h_eo


@triton_op("katago::fused_z2_swiglu_bwd_intermediates", mutates_args={})
def fused_z2_swiglu_bwd_intermediates(
    eo: torch.Tensor, w13_eo: torch.Tensor, dh_eo: torch.Tensor
) -> torch.Tensor:
    eo = eo.contiguous()
    w13_eo = w13_eo.contiguous()
    dh_eo = dh_eo.contiguous()
    t, k = eo.shape[1], eo.shape[2]
    n = w13_eo.shape[1] // 2
    d13_eo = torch.empty((2, t, 2 * n), dtype=eo.dtype, device=eo.device)
    cfg = _BWD_CONFIG
    grid = lambda meta: (triton.cdiv(t, meta["BLOCK_M"]) * triton.cdiv(n, meta["BLOCK_N"]),)
    wrap_triton(_z2_dual_gemm_swiglu_bwd_kernel)[grid](
        eo, w13_eo, dh_eo, d13_eo,
        t, n, k,
        eo.stride(0), eo.stride(1), eo.stride(2),
        w13_eo.stride(0), w13_eo.stride(1), w13_eo.stride(2),
        dh_eo.stride(0), dh_eo.stride(1), dh_eo.stride(2),
        d13_eo.stride(0), d13_eo.stride(1), d13_eo.stride(2),
        **cfg,
    )
    return d13_eo


def _setup_context(ctx, inputs, output):
    eo, w13_eo = inputs
    ctx.save_for_backward(eo, w13_eo)


def _backward(ctx, dh_eo):
    eo, w13_eo = ctx.saved_tensors
    d13_eo = fused_z2_swiglu_bwd_intermediates(eo, w13_eo, dh_eo)
    # Batched bmm for dX (single launch, zero stack copy); 2x aten::mm for dW so cuBLAS uses split-K over T.
    deo = torch.bmm(d13_eo, w13_eo)
    dw13_eo = torch.stack((d13_eo[0].t() @ eo[0], d13_eo[1].t() @ eo[1]), dim=0)
    return deo, dw13_eo


fused_z2_swiglu_fwd.register_autograd(_backward, setup_context=_setup_context)


def fused_z2_swiglu(
    eo: torch.Tensor,
    w1_e: torch.Tensor,
    w2_e: torch.Tensor,
    w1_o: torch.Tensor,
    w2_o: torch.Tensor,
) -> torch.Tensor:
    """Compute Z2 Hadamard-basis SwiGLU output (h_e, h_o) of shape (2, T, N)."""
    if not eo.is_contiguous():
        eo = eo.contiguous()
    w13_eo = torch.stack(
        (torch.cat((w1_e, w2_e), dim=0), torch.cat((w1_o, w2_o), dim=0)),
        dim=0,
    ).contiguous()
    return fused_z2_swiglu_fwd(eo, w13_eo)
