"""Fused Z2 Hadamard-Merge + Learnable 2D RoPE + QK-Norm Triton kernels (triton_op with autograd),
plus fused BHSD <-> Z2-EO attention output layout+Hadamard kernels.

Eliminates:
- Standalone z2_merge_eo(qkv_e, qkv_o) before RoPE+QKN in forward (20x [2T, 384] HBM pass).
- Standalone z2_split_eo(grad_qkv) after RoPE+QKN in backward (20x [2T, 384] HBM pass).
- Non-coalesced permute + Hadamard-split between SDPA output and out_proj.
- Intermediate FP16 rounding between Hadamard merge and RoPE+QKN (all math stays in FP32).
- Half of all cos/sin trig evaluations (twin tokens t and t+T share identical board coordinates).
- Half of the backward partial-sum buffer size.
Uses single non-aliasing base pointers (QKV_EO, GRAD_EO) and distinct 0-element dummies under
torch.library.triton_op + wrap_triton so auto_functionalize never emits clone/scatter copies.
"""

from __future__ import annotations

import torch
from torch.library import triton_op, wrap_triton
import triton
import triton.language as tl


@triton.jit
def _z2_rope_qkn_fwd_kernel(
    QKV_EO, FREQS, POS, QW, KW, Q_OUT, K_OUT, V_OUT, QN2, KN2,
    T, W, NB, EPS,
    H: tl.constexpr, D: tl.constexpr, DV: tl.constexpr,
    BLOCK_T: tl.constexpr, HAS_NORMS: tl.constexpr,
):
    P: tl.constexpr = D // 2
    C: tl.constexpr = 2 * H * D + H * DV
    h = tl.program_id(0)
    tb = tl.program_id(1)

    offs_t = tb * BLOCK_T + tl.arange(0, BLOCK_T)
    mask_t = offs_t < T
    offs_p = tl.arange(0, P)
    offs_d = tl.arange(0, D)
    offs_dv = tl.arange(0, DV)
    mask_td = mask_t[:, None] & (offs_d[None, :] < D)
    mask_tv = mask_t[:, None] & (offs_dv[None, :] < DV)

    fx = tl.load(FREQS + (h * P + offs_p) * 2)
    fy = tl.load(FREQS + (h * P + offs_p) * 2 + 1)
    board_pos = tl.load(POS + offs_t, mask=mask_t, other=0)
    s_x = (board_pos % W).to(tl.float32)
    s_y = (board_pos // W).to(tl.float32)
    angle = s_x[:, None] * fx[None, :] + s_y[:, None] * fy[None, :]
    c = tl.cos(angle)
    sn = tl.sin(angle)

    if HAS_NORMS:
        nb_u = tl.load(POS + 2 * T + offs_t, mask=mask_t, other=NB)
        nb_v = tl.load(POS + 2 * T + T + offs_t, mask=mask_t, other=NB)
        n_ok_u = mask_t & (nb_u < NB)
        n_ok_v = mask_t & (nb_v < NB)
        n_off_u = (nb_u * H + h) * (W * W) + board_pos
        n_off_v = (nb_v * H + h) * (W * W) + board_pos

    qw = tl.load(QW + offs_d)
    kw = tl.load(KW + offs_d)
    inv_s2 = 0.7071067811865475
    inv_d = 1.0 / D

    t64 = offs_t.to(tl.int64)
    eo_stride = tl.cast(T, tl.int64) * C
    x_off = t64[:, None] * C + offs_d[None, :]
    v_off = t64[:, None] * C + offs_dv[None, :]
    o_base_u = tl.cast(h, tl.int64) * (2 * T)
    o_base_v = o_base_u + T
    ou_off = (o_base_u + t64)[:, None] * D + offs_d[None, :]
    ov_off = (o_base_v + t64)[:, None] * D + offs_d[None, :]

    # Q
    qe = tl.load(QKV_EO + h * D + x_off, mask=mask_td, other=0.0).to(tl.float32)
    qo = tl.load(QKV_EO + eo_stride + h * D + x_off, mask=mask_td, other=0.0).to(tl.float32)
    xu = (qe + qo) * inv_s2
    xv = (qe - qo) * inv_s2

    nu = tl.rsqrt(tl.sum(xu * xu, axis=1) * inv_d + EPS)
    x0, x1 = tl.split(tl.reshape(xu, (BLOCK_T, P, 2)))
    yu = tl.reshape(tl.join(x0 * c - x1 * sn, x0 * sn + x1 * c), (BLOCK_T, D)) * (nu[:, None] * qw[None, :])
    tl.store(Q_OUT + ou_off, yu.to(Q_OUT.dtype.element_ty), mask=mask_td)
    if HAS_NORMS:
        tl.store(QN2 + n_off_u, tl.sum(yu * yu, axis=1), mask=n_ok_u)

    nv = tl.rsqrt(tl.sum(xv * xv, axis=1) * inv_d + EPS)
    x0, x1 = tl.split(tl.reshape(xv, (BLOCK_T, P, 2)))
    yv = tl.reshape(tl.join(x0 * c - x1 * sn, x0 * sn + x1 * c), (BLOCK_T, D)) * (nv[:, None] * qw[None, :])
    tl.store(Q_OUT + ov_off, yv.to(Q_OUT.dtype.element_ty), mask=mask_td)
    if HAS_NORMS:
        tl.store(QN2 + n_off_v, tl.sum(yv * yv, axis=1), mask=n_ok_v)

    # K
    ke = tl.load(QKV_EO + H * D + h * D + x_off, mask=mask_td, other=0.0).to(tl.float32)
    ko = tl.load(QKV_EO + eo_stride + H * D + h * D + x_off, mask=mask_td, other=0.0).to(tl.float32)
    xu = (ke + ko) * inv_s2
    xv = (ke - ko) * inv_s2

    nu = tl.rsqrt(tl.sum(xu * xu, axis=1) * inv_d + EPS)
    x0, x1 = tl.split(tl.reshape(xu, (BLOCK_T, P, 2)))
    yu = tl.reshape(tl.join(x0 * c - x1 * sn, x0 * sn + x1 * c), (BLOCK_T, D)) * (nu[:, None] * kw[None, :])
    tl.store(K_OUT + ou_off, yu.to(K_OUT.dtype.element_ty), mask=mask_td)
    if HAS_NORMS:
        tl.store(KN2 + n_off_u, tl.sum(yu * yu, axis=1), mask=n_ok_u)

    nv = tl.rsqrt(tl.sum(xv * xv, axis=1) * inv_d + EPS)
    x0, x1 = tl.split(tl.reshape(xv, (BLOCK_T, P, 2)))
    yv = tl.reshape(tl.join(x0 * c - x1 * sn, x0 * sn + x1 * c), (BLOCK_T, D)) * (nv[:, None] * kw[None, :])
    tl.store(K_OUT + ov_off, yv.to(K_OUT.dtype.element_ty), mask=mask_td)
    if HAS_NORMS:
        tl.store(KN2 + n_off_v, tl.sum(yv * yv, axis=1), mask=n_ok_v)

    # V
    ve = tl.load(QKV_EO + 2 * H * D + h * DV + v_off, mask=mask_tv, other=0.0).to(tl.float32)
    vo = tl.load(QKV_EO + eo_stride + 2 * H * D + h * DV + v_off, mask=mask_tv, other=0.0).to(tl.float32)
    vu = (ve + vo) * inv_s2
    vv = (ve - vo) * inv_s2
    ovu_off = (o_base_u + t64)[:, None] * DV + offs_dv[None, :]
    ovv_off = (o_base_v + t64)[:, None] * DV + offs_dv[None, :]
    tl.store(V_OUT + ovu_off, vu.to(V_OUT.dtype.element_ty), mask=mask_tv)
    tl.store(V_OUT + ovv_off, vv.to(V_OUT.dtype.element_ty), mask=mask_tv)


@triton.jit
def _z2_rope_qkn_bwd_kernel(
    GQ, GK, GV, QKV_EO, FREQS, POS, QW, KW, GRAD_EO, PARTIALS, PARTIALS_W, GQN2, GKN2,
    T, W, NB, EPS,
    gq_sh, gq_ss, gk_sh, gk_ss, gv_sh, gv_ss,
    H: tl.constexpr, D: tl.constexpr, DV: tl.constexpr,
    BLOCK_T: tl.constexpr, HAS_NORMS: tl.constexpr,
):
    P: tl.constexpr = D // 2
    C: tl.constexpr = 2 * H * D + H * DV
    h = tl.program_id(0)
    tb = tl.program_id(1)

    offs_t = tb * BLOCK_T + tl.arange(0, BLOCK_T)
    mask_t = offs_t < T
    offs_p = tl.arange(0, P)
    offs_d = tl.arange(0, D)
    offs_dv = tl.arange(0, DV)
    mask_td = mask_t[:, None] & (offs_d[None, :] < D)
    mask_tv = mask_t[:, None] & (offs_dv[None, :] < DV)

    fx = tl.load(FREQS + (h * P + offs_p) * 2)
    fy = tl.load(FREQS + (h * P + offs_p) * 2 + 1)
    board_pos = tl.load(POS + offs_t, mask=mask_t, other=0)
    s_x = (board_pos % W).to(tl.float32)
    s_y = (board_pos // W).to(tl.float32)
    angle = s_x[:, None] * fx[None, :] + s_y[:, None] * fy[None, :]
    c = tl.cos(angle)
    sn = tl.sin(angle)

    if HAS_NORMS:
        nb_u = tl.load(POS + 2 * T + offs_t, mask=mask_t, other=NB)
        nb_v = tl.load(POS + 2 * T + T + offs_t, mask=mask_t, other=NB)
        n_ok_u = mask_t & (nb_u < NB)
        n_ok_v = mask_t & (nb_v < NB)
        n_off_u = (nb_u * H + h) * (W * W) + board_pos
        n_off_v = (nb_v * H + h) * (W * W) + board_pos

    qw = tl.load(QW + offs_d)
    kw = tl.load(KW + offs_d)
    inv_s2 = 0.7071067811865475
    inv_d = 1.0 / D

    t64 = offs_t.to(tl.int64)
    tv64 = t64 + T
    eo_stride = tl.cast(T, tl.int64) * C
    x_off = t64[:, None] * C + offs_d[None, :]
    v_off = t64[:, None] * C + offs_dv[None, :]

    gq_base = GQ + tl.cast(h, tl.int64) * gq_sh
    gk_base = GK + tl.cast(h, tl.int64) * gk_sh
    gv_base = GV + tl.cast(h, tl.int64) * gv_sh

    dtheta = tl.zeros((BLOCK_T, P), dtype=tl.float32)

    # Q (u & v)
    qe = tl.load(QKV_EO + h * D + x_off, mask=mask_td, other=0.0).to(tl.float32)
    qo = tl.load(QKV_EO + eo_stride + h * D + x_off, mask=mask_td, other=0.0).to(tl.float32)
    xu = (qe + qo) * inv_s2
    xv = (qe - qo) * inv_s2

    g = tl.load(gq_base + t64[:, None] * gq_ss + offs_d[None, :], mask=mask_td, other=0.0).to(tl.float32)
    n = tl.rsqrt(tl.sum(xu * xu, axis=1) * inv_d + EPS)
    x0, x1 = tl.split(tl.reshape(xu, (BLOCK_T, P, 2)))
    r0 = x0 * c - x1 * sn
    r1 = x0 * sn + x1 * c
    r_full = tl.reshape(tl.join(r0, r1), (BLOCK_T, D))
    if HAS_NORMS:
        gn = tl.load(GQN2 + n_off_u, mask=n_ok_u, other=0.0)
        g += (2.0 * gn * n)[:, None] * r_full * qw[None, :]
    dqw = tl.sum(g * r_full * n[:, None], axis=0)
    g0, g1 = tl.split(tl.reshape(g * qw[None, :], (BLOCK_T, P, 2)))
    coef = n * n * n * (tl.sum(g0 * r0 + g1 * r1, axis=1) * inv_d)
    d0 = n[:, None] * g0 - coef[:, None] * r0
    d1 = n[:, None] * g1 - coef[:, None] * r1
    dtheta += d1 * r0 - d0 * r1
    gxu = tl.reshape(tl.join(d0 * c + d1 * sn, d1 * c - d0 * sn), (BLOCK_T, D))

    g = tl.load(gq_base + tv64[:, None] * gq_ss + offs_d[None, :], mask=mask_td, other=0.0).to(tl.float32)
    n = tl.rsqrt(tl.sum(xv * xv, axis=1) * inv_d + EPS)
    x0, x1 = tl.split(tl.reshape(xv, (BLOCK_T, P, 2)))
    r0 = x0 * c - x1 * sn
    r1 = x0 * sn + x1 * c
    r_full = tl.reshape(tl.join(r0, r1), (BLOCK_T, D))
    if HAS_NORMS:
        gn = tl.load(GQN2 + n_off_v, mask=n_ok_v, other=0.0)
        g += (2.0 * gn * n)[:, None] * r_full * qw[None, :]
    dqw += tl.sum(g * r_full * n[:, None], axis=0)
    g0, g1 = tl.split(tl.reshape(g * qw[None, :], (BLOCK_T, P, 2)))
    coef = n * n * n * (tl.sum(g0 * r0 + g1 * r1, axis=1) * inv_d)
    d0 = n[:, None] * g0 - coef[:, None] * r0
    d1 = n[:, None] * g1 - coef[:, None] * r1
    dtheta += d1 * r0 - d0 * r1
    gxv = tl.reshape(tl.join(d0 * c + d1 * sn, d1 * c - d0 * sn), (BLOCK_T, D))

    tl.store(GRAD_EO + h * D + x_off, ((gxu + gxv) * inv_s2).to(GRAD_EO.dtype.element_ty), mask=mask_td)
    tl.store(GRAD_EO + eo_stride + h * D + x_off, ((gxu - gxv) * inv_s2).to(GRAD_EO.dtype.element_ty), mask=mask_td)

    # K (u & v)
    ke = tl.load(QKV_EO + H * D + h * D + x_off, mask=mask_td, other=0.0).to(tl.float32)
    ko = tl.load(QKV_EO + eo_stride + H * D + h * D + x_off, mask=mask_td, other=0.0).to(tl.float32)
    xu = (ke + ko) * inv_s2
    xv = (ke - ko) * inv_s2

    g = tl.load(gk_base + t64[:, None] * gk_ss + offs_d[None, :], mask=mask_td, other=0.0).to(tl.float32)
    n = tl.rsqrt(tl.sum(xu * xu, axis=1) * inv_d + EPS)
    x0, x1 = tl.split(tl.reshape(xu, (BLOCK_T, P, 2)))
    r0 = x0 * c - x1 * sn
    r1 = x0 * sn + x1 * c
    r_full = tl.reshape(tl.join(r0, r1), (BLOCK_T, D))
    if HAS_NORMS:
        gn = tl.load(GKN2 + n_off_u, mask=n_ok_u, other=0.0)
        g += (2.0 * gn * n)[:, None] * r_full * kw[None, :]
    dkw = tl.sum(g * r_full * n[:, None], axis=0)
    g0, g1 = tl.split(tl.reshape(g * kw[None, :], (BLOCK_T, P, 2)))
    coef = n * n * n * (tl.sum(g0 * r0 + g1 * r1, axis=1) * inv_d)
    d0 = n[:, None] * g0 - coef[:, None] * r0
    d1 = n[:, None] * g1 - coef[:, None] * r1
    dtheta += d1 * r0 - d0 * r1
    gxu = tl.reshape(tl.join(d0 * c + d1 * sn, d1 * c - d0 * sn), (BLOCK_T, D))

    g = tl.load(gk_base + tv64[:, None] * gk_ss + offs_d[None, :], mask=mask_td, other=0.0).to(tl.float32)
    n = tl.rsqrt(tl.sum(xv * xv, axis=1) * inv_d + EPS)
    x0, x1 = tl.split(tl.reshape(xv, (BLOCK_T, P, 2)))
    r0 = x0 * c - x1 * sn
    r1 = x0 * sn + x1 * c
    r_full = tl.reshape(tl.join(r0, r1), (BLOCK_T, D))
    if HAS_NORMS:
        gn = tl.load(GKN2 + n_off_v, mask=n_ok_v, other=0.0)
        g += (2.0 * gn * n)[:, None] * r_full * kw[None, :]
    dkw += tl.sum(g * r_full * n[:, None], axis=0)
    g0, g1 = tl.split(tl.reshape(g * kw[None, :], (BLOCK_T, P, 2)))
    coef = n * n * n * (tl.sum(g0 * r0 + g1 * r1, axis=1) * inv_d)
    d0 = n[:, None] * g0 - coef[:, None] * r0
    d1 = n[:, None] * g1 - coef[:, None] * r1
    dtheta += d1 * r0 - d0 * r1
    gxv = tl.reshape(tl.join(d0 * c + d1 * sn, d1 * c - d0 * sn), (BLOCK_T, D))

    tl.store(GRAD_EO + H * D + h * D + x_off, ((gxu + gxv) * inv_s2).to(GRAD_EO.dtype.element_ty), mask=mask_td)
    tl.store(GRAD_EO + eo_stride + H * D + h * D + x_off, ((gxu - gxv) * inv_s2).to(GRAD_EO.dtype.element_ty), mask=mask_td)

    # V (u & v)
    gvu = tl.load(gv_base + t64[:, None] * gv_ss + offs_dv[None, :], mask=mask_tv, other=0.0).to(tl.float32)
    gvv = tl.load(gv_base + tv64[:, None] * gv_ss + offs_dv[None, :], mask=mask_tv, other=0.0).to(tl.float32)
    tl.store(GRAD_EO + 2 * H * D + h * DV + v_off, ((gvu + gvv) * inv_s2).to(GRAD_EO.dtype.element_ty), mask=mask_tv)
    tl.store(GRAD_EO + eo_stride + 2 * H * D + h * DV + v_off, ((gvu - gvv) * inv_s2).to(GRAD_EO.dtype.element_ty), mask=mask_tv)

    gfx = tl.sum(dtheta * s_x[:, None], axis=0)
    gfy = tl.sum(dtheta * s_y[:, None], axis=0)
    slot = tb * H + h
    tl.store(PARTIALS + (slot * P + offs_p) * 2, gfx)
    tl.store(PARTIALS + (slot * P + offs_p) * 2 + 1, gfy)
    tl.store(PARTIALS_W + (slot * 2) * D + offs_d, dqw)
    tl.store(PARTIALS_W + (slot * 2 + 1) * D + offs_d, dkw)


@triton_op("katago::z2_rope_qkn_bwd_nonorms", mutates_args={})
def z2_rope_qkn_bwd_nonorms(
    gq: torch.Tensor, gk: torch.Tensor, gv: torch.Tensor,
    qkv_eo: torch.Tensor, freqs: torch.Tensor, q_weight: torch.Tensor, k_weight: torch.Tensor,
    eps: float, pos_len: int, num_heads: int, head_dim: int, v_head_dim: int, pos: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    T = qkv_eo.shape[1]
    qkv_eo = qkv_eo.contiguous()
    pos = pos.contiguous()
    gq = gq if gq.stride(-1) == 1 else gq.contiguous()
    gk = gk if gk.stride(-1) == 1 else gk.contiguous()
    gv = gv if gv.stride(-1) == 1 else gv.contiguous()
    freqs32 = freqs.detach().to(torch.float32).contiguous()
    qw32 = q_weight.detach().to(torch.float32).contiguous()
    kw32 = k_weight.detach().to(torch.float32).contiguous()
    grad_eo = torch.empty_like(qkv_eo)
    block_t = 64
    num_tb = triton.cdiv(T, block_t)
    partials = torch.empty((num_tb, num_heads, head_dim // 2, 2), dtype=torch.float32, device=qkv_eo.device)
    partials_w = torch.empty((num_tb * num_heads, 2, head_dim), dtype=torch.float32, device=qkv_eo.device)
    dummy_gqn2 = qkv_eo.new_empty((0,), dtype=torch.float32)
    dummy_gkn2 = qkv_eo.new_empty((0,), dtype=torch.float32)
    wrap_triton(_z2_rope_qkn_bwd_kernel)[lambda meta: (num_heads, triton.cdiv(T, meta["BLOCK_T"]))](
        gq, gk, gv, qkv_eo, freqs32, pos, qw32, kw32, grad_eo,
        partials, partials_w, dummy_gqn2, dummy_gkn2,
        T, pos_len, 0, float(eps),
        gq.stride(1), gq.stride(2), gk.stride(1), gk.stride(2), gv.stride(1), gv.stride(2),
        H=num_heads, D=head_dim, DV=v_head_dim, BLOCK_T=block_t, HAS_NORMS=False,
        num_warps=4, num_stages=2,
    )
    return grad_eo, partials.sum(dim=0).to(freqs.dtype), partials_w[:, 0].sum(dim=0).to(q_weight.dtype), partials_w[:, 1].sum(dim=0).to(k_weight.dtype)


@triton_op("katago::z2_rope_qkn_bwd_norms", mutates_args={})
def z2_rope_qkn_bwd_norms(
    gq: torch.Tensor, gk: torch.Tensor, gv: torch.Tensor,
    gqn2: torch.Tensor, gkn2: torch.Tensor,
    qkv_eo: torch.Tensor, freqs: torch.Tensor, q_weight: torch.Tensor, k_weight: torch.Tensor,
    eps: float, pos_len: int, num_heads: int, head_dim: int, v_head_dim: int, pos: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    T = qkv_eo.shape[1]
    qkv_eo = qkv_eo.contiguous()
    pos = pos.contiguous()
    gq = gq if gq.stride(-1) == 1 else gq.contiguous()
    gk = gk if gk.stride(-1) == 1 else gk.contiguous()
    gv = gv if gv.stride(-1) == 1 else gv.contiguous()
    gqn2_c = gqn2.to(torch.float32).contiguous()
    gkn2_c = gkn2.to(torch.float32).contiguous()
    nb = gqn2_c.shape[0]
    freqs32 = freqs.detach().to(torch.float32).contiguous()
    qw32 = q_weight.detach().to(torch.float32).contiguous()
    kw32 = k_weight.detach().to(torch.float32).contiguous()
    grad_eo = torch.empty_like(qkv_eo)
    block_t = 64
    num_tb = triton.cdiv(T, block_t)
    partials = torch.empty((num_tb, num_heads, head_dim // 2, 2), dtype=torch.float32, device=qkv_eo.device)
    partials_w = torch.empty((num_tb * num_heads, 2, head_dim), dtype=torch.float32, device=qkv_eo.device)
    wrap_triton(_z2_rope_qkn_bwd_kernel)[lambda meta: (num_heads, triton.cdiv(T, meta["BLOCK_T"]))](
        gq, gk, gv, qkv_eo, freqs32, pos, qw32, kw32, grad_eo,
        partials, partials_w, gqn2_c, gkn2_c,
        T, pos_len, nb, float(eps),
        gq.stride(1), gq.stride(2), gk.stride(1), gk.stride(2), gv.stride(1), gv.stride(2),
        H=num_heads, D=head_dim, DV=v_head_dim, BLOCK_T=block_t, HAS_NORMS=True,
        num_warps=4, num_stages=2,
    )
    return grad_eo, partials.sum(dim=0).to(freqs.dtype), partials_w[:, 0].sum(dim=0).to(q_weight.dtype), partials_w[:, 1].sum(dim=0).to(k_weight.dtype)


@triton_op("katago::z2_rope_qkn_forward", mutates_args={})
def z2_rope_qkn_forward(
    qkv_eo: torch.Tensor, freqs: torch.Tensor, q_weight: torch.Tensor, k_weight: torch.Tensor,
    eps: float, pos_len: int, num_heads: int, head_dim: int, v_head_dim: int, norm_batch: int, pos: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    T = qkv_eo.shape[1]
    qkv_eo = qkv_eo.contiguous()
    pos = pos.contiguous()
    freqs32 = freqs.detach().to(torch.float32).contiguous()
    qw32 = q_weight.detach().to(torch.float32).contiguous()
    kw32 = k_weight.detach().to(torch.float32).contiguous()

    q_out = torch.empty((1, num_heads, 2 * T, head_dim), dtype=qkv_eo.dtype, device=qkv_eo.device)
    k_out = torch.empty_like(q_out)
    v_out = torch.empty((1, num_heads, 2 * T, v_head_dim), dtype=qkv_eo.dtype, device=qkv_eo.device)
    qn2 = torch.zeros((norm_batch, num_heads, pos_len * pos_len), dtype=torch.float32, device=qkv_eo.device)
    kn2 = torch.zeros_like(qn2)

    block_t = 64
    has_norms = norm_batch > 0
    wrap_triton(_z2_rope_qkn_fwd_kernel)[lambda meta: (num_heads, triton.cdiv(T, meta["BLOCK_T"]))](
        qkv_eo, freqs32, pos, qw32, kw32, q_out, k_out, v_out, qn2, kn2,
        T, pos_len, norm_batch, float(eps),
        H=num_heads, D=head_dim, DV=v_head_dim, BLOCK_T=block_t, HAS_NORMS=has_norms,
        num_warps=4, num_stages=2,
    )
    return q_out, k_out, v_out, qn2, kn2


def _setup_ctx(ctx, inputs, output):
    qkv_eo, freqs, q_weight, k_weight, eps, pos_len, num_heads, head_dim, v_head_dim, norm_batch, pos = inputs
    ctx.save_for_backward(qkv_eo, freqs, q_weight, k_weight, pos)
    ctx.eps = eps
    ctx.pos_len = pos_len
    ctx.num_heads = num_heads
    ctx.head_dim = head_dim
    ctx.v_head_dim = v_head_dim


def _backward(ctx, gq, gk, gv, gqn2, gkn2):
    qkv_eo, freqs, q_weight, k_weight, pos = ctx.saved_tensors
    if gqn2 is None and gkn2 is None:
        grad_eo, grad_freqs, grad_qw, grad_kw = z2_rope_qkn_bwd_nonorms(
            gq, gk, gv, qkv_eo, freqs, q_weight, k_weight,
            ctx.eps, ctx.pos_len, ctx.num_heads, ctx.head_dim, ctx.v_head_dim, pos,
        )
    else:
        ref = gqn2 if gqn2 is not None else gkn2
        gqn2_t = torch.zeros_like(ref) if gqn2 is None else gqn2
        gkn2_t = torch.zeros_like(ref) if gkn2 is None else gkn2
        grad_eo, grad_freqs, grad_qw, grad_kw = z2_rope_qkn_bwd_norms(
            gq, gk, gv, gqn2_t, gkn2_t, qkv_eo, freqs, q_weight, k_weight,
            ctx.eps, ctx.pos_len, ctx.num_heads, ctx.head_dim, ctx.v_head_dim, pos,
        )
    return grad_eo, grad_freqs, grad_qw, grad_kw, None, None, None, None, None, None, None


z2_rope_qkn_forward.register_autograd(_backward, setup_context=_setup_ctx)


def learnable_z2_rope_qkn(
    qkv_eo: torch.Tensor, freqs: torch.Tensor, q_weight: torch.Tensor, k_weight: torch.Tensor,
    eps: float, pos_len: int, num_heads: int, head_dim: int, v_head_dim: int,
    norm_batch: int = 0, pos: torch.Tensor = None,
):
    q, k, v, qn2, kn2 = z2_rope_qkn_forward(
        qkv_eo, freqs, q_weight, k_weight, eps, pos_len, num_heads, head_dim, v_head_dim, norm_batch, pos
    )
    if norm_batch > 0:
        return q, k, v, qn2, kn2
    return q, k, v


# ================================================================================================
# Fused BHSD (1, H, 2T, D) <-> Z2-EO (2, T, H*D) layout + Hadamard transform
# ================================================================================================

@triton.jit
def _z2_bhsd_to_eo_kernel(
    X, EO, T,
    H: tl.constexpr, D: tl.constexpr, BLOCK_T: tl.constexpr, BLOCK_C: tl.constexpr,
):
    tb = tl.program_id(0)
    offs_t = tb * BLOCK_T + tl.arange(0, BLOCK_T)
    offs_c = tl.arange(0, BLOCK_C)
    C: tl.constexpr = H * D
    mask = (offs_t[:, None] < T) & (offs_c[None, :] < C)
    h = (offs_c // D).to(tl.int64)
    d = (offs_c % D).to(tl.int64)
    t64 = offs_t.to(tl.int64)
    in_off_u = (h[None, :] * (2 * T) + t64[:, None]) * D + d[None, :]
    in_off_v = in_off_u + tl.cast(T, tl.int64) * D
    u = tl.load(X + in_off_u, mask=mask, other=0.0).to(tl.float32)
    v = tl.load(X + in_off_v, mask=mask, other=0.0).to(tl.float32)
    inv_s2 = 0.7071067811865475
    out_off = t64[:, None] * C + offs_c[None, :]
    eo_stride = tl.cast(T, tl.int64) * C
    tl.store(EO + out_off, ((u + v) * inv_s2).to(EO.dtype.element_ty), mask=mask)
    tl.store(EO + eo_stride + out_off, ((u - v) * inv_s2).to(EO.dtype.element_ty), mask=mask)


@triton.jit
def _z2_eo_to_bhsd_kernel(
    EO, X, T,
    H: tl.constexpr, D: tl.constexpr, BLOCK_T: tl.constexpr, BLOCK_C: tl.constexpr,
):
    tb = tl.program_id(0)
    offs_t = tb * BLOCK_T + tl.arange(0, BLOCK_T)
    offs_c = tl.arange(0, BLOCK_C)
    C: tl.constexpr = H * D
    mask = (offs_t[:, None] < T) & (offs_c[None, :] < C)
    h = (offs_c // D).to(tl.int64)
    d = (offs_c % D).to(tl.int64)
    t64 = offs_t.to(tl.int64)
    in_off = t64[:, None] * C + offs_c[None, :]
    eo_stride = tl.cast(T, tl.int64) * C
    e = tl.load(EO + in_off, mask=mask, other=0.0).to(tl.float32)
    o = tl.load(EO + eo_stride + in_off, mask=mask, other=0.0).to(tl.float32)
    inv_s2 = 0.7071067811865475
    out_off_u = (h[None, :] * (2 * T) + t64[:, None]) * D + d[None, :]
    out_off_v = out_off_u + tl.cast(T, tl.int64) * D
    tl.store(X + out_off_u, ((e + o) * inv_s2).to(X.dtype.element_ty), mask=mask)
    tl.store(X + out_off_v, ((e - o) * inv_s2).to(X.dtype.element_ty), mask=mask)


@triton_op("katago::z2_bhsd_to_eo", mutates_args={})
def z2_bhsd_to_eo(x: torch.Tensor) -> torch.Tensor:
    x = x.contiguous()
    _, H, T2, D = x.shape
    T = T2 // 2
    C = H * D
    eo = torch.empty((2, T, C), dtype=x.dtype, device=x.device)
    block_c = triton.next_power_of_2(C)
    block_t = max(8, min(32, 4096 // block_c))
    wrap_triton(_z2_bhsd_to_eo_kernel)[lambda meta: (triton.cdiv(T, meta["BLOCK_T"]),)](
        x, eo, T, H=H, D=D, BLOCK_T=block_t, BLOCK_C=block_c, num_warps=4, num_stages=2,
    )
    return eo


@triton_op("katago::z2_eo_to_bhsd", mutates_args={})
def z2_eo_to_bhsd(eo: torch.Tensor, num_heads: int, head_dim: int) -> torch.Tensor:
    eo = eo.contiguous()
    T = eo.shape[1]
    C = num_heads * head_dim
    x = torch.empty((1, num_heads, 2 * T, head_dim), dtype=eo.dtype, device=eo.device)
    block_c = triton.next_power_of_2(C)
    block_t = max(8, min(32, 4096 // block_c))
    wrap_triton(_z2_eo_to_bhsd_kernel)[lambda meta: (triton.cdiv(T, meta["BLOCK_T"]),)](
        eo, x, T, H=num_heads, D=head_dim, BLOCK_T=block_t, BLOCK_C=block_c, num_warps=4, num_stages=2,
    )
    return x


def _bhsd_to_eo_setup_ctx(ctx, inputs, output):
    (x,) = inputs
    ctx.num_heads = x.shape[1]
    ctx.head_dim = x.shape[3]


def _bhsd_to_eo_bwd(ctx, deo):
    return z2_eo_to_bhsd(deo, ctx.num_heads, ctx.head_dim)


z2_bhsd_to_eo.register_autograd(_bhsd_to_eo_bwd, setup_context=_bhsd_to_eo_setup_ctx)
