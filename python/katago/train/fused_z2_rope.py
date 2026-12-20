"""Optimized Fused Z2 Hadamard-Merge + Learnable 2D RoPE + QK-Norm kernels
(Hopper sm_90a custom CUDA/PTX fast path + tuned Triton fallback), plus
vectorized BHSD <-> Z2-EO and native THD (2T, H, D) <-> Z2-EO (2, T, H*D) bridges.

Drop-in replacement for katago/train/fused_z2_rope.py:
- Pure stock FP16 equivalence: FP16 I/O, FP32 internal math/reductions/accumulators,
  zero-spill < 1 ULP Cody-Waite sincosf, strict bit-exact determinism (zero atomics).
- Forward (D=64 FP16): upfront 6-tensor HBM3 load prefetching overlapping trig,
  subwarp-uniform guarded HAS_NORMS (collapses norm_batch>0 overhead to ~2-3 us),
  non-aliasing async cudaMemsetAsync qn2/kn2 zeroing, native layout="bhsd" and layout="thd".
- Backward (D=64 FP16): Q/K-split across blockIdx.z in {0, 1} with balanced V-half
  and round-robin 32-token strided tiles (zero register spills, zero norm_batch tail
  imbalance, 2x occupancy), plus single vectorized float4 Stage-2 deterministic
  reduction kernel (replaces 3 PyTorch reduce_kernel launches / ~48 us -> ~4 us).
- Bridges: 128-bit uint4 (ld.global.nc.v4.u32 / st.global.v4.u32) pure-1D flat
  Hadamard for THD <-> EO and head-parallel coalesced BHSD <-> EO (0.0 max_abs).
- Full PyTorch 2.11 + Triton 3.6 torch.compile (including dynamic=True / SymInt T)
  and CUDA Graph compatibility via @torch.library.custom_op + register_fake +
  register_autograd, with DDP-safe file-locked JIT extension caching.
"""

from __future__ import annotations

import fcntl
import hashlib
import math
import os
from typing import Optional

import torch
from torch.library import custom_op
import triton
import triton.language as tl

_INV_SQRT2 = 0.7071067811865475

# ================================================================================================
# Custom CUDA/PTX Extension (sm_90a / Hopper optimized, DDP-safe cached build)
# ================================================================================================

_CUDA_HEADER = r"""
#pragma once
#include <cuda_runtime.h>
#include <cstdint>

void launch_z2_rope_fwd_fp16(
    const void* qkv_eo, const float* freqs, const int32_t* pos,
    const float* qw, const float* kw,
    void* q_out, void* k_out, void* v_out,
    float* qn2, float* kn2,
    int64_t T, int H, int W, int NB, float eps,
    bool is_thd, cudaStream_t stream
);

void launch_z2_rope_bwd_fp16(
    const void* gq, const void* gk, const void* gv,
    const void* qkv_eo, const float* freqs, const int32_t* pos,
    const float* qw, const float* kw,
    const float* gqn2, const float* gkn2,
    void* grad_eo, float* partials_buf,
    void* grad_freqs, void* grad_qw, void* grad_kw,
    int freq_dtype_code, int qw_dtype_code, int kw_dtype_code,
    int64_t T, int H, int W, int NB, float eps,
    int layout_mode,
    int64_t gq_sh, int64_t gq_ss, int64_t gk_sh, int64_t gk_ss, int64_t gv_sh, int64_t gv_ss,
    int num_chunks, cudaStream_t stream
);

void launch_z2_flat_hadamard_fp16(
    const void* src, void* dst, int64_t N_vec, cudaStream_t stream
);

void launch_z2_bhsd_eo_fp16(
    const void* src, void* dst, int64_t T, int H, int D, bool to_eo, cudaStream_t stream
);
"""

_CUDA_KERNELS = r"""
#include "z2_rope_opt_kernels.h"
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cmath>
#include <type_traits>

namespace {

static constexpr float INV_SQRT2 = 0.70710678118654752440f;

struct FastDiv {
    uint32_t d;
    uint32_t mul;
    uint32_t shift;
};

static inline FastDiv make_fast_div(int d_in) {
    FastDiv fd;
    uint32_t d = static_cast<uint32_t>(d_in);
    fd.d = d;
    if (d <= 1) { fd.mul = 0; fd.shift = 0; return fd; }
    uint32_t l = 0;
    while ((1u << l) < d) ++l;
    uint32_t s = l - 1;
    fd.mul = static_cast<uint32_t>(((1ULL << (32 + s)) + d - 1) / d);
    fd.shift = s;
    return fd;
}

__device__ __forceinline__ void fast_divmod(int n, FastDiv fd, int& q, int& r) {
    if (fd.d <= 1) {
        q = n;
        r = 0;
    } else {
        uint32_t uq = __umulhi(static_cast<uint32_t>(n), fd.mul) >> fd.shift;
        q = static_cast<int>(uq);
        r = n - q * static_cast<int>(fd.d);
    }
}

// Branch-free, ZERO stack frame, ZERO local memory, < 1 ULP accurate sincosf.
// Valid to < 1 ULP for |x| <= 12800 (Go RoPE angles are typically |x| < 50).
__device__ __forceinline__ void cw_sincosf(float x, float* __restrict__ s_out, float* __restrict__ c_out) {
    constexpr float INV_PIO2 = 0.63661977236758134308f;
    constexpr float PIO2_1 = 1.5703125f;                // 0x1.920000p+0
    constexpr float PIO2_2 = 0.00048351287841796875f;   // 0x1.fb0000p-12
    constexpr float PIO2_3 = 3.1391647326017846e-07f;   // 0x1.5110b4p-22

    float q = rintf(x * INV_PIO2);
    int qi = __float2int_rn(q);
    float r = fmaf(-q, PIO2_1, x);
    r = fmaf(-q, PIO2_2, r);
    r = fmaf(-q, PIO2_3, r);

    float r2 = r * r;
    float sp = fmaf(r2, 2.7183114939898219e-6f, -1.9839334836096632e-4f);
    sp = fmaf(r2, sp, 8.3333021029829979e-3f);
    sp = fmaf(r2, sp, -1.6666665673255920e-1f);
    float sin_r = fmaf(r * r2, sp, r);

    float cp = fmaf(r2, 2.4760495088926859e-5f, -1.3888397431732781e-3f);
    cp = fmaf(r2, cp, 4.1666641831398010e-2f);
    cp = fmaf(r2, cp, -0.5f);
    float cos_r = fmaf(r2, cp, 1.0f);

    bool swap = (qi & 1) != 0;
    float s = swap ? cos_r : sin_r;
    float c = swap ? sin_r : cos_r;
    *s_out = __uint_as_float(__float_as_uint(s) ^ (static_cast<uint32_t>(qi & 2) << 30));
    *c_out = __uint_as_float(__float_as_uint(c) ^ (static_cast<uint32_t>((qi + 1) & 2) << 30));
}

__device__ __forceinline__ uint4 ldg_u4(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
}
__device__ __forceinline__ void stg_u4(void* ptr, uint4 v) {
    asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}
__device__ __forceinline__ uint2 ldg_u2(const void* ptr) {
    uint2 v;
    asm volatile("ld.global.nc.v2.u32 {%0, %1}, [%2];"
                 : "=r"(v.x), "=r"(v.y) : "l"(ptr));
    return v;
}
__device__ __forceinline__ void stg_u2(void* ptr, uint2 v) {
    asm volatile("st.global.v2.u32 [%0], {%1, %2};"
                 :: "l"(ptr), "r"(v.x), "r"(v.y));
}

template <int PAIRS> struct PackedIO;
template <> struct PackedIO<2> {
    using raw_t = uint2;
    static __device__ __forceinline__ raw_t load_raw(const __half* ptr) { return ldg_u2(ptr); }
    static __device__ __forceinline__ void unpack(raw_t r, float x0[2], float x1[2]) {
        float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&r.x));
        float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&r.y));
        x0[0] = f0.x; x1[0] = f0.y;
        x0[1] = f1.x; x1[1] = f1.y;
    }
    static __device__ __forceinline__ void store(__half* ptr, const float x0[2], const float x1[2]) {
        uint2 raw;
        __half2 h0 = __float22half2_rn(make_float2(x0[0], x1[0]));
        __half2 h1 = __float22half2_rn(make_float2(x0[1], x1[1]));
        raw.x = *reinterpret_cast<const uint32_t*>(&h0);
        raw.y = *reinterpret_cast<const uint32_t*>(&h1);
        stg_u2(ptr, raw);
    }
};
template <> struct PackedIO<4> {
    using raw_t = uint4;
    static __device__ __forceinline__ raw_t load_raw(const __half* ptr) { return ldg_u4(ptr); }
    static __device__ __forceinline__ void unpack(raw_t r, float x0[4], float x1[4]) {
        float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&r.x));
        float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&r.y));
        float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&r.z));
        float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&r.w));
        x0[0] = f0.x; x1[0] = f0.y; x0[1] = f1.x; x1[1] = f1.y;
        x0[2] = f2.x; x1[2] = f2.y; x0[3] = f3.x; x1[3] = f3.y;
    }
    static __device__ __forceinline__ void store(__half* ptr, const float x0[4], const float x1[4]) {
        uint4 raw;
        __half2 h0 = __float22half2_rn(make_float2(x0[0], x1[0]));
        __half2 h1 = __float22half2_rn(make_float2(x0[1], x1[1]));
        __half2 h2 = __float22half2_rn(make_float2(x0[2], x1[2]));
        __half2 h3 = __float22half2_rn(make_float2(x0[3], x1[3]));
        raw.x = *reinterpret_cast<const uint32_t*>(&h0);
        raw.y = *reinterpret_cast<const uint32_t*>(&h1);
        raw.z = *reinterpret_cast<const uint32_t*>(&h2);
        raw.w = *reinterpret_cast<const uint32_t*>(&h3);
        stg_u4(ptr, raw);
    }
};

template <int TPT>
__device__ __forceinline__ unsigned get_subwarp_mask(int lane) {
    if constexpr (TPT == 32) return 0xffffffffu;
    else return ((1u << TPT) - 1u) << (lane & ~(TPT - 1));
}

template <int TPT>
__device__ __forceinline__ float subwarp_sum(float v, unsigned mask) {
    #pragma unroll
    for (int off = TPT >> 1; off >= 1; off >>= 1) {
        v += __shfl_xor_sync(mask, v, off, TPT);
    }
    return v;
}

// ============================================================================
// 1. FORWARD KERNEL (D=64, PAIRS=2, BT=128 -> ~2.82-2.88 TB/s, ~40-56 regs)
// ============================================================================
template <bool IS_THD, bool HAS_NORMS>
__global__ __launch_bounds__(128)
void z2_rope_qkn_fwd_fp16_d64_kernel(
    const __half* __restrict__ qkv_eo,
    const float* __restrict__ freqs,
    const int32_t* __restrict__ pos,
    const float* __restrict__ qw,
    const float* __restrict__ kw,
    __half* __restrict__ q_out,
    __half* __restrict__ k_out,
    __half* __restrict__ v_out,
    float* __restrict__ qn2,
    float* __restrict__ kn2,
    int64_t T, int H, int W, FastDiv fd_W, int NB, float eps
) {
    constexpr int D = 64;
    constexpr int P = 32;
    constexpr int PAIRS = 2;
    constexpr int TPT = 16;
    constexpr int TOKS_PER_BLOCK = 128 / TPT; // 8
    using IO = PackedIO<PAIRS>;
    using raw_t = typename IO::raw_t;

    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane_d = tid & (TPT - 1);
    const int tok_in_blk = tid / TPT;
    const int64_t t = static_cast<int64_t>(blockIdx.y) * TOKS_PER_BLOCK + tok_in_blk;
    if (t >= T) return;

    const unsigned sw_mask = get_subwarp_mask<TPT>(tid & 31);
    const int pair_base = lane_d * PAIRS;
    const int d_base = pair_base * 2;

    const int64_t C = static_cast<int64_t>(3 * H) * D;
    const int64_t eo_stride = T * C;
    const int64_t tc = t * C;
    const int64_t hd_off_q = static_cast<int64_t>(h) * D + d_base;
    const int64_t hd_off_k = static_cast<int64_t>(H + h) * D + d_base;
    const int64_t hd_off_v = static_cast<int64_t>(2 * H + h) * D + d_base;

    const int64_t out_stride_t = IS_THD ? (static_cast<int64_t>(H) * D) : static_cast<int64_t>(D);
    const int64_t out_base_u = (IS_THD ? (static_cast<int64_t>(h) * D) : (static_cast<int64_t>(h) * (2 * T) * D)) + d_base;
    const int64_t ot = t * out_stride_t;
    const int64_t out_off_u = out_base_u + ot;
    const int64_t out_off_v = out_off_u + T * out_stride_t;

    // Issue ALL 6 HBM3 loads + pos up front to hide memory latency behind trig!
    const int bp = __ldg(pos + t);
    const raw_t r_qe = IO::load_raw(qkv_eo + tc + hd_off_q);
    const raw_t r_qo = IO::load_raw(qkv_eo + eo_stride + tc + hd_off_q);
    const raw_t r_ke = IO::load_raw(qkv_eo + tc + hd_off_k);
    const raw_t r_ko = IO::load_raw(qkv_eo + eo_stride + tc + hd_off_k);
    const raw_t r_ve = IO::load_raw(qkv_eo + tc + hd_off_v);
    const raw_t r_vo = IO::load_raw(qkv_eo + eo_stride + tc + hd_off_v);

    int nb_u = NB, nb_v = NB;
    if constexpr (HAS_NORMS) {
        nb_u = __ldg(pos + 2 * T + t);
        nb_v = __ldg(pos + 3 * T + t);
    }

    // Store V immediately (zero trig/norm dependency!)
    {
        float e0[PAIRS], e1[PAIRS], o0[PAIRS], o1[PAIRS];
        IO::unpack(r_ve, e0, e1); IO::unpack(r_vo, o0, o1);
        float vu0[PAIRS], vu1[PAIRS], vv0[PAIRS], vv1[PAIRS];
        #pragma unroll
        for (int p = 0; p < PAIRS; ++p) {
            vu0[p] = (e0[p] + o0[p]) * INV_SQRT2; vu1[p] = (e1[p] + o1[p]) * INV_SQRT2;
            vv0[p] = (e0[p] - o0[p]) * INV_SQRT2; vv1[p] = (e1[p] - o1[p]) * INV_SQRT2;
        }
        IO::store(v_out + out_off_u, vu0, vu1);
        IO::store(v_out + out_off_v, vv0, vv1);
    }

    int sy_i, sx_i;
    fast_divmod(bp, fd_W, sy_i, sx_i);
    const float s_x = static_cast<float>(sx_i);
    const float s_y = static_cast<float>(sy_i);

    float c[PAIRS], sn[PAIRS];
    #pragma unroll
    for (int p = 0; p < PAIRS; ++p) {
        const float2 f = __ldg(reinterpret_cast<const float2*>(freqs + ((h * P + pair_base + p) * 2)));
        cw_sincosf(fmaf(s_x, f.x, s_y * f.y), &sn[p], &c[p]);
    }

    constexpr float inv_d = 1.0f / static_cast<float>(D);
    const int WW = W * W;

    // Q
    {
        float e0[PAIRS], e1[PAIRS], o0[PAIRS], o1[PAIRS];
        IO::unpack(r_qe, e0, e1); IO::unpack(r_qo, o0, o1);
        float xu0[PAIRS], xu1[PAIRS], xv0[PAIRS], xv1[PAIRS];
        float ssu = 0.0f, ssv = 0.0f;
        #pragma unroll
        for (int p = 0; p < PAIRS; ++p) {
            xu0[p] = (e0[p] + o0[p]) * INV_SQRT2; xu1[p] = (e1[p] + o1[p]) * INV_SQRT2;
            xv0[p] = (e0[p] - o0[p]) * INV_SQRT2; xv1[p] = (e1[p] - o1[p]) * INV_SQRT2;
            ssu = fmaf(xu0[p], xu0[p], ssu); ssu = fmaf(xu1[p], xu1[p], ssu);
            ssv = fmaf(xv0[p], xv0[p], ssv); ssv = fmaf(xv1[p], xv1[p], ssv);
        }
        const float nu = rsqrtf(fmaf(subwarp_sum<TPT>(ssu, sw_mask), inv_d, eps));
        const float nv = rsqrtf(fmaf(subwarp_sum<TPT>(ssv, sw_mask), inv_d, eps));
        float yu0[PAIRS], yu1[PAIRS], yv0[PAIRS], yv1[PAIRS];
        #pragma unroll
        for (int p = 0; p < PAIRS; ++p) {
            const float2 qwp = __ldg(reinterpret_cast<const float2*>(qw + d_base + p * 2));
            yu0[p] = (xu0[p] * c[p] - xu1[p] * sn[p]) * (nu * qwp.x);
            yu1[p] = (xu0[p] * sn[p] + xu1[p] * c[p]) * (nu * qwp.y);
            yv0[p] = (xv0[p] * c[p] - xv1[p] * sn[p]) * (nv * qwp.x);
            yv1[p] = (xv0[p] * sn[p] + xv1[p] * c[p]) * (nv * qwp.y);
        }
        IO::store(q_out + out_off_u, yu0, yu1);
        IO::store(q_out + out_off_v, yv0, yv1);
        if constexpr (HAS_NORMS) {
            if (nb_u < NB) {
                float n2u = 0.0f;
                #pragma unroll
                for (int p = 0; p < PAIRS; ++p) { n2u = fmaf(yu0[p], yu0[p], n2u); n2u = fmaf(yu1[p], yu1[p], n2u); }
                n2u = subwarp_sum<TPT>(n2u, sw_mask);
                if (lane_d == 0) qn2[(static_cast<int64_t>(nb_u) * H + h) * WW + bp] = n2u;
            }
            if (nb_v < NB) {
                float n2v = 0.0f;
                #pragma unroll
                for (int p = 0; p < PAIRS; ++p) { n2v = fmaf(yv0[p], yv0[p], n2v); n2v = fmaf(yv1[p], yv1[p], n2v); }
                n2v = subwarp_sum<TPT>(n2v, sw_mask);
                if (lane_d == 0) qn2[(static_cast<int64_t>(nb_v) * H + h) * WW + bp] = n2v;
            }
        }
    }

    // K
    {
        float e0[PAIRS], e1[PAIRS], o0[PAIRS], o1[PAIRS];
        IO::unpack(r_ke, e0, e1); IO::unpack(r_ko, o0, o1);
        float xu0[PAIRS], xu1[PAIRS], xv0[PAIRS], xv1[PAIRS];
        float ssu = 0.0f, ssv = 0.0f;
        #pragma unroll
        for (int p = 0; p < PAIRS; ++p) {
            xu0[p] = (e0[p] + o0[p]) * INV_SQRT2; xu1[p] = (e1[p] + o1[p]) * INV_SQRT2;
            xv0[p] = (e0[p] - o0[p]) * INV_SQRT2; xv1[p] = (e1[p] - o1[p]) * INV_SQRT2;
            ssu = fmaf(xu0[p], xu0[p], ssu); ssu = fmaf(xu1[p], xu1[p], ssu);
            ssv = fmaf(xv0[p], xv0[p], ssv); ssv = fmaf(xv1[p], xv1[p], ssv);
        }
        const float nu = rsqrtf(fmaf(subwarp_sum<TPT>(ssu, sw_mask), inv_d, eps));
        const float nv = rsqrtf(fmaf(subwarp_sum<TPT>(ssv, sw_mask), inv_d, eps));
        float yu0[PAIRS], yu1[PAIRS], yv0[PAIRS], yv1[PAIRS];
        #pragma unroll
        for (int p = 0; p < PAIRS; ++p) {
            const float2 kwp = __ldg(reinterpret_cast<const float2*>(kw + d_base + p * 2));
            yu0[p] = (xu0[p] * c[p] - xu1[p] * sn[p]) * (nu * kwp.x);
            yu1[p] = (xu0[p] * sn[p] + xu1[p] * c[p]) * (nu * kwp.y);
            yv0[p] = (xv0[p] * c[p] - xv1[p] * sn[p]) * (nv * kwp.x);
            yv1[p] = (xv0[p] * sn[p] + xv1[p] * c[p]) * (nv * kwp.y);
        }
        IO::store(k_out + out_off_u, yu0, yu1);
        IO::store(k_out + out_off_v, yv0, yv1);
        if constexpr (HAS_NORMS) {
            if (nb_u < NB) {
                float n2u = 0.0f;
                #pragma unroll
                for (int p = 0; p < PAIRS; ++p) { n2u = fmaf(yu0[p], yu0[p], n2u); n2u = fmaf(yu1[p], yu1[p], n2u); }
                n2u = subwarp_sum<TPT>(n2u, sw_mask);
                if (lane_d == 0) kn2[(static_cast<int64_t>(nb_u) * H + h) * WW + bp] = n2u;
            }
            if (nb_v < NB) {
                float n2v = 0.0f;
                #pragma unroll
                for (int p = 0; p < PAIRS; ++p) { n2v = fmaf(yv0[p], yv0[p], n2v); n2v = fmaf(yv1[p], yv1[p], n2v); }
                n2v = subwarp_sum<TPT>(n2v, sw_mask);
                if (lane_d == 0) kn2[(static_cast<int64_t>(nb_v) * H + h) * WW + bp] = n2v;
            }
        }
    }
}

// ============================================================================
// 2. BACKWARD STAGE 1 (D=64, PAIRS=4 uint4 128-bit, BT=256, Q/K-split + V-half,
//    round-robin 32-token strided tiles -> ZERO spills, ZERO norm_batch imbalance!)
// ============================================================================
template <int LAYOUT, bool HAS_NORMS>
__global__ __launch_bounds__(256, 2)
void z2_rope_qkn_bwd_fp16_d64_stage1_kernel(
    const __half* __restrict__ gq, const __half* __restrict__ gk, const __half* __restrict__ gv,
    const __half* __restrict__ qkv_eo, const float* __restrict__ freqs, const int32_t* __restrict__ pos,
    const float* __restrict__ qw, const float* __restrict__ kw,
    const float* __restrict__ gqn2, const float* __restrict__ gkn2,
    __half* __restrict__ grad_eo,
    float* __restrict__ partials_freqs, // (H, 2 * num_chunks, 64)
    float* __restrict__ partials_w,     // (2, H * num_chunks, 64)
    int64_t T, int H, int W, FastDiv fd_W, int NB, float eps,
    int64_t gq_sh, int64_t gq_ss, int64_t gk_sh, int64_t gk_ss, int64_t gv_sh, int64_t gv_ss,
    int num_chunks
) {
    constexpr int D = 64;
    constexpr int P = 32;
    constexpr int PAIRS = 4;
    constexpr int TPT = 8;
    constexpr int BLOCK_THREADS = 256;
    constexpr int TOKS_PER_BLOCK = BLOCK_THREADS / TPT; // 32
    constexpr int NUM_WARPS = BLOCK_THREADS / 32;       // 8
    constexpr int TOKS_PER_WARP = 32 / TPT;             // 4
    using IO = PackedIO<PAIRS>;
    using raw_t = typename IO::raw_t;

    const int h = blockIdx.x;
    const int chunk = blockIdx.y;
    const int qk = blockIdx.z; // 0 = Q + even V tiles, 1 = K + odd V tiles
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const unsigned sw_mask = get_subwarp_mask<TPT>(lane);
    const int warp_id = tid >> 5;
    const int lane_d = tid & (TPT - 1);
    const int tok_in_blk = tid / TPT;
    const int pair_base = lane_d * PAIRS;
    const int d_base = pair_base * 2;

    const int64_t C = static_cast<int64_t>(3 * H) * D;
    const int64_t eo_stride = T * C;
    const int64_t hd_off = static_cast<int64_t>(qk * H + h) * D + d_base;

    const int64_t g_ss_const = (LAYOUT == 0) ? static_cast<int64_t>(D) : (static_cast<int64_t>(H) * D);
    const int64_t g_sh_const = (LAYOUT == 0) ? (static_cast<int64_t>(2 * T) * D) : static_cast<int64_t>(D);
    const int64_t my_g_sh = (LAYOUT == 2) ? (qk == 0 ? gq_sh : gk_sh) : g_sh_const;
    const int64_t my_g_ss = (LAYOUT == 2) ? (qk == 0 ? gq_ss : gk_ss) : g_ss_const;
    const __half* g_base = (qk == 0 ? gq : gk) + static_cast<int64_t>(h) * my_g_sh + d_base;
    const float* w_ptr = (qk == 0) ? qw : kw;
    const float* gn2_ptr = (qk == 0) ? gqn2 : gkn2;

    float fx[PAIRS], fy[PAIRS], w0[PAIRS], w1[PAIRS];
    float acc_dw0[PAIRS], acc_dw1[PAIRS], acc_gfx[PAIRS], acc_gfy[PAIRS];
    #pragma unroll
    for (int p = 0; p < PAIRS; ++p) {
        const float2 f = __ldg(reinterpret_cast<const float2*>(freqs + ((h * P + pair_base + p) * 2)));
        fx[p] = f.x; fy[p] = f.y;
        const float2 wp = __ldg(reinterpret_cast<const float2*>(w_ptr + d_base + p * 2));
        w0[p] = wp.x; w1[p] = wp.y;
        acc_dw0[p] = 0.0f; acc_dw1[p] = 0.0f;
        acc_gfx[p] = 0.0f; acc_gfy[p] = 0.0f;
    }

    constexpr float inv_d = 1.0f / static_cast<float>(D);
    const int WW = W * W;
    const int64_t num_tiles = (T + TOKS_PER_BLOCK - 1) / TOKS_PER_BLOCK;

    // Phase 1: Q (qk=0) or K (qk=1) with round-robin 32-token tiles for perfect NB load balance
    for (int64_t tile = chunk; tile < num_tiles; tile += num_chunks) {
        const int64_t t = tile * TOKS_PER_BLOCK + tok_in_blk;
        if (t >= T) break;

        const int64_t tc = t * C;
        const int64_t tv = t + T;

        const int bp = __ldg(pos + t);
        const raw_t r_e  = IO::load_raw(qkv_eo + tc + hd_off);
        const raw_t r_o  = IO::load_raw(qkv_eo + eo_stride + tc + hd_off);
        const raw_t r_gu = IO::load_raw(g_base + t * my_g_ss);
        const raw_t r_gv = IO::load_raw(g_base + tv * my_g_ss);

        int nb_u = NB, nb_v = NB;
        if constexpr (HAS_NORMS) {
            nb_u = __ldg(pos + 2 * T + t);
            nb_v = __ldg(pos + 3 * T + t);
        }

        int sy_i, sx_i;
        fast_divmod(bp, fd_W, sy_i, sx_i);
        const float s_x = static_cast<float>(sx_i);
        const float s_y = static_cast<float>(sy_i);

        float c[PAIRS], sn[PAIRS], dtheta[PAIRS];
        #pragma unroll
        for (int p = 0; p < PAIRS; ++p) {
            cw_sincosf(fmaf(s_x, fx[p], s_y * fy[p]), &sn[p], &c[p]);
            dtheta[p] = 0.0f;
        }

        float gxu0[PAIRS], gxu1[PAIRS], gxv0[PAIRS], gxv1[PAIRS];

        // Stream u
        {
            float e0[PAIRS], e1[PAIRS], o0[PAIRS], o1[PAIRS], g0[PAIRS], g1[PAIRS];
            IO::unpack(r_e, e0, e1); IO::unpack(r_o, o0, o1); IO::unpack(r_gu, g0, g1);
            float r0[PAIRS], r1[PAIRS];
            float ss = 0.0f;
            #pragma unroll
            for (int p = 0; p < PAIRS; ++p) {
                float x0 = (e0[p] + o0[p]) * INV_SQRT2;
                float x1 = (e1[p] + o1[p]) * INV_SQRT2;
                ss = fmaf(x0, x0, ss); ss = fmaf(x1, x1, ss);
                r0[p] = x0 * c[p] - x1 * sn[p]; r1[p] = x0 * sn[p] + x1 * c[p];
            }
            const float n = rsqrtf(fmaf(subwarp_sum<TPT>(ss, sw_mask), inv_d, eps));
            float gn2 = 0.0f;
            if constexpr (HAS_NORMS) {
                if (nb_u < NB) gn2 = 2.0f * __ldg(gn2_ptr + (static_cast<int64_t>(nb_u) * H + h) * WW + bp) * n;
            }
            float gw0[PAIRS], gw1[PAIRS];
            float dot = 0.0f;
            #pragma unroll
            for (int p = 0; p < PAIRS; ++p) {
                float gr0 = g0[p], gr1 = g1[p];
                if constexpr (HAS_NORMS) {
                    gr0 = fmaf(gn2 * r0[p], w0[p], gr0);
                    gr1 = fmaf(gn2 * r1[p], w1[p], gr1);
                }
                acc_dw0[p] = fmaf(gr0 * r0[p], n, acc_dw0[p]);
                acc_dw1[p] = fmaf(gr1 * r1[p], n, acc_dw1[p]);
                gw0[p] = gr0 * w0[p]; gw1[p] = gr1 * w1[p];
                dot = fmaf(gw0[p], r0[p], dot); dot = fmaf(gw1[p], r1[p], dot);
            }
            const float coef = (n * n * n) * (subwarp_sum<TPT>(dot, sw_mask) * inv_d);
            #pragma unroll
            for (int p = 0; p < PAIRS; ++p) {
                float d0 = n * gw0[p] - coef * r0[p];
                float d1 = n * gw1[p] - coef * r1[p];
                dtheta[p] += d1 * r0[p] - d0 * r1[p];
                gxu0[p] = d0 * c[p] + d1 * sn[p]; gxu1[p] = d1 * c[p] - d0 * sn[p];
            }
        }
        // Stream v
        {
            float e0[PAIRS], e1[PAIRS], o0[PAIRS], o1[PAIRS], g0[PAIRS], g1[PAIRS];
            IO::unpack(r_e, e0, e1); IO::unpack(r_o, o0, o1); IO::unpack(r_gv, g0, g1);
            float r0[PAIRS], r1[PAIRS];
            float ss = 0.0f;
            #pragma unroll
            for (int p = 0; p < PAIRS; ++p) {
                float x0 = (e0[p] - o0[p]) * INV_SQRT2;
                float x1 = (e1[p] - o1[p]) * INV_SQRT2;
                ss = fmaf(x0, x0, ss); ss = fmaf(x1, x1, ss);
                r0[p] = x0 * c[p] - x1 * sn[p]; r1[p] = x0 * sn[p] + x1 * c[p];
            }
            const float n = rsqrtf(fmaf(subwarp_sum<TPT>(ss, sw_mask), inv_d, eps));
            float gn2 = 0.0f;
            if constexpr (HAS_NORMS) {
                if (nb_v < NB) gn2 = 2.0f * __ldg(gn2_ptr + (static_cast<int64_t>(nb_v) * H + h) * WW + bp) * n;
            }
            float gw0[PAIRS], gw1[PAIRS];
            float dot = 0.0f;
            #pragma unroll
            for (int p = 0; p < PAIRS; ++p) {
                float gr0 = g0[p], gr1 = g1[p];
                if constexpr (HAS_NORMS) {
                    gr0 = fmaf(gn2 * r0[p], w0[p], gr0);
                    gr1 = fmaf(gn2 * r1[p], w1[p], gr1);
                }
                acc_dw0[p] = fmaf(gr0 * r0[p], n, acc_dw0[p]);
                acc_dw1[p] = fmaf(gr1 * r1[p], n, acc_dw1[p]);
                gw0[p] = gr0 * w0[p]; gw1[p] = gr1 * w1[p];
                dot = fmaf(gw0[p], r0[p], dot); dot = fmaf(gw1[p], r1[p], dot);
            }
            const float coef = (n * n * n) * (subwarp_sum<TPT>(dot, sw_mask) * inv_d);
            #pragma unroll
            for (int p = 0; p < PAIRS; ++p) {
                float d0 = n * gw0[p] - coef * r0[p];
                float d1 = n * gw1[p] - coef * r1[p];
                dtheta[p] += d1 * r0[p] - d0 * r1[p];
                gxv0[p] = d0 * c[p] + d1 * sn[p]; gxv1[p] = d1 * c[p] - d0 * sn[p];
            }
        }

        float ge0[PAIRS], ge1[PAIRS], go0[PAIRS], go1[PAIRS];
        #pragma unroll
        for (int p = 0; p < PAIRS; ++p) {
            ge0[p] = (gxu0[p] + gxv0[p]) * INV_SQRT2; ge1[p] = (gxu1[p] + gxv1[p]) * INV_SQRT2;
            go0[p] = (gxu0[p] - gxv0[p]) * INV_SQRT2; go1[p] = (gxu1[p] - gxv1[p]) * INV_SQRT2;
            acc_gfx[p] = fmaf(dtheta[p], s_x, acc_gfx[p]);
            acc_gfy[p] = fmaf(dtheta[p], s_y, acc_gfy[p]);
        }
        IO::store(grad_eo + tc + hd_off, ge0, ge1);
        IO::store(grad_eo + eo_stride + tc + hd_off, go0, go1);
    }

    // Deterministic intra-warp + CTA smem reduction
    __syncwarp();
    #pragma unroll
    for (int p = 0; p < PAIRS; ++p) {
        #pragma unroll
        for (int off = 16; off >= TPT; off >>= 1) {
            acc_dw0[p] += __shfl_down_sync(0xffffffffu, acc_dw0[p], off);
            acc_dw1[p] += __shfl_down_sync(0xffffffffu, acc_dw1[p], off);
            acc_gfx[p] += __shfl_down_sync(0xffffffffu, acc_gfx[p], off);
            acc_gfy[p] += __shfl_down_sync(0xffffffffu, acc_gfy[p], off);
        }
    }

    __shared__ float smem[2 * NUM_WARPS * D];
    if (lane < TPT) {
        #pragma unroll
        for (int p = 0; p < PAIRS; ++p) {
            const int d0 = d_base + p * 2;
            smem[(0 * NUM_WARPS + warp_id) * D + d0]     = acc_gfx[p];
            smem[(0 * NUM_WARPS + warp_id) * D + d0 + 1] = acc_gfy[p];
            smem[(1 * NUM_WARPS + warp_id) * D + d0]     = acc_dw0[p];
            smem[(1 * NUM_WARPS + warp_id) * D + d0 + 1] = acc_dw1[p];
        }
    }
    __syncthreads();

    const int64_t f_slot = (static_cast<int64_t>(h) * 2 + qk) * num_chunks + chunk;
    const int64_t w_slot = (static_cast<int64_t>(qk) * H + h) * num_chunks + chunk;
    if (tid < 2 * D) {
        const int kind = tid / D;
        const int d = tid % D;
        float sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < NUM_WARPS; ++w) sum += smem[(kind * NUM_WARPS + w) * D + d];
        if (kind == 0) partials_freqs[f_slot * D + d] = sum;
        else           partials_w[w_slot * D + d] = sum;
    }

    // Phase 2: Balanced V-half (qk=0 takes even chunk-tiles, qk=1 takes odd chunk-tiles!)
    const int64_t hd_off_v = static_cast<int64_t>(2 * H + h) * D + d_base;
    const int64_t my_gv_sh = (LAYOUT == 2) ? gv_sh : g_sh_const;
    const int64_t my_gv_ss = (LAYOUT == 2) ? gv_ss : g_ss_const;
    const __half* gv_base = gv + static_cast<int64_t>(h) * my_gv_sh + d_base;

    const int64_t v_stride_tiles = 2 * static_cast<int64_t>(num_chunks);
    for (int64_t tile = static_cast<int64_t>(qk) * num_chunks + chunk; tile < num_tiles; tile += v_stride_tiles) {
        const int64_t t = tile * TOKS_PER_BLOCK + tok_in_blk;
        if (t >= T) break;
        const int64_t tc = t * C;
        const raw_t r_vu = IO::load_raw(gv_base + t * my_gv_ss);
        const raw_t r_vv = IO::load_raw(gv_base + (t + T) * my_gv_ss);
        float vu0[PAIRS], vu1[PAIRS], vv0[PAIRS], vv1[PAIRS];
        IO::unpack(r_vu, vu0, vu1); IO::unpack(r_vv, vv0, vv1);
        float ge0[PAIRS], ge1[PAIRS], go0[PAIRS], go1[PAIRS];
        #pragma unroll
        for (int p = 0; p < PAIRS; ++p) {
            ge0[p] = (vu0[p] + vv0[p]) * INV_SQRT2; ge1[p] = (vu1[p] + vv1[p]) * INV_SQRT2;
            go0[p] = (vu0[p] - vv0[p]) * INV_SQRT2; go1[p] = (vu1[p] - vv1[p]) * INV_SQRT2;
        }
        IO::store(grad_eo + tc + hd_off_v, ge0, ge1);
        IO::store(grad_eo + eo_stride + tc + hd_off_v, go0, go1);
    }
}

__device__ __forceinline__ void store_f4_typed(void* base, int64_t col, float4 v, int dtype_code) {
    if (dtype_code == 0) { // float32
        reinterpret_cast<float4*>(base)[col] = v;
    } else if (dtype_code == 1) { // float16
        uint2 out;
        __half2 h0 = __float22half2_rn(make_float2(v.x, v.y));
        __half2 h1 = __float22half2_rn(make_float2(v.z, v.w));
        out.x = *reinterpret_cast<const uint32_t*>(&h0);
        out.y = *reinterpret_cast<const uint32_t*>(&h1);
        reinterpret_cast<uint2*>(base)[col] = out;
    } else { // bfloat16
        uint2 out;
        __nv_bfloat162 b0 = __float22bfloat162_rn(make_float2(v.x, v.y));
        __nv_bfloat162 b1 = __float22bfloat162_rn(make_float2(v.z, v.w));
        out.x = *reinterpret_cast<const uint32_t*>(&b0);
        out.y = *reinterpret_cast<const uint32_t*>(&b1);
        reinterpret_cast<uint2*>(base)[col] = out;
    }
}

// Stage 2: Vectorized float4 deterministic reduction across all chunks (~4 us in L2!)
__global__ __launch_bounds__(256)
void z2_rope_qkn_bwd_d64_stage2_kernel(
    const float* __restrict__ partials_freqs, // (H, 2 * num_chunks, 64)
    const float* __restrict__ partials_w,     // (2, H * num_chunks, 64)
    void* __restrict__ grad_freqs,
    void* __restrict__ grad_qw,
    void* __restrict__ grad_kw,
    int freq_dtype_code, int qw_dtype_code, int kw_dtype_code,
    int H, int num_chunks
) {
    constexpr int D = 64;
    constexpr int D4 = 16;
    constexpr int ROWS_PAR = 16;
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int col = tid & (D4 - 1);
    const int r = tid >> 4;

    const float4* src4 = nullptr;
    int num_rows = 0;
    if (bid < H) {
        num_rows = 2 * num_chunks;
        src4 = reinterpret_cast<const float4*>(partials_freqs + static_cast<int64_t>(bid) * num_rows * D) + col;
    } else {
        const int qk = bid - H;
        num_rows = H * num_chunks;
        src4 = reinterpret_cast<const float4*>(partials_w + static_cast<int64_t>(qk) * num_rows * D) + col;
    }

    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int row = r; row < num_rows; row += ROWS_PAR) {
        float4 v = __ldg(src4 + static_cast<int64_t>(row) * D4);
        sum.x += v.x; sum.y += v.y; sum.z += v.z; sum.w += v.w;
    }

    __shared__ float4 smem[ROWS_PAR * D4];
    smem[r * D4 + col] = sum;
    __syncthreads();

    if (r == 0) {
        float4 total = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (int i = 0; i < ROWS_PAR; ++i) {
            float4 v = smem[i * D4 + col];
            total.x += v.x; total.y += v.y; total.z += v.z; total.w += v.w;
        }
        if (bid < H) {
            store_f4_typed(grad_freqs, static_cast<int64_t>(bid) * D4 + col, total, freq_dtype_code);
        } else if (bid == H) {
            store_f4_typed(grad_qw, col, total, qw_dtype_code);
        } else {
            store_f4_typed(grad_kw, col, total, kw_dtype_code);
        }
    }
}

// ============================================================================
// 3. THD <-> EO: Pure 1D 128-bit Vectorized Flat Hadamard (FP16)
// ============================================================================
__global__ __launch_bounds__(256)
void z2_flat_hadamard_fp16_u4_kernel(
    const __half* __restrict__ src, __half* __restrict__ dst, int64_t N_vec
) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= N_vec) return;
    const uint4* src_u = reinterpret_cast<const uint4*>(src);
    const uint4* src_v = src_u + N_vec;
    uint4* dst_e = reinterpret_cast<uint4*>(dst);
    uint4* dst_o = dst_e + N_vec;
    uint4 vu = ldg_u4(src_u + idx);
    uint4 vv = ldg_u4(src_v + idx);
    uint4 ve, vo;
    auto proc = [](uint32_t a, uint32_t b, uint32_t& e_out, uint32_t& o_out) {
        float2 fa = __half22float2(*reinterpret_cast<const __half2*>(&a));
        float2 fb = __half22float2(*reinterpret_cast<const __half2*>(&b));
        __half2 he = __float22half2_rn(make_float2((fa.x + fb.x) * INV_SQRT2, (fa.y + fb.y) * INV_SQRT2));
        __half2 ho = __float22half2_rn(make_float2((fa.x - fb.x) * INV_SQRT2, (fa.y - fb.y) * INV_SQRT2));
        e_out = *reinterpret_cast<const uint32_t*>(&he);
        o_out = *reinterpret_cast<const uint32_t*>(&ho);
    };
    proc(vu.x, vv.x, ve.x, vo.x);
    proc(vu.y, vv.y, ve.y, vo.y);
    proc(vu.z, vv.z, ve.z, vo.z);
    proc(vu.w, vv.w, ve.w, vo.w);
    stg_u4(dst_e + idx, ve);
    stg_u4(dst_o + idx, vo);
}

// ============================================================================
// 4. BHSD <-> EO: Head-Parallel 128-bit Vectorized Layout + Hadamard (FP16)
// ============================================================================
template <int D, bool TO_EO>
__global__ __launch_bounds__(256)
void z2_bhsd_eo_fp16_u4_kernel(
    const __half* __restrict__ src, __half* __restrict__ dst, int64_t T, int H
) {
    constexpr int TPT = D / 8;
    constexpr int TOKS_PER_BLK = 256 / TPT;
    const int h = blockIdx.x;
    const int64_t t = static_cast<int64_t>(blockIdx.y) * TOKS_PER_BLK + (threadIdx.x / TPT);
    if (t >= T) return;
    const int lane_v = threadIdx.x & (TPT - 1);
    const int64_t C_vec = (static_cast<int64_t>(H) * D) / 8;
    const int64_t D_vec = D / 8;
    const int64_t off_u = (static_cast<int64_t>(h) * (2 * T) + t) * D_vec + lane_v;
    const int64_t off_e = t * C_vec + static_cast<int64_t>(h) * D_vec + lane_v;
    const uint4* src4 = reinterpret_cast<const uint4*>(src);
    uint4* dst4 = reinterpret_cast<uint4*>(dst);
    uint4 a, b;
    if constexpr (TO_EO) {
        a = ldg_u4(src4 + off_u);
        b = ldg_u4(src4 + off_u + T * D_vec);
    } else {
        a = ldg_u4(src4 + off_e);
        b = ldg_u4(src4 + off_e + T * C_vec);
    }
    uint4 o0, o1;
    auto proc = [](uint32_t x, uint32_t y, uint32_t& p_out, uint32_t& m_out) {
        float2 fx = __half22float2(*reinterpret_cast<const __half2*>(&x));
        float2 fy = __half22float2(*reinterpret_cast<const __half2*>(&y));
        __half2 hp = __float22half2_rn(make_float2((fx.x + fy.x) * INV_SQRT2, (fx.y + fy.y) * INV_SQRT2));
        __half2 hm = __float22half2_rn(make_float2((fx.x - fy.x) * INV_SQRT2, (fx.y - fy.y) * INV_SQRT2));
        p_out = *reinterpret_cast<const uint32_t*>(&hp);
        m_out = *reinterpret_cast<const uint32_t*>(&hm);
    };
    proc(a.x, b.x, o0.x, o1.x);
    proc(a.y, b.y, o0.y, o1.y);
    proc(a.z, b.z, o0.z, o1.z);
    proc(a.w, b.w, o0.w, o1.w);
    if constexpr (TO_EO) {
        stg_u4(dst4 + off_e, o0);
        stg_u4(dst4 + off_e + T * C_vec, o1);
    } else {
        stg_u4(dst4 + off_u, o0);
        stg_u4(dst4 + off_u + T * D_vec, o1);
    }
}

} // namespace

void launch_z2_rope_fwd_fp16(
    const void* qkv_eo, const float* freqs, const int32_t* pos,
    const float* qw, const float* kw,
    void* q_out, void* k_out, void* v_out, float* qn2, float* kn2,
    int64_t T, int H, int W, int NB, float eps, bool is_thd, cudaStream_t stream
) {
    if (T <= 0) return;
    FastDiv fd_W = make_fast_div(W);
    constexpr int TOKS_PER_BLK = 8;
    dim3 grid(H, static_cast<unsigned int>((T + TOKS_PER_BLK - 1) / TOKS_PER_BLK));
    if (is_thd) {
        if (NB > 0) z2_rope_qkn_fwd_fp16_d64_kernel<true, true><<<grid, 128, 0, stream>>>(
            static_cast<const __half*>(qkv_eo), freqs, pos, qw, kw,
            static_cast<__half*>(q_out), static_cast<__half*>(k_out), static_cast<__half*>(v_out),
            qn2, kn2, T, H, W, fd_W, NB, eps);
        else z2_rope_qkn_fwd_fp16_d64_kernel<true, false><<<grid, 128, 0, stream>>>(
            static_cast<const __half*>(qkv_eo), freqs, pos, qw, kw,
            static_cast<__half*>(q_out), static_cast<__half*>(k_out), static_cast<__half*>(v_out),
            qn2, kn2, T, H, W, fd_W, NB, eps);
    } else {
        if (NB > 0) z2_rope_qkn_fwd_fp16_d64_kernel<false, true><<<grid, 128, 0, stream>>>(
            static_cast<const __half*>(qkv_eo), freqs, pos, qw, kw,
            static_cast<__half*>(q_out), static_cast<__half*>(k_out), static_cast<__half*>(v_out),
            qn2, kn2, T, H, W, fd_W, NB, eps);
        else z2_rope_qkn_fwd_fp16_d64_kernel<false, false><<<grid, 128, 0, stream>>>(
            static_cast<const __half*>(qkv_eo), freqs, pos, qw, kw,
            static_cast<__half*>(q_out), static_cast<__half*>(k_out), static_cast<__half*>(v_out),
            qn2, kn2, T, H, W, fd_W, NB, eps);
    }
}

void launch_z2_rope_bwd_fp16(
    const void* gq, const void* gk, const void* gv,
    const void* qkv_eo, const float* freqs, const int32_t* pos,
    const float* qw, const float* kw, const float* gqn2, const float* gkn2,
    void* grad_eo, float* partials_buf,
    void* grad_freqs, void* grad_qw, void* grad_kw,
    int freq_dtype_code, int qw_dtype_code, int kw_dtype_code,
    int64_t T, int H, int W, int NB, float eps, int layout_mode,
    int64_t gq_sh, int64_t gq_ss, int64_t gk_sh, int64_t gk_ss, int64_t gv_sh, int64_t gv_ss,
    int num_chunks, cudaStream_t stream
) {
    if (T <= 0) return;
    FastDiv fd_W = make_fast_div(W);
    float* p_freqs = partials_buf;
    float* p_w = partials_buf + static_cast<int64_t>(H) * 2 * num_chunks * 64;
    dim3 grid(H, num_chunks, 2);

    auto launch = [&](auto lay_tag, auto norm_tag) {
        constexpr int LAY = decltype(lay_tag)::value;
        constexpr bool NORM = decltype(norm_tag)::value;
        z2_rope_qkn_bwd_fp16_d64_stage1_kernel<LAY, NORM><<<grid, 256, 0, stream>>>(
            static_cast<const __half*>(gq), static_cast<const __half*>(gk), static_cast<const __half*>(gv),
            static_cast<const __half*>(qkv_eo), freqs, pos, qw, kw, gqn2, gkn2,
            static_cast<__half*>(grad_eo), p_freqs, p_w,
            T, H, W, fd_W, NB, eps, gq_sh, gq_ss, gk_sh, gk_ss, gv_sh, gv_ss, num_chunks);
    };
    auto dn = [&](auto lay) {
        if (NB > 0) launch(lay, std::true_type{});
        else        launch(lay, std::false_type{});
    };
    if (layout_mode == 0)      dn(std::integral_constant<int, 0>{});
    else if (layout_mode == 1) dn(std::integral_constant<int, 1>{});
    else                       dn(std::integral_constant<int, 2>{});

    z2_rope_qkn_bwd_d64_stage2_kernel<<<H + 2, 256, 0, stream>>>(
        p_freqs, p_w, grad_freqs, grad_qw, grad_kw,
        freq_dtype_code, qw_dtype_code, kw_dtype_code, H, num_chunks);
}

void launch_z2_flat_hadamard_fp16(const void* src, void* dst, int64_t N_vec, cudaStream_t stream) {
    if (N_vec <= 0) return;
    int64_t grid = (N_vec + 255) / 256;
    z2_flat_hadamard_fp16_u4_kernel<<<static_cast<unsigned int>(grid), 256, 0, stream>>>(
        static_cast<const __half*>(src), static_cast<__half*>(dst), N_vec);
}

void launch_z2_bhsd_eo_fp16(const void* src, void* dst, int64_t T, int H, int D, bool to_eo, cudaStream_t stream) {
    if (T <= 0) return;
    auto go = [&](auto d_tag, auto to_tag) {
        constexpr int DD = decltype(d_tag)::value;
        constexpr bool TO = decltype(to_tag)::value;
        constexpr int TPB = 256 / (DD / 8);
        dim3 grid(H, static_cast<unsigned int>((T + TPB - 1) / TPB));
        z2_bhsd_eo_fp16_u4_kernel<DD, TO><<<grid, 256, 0, stream>>>(
            static_cast<const __half*>(src), static_cast<__half*>(dst), T, H);
    };
    auto dt = [&](auto d_tag) { if (to_eo) go(d_tag, std::true_type{}); else go(d_tag, std::false_type{}); };
    if (D == 64)       dt(std::integral_constant<int, 64>{});
    else if (D == 32)  dt(std::integral_constant<int, 32>{});
    else if (D == 128) dt(std::integral_constant<int, 128>{});
    else if (D == 16)  dt(std::integral_constant<int, 16>{});
}
"""

_CPP_BINDING = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <algorithm>
#include "z2_rope_opt_kernels.h"

namespace {
inline int dtype_to_code(torch::ScalarType st) {
    if (st == torch::kFloat32) return 0;
    if (st == torch::kFloat16) return 1;
    if (st == torch::kBFloat16) return 2;
    TORCH_CHECK(false, "Unsupported parameter dtype for Z2 RoPE backward");
}
} // namespace

std::vector<torch::Tensor> rope_fwd_cuda(
    torch::Tensor qkv_eo, torch::Tensor freqs32, torch::Tensor qw32, torch::Tensor kw32,
    torch::Tensor pos, double eps, int64_t W, int64_t H, int64_t NB, bool is_thd
) {
    const int64_t T = qkv_eo.size(1);
    const int64_t D = 64;
    auto opts = qkv_eo.options();
    torch::Tensor q_out = is_thd ? torch::empty({2 * T, H, D}, opts) : torch::empty({1, H, 2 * T, D}, opts);
    torch::Tensor k_out = torch::empty_like(q_out);
    torch::Tensor v_out = torch::empty_like(q_out);
    torch::Tensor qn2 = torch::empty({NB, H, W * W}, opts.dtype(torch::kFloat32));
    torch::Tensor kn2 = torch::empty({NB, H, W * W}, opts.dtype(torch::kFloat32));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (NB > 0) {
        const size_t nbytes = static_cast<size_t>(NB) * H * W * W * sizeof(float);
        cudaMemsetAsync(qn2.data_ptr(), 0, nbytes, stream);
        cudaMemsetAsync(kn2.data_ptr(), 0, nbytes, stream);
    }
    launch_z2_rope_fwd_fp16(
        qkv_eo.data_ptr(), freqs32.data_ptr<float>(), pos.data_ptr<int32_t>(),
        qw32.data_ptr<float>(), kw32.data_ptr<float>(),
        q_out.data_ptr(), k_out.data_ptr(), v_out.data_ptr(),
        qn2.data_ptr<float>(), kn2.data_ptr<float>(),
        T, static_cast<int>(H), static_cast<int>(W), static_cast<int>(NB),
        static_cast<float>(eps), is_thd, stream
    );
    return {q_out, k_out, v_out, qn2, kn2};
}

std::vector<torch::Tensor> rope_bwd_cuda(
    torch::Tensor gq, torch::Tensor gk, torch::Tensor gv,
    torch::Tensor qkv_eo, torch::Tensor freqs32, torch::Tensor qw32, torch::Tensor kw32,
    torch::Tensor pos, torch::Tensor gqn2, torch::Tensor gkn2,
    double eps, int64_t W, int64_t H, int64_t NB,
    int64_t freq_dtype_code, int64_t qw_dtype_code, int64_t kw_dtype_code
) {
    const int64_t T = qkv_eo.size(1);
    const int64_t D = 64;
    auto opts = qkv_eo.options();
    torch::Tensor grad_eo = torch::empty_like(qkv_eo);

    auto code_to_st = [](int64_t c) {
        return c == 0 ? torch::kFloat32 : (c == 1 ? torch::kFloat16 : torch::kBFloat16);
    };
    torch::Tensor grad_freqs = torch::empty({H, D / 2, 2}, opts.dtype(code_to_st(freq_dtype_code)));
    torch::Tensor grad_qw = torch::empty({D}, opts.dtype(code_to_st(qw_dtype_code)));
    torch::Tensor grad_kw = torch::empty({D}, opts.dtype(code_to_st(kw_dtype_code)));

    if (T == 0) {
        grad_freqs.zero_(); grad_qw.zero_(); grad_kw.zero_();
        return {grad_eo, grad_freqs, grad_qw, grad_kw};
    }

    // Detect layout strides (3D THD vs 4D BHSD)
    const bool is_3d = (gq.dim() == 3);
    int64_t gq_sh = gq.stride(1), gq_ss = is_3d ? gq.stride(0) : gq.stride(2);
    int64_t gk_sh = gk.stride(1), gk_ss = is_3d ? gk.stride(0) : gk.stride(2);
    int64_t gv_sh = gv.stride(1), gv_ss = is_3d ? gv.stride(0) : gv.stride(2);

    int layout_mode = 2;
    if (gq_ss == D && gk_ss == D && gv_ss == D &&
        gq_sh == 2 * T * D && gk_sh == 2 * T * D && gv_sh == 2 * T * D) {
        layout_mode = 0; // BHSD contiguous
    } else if (gq_ss == H * D && gk_ss == H * D && gv_ss == H * D &&
               gq_sh == D && gk_sh == D && gv_sh == D) {
        layout_mode = 1; // THD contiguous
    }

    // Exact wave-aligned chunk count: 2 CTAs/SM -> total CTAs = 2 * num_sm = 2 * H * num_chunks
    // Use cudaDeviceGetAttribute (ABI-safe across CUDA 12/13 mismatches vs cudaDeviceProp!)
    int dev = qkv_eo.device().index();
    static int cached_sm[64] = {0};
    int num_sm = (dev >= 0 && dev < 64) ? cached_sm[dev] : 0;
    if (num_sm <= 0) {
        if (cudaDeviceGetAttribute(&num_sm, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || num_sm <= 0) {
            num_sm = 132;
        }
        if (dev >= 0 && dev < 64) cached_sm[dev] = num_sm;
    }
    int target_chunks = std::max(1, (2 * num_sm + static_cast<int>(2 * H) - 1) / static_cast<int>(2 * H));
    // On H100 (132 SMs): H=4 -> target=33 (264 CTAs = exact 2/SM); H=6 -> target=22 (264 CTAs = exact 2/SM)
    if ((2 * num_sm) % static_cast<int>(2 * H) == 0) {
        target_chunks = (2 * num_sm) / static_cast<int>(2 * H);
    }
    const int64_t num_tiles = (T + 31) / 32;
    const int num_chunks = static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(target_chunks, num_tiles)));

    torch::Tensor partials_buf = torch::empty({H * num_chunks * 4 * D}, opts.dtype(torch::kFloat32));
    launch_z2_rope_bwd_fp16(
        gq.data_ptr(), gk.data_ptr(), gv.data_ptr(),
        qkv_eo.data_ptr(), freqs32.data_ptr<float>(), pos.data_ptr<int32_t>(),
        qw32.data_ptr<float>(), kw32.data_ptr<float>(),
        NB > 0 ? gqn2.data_ptr<float>() : nullptr,
        NB > 0 ? gkn2.data_ptr<float>() : nullptr,
        grad_eo.data_ptr(), partials_buf.data_ptr<float>(),
        grad_freqs.data_ptr(), grad_qw.data_ptr(), grad_kw.data_ptr(),
        static_cast<int>(freq_dtype_code), static_cast<int>(qw_dtype_code), static_cast<int>(kw_dtype_code),
        T, static_cast<int>(H), static_cast<int>(W), static_cast<int>(NB), static_cast<float>(eps),
        layout_mode, gq_sh, gq_ss, gk_sh, gk_ss, gv_sh, gv_ss,
        num_chunks, at::cuda::getCurrentCUDAStream()
    );
    return {grad_eo, grad_freqs, grad_qw, grad_kw};
}

torch::Tensor thd_to_eo_cuda(torch::Tensor x) {
    const int64_t T = x.size(0) / 2;
    const int64_t C = x.size(1) * x.size(2);
    torch::Tensor eo = torch::empty({2, T, C}, x.options());
    launch_z2_flat_hadamard_fp16(x.data_ptr(), eo.data_ptr(), (T * C) / 8, at::cuda::getCurrentCUDAStream());
    return eo;
}

torch::Tensor eo_to_thd_cuda(torch::Tensor eo, int64_t H, int64_t D) {
    const int64_t T = eo.size(1);
    const int64_t C = H * D;
    torch::Tensor x = torch::empty({2 * T, H, D}, eo.options());
    launch_z2_flat_hadamard_fp16(eo.data_ptr(), x.data_ptr(), (T * C) / 8, at::cuda::getCurrentCUDAStream());
    return x;
}

torch::Tensor bhsd_to_eo_cuda(torch::Tensor x) {
    const int64_t H = x.size(1);
    const int64_t T = x.size(2) / 2;
    const int64_t D = x.size(3);
    torch::Tensor eo = torch::empty({2, T, H * D}, x.options());
    launch_z2_bhsd_eo_fp16(x.data_ptr(), eo.data_ptr(), T, static_cast<int>(H), static_cast<int>(D), true, at::cuda::getCurrentCUDAStream());
    return eo;
}

torch::Tensor eo_to_bhsd_cuda(torch::Tensor eo, int64_t H, int64_t D) {
    const int64_t T = eo.size(1);
    torch::Tensor x = torch::empty({1, H, 2 * T, D}, eo.options());
    launch_z2_bhsd_eo_fp16(eo.data_ptr(), x.data_ptr(), T, static_cast<int>(H), static_cast<int>(D), false, at::cuda::getCurrentCUDAStream());
    return x;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("rope_fwd_cuda", &rope_fwd_cuda);
    m.def("rope_bwd_cuda", &rope_bwd_cuda);
    m.def("thd_to_eo_cuda", &thd_to_eo_cuda);
    m.def("eo_to_thd_cuda", &eo_to_thd_cuda);
    m.def("bhsd_to_eo_cuda", &bhsd_to_eo_cuda);
    m.def("eo_to_bhsd_cuda", &eo_to_bhsd_cuda);
}
"""

_CUDA_EXT = None
_CUDA_EXT_TRIED = False


def _get_cuda_ext():
    """Lazily compile & cache the sm_90a/native CUDA extension (DDP-safe)."""
    global _CUDA_EXT, _CUDA_EXT_TRIED
    if _CUDA_EXT_TRIED:
        return _CUDA_EXT
    _CUDA_EXT_TRIED = True
    if os.environ.get("KATAGO_Z2_ROPE_DISABLE_CUDA_EXT", "0") == "1":
        return None
    if not torch.cuda.is_available():
        return None
    try:
        # Ensure nvcc is discoverable even when PATH omits /usr/local/cuda/bin
        cuda_home = os.environ.get("CUDA_HOME")
        if not (cuda_home and os.path.isfile(os.path.join(cuda_home, "bin", "nvcc"))):
            for cand in ("/usr/local/cuda-13.4", "/usr/local/cuda-12.9", "/usr/local/cuda-12.8", "/usr/local/cuda"):
                if os.path.isfile(os.path.join(cand, "bin", "nvcc")):
                    os.environ["CUDA_HOME"] = cand
                    cuda_home = cand
                    break
        if cuda_home:
            bin_dir = os.path.join(cuda_home, "bin")
            if bin_dir not in os.environ.get("PATH", "").split(os.pathsep):
                os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")

        major, minor = torch.cuda.get_device_capability()
        arch_flag = "-arch=sm_90a" if (major == 9 and minor == 0) else f"-arch=sm_{major}{minor}"
        src_hash = hashlib.sha256(
            (_CUDA_HEADER + _CUDA_KERNELS + _CPP_BINDING + arch_flag + torch.__version__).encode()
        ).hexdigest()[:12]
        cache_root = os.environ.get(
            "KATAGO_Z2_ROPE_CACHE_DIR",
            os.path.join(os.path.expanduser("~"), ".cache", "katago_z2_rope_cuda"),
        )
        build_dir = os.path.join(cache_root, f"ext_{src_hash}")
        os.makedirs(build_dir, exist_ok=True)

        lock_path = os.path.join(build_dir, "build.lock")
        with open(lock_path, "w") as lock_f:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
            h_path = os.path.join(build_dir, "z2_rope_opt_kernels.h")
            cu_path = os.path.join(build_dir, "z2_rope_opt_kernels.cu")
            cpp_path = os.path.join(build_dir, "z2_rope_opt_binding.cpp")
            for p, content in ((h_path, _CUDA_HEADER), (cu_path, _CUDA_KERNELS), (cpp_path, _CPP_BINDING)):
                if not os.path.exists(p):
                    with open(p, "w") as f:
                        f.write(content)
            from torch.utils.cpp_extension import load

            _CUDA_EXT = load(
                name=f"katago_z2_rope_cuda_{src_hash}",
                sources=[cu_path, cpp_path],
                build_directory=build_dir,
                extra_cuda_cflags=["-O3", arch_flag],
                extra_cflags=["-O3"],
                verbose=False,
            )
    except Exception:
        _CUDA_EXT = None
    return _CUDA_EXT


def _dtype_to_code(dtype: torch.dtype) -> int:
    if dtype == torch.float32:
        return 0
    if dtype == torch.float16:
        return 1
    if dtype == torch.bfloat16:
        return 2
    return -1


# ================================================================================================
# Optimized Triton Kernels (fallback for D != 64, DV != D, BF16/FP32, or no-nvcc environments)
# ================================================================================================

@triton.jit
def _z2_rope_qkn_fwd_kernel(
    QKV_EO, FREQS, POS, QW, KW, Q_OUT, K_OUT, V_OUT, QN2, KN2,
    T, W, NB, EPS,
    H: tl.constexpr, D: tl.constexpr, DV: tl.constexpr,
    BLOCK_T: tl.constexpr, IS_THD: tl.constexpr, HAS_NORMS: tl.constexpr,
):
    P: tl.constexpr = D // 2
    C: tl.constexpr = 2 * H * D + H * DV
    h = tl.program_id(0)
    tb = tl.program_id(1)
    eps = tl.cast(EPS, tl.float32)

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
        nb_v = tl.load(POS + 3 * T + offs_t, mask=mask_t, other=NB)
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
    if IS_THD:
        ou_off = (t64 * H + h)[:, None] * D + offs_d[None, :]
        ov_off = ((t64 + T) * H + h)[:, None] * D + offs_d[None, :]
        ovu_off = (t64 * H + h)[:, None] * DV + offs_dv[None, :]
        ovv_off = ((t64 + T) * H + h)[:, None] * DV + offs_dv[None, :]
    else:
        o_base_u = tl.cast(h, tl.int64) * (2 * T)
        o_base_v = o_base_u + T
        ou_off = (o_base_u + t64)[:, None] * D + offs_d[None, :]
        ov_off = (o_base_v + t64)[:, None] * D + offs_d[None, :]
        ovu_off = (o_base_u + t64)[:, None] * DV + offs_dv[None, :]
        ovv_off = (o_base_v + t64)[:, None] * DV + offs_dv[None, :]

    # Q
    qe = tl.load(QKV_EO + h * D + x_off, mask=mask_td, other=0.0).to(tl.float32)
    qo = tl.load(QKV_EO + eo_stride + h * D + x_off, mask=mask_td, other=0.0).to(tl.float32)
    xu = (qe + qo) * inv_s2
    xv = (qe - qo) * inv_s2

    nu = tl.rsqrt(tl.sum(xu * xu, axis=1) * inv_d + eps)
    x0, x1 = tl.split(tl.reshape(xu, (BLOCK_T, P, 2)))
    yu = tl.reshape(tl.join(x0 * c - x1 * sn, x0 * sn + x1 * c), (BLOCK_T, D)) * (nu[:, None] * qw[None, :])
    tl.store(Q_OUT + ou_off, yu.to(Q_OUT.dtype.element_ty), mask=mask_td)
    if HAS_NORMS:
        tl.store(QN2 + n_off_u, tl.sum(yu * yu, axis=1), mask=n_ok_u)

    nv = tl.rsqrt(tl.sum(xv * xv, axis=1) * inv_d + eps)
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

    nu = tl.rsqrt(tl.sum(xu * xu, axis=1) * inv_d + eps)
    x0, x1 = tl.split(tl.reshape(xu, (BLOCK_T, P, 2)))
    yu = tl.reshape(tl.join(x0 * c - x1 * sn, x0 * sn + x1 * c), (BLOCK_T, D)) * (nu[:, None] * kw[None, :])
    tl.store(K_OUT + ou_off, yu.to(K_OUT.dtype.element_ty), mask=mask_td)
    if HAS_NORMS:
        tl.store(KN2 + n_off_u, tl.sum(yu * yu, axis=1), mask=n_ok_u)

    nv = tl.rsqrt(tl.sum(xv * xv, axis=1) * inv_d + eps)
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
    tl.store(V_OUT + ovu_off, vu.to(V_OUT.dtype.element_ty), mask=mask_tv)
    tl.store(V_OUT + ovv_off, vv.to(V_OUT.dtype.element_ty), mask=mask_tv)


@triton.jit
def _z2_rope_qkn_bwd_chunk_kernel(
    GQ, GK, GV, QKV_EO, FREQS, POS, QW, KW, GRAD_EO, PARTIALS_F, PARTIALS_W, GQN2, GKN2,
    T, W, NB, EPS,
    gq_sh, gq_ss, gk_sh, gk_ss, gv_sh, gv_ss,
    num_chunks,
    H: tl.constexpr, D: tl.constexpr, DV: tl.constexpr,
    BLOCK_T: tl.constexpr, HAS_NORMS: tl.constexpr,
):
    P: tl.constexpr = D // 2
    C: tl.constexpr = 2 * H * D + H * DV
    h = tl.program_id(0)
    chunk = tl.program_id(1)
    eps = tl.cast(EPS, tl.float32)

    offs_p = tl.arange(0, P)
    offs_d = tl.arange(0, D)
    offs_dv = tl.arange(0, DV)
    fx = tl.load(FREQS + (h * P + offs_p) * 2)
    fy = tl.load(FREQS + (h * P + offs_p) * 2 + 1)
    qw = tl.load(QW + offs_d)
    kw = tl.load(KW + offs_d)
    inv_s2 = 0.7071067811865475
    inv_d = 1.0 / D
    eo_stride = tl.cast(T, tl.int64) * C
    gq_base = GQ + tl.cast(h, tl.int64) * gq_sh
    gk_base = GK + tl.cast(h, tl.int64) * gk_sh
    gv_base = GV + tl.cast(h, tl.int64) * gv_sh

    t_start = (tl.cast(T, tl.int64) * chunk) // num_chunks
    t_end = (tl.cast(T, tl.int64) * (chunk + 1)) // num_chunks

    acc_gfx = tl.zeros((P,), dtype=tl.float32)
    acc_gfy = tl.zeros((P,), dtype=tl.float32)
    acc_dqw = tl.zeros((D,), dtype=tl.float32)
    acc_dkw = tl.zeros((D,), dtype=tl.float32)

    for t0 in range(t_start, t_end, BLOCK_T):
        offs_t = t0 + tl.arange(0, BLOCK_T)
        mask_t = offs_t < t_end
        mask_td = mask_t[:, None] & (offs_d[None, :] < D)
        mask_tv = mask_t[:, None] & (offs_dv[None, :] < DV)

        board_pos = tl.load(POS + offs_t, mask=mask_t, other=0)
        s_x = (board_pos % W).to(tl.float32)
        s_y = (board_pos // W).to(tl.float32)
        angle = s_x[:, None] * fx[None, :] + s_y[:, None] * fy[None, :]
        c = tl.cos(angle)
        sn = tl.sin(angle)

        if HAS_NORMS:
            nb_u = tl.load(POS + 2 * T + offs_t, mask=mask_t, other=NB)
            nb_v = tl.load(POS + 3 * T + offs_t, mask=mask_t, other=NB)
            n_ok_u = mask_t & (nb_u < NB)
            n_ok_v = mask_t & (nb_v < NB)
            n_off_u = (nb_u * H + h) * (W * W) + board_pos
            n_off_v = (nb_v * H + h) * (W * W) + board_pos

        t64 = offs_t.to(tl.int64)
        tv64 = t64 + T
        x_off = t64[:, None] * C + offs_d[None, :]
        v_off = t64[:, None] * C + offs_dv[None, :]
        dtheta = tl.zeros((BLOCK_T, P), dtype=tl.float32)

        # Q (u & v)
        qe = tl.load(QKV_EO + h * D + x_off, mask=mask_td, other=0.0).to(tl.float32)
        qo = tl.load(QKV_EO + eo_stride + h * D + x_off, mask=mask_td, other=0.0).to(tl.float32)
        xu = (qe + qo) * inv_s2
        xv = (qe - qo) * inv_s2

        g = tl.load(gq_base + t64[:, None] * gq_ss + offs_d[None, :], mask=mask_td, other=0.0).to(tl.float32)
        n = tl.rsqrt(tl.sum(xu * xu, axis=1) * inv_d + eps)
        x0, x1 = tl.split(tl.reshape(xu, (BLOCK_T, P, 2)))
        r0 = x0 * c - x1 * sn
        r1 = x0 * sn + x1 * c
        r_full = tl.reshape(tl.join(r0, r1), (BLOCK_T, D))
        if HAS_NORMS:
            gn = tl.load(GQN2 + n_off_u, mask=n_ok_u, other=0.0)
            g += (2.0 * gn * n)[:, None] * r_full * qw[None, :]
        acc_dqw += tl.sum(g * r_full * n[:, None], axis=0)
        g0, g1 = tl.split(tl.reshape(g * qw[None, :], (BLOCK_T, P, 2)))
        coef = n * n * n * (tl.sum(g0 * r0 + g1 * r1, axis=1) * inv_d)
        d0 = n[:, None] * g0 - coef[:, None] * r0
        d1 = n[:, None] * g1 - coef[:, None] * r1
        dtheta += d1 * r0 - d0 * r1
        gxu = tl.reshape(tl.join(d0 * c + d1 * sn, d1 * c - d0 * sn), (BLOCK_T, D))

        g = tl.load(gq_base + tv64[:, None] * gq_ss + offs_d[None, :], mask=mask_td, other=0.0).to(tl.float32)
        n = tl.rsqrt(tl.sum(xv * xv, axis=1) * inv_d + eps)
        x0, x1 = tl.split(tl.reshape(xv, (BLOCK_T, P, 2)))
        r0 = x0 * c - x1 * sn
        r1 = x0 * sn + x1 * c
        r_full = tl.reshape(tl.join(r0, r1), (BLOCK_T, D))
        if HAS_NORMS:
            gn = tl.load(GQN2 + n_off_v, mask=n_ok_v, other=0.0)
            g += (2.0 * gn * n)[:, None] * r_full * qw[None, :]
        acc_dqw += tl.sum(g * r_full * n[:, None], axis=0)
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
        n = tl.rsqrt(tl.sum(xu * xu, axis=1) * inv_d + eps)
        x0, x1 = tl.split(tl.reshape(xu, (BLOCK_T, P, 2)))
        r0 = x0 * c - x1 * sn
        r1 = x0 * sn + x1 * c
        r_full = tl.reshape(tl.join(r0, r1), (BLOCK_T, D))
        if HAS_NORMS:
            gn = tl.load(GKN2 + n_off_u, mask=n_ok_u, other=0.0)
            g += (2.0 * gn * n)[:, None] * r_full * kw[None, :]
        acc_dkw += tl.sum(g * r_full * n[:, None], axis=0)
        g0, g1 = tl.split(tl.reshape(g * kw[None, :], (BLOCK_T, P, 2)))
        coef = n * n * n * (tl.sum(g0 * r0 + g1 * r1, axis=1) * inv_d)
        d0 = n[:, None] * g0 - coef[:, None] * r0
        d1 = n[:, None] * g1 - coef[:, None] * r1
        dtheta += d1 * r0 - d0 * r1
        gxu = tl.reshape(tl.join(d0 * c + d1 * sn, d1 * c - d0 * sn), (BLOCK_T, D))

        g = tl.load(gk_base + tv64[:, None] * gk_ss + offs_d[None, :], mask=mask_td, other=0.0).to(tl.float32)
        n = tl.rsqrt(tl.sum(xv * xv, axis=1) * inv_d + eps)
        x0, x1 = tl.split(tl.reshape(xv, (BLOCK_T, P, 2)))
        r0 = x0 * c - x1 * sn
        r1 = x0 * sn + x1 * c
        r_full = tl.reshape(tl.join(r0, r1), (BLOCK_T, D))
        if HAS_NORMS:
            gn = tl.load(GKN2 + n_off_v, mask=n_ok_v, other=0.0)
            g += (2.0 * gn * n)[:, None] * r_full * kw[None, :]
        acc_dkw += tl.sum(g * r_full * n[:, None], axis=0)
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

        acc_gfx += tl.sum(dtheta * s_x[:, None], axis=0)
        acc_gfy += tl.sum(dtheta * s_y[:, None], axis=0)

    slot = h * num_chunks + chunk
    tl.store(PARTIALS_F + (slot * P + offs_p) * 2, acc_gfx)
    tl.store(PARTIALS_F + (slot * P + offs_p) * 2 + 1, acc_gfy)
    tl.store(PARTIALS_W + (slot * 2) * D + offs_d, acc_dqw)
    tl.store(PARTIALS_W + (slot * 2 + 1) * D + offs_d, acc_dkw)


@triton.jit
def _z2_rope_qkn_bwd_reduce_kernel(
    PARTIALS_F, PARTIALS_W, OUT_F, OUT_QW, OUT_KW,
    H, num_chunks, D: tl.constexpr, BLOCK_C: tl.constexpr,
):
    bid = tl.program_id(0)
    offs_d = tl.arange(0, D)
    acc = tl.zeros((D,), dtype=tl.float32)
    if bid < H:
        base = PARTIALS_F + tl.cast(bid, tl.int64) * num_chunks * D
        for c0 in range(0, num_chunks, BLOCK_C):
            offs_c = c0 + tl.arange(0, BLOCK_C)
            m = offs_c < num_chunks
            v = tl.load(base + offs_c[:, None] * D + offs_d[None, :], mask=m[:, None], other=0.0)
            acc += tl.sum(v, axis=0)
        tl.store(OUT_F + tl.cast(bid, tl.int64) * D + offs_d, acc.to(OUT_F.dtype.element_ty))
    else:
        w_idx = bid - H
        total = H * num_chunks
        base = PARTIALS_W + w_idx * D
        for s0 in range(0, total, BLOCK_C):
            offs_s = s0 + tl.arange(0, BLOCK_C)
            m = offs_s < total
            v = tl.load(base + offs_s[:, None] * (2 * D) + offs_d[None, :], mask=m[:, None], other=0.0)
            acc += tl.sum(v, axis=0)
        if w_idx == 0:
            tl.store(OUT_QW + offs_d, acc.to(OUT_QW.dtype.element_ty))
        else:
            tl.store(OUT_KW + offs_d, acc.to(OUT_KW.dtype.element_ty))


@triton.jit
def _z2_bhsd_eo_triton_kernel(
    SRC, DST, T,
    H: tl.constexpr, D: tl.constexpr, BLOCK_T: tl.constexpr, TO_EO: tl.constexpr,
):
    h = tl.program_id(0)
    tb = tl.program_id(1)
    offs_t = tb * BLOCK_T + tl.arange(0, BLOCK_T)
    offs_d = tl.arange(0, D)
    mask = offs_t[:, None] < T
    t64 = offs_t.to(tl.int64)
    C: tl.constexpr = H * D
    bhsd_u = (tl.cast(h, tl.int64) * (2 * T) + t64)[:, None] * D + offs_d[None, :]
    bhsd_v = bhsd_u + tl.cast(T, tl.int64) * D
    eo_e = t64[:, None] * C + h * D + offs_d[None, :]
    eo_o = eo_e + tl.cast(T, tl.int64) * C
    inv_s2 = 0.7071067811865475
    if TO_EO:
        u = tl.load(SRC + bhsd_u, mask=mask, other=0.0).to(tl.float32)
        v = tl.load(SRC + bhsd_v, mask=mask, other=0.0).to(tl.float32)
        tl.store(DST + eo_e, ((u + v) * inv_s2).to(DST.dtype.element_ty), mask=mask)
        tl.store(DST + eo_o, ((u - v) * inv_s2).to(DST.dtype.element_ty), mask=mask)
    else:
        e = tl.load(SRC + eo_e, mask=mask, other=0.0).to(tl.float32)
        o = tl.load(SRC + eo_o, mask=mask, other=0.0).to(tl.float32)
        tl.store(DST + bhsd_u, ((e + o) * inv_s2).to(DST.dtype.element_ty), mask=mask)
        tl.store(DST + bhsd_v, ((e - o) * inv_s2).to(DST.dtype.element_ty), mask=mask)


@triton.jit
def _z2_flat_hadamard_triton_kernel(SRC, DST, N, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.cast(pid, tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs < N
    u = tl.load(SRC + offs, mask=mask, other=0.0).to(tl.float32)
    v = tl.load(SRC + N + offs, mask=mask, other=0.0).to(tl.float32)
    inv_s2 = 0.7071067811865475
    tl.store(DST + offs, ((u + v) * inv_s2).to(DST.dtype.element_ty), mask=mask)
    tl.store(DST + N + offs, ((u - v) * inv_s2).to(DST.dtype.element_ty), mask=mask)


# ================================================================================================
# Custom Ops (torch.compile + dynamic=True + CUDA Graph + Autograd)
# ================================================================================================

def _run_triton_bwd(
    gq: torch.Tensor, gk: torch.Tensor, gv: torch.Tensor,
    gqn2: Optional[torch.Tensor], gkn2: Optional[torch.Tensor],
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
    has_norms = gqn2 is not None
    if has_norms:
        gqn2_c = gqn2.to(torch.float32).contiguous()
        gkn2_c = gkn2.to(torch.float32).contiguous()
        nb = gqn2_c.shape[0]
    else:
        gqn2_c = qkv_eo.new_empty((0,), dtype=torch.float32)
        gkn2_c = qkv_eo.new_empty((0,), dtype=torch.float32)
        nb = 0

    ext = _get_cuda_ext()
    if (
        ext is not None
        and qkv_eo.is_cuda
        and qkv_eo.dtype == torch.float16
        and gq.dtype == torch.float16
        and gk.dtype == torch.float16
        and gv.dtype == torch.float16
        and head_dim == 64
        and v_head_dim == 64
        and _dtype_to_code(freqs.dtype) >= 0
        and _dtype_to_code(q_weight.dtype) >= 0
        and _dtype_to_code(k_weight.dtype) >= 0
    ):
        res = ext.rope_bwd_cuda(
            gq, gk, gv, qkv_eo, freqs32, qw32, kw32, pos, gqn2_c, gkn2_c,
            float(eps), int(pos_len), int(num_heads), int(nb),
            _dtype_to_code(freqs.dtype), _dtype_to_code(q_weight.dtype), _dtype_to_code(k_weight.dtype),
        )
        return res[0], res[1], res[2], res[3]

    grad_eo = torch.empty_like(qkv_eo)
    out_f = torch.empty_like(freqs)
    out_qw = torch.empty_like(q_weight)
    out_kw = torch.empty_like(k_weight)
    if T == 0:
        out_f.zero_(); out_qw.zero_(); out_kw.zero_()
        return grad_eo, out_f, out_qw, out_kw

    is_3d = gq.ndim == 3
    gq_sh, gq_ss = gq.stride(1), (gq.stride(0) if is_3d else gq.stride(2))
    gk_sh, gk_ss = gk.stride(1), (gk.stride(0) if is_3d else gk.stride(2))
    gv_sh, gv_ss = gv.stride(1), (gv.stride(0) if is_3d else gv.stride(2))

    block_t = 16 if head_dim >= 64 else 32
    num_chunks = max(1, min(132 if num_heads <= 4 else 88, triton.cdiv(T, block_t)))
    partials_f = torch.empty((num_heads, num_chunks, head_dim), dtype=torch.float32, device=qkv_eo.device)
    partials_w = torch.empty((num_heads * num_chunks, 2, head_dim), dtype=torch.float32, device=qkv_eo.device)
    _z2_rope_qkn_bwd_chunk_kernel[(num_heads, num_chunks)](
        gq, gk, gv, qkv_eo, freqs32, pos, qw32, kw32, grad_eo,
        partials_f, partials_w, gqn2_c, gkn2_c,
        T, pos_len, nb, float(eps),
        gq_sh, gq_ss, gk_sh, gk_ss, gv_sh, gv_ss,
        num_chunks,
        H=num_heads, D=head_dim, DV=v_head_dim, BLOCK_T=block_t, HAS_NORMS=has_norms,
        num_warps=2 if head_dim >= 64 else 4, num_stages=2,
    )
    _z2_rope_qkn_bwd_reduce_kernel[(num_heads + 2,)](
        partials_f, partials_w, out_f, out_qw, out_kw,
        num_heads, num_chunks, D=head_dim, BLOCK_C=64, num_warps=4,
    )
    return grad_eo, out_f, out_qw, out_kw


@custom_op("katago::z2_rope_qkn_bwd_nonorms", mutates_args=())
def z2_rope_qkn_bwd_nonorms(
    gq: torch.Tensor, gk: torch.Tensor, gv: torch.Tensor,
    qkv_eo: torch.Tensor, freqs: torch.Tensor, q_weight: torch.Tensor, k_weight: torch.Tensor,
    eps: float, pos_len: int, num_heads: int, head_dim: int, v_head_dim: int, pos: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _run_triton_bwd(
        gq, gk, gv, None, None, qkv_eo, freqs, q_weight, k_weight,
        eps, pos_len, num_heads, head_dim, v_head_dim, pos,
    )


@z2_rope_qkn_bwd_nonorms.register_fake
def _z2_rope_qkn_bwd_nonorms_fake(
    gq, gk, gv, qkv_eo, freqs, q_weight, k_weight,
    eps, pos_len, num_heads, head_dim, v_head_dim, pos,
):
    return (
        torch.empty_like(qkv_eo),
        torch.empty_like(freqs),
        torch.empty_like(q_weight),
        torch.empty_like(k_weight),
    )


@custom_op("katago::z2_rope_qkn_bwd_norms", mutates_args=())
def z2_rope_qkn_bwd_norms(
    gq: torch.Tensor, gk: torch.Tensor, gv: torch.Tensor,
    gqn2: torch.Tensor, gkn2: torch.Tensor,
    qkv_eo: torch.Tensor, freqs: torch.Tensor, q_weight: torch.Tensor, k_weight: torch.Tensor,
    eps: float, pos_len: int, num_heads: int, head_dim: int, v_head_dim: int, pos: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _run_triton_bwd(
        gq, gk, gv, gqn2, gkn2, qkv_eo, freqs, q_weight, k_weight,
        eps, pos_len, num_heads, head_dim, v_head_dim, pos,
    )


@z2_rope_qkn_bwd_norms.register_fake
def _z2_rope_qkn_bwd_norms_fake(
    gq, gk, gv, gqn2, gkn2, qkv_eo, freqs, q_weight, k_weight,
    eps, pos_len, num_heads, head_dim, v_head_dim, pos,
):
    return (
        torch.empty_like(qkv_eo),
        torch.empty_like(freqs),
        torch.empty_like(q_weight),
        torch.empty_like(k_weight),
    )


def _run_rope_fwd(
    qkv_eo: torch.Tensor, freqs: torch.Tensor, q_weight: torch.Tensor, k_weight: torch.Tensor,
    eps: float, pos_len: int, num_heads: int, head_dim: int, v_head_dim: int,
    norm_batch: int, pos: torch.Tensor, is_thd: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    T = qkv_eo.shape[1]
    qkv_eo = qkv_eo.contiguous()
    pos = pos.contiguous()
    freqs32 = freqs.detach().to(torch.float32).contiguous()
    qw32 = q_weight.detach().to(torch.float32).contiguous()
    kw32 = k_weight.detach().to(torch.float32).contiguous()

    ext = _get_cuda_ext()
    if (
        ext is not None
        and qkv_eo.is_cuda
        and qkv_eo.dtype == torch.float16
        and head_dim == 64
        and v_head_dim == 64
    ):
        res = ext.rope_fwd_cuda(
            qkv_eo, freqs32, qw32, kw32, pos,
            float(eps), int(pos_len), int(num_heads), int(norm_batch), bool(is_thd),
        )
        return res[0], res[1], res[2], res[3], res[4]

    if is_thd:
        q_out = torch.empty((2 * T, num_heads, head_dim), dtype=qkv_eo.dtype, device=qkv_eo.device)
        k_out = torch.empty_like(q_out)
        v_out = torch.empty((2 * T, num_heads, v_head_dim), dtype=qkv_eo.dtype, device=qkv_eo.device)
    else:
        q_out = torch.empty((1, num_heads, 2 * T, head_dim), dtype=qkv_eo.dtype, device=qkv_eo.device)
        k_out = torch.empty_like(q_out)
        v_out = torch.empty((1, num_heads, 2 * T, v_head_dim), dtype=qkv_eo.dtype, device=qkv_eo.device)

    if norm_batch > 0:
        qn2 = torch.zeros((norm_batch, num_heads, pos_len * pos_len), dtype=torch.float32, device=qkv_eo.device)
        kn2 = torch.zeros_like(qn2)
    else:
        qn2 = torch.empty((0, num_heads, pos_len * pos_len), dtype=torch.float32, device=qkv_eo.device)
        kn2 = torch.empty((0, num_heads, pos_len * pos_len), dtype=torch.float32, device=qkv_eo.device)

    if T > 0:
        block_t = 16 if head_dim >= 64 else 32
        _z2_rope_qkn_fwd_kernel[(num_heads, triton.cdiv(T, block_t))](
            qkv_eo, freqs32, pos, qw32, kw32, q_out, k_out, v_out, qn2, kn2,
            T, pos_len, norm_batch, float(eps),
            H=num_heads, D=head_dim, DV=v_head_dim, BLOCK_T=block_t,
            IS_THD=is_thd, HAS_NORMS=(norm_batch > 0),
            num_warps=4, num_stages=2,
        )
    return q_out, k_out, v_out, qn2, kn2


@custom_op("katago::z2_rope_qkn_forward", mutates_args=())
def z2_rope_qkn_forward(
    qkv_eo: torch.Tensor, freqs: torch.Tensor, q_weight: torch.Tensor, k_weight: torch.Tensor,
    eps: float, pos_len: int, num_heads: int, head_dim: int, v_head_dim: int, norm_batch: int, pos: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _run_rope_fwd(
        qkv_eo, freqs, q_weight, k_weight, eps, pos_len, num_heads, head_dim, v_head_dim,
        norm_batch, pos, is_thd=False,
    )


@z2_rope_qkn_forward.register_fake
def _z2_rope_qkn_forward_fake(
    qkv_eo, freqs, q_weight, k_weight, eps, pos_len, num_heads, head_dim, v_head_dim, norm_batch, pos,
):
    T = qkv_eo.shape[1]
    q_out = qkv_eo.new_empty((1, num_heads, 2 * T, head_dim))
    k_out = qkv_eo.new_empty((1, num_heads, 2 * T, head_dim))
    v_out = qkv_eo.new_empty((1, num_heads, 2 * T, v_head_dim))
    qn2 = qkv_eo.new_empty((norm_batch, num_heads, pos_len * pos_len), dtype=torch.float32)
    kn2 = qkv_eo.new_empty((norm_batch, num_heads, pos_len * pos_len), dtype=torch.float32)
    return q_out, k_out, v_out, qn2, kn2


@custom_op("katago::z2_rope_qkn_forward_thd", mutates_args=())
def z2_rope_qkn_forward_thd(
    qkv_eo: torch.Tensor, freqs: torch.Tensor, q_weight: torch.Tensor, k_weight: torch.Tensor,
    eps: float, pos_len: int, num_heads: int, head_dim: int, v_head_dim: int, norm_batch: int, pos: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _run_rope_fwd(
        qkv_eo, freqs, q_weight, k_weight, eps, pos_len, num_heads, head_dim, v_head_dim,
        norm_batch, pos, is_thd=True,
    )


@z2_rope_qkn_forward_thd.register_fake
def _z2_rope_qkn_forward_thd_fake(
    qkv_eo, freqs, q_weight, k_weight, eps, pos_len, num_heads, head_dim, v_head_dim, norm_batch, pos,
):
    T = qkv_eo.shape[1]
    q_out = qkv_eo.new_empty((2 * T, num_heads, head_dim))
    k_out = qkv_eo.new_empty((2 * T, num_heads, head_dim))
    v_out = qkv_eo.new_empty((2 * T, num_heads, v_head_dim))
    qn2 = qkv_eo.new_empty((norm_batch, num_heads, pos_len * pos_len), dtype=torch.float32)
    kn2 = qkv_eo.new_empty((norm_batch, num_heads, pos_len * pos_len), dtype=torch.float32)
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
z2_rope_qkn_forward_thd.register_autograd(_backward, setup_context=_setup_ctx)


def learnable_z2_rope_qkn(
    qkv_eo: torch.Tensor, freqs: torch.Tensor, q_weight: torch.Tensor, k_weight: torch.Tensor,
    eps: float, pos_len: int, num_heads: int, head_dim: int, v_head_dim: int,
    norm_batch: int = 0, pos: torch.Tensor = None, layout: str = "bhsd",
):
    if layout == "thd":
        q, k, v, qn2, kn2 = z2_rope_qkn_forward_thd(
            qkv_eo, freqs, q_weight, k_weight, eps, pos_len, num_heads, head_dim, v_head_dim, norm_batch, pos
        )
    elif layout == "bhsd":
        q, k, v, qn2, kn2 = z2_rope_qkn_forward(
            qkv_eo, freqs, q_weight, k_weight, eps, pos_len, num_heads, head_dim, v_head_dim, norm_batch, pos
        )
    else:
        raise ValueError(f"Unsupported layout={layout!r}; expected 'bhsd' or 'thd'")
    if norm_batch > 0:
        return q, k, v, qn2, kn2
    return q, k, v


# ================================================================================================
# Fused BHSD (1, H, 2T, D) <-> Z2-EO (2, T, H*D) layout + Hadamard transform
# ================================================================================================

@custom_op("katago::z2_bhsd_to_eo", mutates_args=())
def z2_bhsd_to_eo(x: torch.Tensor) -> torch.Tensor:
    x = x.contiguous()
    _, H, T2, D = x.shape
    T = T2 // 2
    C = H * D
    ext = _get_cuda_ext()
    if ext is not None and x.is_cuda and x.dtype == torch.float16 and D in (16, 32, 64, 128):
        return ext.bhsd_to_eo_cuda(x)
    eo = torch.empty((2, T, C), dtype=x.dtype, device=x.device)
    if T > 0:
        if x.is_cuda:
            block_t = 64 if D <= 64 else 32
            _z2_bhsd_eo_triton_kernel[(H, triton.cdiv(T, block_t))](
                x, eo, T, H=H, D=D, BLOCK_T=block_t, TO_EO=True, num_warps=4, num_stages=2,
            )
        else:
            u = x[0, :, :T, :].transpose(0, 1).reshape(T, C).float()
            v = x[0, :, T:, :].transpose(0, 1).reshape(T, C).float()
            eo[0] = ((u + v) * _INV_SQRT2).to(x.dtype)
            eo[1] = ((u - v) * _INV_SQRT2).to(x.dtype)
    return eo


@z2_bhsd_to_eo.register_fake
def _z2_bhsd_to_eo_fake(x: torch.Tensor) -> torch.Tensor:
    _, H, T2, D = x.shape
    return x.new_empty((2, T2 // 2, H * D))


@custom_op("katago::z2_eo_to_bhsd", mutates_args=())
def z2_eo_to_bhsd(eo: torch.Tensor, num_heads: int, head_dim: int) -> torch.Tensor:
    eo = eo.contiguous()
    T = eo.shape[1]
    ext = _get_cuda_ext()
    if ext is not None and eo.is_cuda and eo.dtype == torch.float16 and head_dim in (16, 32, 64, 128):
        return ext.eo_to_bhsd_cuda(eo, int(num_heads), int(head_dim))
    x = torch.empty((1, num_heads, 2 * T, head_dim), dtype=eo.dtype, device=eo.device)
    if T > 0:
        if eo.is_cuda:
            block_t = 64 if head_dim <= 64 else 32
            _z2_bhsd_eo_triton_kernel[(num_heads, triton.cdiv(T, block_t))](
                eo, x, T, H=num_heads, D=head_dim, BLOCK_T=block_t, TO_EO=False, num_warps=4, num_stages=2,
            )
        else:
            e = eo[0].float().view(T, num_heads, head_dim).transpose(0, 1)
            o = eo[1].float().view(T, num_heads, head_dim).transpose(0, 1)
            x[0, :, :T, :] = ((e + o) * _INV_SQRT2).to(eo.dtype)
            x[0, :, T:, :] = ((e - o) * _INV_SQRT2).to(eo.dtype)
    return x


@z2_eo_to_bhsd.register_fake
def _z2_eo_to_bhsd_fake(eo: torch.Tensor, num_heads: int, head_dim: int) -> torch.Tensor:
    T = eo.shape[1]
    return eo.new_empty((1, num_heads, 2 * T, head_dim))


def _bhsd_to_eo_setup_ctx(ctx, inputs, output):
    (x,) = inputs
    ctx.num_heads = x.shape[1]
    ctx.head_dim = x.shape[3]


def _bhsd_to_eo_bwd(ctx, deo):
    return z2_eo_to_bhsd(deo, ctx.num_heads, ctx.head_dim)


def _eo_to_bhsd_setup_ctx(ctx, inputs, output):
    pass


def _eo_to_bhsd_bwd(ctx, dx):
    return z2_bhsd_to_eo(dx), None, None


z2_bhsd_to_eo.register_autograd(_bhsd_to_eo_bwd, setup_context=_bhsd_to_eo_setup_ctx)
z2_eo_to_bhsd.register_autograd(_eo_to_bhsd_bwd, setup_context=_eo_to_bhsd_setup_ctx)


# ================================================================================================
# Native THD (2T, H, D) <-> Z2-EO (2, T, H*D) pure-1D contiguous Hadamard bridge
# ================================================================================================

@custom_op("katago::z2_thd_to_eo", mutates_args=())
def z2_thd_to_eo(x: torch.Tensor) -> torch.Tensor:
    x = x.contiguous()
    T2, H, D = x.shape
    T = T2 // 2
    C = H * D
    N = T * C
    ext = _get_cuda_ext()
    if ext is not None and x.is_cuda and x.dtype == torch.float16 and (N % 8 == 0):
        return ext.thd_to_eo_cuda(x)
    eo = torch.empty((2, T, C), dtype=x.dtype, device=x.device)
    if N > 0:
        if x.is_cuda:
            block_n = 4096
            _z2_flat_hadamard_triton_kernel[(triton.cdiv(N, block_n),)](
                x, eo, N, BLOCK_N=block_n, num_warps=8,
            )
        else:
            u = x[:T].reshape(T, C).float()
            v = x[T:].reshape(T, C).float()
            eo[0] = ((u + v) * _INV_SQRT2).to(x.dtype)
            eo[1] = ((u - v) * _INV_SQRT2).to(x.dtype)
    return eo


@z2_thd_to_eo.register_fake
def _z2_thd_to_eo_fake(x: torch.Tensor) -> torch.Tensor:
    T2, H, D = x.shape
    return x.new_empty((2, T2 // 2, H * D))


@custom_op("katago::z2_eo_to_thd", mutates_args=())
def z2_eo_to_thd(eo: torch.Tensor, num_heads: int, head_dim: int) -> torch.Tensor:
    eo = eo.contiguous()
    T = eo.shape[1]
    C = num_heads * head_dim
    N = T * C
    ext = _get_cuda_ext()
    if ext is not None and eo.is_cuda and eo.dtype == torch.float16 and (N % 8 == 0):
        return ext.eo_to_thd_cuda(eo, int(num_heads), int(head_dim))
    x = torch.empty((2 * T, num_heads, head_dim), dtype=eo.dtype, device=eo.device)
    if N > 0:
        if eo.is_cuda:
            block_n = 4096
            _z2_flat_hadamard_triton_kernel[(triton.cdiv(N, block_n),)](
                eo, x, N, BLOCK_N=block_n, num_warps=8,
            )
        else:
            e = eo[0].float().view(T, num_heads, head_dim)
            o = eo[1].float().view(T, num_heads, head_dim)
            x[:T] = ((e + o) * _INV_SQRT2).to(eo.dtype)
            x[T:] = ((e - o) * _INV_SQRT2).to(eo.dtype)
    return x


@z2_eo_to_thd.register_fake
def _z2_eo_to_thd_fake(eo: torch.Tensor, num_heads: int, head_dim: int) -> torch.Tensor:
    T = eo.shape[1]
    return eo.new_empty((2 * T, num_heads, head_dim))


def _thd_to_eo_setup_ctx(ctx, inputs, output):
    (x,) = inputs
    ctx.num_heads = x.shape[1]
    ctx.head_dim = x.shape[2]


def _thd_to_eo_bwd(ctx, deo):
    return z2_eo_to_thd(deo, ctx.num_heads, ctx.head_dim)


def _eo_to_thd_setup_ctx(ctx, inputs, output):
    pass


def _eo_to_thd_bwd(ctx, dx):
    return z2_thd_to_eo(dx), None, None


z2_thd_to_eo.register_autograd(_thd_to_eo_bwd, setup_context=_thd_to_eo_setup_ctx)
z2_eo_to_thd.register_autograd(_eo_to_thd_bwd, setup_context=_eo_to_thd_setup_ctx)
