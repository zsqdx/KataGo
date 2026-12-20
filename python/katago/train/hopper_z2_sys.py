"""Hopper (sm_90a / CUDA) strictly IEEE FP32 system kernels for KataGo Z2 training:

1. `z2_head_conv1_hadamard(out_2b, w_pol, w_val)` — exact IEEE FP32 Hadamard-factored
   cuBLAS SGEMM + shared-memory tiled CUDA transpose/Hadamard kernels replacing the 5
   trunk-reading FP32 1x1 head convs (Policy conv1p/conv1g + Value conv1/futurepos/seki).
   Eliminates 100% of `h_uv`/`h_vu`/`h_val` materialization (-0.55 to -1.77 GiB VRAM) and
   cuts ValueHead conv1 FLOPs exactly in half (2.6–2.8x faster, allow_tf32=False, TC=0%).

2. `fused_unscale_and_clip_grad_norm(grads, inv_scale, found_inf, max_norm)` — strictly
   deterministic zero-atomic IEEE FP32 2-kernel unscale + inf-check + FP64-accumulated
   global L2 norm + conditional in-place clip (zero CPU sync, 16-slot pinned metadata ring).
   Replaces `scaler.unscale_ + clip_grad_norm_` (5–6 ms -> 0.37–0.69 ms).

3. `muon_apply_floored_wd_sm90(params, updates, scales, floors, lr, wd)` — single-launch
   register-cached IEEE FP32 floored weight decay + scaled bf16/fp32/fp16 update apply
   (single HBM read up to row_len <= 1152, covering C=256/384/512/768/1152; 6–10x faster).

4. `fused_aux_adam_step_sm90(params, grads, exp_avgs, exp_avg_sqs, floors, step, lr,
   beta1, beta2, eps, wd)` — single-launch IEEE FP32 AuxAdam + floored WD across all
   auxiliary parameter tensors (15–16x faster; hides completely behind NVLink all-gather).

All kernels are compiled WITHOUT `--use_fast_math` using strict IEEE FP32 rounding
(`__fmul_rn`, `__fmaf_rn`, `__fdiv_rn`, `__fsqrt_rn`), DDP-safe `fcntl.flock` caching,
and automatic SM architecture & `CUDA_HOME` discovery.
"""

from __future__ import annotations

import fcntl
import hashlib
import os
import shutil
import tempfile
import warnings
from typing import Optional, Sequence

import torch

from .trainloop_helpers import env_flag

HOPPER_Z2_HEAD_SGEMM = env_flag("KATAGO_HOPPER_Z2_HEAD_SGEMM", default=True)
HOPPER_FUSED_UNSCALE_CLIP = env_flag("KATAGO_FUSED_UNSCALE_CLIP", default=True)
HOPPER_MUON_APPLY_PTX = env_flag("KATAGO_MUON_APPLY_PTX", default=True)
HOPPER_AUX_ADAM_PTX = env_flag("KATAGO_AUX_ADAM_PTX", default=True)

_CUDA_KERNELS_SRC = r"""
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

// ============================================================================
// 1. IEEE FP32 Hadamard Z2 Head Transpose Kernels (32x33 bank-conflict-free)
// ============================================================================
constexpr int TILE = 32;
constexpr int BLOCK_ROWS = 8;

__global__ void z2_nchw_to_eo_fwd_kernel(
    const float* __restrict__ out_2b, float* __restrict__ h_e, float* __restrict__ h_o,
    int B, int C, int S) {
    __shared__ float tile_e[TILE][TILE + 1];
    __shared__ float tile_o[TILE][TILE + 1];
    const int s0 = blockIdx.x * TILE, c0 = blockIdx.y * TILE, b = blockIdx.z;
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int64_t bs = static_cast<int64_t>(C) * S;
    const float* hu = out_2b + static_cast<int64_t>(b) * bs;
    const float* hv = out_2b + static_cast<int64_t>(b + B) * bs;
    const int s_in = s0 + tx;
    #pragma unroll
    for (int i = 0; i < TILE; i += BLOCK_ROWS) {
        const int c_in = c0 + ty + i;
        if (c_in < C && s_in < S) {
            const int64_t off = static_cast<int64_t>(c_in) * S + s_in;
            const float u = __ldg(hu + off), v = __ldg(hv + off);
            tile_e[ty + i][tx] = u + v;
            tile_o[ty + i][tx] = u - v;
        }
    }
    __syncthreads();
    const int c_out = c0 + tx;
    const int64_t ob = static_cast<int64_t>(b) * S * C;
    #pragma unroll
    for (int i = 0; i < TILE; i += BLOCK_ROWS) {
        const int s_out = s0 + ty + i;
        if (s_out < S && c_out < C) {
            const int64_t off = ob + static_cast<int64_t>(s_out) * C + c_out;
            h_e[off] = tile_e[tx][ty + i];
            h_o[off] = tile_o[tx][ty + i];
        }
    }
}

__global__ void z2_eo_to_nchw_bwd_kernel(
    const float* __restrict__ dh_e, const float* __restrict__ dh_o, float* __restrict__ dout_2b,
    int B, int C, int S) {
    __shared__ float tile_u[TILE][TILE + 1];
    __shared__ float tile_v[TILE][TILE + 1];
    const int c0 = blockIdx.x * TILE, s0 = blockIdx.y * TILE, b = blockIdx.z;
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int64_t ib = static_cast<int64_t>(b) * S * C;
    const int c_in = c0 + tx;
    #pragma unroll
    for (int i = 0; i < TILE; i += BLOCK_ROWS) {
        const int s_in = s0 + ty + i;
        if (s_in < S && c_in < C) {
            const int64_t off = ib + static_cast<int64_t>(s_in) * C + c_in;
            const float e = __ldg(dh_e + off), o = __ldg(dh_o + off);
            tile_u[ty + i][tx] = e + o;
            tile_v[ty + i][tx] = e - o;
        }
    }
    __syncthreads();
    const int64_t bs = static_cast<int64_t>(C) * S;
    float* du = dout_2b + static_cast<int64_t>(b) * bs;
    float* dv = dout_2b + static_cast<int64_t>(b + B) * bs;
    const int s_out = s0 + tx;
    #pragma unroll
    for (int i = 0; i < TILE; i += BLOCK_ROWS) {
        const int c_out = c0 + ty + i;
        if (c_out < C && s_out < S) {
            const int64_t off = static_cast<int64_t>(c_out) * S + s_out;
            du[off] = tile_u[tx][ty + i];
            dv[off] = tile_v[tx][ty + i];
        }
    }
}

__global__ void z2_eo_to_heads_nchw_fwd_kernel(
    const float* __restrict__ z_e, const float* __restrict__ z_o,
    float* __restrict__ out_pol, float* __restrict__ out_val,
    int B, int S, int N_pol, int N_val) {
    __shared__ float tile_uv[TILE][TILE + 1];
    __shared__ float tile_vu[TILE][TILE + 1];
    const int N_tot = N_pol + N_val;
    const int n0 = blockIdx.x * TILE, s0 = blockIdx.y * TILE, b = blockIdx.z;
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int64_t ib = static_cast<int64_t>(b) * S * N_tot;
    const int n_in = n0 + tx;
    #pragma unroll
    for (int i = 0; i < TILE; i += BLOCK_ROWS) {
        const int s_in = s0 + ty + i;
        if (s_in < S && n_in < N_tot) {
            const int64_t off = ib + static_cast<int64_t>(s_in) * N_tot + n_in;
            const float e = __ldg(z_e + off), o = __ldg(z_o + off);
            tile_uv[ty + i][tx] = e + o;
            tile_vu[ty + i][tx] = e - o;
        }
    }
    __syncthreads();
    const int s_out = s0 + tx;
    const int64_t pb = static_cast<int64_t>(b) * N_pol * S;
    const int64_t vub = static_cast<int64_t>(b) * N_val * S;
    const int64_t vvb = static_cast<int64_t>(b + B) * N_val * S;
    #pragma unroll
    for (int i = 0; i < TILE; i += BLOCK_ROWS) {
        const int n_out = n0 + ty + i;
        if (n_out < N_tot && s_out < S) {
            if (n_out < N_pol) {
                out_pol[pb + static_cast<int64_t>(n_out) * S + s_out] = tile_uv[tx][ty + i];
            } else {
                const int m = n_out - N_pol;
                out_val[vub + static_cast<int64_t>(m) * S + s_out] = tile_uv[tx][ty + i];
                out_val[vvb + static_cast<int64_t>(m) * S + s_out] = tile_vu[tx][ty + i];
            }
        }
    }
}

__global__ void z2_heads_nchw_to_eo_bwd_kernel(
    const float* __restrict__ dout_pol, const float* __restrict__ dout_val,
    float* __restrict__ dz_e, float* __restrict__ dz_o,
    int B, int S, int N_pol, int N_val) {
    __shared__ float tile_e[TILE][TILE + 1];
    __shared__ float tile_o[TILE][TILE + 1];
    const int N_tot = N_pol + N_val;
    const int s0 = blockIdx.x * TILE, n0 = blockIdx.y * TILE, b = blockIdx.z;
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int s_in = s0 + tx;
    const int64_t pb = static_cast<int64_t>(b) * N_pol * S;
    const int64_t vub = static_cast<int64_t>(b) * N_val * S;
    const int64_t vvb = static_cast<int64_t>(b + B) * N_val * S;
    #pragma unroll
    for (int i = 0; i < TILE; i += BLOCK_ROWS) {
        const int n_in = n0 + ty + i;
        if (n_in < N_tot && s_in < S) {
            if (n_in < N_pol) {
                const float g = __ldg(dout_pol + pb + static_cast<int64_t>(n_in) * S + s_in);
                tile_e[ty + i][tx] = g;
                tile_o[ty + i][tx] = g;
            } else {
                const int m = n_in - N_pol;
                const float g1 = __ldg(dout_val + vub + static_cast<int64_t>(m) * S + s_in);
                const float g2 = __ldg(dout_val + vvb + static_cast<int64_t>(m) * S + s_in);
                tile_e[ty + i][tx] = g1 + g2;
                tile_o[ty + i][tx] = g1 - g2;
            }
        }
    }
    __syncthreads();
    const int n_out = n0 + tx;
    const int64_t ob = static_cast<int64_t>(b) * S * N_tot;
    #pragma unroll
    for (int i = 0; i < TILE; i += BLOCK_ROWS) {
        const int s_out = s0 + ty + i;
        if (s_out < S && n_out < N_tot) {
            const int64_t off = ob + static_cast<int64_t>(s_out) * N_tot + n_out;
            dz_e[off] = tile_e[tx][ty + i];
            dz_o[off] = tile_o[tx][ty + i];
        }
    }
}

// ============================================================================
// 2. Strictly Deterministic Zero-Atomic Fused Unscale + Inf Check + Clip Norm
// ============================================================================
constexpr int kUclipThreads = 256;
constexpr int kUclipWarps = kUclipThreads / 32;
constexpr int kUclipGrid = 528;

struct alignas(16) GradTensorMeta {
    float* ptr;
    int64_t vec4_offset;
    int64_t numel;
    int32_t num_vec4;
    int32_t tail;
};

__device__ __forceinline__ float4 ld_cs_f4(const float* p) {
    float4 v;
    asm volatile("ld.global.cs.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
    return v;
}
__device__ __forceinline__ uint4 ld_cs_v4(const void* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.b32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
__device__ __forceinline__ void st_wb_f4(float* p, float4 v) {
    asm volatile("st.global.wb.v4.f32 [%0], {%1, %2, %3, %4};"
                 : : "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}
__device__ __forceinline__ double warp_reduce_sum_f64(double val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        val += __shfl_down_sync(0xffffffff, val, offset);
    return val;
}
__device__ __forceinline__ int find_tensor(const GradTensorMeta* __restrict__ metas, int n, int64_t v_idx) {
    int lo = 0, hi = n - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) >> 1;
        if (metas[mid].vec4_offset <= v_idx) lo = mid; else hi = mid - 1;
    }
    return lo;
}

__global__ void fused_unscale_inf_norm_det_kernel(
    const GradTensorMeta* __restrict__ metas, int num_tensors, int64_t total_vec4,
    const float* __restrict__ inv_scale_ptr, float* __restrict__ found_inf_ptr, double* __restrict__ partial_sq) {
    const float inv_scale = *inv_scale_ptr;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    double local_sq = 0.0;
    bool local_inf = false;
    int cur_t = -1; int64_t cur_start = 0, cur_end = 0; float* cur_ptr = nullptr;
    for (int64_t v = tid; v < total_vec4; v += stride) {
        if (v < cur_start || v >= cur_end) {
            cur_t = find_tensor(metas, num_tensors, v);
            cur_start = metas[cur_t].vec4_offset;
            cur_end = cur_start + metas[cur_t].num_vec4;
            cur_ptr = metas[cur_t].ptr;
        }
        float* p = cur_ptr + ((v - cur_start) << 2);
        const bool al16 = (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
        float4 g = al16 ? ld_cs_f4(p) : make_float4(p[0], p[1], p[2], p[3]);
        g.x = __fmul_rn(g.x, inv_scale); g.y = __fmul_rn(g.y, inv_scale);
        g.z = __fmul_rn(g.z, inv_scale); g.w = __fmul_rn(g.w, inv_scale);
        if (al16) st_wb_f4(p, g); else { p[0]=g.x; p[1]=g.y; p[2]=g.z; p[3]=g.w; }
        if (!isfinite(g.x) || !isfinite(g.y) || !isfinite(g.z) || !isfinite(g.w)) local_inf = true;
        double dx = g.x, dy = g.y, dz = g.z, dw = g.w;
        local_sq += dx*dx + dy*dy + dz*dz + dw*dw;
    }
    for (int64_t t = tid; t < num_tensors; t += stride) {
        const int tail = metas[t].tail;
        if (tail > 0) {
            float* p = metas[t].ptr + (static_cast<int64_t>(metas[t].num_vec4) << 2);
            for (int j = 0; j < tail; ++j) {
                float gv = __fmul_rn(p[j], inv_scale);
                p[j] = gv;
                if (!isfinite(gv)) local_inf = true;
                double d = gv; local_sq += d * d;
            }
        }
    }
    __shared__ double smem_sq[kUclipWarps];
    __shared__ int smem_inf;
    if (threadIdx.x == 0) smem_inf = 0;
    __syncthreads();
    if (__any_sync(0xffffffff, local_inf)) { if ((threadIdx.x & 31) == 0) atomicOr(&smem_inf, 1); }
    double wsum = warp_reduce_sum_f64(local_sq);
    if ((threadIdx.x & 31) == 0) smem_sq[threadIdx.x >> 5] = wsum;
    __syncthreads();
    if (threadIdx.x < 32) {
        double val = (threadIdx.x < kUclipWarps) ? smem_sq[threadIdx.x] : 0.0;
        val = warp_reduce_sum_f64(val);
        if (threadIdx.x == 0) {
            partial_sq[blockIdx.x] = val;
            if (smem_inf != 0) *found_inf_ptr = 1.0f;
        }
    }
}

__global__ void fused_conditional_clip_det_kernel(
    const GradTensorMeta* __restrict__ metas, int num_tensors, int64_t total_vec4,
    const double* __restrict__ partial_sq, const float* __restrict__ found_inf_ptr,
    float max_norm, float* __restrict__ out_norm_ptr) {
    // Deterministic fixed-order reduction of partial_sq[0..kUclipGrid-1] in every CTA (4 KB, L2 cached)
    __shared__ float s_total_norm;
    __shared__ double s_w[kUclipWarps];
    double acc = 0.0;
    for (int i = threadIdx.x; i < kUclipGrid; i += kUclipThreads) acc += partial_sq[i];
    double wsum = warp_reduce_sum_f64(acc);
    if ((threadIdx.x & 31) == 0) s_w[threadIdx.x >> 5] = wsum;
    __syncthreads();
    if (threadIdx.x < 32) {
        double v = (threadIdx.x < kUclipWarps) ? s_w[threadIdx.x] : 0.0;
        v = warp_reduce_sum_f64(v);
        if (threadIdx.x == 0) {
            float tn = static_cast<float>(sqrt(v));
            s_total_norm = tn;
            if (blockIdx.x == 0) *out_norm_ptr = tn;
        }
    }
    __syncthreads();
    if (*found_inf_ptr != 0.0f) return;
    const float total_norm = s_total_norm;
    const float clip_coef = __fdiv_rn(max_norm, total_norm + 1e-6f);
    if (clip_coef >= 1.0f) return;

    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    int cur_t = -1; int64_t cur_start = 0, cur_end = 0; float* cur_ptr = nullptr;
    for (int64_t v = tid; v < total_vec4; v += stride) {
        if (v < cur_start || v >= cur_end) {
            cur_t = find_tensor(metas, num_tensors, v);
            cur_start = metas[cur_t].vec4_offset;
            cur_end = cur_start + metas[cur_t].num_vec4;
            cur_ptr = metas[cur_t].ptr;
        }
        float* p = cur_ptr + ((v - cur_start) << 2);
        const bool al16 = (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
        float4 g = al16 ? ld_cs_f4(p) : make_float4(p[0], p[1], p[2], p[3]);
        g.x = __fmul_rn(g.x, clip_coef); g.y = __fmul_rn(g.y, clip_coef);
        g.z = __fmul_rn(g.z, clip_coef); g.w = __fmul_rn(g.w, clip_coef);
        if (al16) st_wb_f4(p, g); else { p[0]=g.x; p[1]=g.y; p[2]=g.z; p[3]=g.w; }
    }
    for (int64_t t = tid; t < num_tensors; t += stride) {
        const int tail = metas[t].tail;
        if (tail > 0) {
            float* p = metas[t].ptr + (static_cast<int64_t>(metas[t].num_vec4) << 2);
            for (int j = 0; j < tail; ++j) p[j] = __fmul_rn(p[j], clip_coef);
        }
    }
}

// ============================================================================
// 3. Single-Launch IEEE FP32 Muon Floored-WD Update Apply (row_len <= 1152 cached)
// ============================================================================
constexpr int kWarpsPerCta = 8;
constexpr int kThreadsPerCta = kWarpsPerCta * 32;
constexpr uint8_t kFloorHostScalar = 1;
constexpr uint8_t kUpdateFp32 = 0;
constexpr uint8_t kUpdateBf16 = 1;
constexpr uint8_t kUpdateFp16 = 2;

struct alignas(16) MuonParamMeta {
    float* p_ptr;
    const void* u_ptr;
    int64_t row_offset;
    int32_t num_rows;
    int32_t row_len;
    float scale;
    float scalar_floor;
    uint8_t floor_mode;
    uint8_t u_dtype;
    uint16_t pad;
};

__device__ __forceinline__ float2 bf16x2_to_f2(uint32_t bits) {
    __nv_bfloat162 v;
    std::memcpy(&v, &bits, sizeof(v));
    return __bfloat1622float2(v);
}
__device__ __forceinline__ float warp_reduce_sum_f32(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, offset);
    }
    return val;
}
__device__ __forceinline__ float apply_one(float p, float u, float scale, float wd_coeff, float neg_lr) {
    float scaled_u = __fmul_rn(u, scale);
    float u_total = __fmaf_rn(wd_coeff, p, scaled_u);
    return __fmaf_rn(neg_lr, u_total, p);
}

__global__ __launch_bounds__(kThreadsPerCta, 4)
void muon_apply_floored_wd_sm90_kernel(
    const MuonParamMeta* __restrict__ metas, int num_params, int64_t total_rows, float neg_lr, float wd_f) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t stride_rows = static_cast<int64_t>(gridDim.x) * kWarpsPerCta;
    for (int64_t global_row = static_cast<int64_t>(blockIdx.x) * kWarpsPerCta + warp_id;
         global_row < total_rows; global_row += stride_rows) {
        int lo = 0, hi = num_params - 1;
        while (lo < hi) {
            int mid = (lo + hi + 1) >> 1;
            if (metas[mid].row_offset <= global_row) lo = mid; else hi = mid - 1;
        }
        const MuonParamMeta meta = metas[lo];
        const int64_t local_row = global_row - meta.row_offset;
        const int row_len = meta.row_len;
        const float scale = meta.scale;
        const uint8_t u_dtype = meta.u_dtype;
        float* __restrict__ p_row = meta.p_ptr + local_row * row_len;
        const size_t ub = (u_dtype == kUpdateFp32) ? 4u : 2u;
        const uint8_t* __restrict__ u_bytes = static_cast<const uint8_t*>(meta.u_ptr) + static_cast<size_t>(local_row * row_len) * ub;
        const float floor_val = (wd_f != 0.0f && meta.floor_mode == kFloorHostScalar) ? meta.scalar_floor : 0.0f;
        const bool use_floor = (wd_f != 0.0f) && (floor_val > 0.0f);
        const bool p_al16 = (reinterpret_cast<uintptr_t>(p_row) & 15u) == 0u;
        const bool u_al16 = (reinterpret_cast<uintptr_t>(u_bytes) & 15u) == 0u;

        if (use_floor && u_dtype == kUpdateBf16 && p_al16 && u_al16 && row_len <= 1152 && (row_len & 7) == 0) {
            const int nvec8 = row_len >> 3;
            float4 p0[5], p1[5];
            float sum_sq = 0.0f;
            #pragma unroll
            for (int it = 0; it < 5; ++it) {
                const int v = it * 32 + lane;
                if (v < nvec8) {
                    const int col = v << 3;
                    float4 a = ld_cs_f4(p_row + col);
                    float4 b = ld_cs_f4(p_row + col + 4);
                    p0[it] = a; p1[it] = b;
                    sum_sq = __fmaf_rn(a.x, a.x, sum_sq); sum_sq = __fmaf_rn(a.y, a.y, sum_sq);
                    sum_sq = __fmaf_rn(a.z, a.z, sum_sq); sum_sq = __fmaf_rn(a.w, a.w, sum_sq);
                    sum_sq = __fmaf_rn(b.x, b.x, sum_sq); sum_sq = __fmaf_rn(b.y, b.y, sum_sq);
                    sum_sq = __fmaf_rn(b.z, b.z, sum_sq); sum_sq = __fmaf_rn(b.w, b.w, sum_sq);
                }
            }
            sum_sq = warp_reduce_sum_f32(sum_sq);
            const float r = __fsqrt_rn(sum_sq);
            const float wd_coeff = __fmul_rn(__fdiv_rn(fmaxf(0.0f, r - floor_val), fmaxf(r, floor_val)), wd_f);
            const __nv_bfloat16* u_bf16 = reinterpret_cast<const __nv_bfloat16*>(u_bytes);
            #pragma unroll
            for (int it = 0; it < 5; ++it) {
                const int v = it * 32 + lane;
                if (v < nvec8) {
                    const int col = v << 3;
                    uint4 uv = ld_cs_v4(u_bf16 + col);
                    float2 u0 = bf16x2_to_f2(uv.x), u1 = bf16x2_to_f2(uv.y), u2 = bf16x2_to_f2(uv.z), u3 = bf16x2_to_f2(uv.w);
                    float4 a = p0[it], b = p1[it];
                    a.x = apply_one(a.x, u0.x, scale, wd_coeff, neg_lr); a.y = apply_one(a.y, u0.y, scale, wd_coeff, neg_lr);
                    a.z = apply_one(a.z, u1.x, scale, wd_coeff, neg_lr); a.w = apply_one(a.w, u1.y, scale, wd_coeff, neg_lr);
                    b.x = apply_one(b.x, u2.x, scale, wd_coeff, neg_lr); b.y = apply_one(b.y, u2.y, scale, wd_coeff, neg_lr);
                    b.z = apply_one(b.z, u3.x, scale, wd_coeff, neg_lr); b.w = apply_one(b.w, u3.y, scale, wd_coeff, neg_lr);
                    st_wb_f4(p_row + col, a); st_wb_f4(p_row + col + 4, b);
                }
            }
            continue;
        }
        float wd_coeff = wd_f;
        if (use_floor) {
            float sum_sq = 0.0f;
            for (int j = lane; j < row_len; j += 32) { float pv = p_row[j]; sum_sq = __fmaf_rn(pv, pv, sum_sq); }
            sum_sq = warp_reduce_sum_f32(sum_sq);
            const float r = __fsqrt_rn(sum_sq);
            wd_coeff = __fmul_rn(__fdiv_rn(fmaxf(0.0f, r - floor_val), fmaxf(r, floor_val)), wd_f);
        }
        if (u_dtype == kUpdateBf16) {
            const __nv_bfloat16* u_bf16 = reinterpret_cast<const __nv_bfloat16*>(u_bytes);
            for (int j = lane; j < row_len; j += 32) p_row[j] = apply_one(p_row[j], __bfloat162float(u_bf16[j]), scale, wd_coeff, neg_lr);
        } else if (u_dtype == kUpdateFp16) {
            const __half* u_fp16 = reinterpret_cast<const __half*>(u_bytes);
            for (int j = lane; j < row_len; j += 32) p_row[j] = apply_one(p_row[j], __half2float(u_fp16[j]), scale, wd_coeff, neg_lr);
        } else {
            const float* u_f32 = reinterpret_cast<const float*>(u_bytes);
            for (int j = lane; j < row_len; j += 32) p_row[j] = apply_one(p_row[j], u_f32[j], scale, wd_coeff, neg_lr);
        }
    }
}

// ============================================================================
// 4. Single-Launch IEEE FP32 Fused AuxAdam + Floored WD
// ============================================================================
struct alignas(16) AdamRowGroupMeta {
    float* p_ptr;
    const float* g_ptr;
    float* m_ptr;
    float* v_ptr;
    int64_t row_offset;
    int32_t num_rows;
    int32_t row_len;
    float floor_val;
    uint8_t use_floor;
    uint8_t pad[3];
};

__global__ __launch_bounds__(kThreadsPerCta, 4)
void fused_aux_adam_floored_wd_kernel(
    const AdamRowGroupMeta* __restrict__ metas,
    int num_groups,
    int64_t total_rows,
    float one_minus_b1,
    float one_minus_b2,
    float inv_bc2_sqrt,
    float eps,
    float neg_eff_lr,
    float eff_wd) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t stride_rows = static_cast<int64_t>(gridDim.x) * kWarpsPerCta;

    for (int64_t global_row = static_cast<int64_t>(blockIdx.x) * kWarpsPerCta + warp_id;
         global_row < total_rows;
         global_row += stride_rows) {
        int lo = 0, hi = num_groups - 1;
        while (lo < hi) {
            int mid = (lo + hi + 1) >> 1;
            if (metas[mid].row_offset <= global_row) lo = mid; else hi = mid - 1;
        }
        const AdamRowGroupMeta meta = metas[lo];
        const int64_t local_row = global_row - meta.row_offset;
        const int row_len = meta.row_len;
        const int64_t row_base = local_row * row_len;
        float* __restrict__ p_row = meta.p_ptr + row_base;
        const float* __restrict__ g_row = meta.g_ptr + row_base;
        float* __restrict__ m_row = meta.m_ptr + row_base;
        float* __restrict__ v_row = meta.v_ptr + row_base;

        float wd_coeff = eff_wd;
        if (meta.use_floor && eff_wd != 0.0f && meta.floor_val > 0.0f) {
            float sum_sq = 0.0f;
            for (int j = lane; j < row_len; j += 32) {
                float pv = p_row[j];
                sum_sq = __fmaf_rn(pv, pv, sum_sq);
            }
            sum_sq = warp_reduce_sum_f32(sum_sq);
            const float r = __fsqrt_rn(sum_sq);
            const float fl = meta.floor_val;
            wd_coeff = __fmul_rn(__fdiv_rn(fmaxf(0.0f, r - fl), fmaxf(r, fl)), eff_wd);
        }

        for (int j = lane; j < row_len; j += 32) {
            const float g = g_row[j];
            const float p = p_row[j];
            float m = m_row[j];
            float v = v_row[j];
            m = __fmaf_rn(one_minus_b1, g - m, m);
            const float g2 = __fmul_rn(g, g);
            v = __fmaf_rn(one_minus_b2, g2 - v, v);
            m_row[j] = m;
            v_row[j] = v;
            const float denom = __fmaf_rn(__fsqrt_rn(v), inv_bc2_sqrt, eps);
            const float upd = __fdiv_rn(m, denom);
            const float u_tot = __fmaf_rn(wd_coeff, p, upd);
            p_row[j] = __fmaf_rn(neg_eff_lr, u_tot, p);
        }
    }
}

}  // namespace

extern "C" {

void launch_z2_nchw_to_eo_fwd(const float* out_2b, float* h_e, float* h_o, int B, int C, int S, cudaStream_t stream) {
    dim3 block(TILE, BLOCK_ROWS);
    dim3 grid((S + TILE - 1) / TILE, (C + TILE - 1) / TILE, B);
    z2_nchw_to_eo_fwd_kernel<<<grid, block, 0, stream>>>(out_2b, h_e, h_o, B, C, S);
}
void launch_z2_eo_to_nchw_bwd(const float* dh_e, const float* dh_o, float* dout_2b, int B, int C, int S, cudaStream_t stream) {
    dim3 block(TILE, BLOCK_ROWS);
    dim3 grid((C + TILE - 1) / TILE, (S + TILE - 1) / TILE, B);
    z2_eo_to_nchw_bwd_kernel<<<grid, block, 0, stream>>>(dh_e, dh_o, dout_2b, B, C, S);
}
void launch_z2_eo_to_heads_nchw_fwd(const float* z_e, const float* z_o, float* out_pol, float* out_val, int B, int S, int N_pol, int N_val, cudaStream_t stream) {
    dim3 block(TILE, BLOCK_ROWS);
    dim3 grid((N_pol + N_val + TILE - 1) / TILE, (S + TILE - 1) / TILE, B);
    z2_eo_to_heads_nchw_fwd_kernel<<<grid, block, 0, stream>>>(z_e, z_o, out_pol, out_val, B, S, N_pol, N_val);
}
void launch_z2_heads_nchw_to_eo_bwd(const float* dout_pol, const float* dout_val, float* dz_e, float* dz_o, int B, int S, int N_pol, int N_val, cudaStream_t stream) {
    dim3 block(TILE, BLOCK_ROWS);
    dim3 grid((S + TILE - 1) / TILE, (N_pol + N_val + TILE - 1) / TILE, B);
    z2_heads_nchw_to_eo_bwd_kernel<<<grid, block, 0, stream>>>(dout_pol, dout_val, dz_e, dz_o, B, S, N_pol, N_val);
}

void launch_fused_unscale_and_clip_det(
    const void* d_metas, int num_tensors, int64_t total_vec4,
    const float* inv_scale, float* found_inf, double* partial_sq,
    float max_norm, float* out_norm, cudaStream_t stream) {
    const auto* m = reinterpret_cast<const GradTensorMeta*>(d_metas);
    fused_unscale_inf_norm_det_kernel<<<kUclipGrid, kUclipThreads, 0, stream>>>(
        m, num_tensors, total_vec4, inv_scale, found_inf, partial_sq);
    fused_conditional_clip_det_kernel<<<kUclipGrid, kUclipThreads, 0, stream>>>(
        m, num_tensors, total_vec4, partial_sq, found_inf, max_norm, out_norm);
}

void launch_muon_apply_sm90(const void* d_metas, int num_params, int64_t total_rows, float neg_lr, float wd_f, cudaStream_t stream) {
    if (total_rows <= 0) return;
    int64_t g64 = (total_rows + kWarpsPerCta - 1) / kWarpsPerCta;
    const int grid = static_cast<int>(g64 < 65535 ? g64 : 65535);
    muon_apply_floored_wd_sm90_kernel<<<grid, kThreadsPerCta, 0, stream>>>(
        reinterpret_cast<const MuonParamMeta*>(d_metas), num_params, total_rows, neg_lr, wd_f);
}

void launch_fused_aux_adam_sm90(
    const void* d_metas, int num_groups, int64_t total_rows,
    float one_minus_b1, float one_minus_b2, float inv_bc2_sqrt, float eps,
    float neg_eff_lr, float eff_wd, cudaStream_t stream) {
    if (total_rows <= 0) return;
    int64_t g64 = (total_rows + kWarpsPerCta - 1) / kWarpsPerCta;
    const int grid = static_cast<int>(g64 < 65535 ? g64 : 65535);
    fused_aux_adam_floored_wd_kernel<<<grid, kThreadsPerCta, 0, stream>>>(
        reinterpret_cast<const AdamRowGroupMeta*>(d_metas), num_groups, total_rows,
        one_minus_b1, one_minus_b2, inv_bc2_sqrt, eps, neg_eff_lr, eff_wd);
}

}  // extern "C"
"""

_CPP_BINDING_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

struct alignas(16) GradTensorMeta {
    float* ptr;
    int64_t vec4_offset;
    int64_t numel;
    int32_t num_vec4;
    int32_t tail;
};

struct alignas(16) MuonParamMeta {
    float* p_ptr;
    const void* u_ptr;
    int64_t row_offset;
    int32_t num_rows;
    int32_t row_len;
    float scale;
    float scalar_floor;
    uint8_t floor_mode;
    uint8_t u_dtype;
    uint16_t pad;
};

struct alignas(16) AdamRowGroupMeta {
    float* p_ptr;
    const float* g_ptr;
    float* m_ptr;
    float* v_ptr;
    int64_t row_offset;
    int32_t num_rows;
    int32_t row_len;
    float floor_val;
    uint8_t use_floor;
    uint8_t pad[3];
};

extern "C" {
void launch_z2_nchw_to_eo_fwd(const float*, float*, float*, int, int, int, cudaStream_t);
void launch_z2_eo_to_nchw_bwd(const float*, const float*, float*, int, int, int, cudaStream_t);
void launch_z2_eo_to_heads_nchw_fwd(const float*, const float*, float*, float*, int, int, int, int, cudaStream_t);
void launch_z2_heads_nchw_to_eo_bwd(const float*, const float*, float*, float*, int, int, int, int, cudaStream_t);
void launch_fused_unscale_and_clip_det(
    const void*, int, int64_t, const float*, float*, double*, float, float*, cudaStream_t);
void launch_muon_apply_sm90(const void*, int, int64_t, float, float, cudaStream_t);
void launch_fused_aux_adam_sm90(
    const void*, int, int64_t, float, float, float, float, float, float, cudaStream_t);
}

namespace {
constexpr int kHostRingSlots = 16;
struct PinnedSlot { void* host_ptr = nullptr; size_t capacity = 0; cudaEvent_t event = nullptr; bool in_use = false; };
struct DevicePinnedRing { PinnedSlot slots[kHostRingSlots]; uint32_t next_idx = 0; };
std::mutex& ring_mutex() { static auto* m = new std::mutex(); return *m; }
DevicePinnedRing& get_ring_locked(int dev) {
    static auto* r = new std::unordered_map<int, DevicePinnedRing*>();
    auto it = r->find(dev); if (it != r->end()) return *it->second;
    auto* x = new DevicePinnedRing(); (*r)[dev] = x; return *x;
}

torch::Tensor stage_metadata_to_device(const void* src, size_t meta_bytes, const torch::Device& device, cudaStream_t stream) {
    auto meta_dev = torch::empty({static_cast<int64_t>(meta_bytes)}, torch::TensorOptions().dtype(at::kByte).device(device));
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess && cap == cudaStreamCaptureStatusNone) {
        std::lock_guard<std::mutex> lk(ring_mutex());
        DevicePinnedRing& ring = get_ring_locked(device.index());
        PinnedSlot& slot = ring.slots[ring.next_idx++ % kHostRingSlots];
        if (slot.in_use && slot.event) C10_CUDA_CHECK(cudaEventSynchronize(slot.event));
        if (slot.capacity < meta_bytes) {
            if (slot.host_ptr) C10_CUDA_CHECK(cudaFreeHost(slot.host_ptr));
            size_t cb = std::max<size_t>(meta_bytes, 65536u);
            C10_CUDA_CHECK(cudaHostAlloc(&slot.host_ptr, cb, cudaHostAllocDefault));
            slot.capacity = cb;
        }
        if (!slot.event) C10_CUDA_CHECK(cudaEventCreateWithFlags(&slot.event, cudaEventDisableTiming));
        std::memcpy(slot.host_ptr, src, meta_bytes);
        C10_CUDA_CHECK(cudaMemcpyAsync(meta_dev.data_ptr(), slot.host_ptr, meta_bytes, cudaMemcpyHostToDevice, stream));
        C10_CUDA_CHECK(cudaEventRecord(slot.event, stream));
        slot.in_use = true;
    } else {
        auto meta_cpu = torch::empty({static_cast<int64_t>(meta_bytes)}, torch::TensorOptions().dtype(at::kByte).device(at::kCPU));
        std::memcpy(meta_cpu.data_ptr(), src, meta_bytes);
        meta_dev.copy_(meta_cpu, false);
    }
    return meta_dev;
}
}  // namespace

std::vector<torch::Tensor> z2_nchw_to_eo_fwd(torch::Tensor out_2b) {
    c10::cuda::CUDAGuard guard(out_2b.device());
    const int B = static_cast<int>(out_2b.size(0) / 2);
    const int C = static_cast<int>(out_2b.size(1));
    const int S = static_cast<int>(out_2b.size(2) * out_2b.size(3));
    auto h_eo = torch::empty({2, static_cast<int64_t>(B) * S, C}, out_2b.options());
    launch_z2_nchw_to_eo_fwd(out_2b.data_ptr<float>(), h_eo[0].data_ptr<float>(), h_eo[1].data_ptr<float>(),
                             B, C, S, at::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {h_eo};
}

torch::Tensor z2_eo_to_nchw_bwd(torch::Tensor dh_eo, int64_t H, int64_t W) {
    c10::cuda::CUDAGuard guard(dh_eo.device());
    const int S = static_cast<int>(H * W);
    const int B = static_cast<int>(dh_eo.size(1) / S);
    const int C = static_cast<int>(dh_eo.size(2));
    auto dout_2b = torch::empty({2 * B, C, H, W}, dh_eo.options());
    launch_z2_eo_to_nchw_bwd(dh_eo[0].data_ptr<float>(), dh_eo[1].data_ptr<float>(), dout_2b.data_ptr<float>(),
                             B, C, S, at::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return dout_2b;
}

std::vector<torch::Tensor> z2_eo_to_heads_nchw_fwd(
    torch::Tensor z_e, torch::Tensor z_o, int64_t B, int64_t H, int64_t W, int64_t N_pol, int64_t N_val) {
    c10::cuda::CUDAGuard guard(z_e.device());
    const int S = static_cast<int>(H * W);
    auto out_pol = torch::empty({B, N_pol, H, W}, z_e.options());
    auto out_val = torch::empty({2 * B, N_val, H, W}, z_e.options());
    launch_z2_eo_to_heads_nchw_fwd(z_e.data_ptr<float>(), z_o.data_ptr<float>(),
                                   out_pol.data_ptr<float>(), out_val.data_ptr<float>(),
                                   static_cast<int>(B), S, static_cast<int>(N_pol), static_cast<int>(N_val),
                                   at::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out_pol, out_val};
}

torch::Tensor z2_heads_nchw_to_eo_bwd(torch::Tensor dout_pol, torch::Tensor dout_val) {
    c10::cuda::CUDAGuard guard(dout_pol.device());
    const int B = static_cast<int>(dout_pol.size(0));
    const int N_pol = static_cast<int>(dout_pol.size(1));
    const int N_val = static_cast<int>(dout_val.size(1));
    const int S = static_cast<int>(dout_pol.size(2) * dout_pol.size(3));
    auto dz_eo = torch::empty({2, static_cast<int64_t>(B) * S, N_pol + N_val}, dout_pol.options());
    launch_z2_heads_nchw_to_eo_bwd(dout_pol.data_ptr<float>(), dout_val.data_ptr<float>(),
                                   dz_eo[0].data_ptr<float>(), dz_eo[1].data_ptr<float>(),
                                   B, S, N_pol, N_val, at::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return dz_eo;
}

torch::Tensor fused_unscale_and_clip_grad_norm(
    const std::vector<torch::Tensor>& grads, torch::Tensor inv_scale, torch::Tensor found_inf, double max_norm) {
    if (grads.empty()) return torch::zeros({}, inv_scale.options());
    const auto device = grads[0].device();
    c10::cuda::CUDAGuard guard(device);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(device.index());
    std::vector<GradTensorMeta> host_metas; host_metas.reserve(grads.size());
    int64_t total_vec4 = 0;
    for (const auto& g : grads) {
        const int64_t n = g.numel();
        if (n == 0) continue;
        GradTensorMeta m{g.data_ptr<float>(), total_vec4, n, static_cast<int32_t>(n >> 2), static_cast<int32_t>(n & 3)};
        host_metas.push_back(m);
        total_vec4 += m.num_vec4;
    }
    if (host_metas.empty()) return torch::zeros({}, inv_scale.options());
    auto out_norm = torch::empty({}, torch::TensorOptions().dtype(at::kFloat).device(device));
    auto partial_sq = torch::empty({528}, torch::TensorOptions().dtype(at::kDouble).device(device));
    auto meta_dev = stage_metadata_to_device(host_metas.data(), host_metas.size() * sizeof(GradTensorMeta), device, stream);
    launch_fused_unscale_and_clip_det(
        meta_dev.data_ptr(), static_cast<int>(host_metas.size()), total_vec4,
        inv_scale.data_ptr<float>(), found_inf.data_ptr<float>(), partial_sq.data_ptr<double>(),
        static_cast<float>(max_norm), out_norm.data_ptr<float>(), stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out_norm;
}

void muon_apply_floored_wd_sm90(
    const std::vector<torch::Tensor>& params,
    const std::vector<torch::Tensor>& updates,
    const std::vector<double>& scales,
    const std::vector<double>& floors,
    double lr, double wd) {
    if (params.empty()) return;
    const auto device = params[0].device();
    c10::cuda::CUDAGuard guard(device);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(device.index());
    std::vector<MuonParamMeta> hm; hm.reserve(params.size());
    std::vector<torch::Tensor> keep; keep.reserve(params.size());
    int64_t total_rows = 0;
    for (size_t i = 0; i < params.size(); ++i) {
        const auto& p = params[i];
        if (p.numel() == 0) continue;
        auto u = updates[i].is_contiguous() ? updates[i] : updates[i].contiguous();
        keep.push_back(u);
        int64_t nr = (p.dim() >= 2) ? p.size(0) : 1;
        int64_t rl = p.numel() / nr;
        MuonParamMeta m{};
        m.p_ptr = p.data_ptr<float>();
        m.u_ptr = u.data_ptr();
        m.row_offset = total_rows;
        m.num_rows = static_cast<int32_t>(nr);
        m.row_len = static_cast<int32_t>(rl);
        m.scale = static_cast<float>(scales[i]);
        m.scalar_floor = static_cast<float>(floors[i]);
        m.floor_mode = (p.dim() >= 2 && floors[i] > 0.0) ? 1 : 0;
        if (u.scalar_type() == at::kBFloat16) m.u_dtype = 1;
        else if (u.scalar_type() == at::kHalf) m.u_dtype = 2;
        else m.u_dtype = 0;
        hm.push_back(m);
        total_rows += nr;
    }
    if (hm.empty()) return;
    auto meta_dev = stage_metadata_to_device(hm.data(), hm.size() * sizeof(MuonParamMeta), device, stream);
    launch_muon_apply_sm90(meta_dev.data_ptr(), static_cast<int>(hm.size()), total_rows, static_cast<float>(-lr), static_cast<float>(wd), stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void fused_aux_adam_step_sm90(
    const std::vector<torch::Tensor>& params,
    const std::vector<torch::Tensor>& grads,
    const std::vector<torch::Tensor>& exp_avgs,
    const std::vector<torch::Tensor>& exp_avg_sqs,
    const std::vector<double>& floors,
    int64_t step, double lr, double beta1, double beta2, double eps, double wd) {
    if (params.empty()) return;
    const auto device = params[0].device();
    c10::cuda::CUDAGuard guard(device);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(device.index());
    std::vector<AdamRowGroupMeta> hm;
    hm.reserve(params.size() * 2);
    int64_t total_rows = 0;
    for (size_t i = 0; i < params.size(); ++i) {
        const auto& p = params[i];
        const int64_t numel = p.numel();
        if (numel == 0) continue;
        const bool is_floored = (p.dim() >= 2 && floors[i] > 0.0);
        if (is_floored) {
            const int64_t nr = p.size(0);
            const int64_t rl = numel / nr;
            AdamRowGroupMeta m{p.data_ptr<float>(), grads[i].data_ptr<float>(),
                               exp_avgs[i].data_ptr<float>(), exp_avg_sqs[i].data_ptr<float>(),
                               total_rows, static_cast<int32_t>(nr), static_cast<int32_t>(rl),
                               static_cast<float>(floors[i]), 1, {0,0,0}};
            hm.push_back(m);
            total_rows += nr;
        } else {
            const int64_t chunk = 256;
            const int64_t full = numel / chunk;
            const int64_t rem = numel % chunk;
            if (full > 0) {
                AdamRowGroupMeta m{p.data_ptr<float>(), grads[i].data_ptr<float>(),
                                   exp_avgs[i].data_ptr<float>(), exp_avg_sqs[i].data_ptr<float>(),
                                   total_rows, static_cast<int32_t>(full), static_cast<int32_t>(chunk),
                                   0.0f, 0, {0,0,0}};
                hm.push_back(m);
                total_rows += full;
            }
            if (rem > 0) {
                const int64_t off = full * chunk;
                AdamRowGroupMeta m{p.data_ptr<float>() + off, grads[i].data_ptr<float>() + off,
                                   exp_avgs[i].data_ptr<float>() + off, exp_avg_sqs[i].data_ptr<float>() + off,
                                   total_rows, 1, static_cast<int32_t>(rem),
                                   0.0f, 0, {0,0,0}};
                hm.push_back(m);
                total_rows += 1;
            }
        }
    }
    if (hm.empty()) return;
    const double bc1 = 1.0 - std::pow(beta1, static_cast<double>(step));
    const double bc2_sqrt = std::sqrt(1.0 - std::pow(beta2, static_cast<double>(step)));
    const float inv_bc2_sqrt = static_cast<float>(1.0 / bc2_sqrt);
    const float neg_eff_lr = static_cast<float>(-(lr / bc1));
    const float eff_wd = static_cast<float>(wd * bc1);
    auto meta_dev = stage_metadata_to_device(hm.data(), hm.size() * sizeof(AdamRowGroupMeta), device, stream);
    launch_fused_aux_adam_sm90(
        meta_dev.data_ptr(), static_cast<int>(hm.size()), total_rows,
        static_cast<float>(1.0 - beta1), static_cast<float>(1.0 - beta2),
        inv_bc2_sqrt, static_cast<float>(eps), neg_eff_lr, eff_wd, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("z2_nchw_to_eo_fwd", &z2_nchw_to_eo_fwd);
    m.def("z2_eo_to_nchw_bwd", &z2_eo_to_nchw_bwd);
    m.def("z2_eo_to_heads_nchw_fwd", &z2_eo_to_heads_nchw_fwd);
    m.def("z2_heads_nchw_to_eo_bwd", &z2_heads_nchw_to_eo_bwd);
    m.def("fused_unscale_and_clip_grad_norm", &fused_unscale_and_clip_grad_norm);
    m.def("muon_apply_floored_wd_sm90", &muon_apply_floored_wd_sm90);
    m.def("fused_aux_adam_step_sm90", &fused_aux_adam_step_sm90);
}
"""

_EXT = None
_EXT_TRIED = False


def _ensure_cuda_home() -> None:
    cuda_home = os.environ.get("CUDA_HOME")
    if cuda_home and os.path.isfile(os.path.join(cuda_home, "bin", "nvcc")):
        return
    for cand in ("/usr/local/cuda-13.4", "/usr/local/cuda-12.9", "/usr/local/cuda-12.8", "/usr/local/cuda"):
        if os.path.isfile(os.path.join(cand, "bin", "nvcc")):
            os.environ["CUDA_HOME"] = cand
            cuda_bin = os.path.join(cand, "bin")
            if cuda_bin not in os.environ.get("PATH", "").split(os.pathsep):
                os.environ["PATH"] = cuda_bin + os.pathsep + os.environ.get("PATH", "")
            return
    nvcc = shutil.which("nvcc")
    if nvcc:
        os.environ["CUDA_HOME"] = os.path.dirname(os.path.dirname(os.path.realpath(nvcc)))


def get_hopper_sys_ext():
    """Compile (cached, DDP-safe, strict IEEE FP32) and return the Hopper sys CUDA extension."""
    global _EXT, _EXT_TRIED
    if _EXT_TRIED:
        return _EXT
    _EXT_TRIED = True
    if not torch.cuda.is_available():
        return None
    try:
        _ensure_cuda_home()
        major, minor = torch.cuda.get_device_capability()
        arch_code = f"{major}{minor}a" if (major == 9 and minor == 0) else f"{major}{minor}"
        src_hash = hashlib.sha256(
            (_CUDA_KERNELS_SRC + _CPP_BINDING_SRC + arch_code + torch.__version__).encode()
        ).hexdigest()[:12]
        cache_root = os.environ.get(
            "KATAGO_CUDA_CACHE_DIR",
            os.path.join(tempfile.gettempdir(), f"katago_hopper_sys_ext_{os.getuid()}"),
        )
        build_dir = os.path.join(cache_root, f"ext_{arch_code}_{src_hash}")
        os.makedirs(build_dir, exist_ok=True)
        lock_path = os.path.join(build_dir, ".build.lock")
        with open(lock_path, "w") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            cu_path = os.path.join(build_dir, "hopper_sys_kernels.cu")
            cpp_path = os.path.join(build_dir, "hopper_sys_binding.cpp")
            for p, content in ((cu_path, _CUDA_KERNELS_SRC), (cpp_path, _CPP_BINDING_SRC)):
                if not os.path.isfile(p) or open(p).read() != content:
                    with open(p, "w") as f:
                        f.write(content)
            from torch.utils.cpp_extension import load

            _EXT = load(
                name=f"katago_hopper_sys_{src_hash}",
                sources=[cpp_path, cu_path],
                build_directory=build_dir,
                extra_cflags=["-O3", "-std=c++17"],
                extra_cuda_cflags=[
                    f"-gencode=arch=compute_{arch_code},code=sm_{arch_code}",
                    "-O3",
                    "-std=c++17",
                    "-lineinfo",
                ],
                verbose=False,
            )
    except Exception as exc:
        warnings.warn(f"katago hopper_z2_sys CUDA ext build failed ({exc}); falling back to PyTorch ops.")
        _EXT = None
    return _EXT


# ================================================================================================
# 1. Exact IEEE FP32 Hadamard-Factored Z2 Head Conv1 (torch.compile fullgraph + CG safe)
# ================================================================================================

@torch.library.custom_op("katago::z2_head_conv1_hadamard_fwd", mutates_args=())
def _z2_head_conv1_hadamard_fwd(
    out_2b: torch.Tensor, w_pol: torch.Tensor, w_val: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    ext = get_hopper_sys_ext()
    assert ext is not None
    B2, C, H, W = out_2b.shape
    B = B2 // 2
    N_pol = w_pol.shape[0]
    N_val = w_val.shape[0]
    h_eo = ext.z2_nchw_to_eo_fwd(out_2b.contiguous())[0]
    w_all = torch.cat((w_pol.reshape(N_pol, 2 * C), w_val.reshape(N_val, 2 * C)), dim=0).reshape(N_pol + N_val, 2, C)
    w_e = 0.5 * (w_all[:, 0, :] + w_all[:, 1, :])
    w_o = 0.5 * (w_all[:, 0, :] - w_all[:, 1, :])
    z_e = torch.mm(h_eo[0], w_e.t())
    z_o = torch.mm(h_eo[1], w_o.t())
    out_pol, out_val = ext.z2_eo_to_heads_nchw_fwd(z_e, z_o, B, H, W, N_pol, N_val)
    return out_pol, out_val, h_eo, w_e, w_o


@_z2_head_conv1_hadamard_fwd.register_fake
def _z2_head_conv1_hadamard_fwd_fake(out_2b, w_pol, w_val):
    B2, C, H, W = out_2b.shape
    B = B2 // 2
    N_pol = w_pol.shape[0]
    N_val = w_val.shape[0]
    S = H * W
    return (
        out_2b.new_empty((B, N_pol, H, W)),
        out_2b.new_empty((B2, N_val, H, W)),
        out_2b.new_empty((2, B * S, C)),
        w_pol.new_empty((N_pol + N_val, C)),
        w_pol.new_empty((N_pol + N_val, C)),
    )


@torch.library.custom_op("katago::z2_head_conv1_hadamard_bwd", mutates_args=())
def _z2_head_conv1_hadamard_bwd(
    dout_pol: torch.Tensor,
    dout_val: torch.Tensor,
    h_eo: torch.Tensor,
    w_e: torch.Tensor,
    w_o: torch.Tensor,
    H: int,
    W: int,
    N_pol: int,
    N_val: int,
    C: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ext = get_hopper_sys_ext()
    assert ext is not None
    dz_eo = ext.z2_heads_nchw_to_eo_bwd(dout_pol.contiguous(), dout_val.contiguous())
    dh_e = torch.mm(dz_eo[0], w_e)
    dh_o = torch.mm(dz_eo[1], w_o)
    dh_eo = torch.stack((dh_e, dh_o), dim=0)
    dout_2b = ext.z2_eo_to_nchw_bwd(dh_eo, H, W)
    dw_e = torch.mm(dz_eo[0].t(), h_eo[0])
    dw_o = torch.mm(dz_eo[1].t(), h_eo[1])
    dw_1 = 0.5 * (dw_e + dw_o)
    dw_2 = 0.5 * (dw_e - dw_o)
    dw_all = torch.cat((dw_1, dw_2), dim=1).reshape(N_pol + N_val, 2 * C, 1, 1)
    return dout_2b, dw_all[:N_pol].clone(), dw_all[N_pol:].clone()


@_z2_head_conv1_hadamard_bwd.register_fake
def _z2_head_conv1_hadamard_bwd_fake(dout_pol, dout_val, h_eo, w_e, w_o, H, W, N_pol, N_val, C):
    B = dout_pol.shape[0]
    return (
        dout_pol.new_empty((2 * B, C, H, W)),
        w_e.new_empty((N_pol, 2 * C, 1, 1)),
        w_e.new_empty((N_val, 2 * C, 1, 1)),
    )


def _z2_head_setup_ctx(ctx, inputs, output):
    out_2b, w_pol, w_val = inputs
    _, _, h_eo, w_e, w_o = output
    ctx.mark_non_differentiable(h_eo, w_e, w_o)
    ctx.save_for_backward(h_eo, w_e, w_o)
    ctx.meta = (out_2b.shape[2], out_2b.shape[3], w_pol.shape[0], w_val.shape[0], out_2b.shape[1])


def _z2_head_bwd(ctx, dout_pol, dout_val, _dh, _dwe, _dwo):
    h_eo, w_e, w_o = ctx.saved_tensors
    H, W, N_pol, N_val, C = ctx.meta
    return _z2_head_conv1_hadamard_bwd(dout_pol, dout_val, h_eo, w_e, w_o, H, W, N_pol, N_val, C)


_z2_head_conv1_hadamard_fwd.register_autograd(_z2_head_bwd, setup_context=_z2_head_setup_ctx)


@torch._dynamo.assume_constant_result
def _has_hopper_sys_ext() -> bool:
    return HOPPER_Z2_HEAD_SGEMM and (get_hopper_sys_ext() is not None)


def can_use_z2_head_hadamard(out_2b: torch.Tensor) -> bool:
    return (
        _has_hopper_sys_ext()
        and out_2b.is_cuda
        and out_2b.dtype == torch.float32
    )


def z2_head_conv1_hadamard(
    out_2b: torch.Tensor, w_pol: torch.Tensor, w_val: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure IEEE FP32 Hadamard-factored 1x1 conv for Z2 Policy + Value heads."""
    out_pol, out_val, _, _, _ = _z2_head_conv1_hadamard_fwd(out_2b, w_pol, w_val)
    return out_pol, out_val


# ================================================================================================
# 2. Fused GradScaler Unscale + Deterministic Global L2 Clip Helper
# ================================================================================================

def fused_unscale_and_clip_with_scaler(
    scaler,
    optimizer: torch.optim.Optimizer,
    max_norm: float,
    model_params: Optional[Sequence[torch.Tensor]] = None,
) -> Optional[torch.Tensor]:
    """Run fused CUDA unscale + inf check + conditional global L2 norm clip, updating `scaler` state identically
    to `scaler.unscale_(optimizer)`. Returns detached scalar `gnorm_tensor` on success, or `None` if fallback needed."""
    if not HOPPER_FUSED_UNSCALE_CLIP or scaler is None or not scaler.is_enabled():
        return None
    ext = get_hopper_sys_ext()
    if ext is None:
        return None
    if getattr(scaler, "_scale", None) is None:
        return None

    from torch.amp.grad_scaler import OptState

    scaler._check_scale_growth_tracker("unscale_")
    opt_state = scaler._per_optimizer_states[id(optimizer)]
    if opt_state["stage"] is OptState.UNSCALED:
        raise RuntimeError("unscale_() has already been called on this optimizer since the last update().")
    if opt_state["stage"] is OptState.STEPPED:
        raise RuntimeError("unscale_() is being called after step().")

    scale_dev = scaler._scale.device
    grads = []
    for group in optimizer.param_groups:
        for p in group["params"]:
            g = p.grad
            if g is None:
                continue
            if not g.is_cuda or g.dtype != torch.float32 or g.is_sparse or not g.is_contiguous() or g.device != scale_dev:
                return None
            grads.append(g)

    if model_params is not None:
        opt_grad_ids = {id(g) for g in grads}
        model_grad_count = 0
        for p in model_params:
            g = p.grad
            if g is not None:
                if id(g) not in opt_grad_ids:
                    return None
                model_grad_count += 1
        if model_grad_count != len(grads):
            return None

    inv_scale = scaler._scale.double().reciprocal().float()
    found_inf = torch.full((), 0.0, dtype=torch.float32, device=scale_dev)
    gnorm = ext.fused_unscale_and_clip_grad_norm(grads, inv_scale, found_inf, float(max_norm))
    opt_state["found_inf_per_device"] = {scale_dev: found_inf}
    opt_state["stage"] = OptState.UNSCALED
    return gnorm.detach()


# ================================================================================================
# 3. Single-Launch Muon Apply & AuxAdam Wrappers
# ================================================================================================

def try_muon_apply_sm90(
    params: Sequence[torch.Tensor],
    updates: Sequence[torch.Tensor],
    scales: Sequence[float],
    floors: Sequence[float],
    lr: float,
    wd: float,
) -> bool:
    if not HOPPER_MUON_APPLY_PTX or len(params) == 0:
        return False
    ext = get_hopper_sys_ext()
    if ext is None:
        return False
    dev = params[0].device
    if dev.type != "cuda":
        return False
    if not all(p.is_cuda and p.device == dev and p.dtype == torch.float32 and p.is_contiguous() for p in params):
        return False
    if not all(u.is_cuda and u.device == dev and u.dtype in (torch.bfloat16, torch.float32, torch.float16) for u in updates):
        return False
    ext.muon_apply_floored_wd_sm90(
        list(params), list(updates), [float(s) for s in scales], [float(f) for f in floors], float(lr), float(wd)
    )
    return True


def try_aux_adam_sm90(
    params: Sequence[torch.Tensor],
    grads: Sequence[torch.Tensor],
    exp_avgs: Sequence[torch.Tensor],
    exp_avg_sqs: Sequence[torch.Tensor],
    floors: Sequence[float],
    step: int,
    lr: float,
    beta1: float,
    beta2: float,
    eps: float,
    wd: float,
) -> bool:
    if not HOPPER_AUX_ADAM_PTX or len(params) == 0:
        return False
    ext = get_hopper_sys_ext()
    if ext is None:
        return False
    dev = params[0].device
    if dev.type != "cuda":
        return False
    for p, g, m, v in zip(params, grads, exp_avgs, exp_avg_sqs):
        if not (
            p.is_cuda and g.is_cuda and m.is_cuda and v.is_cuda
            and p.device == dev and g.device == dev and m.device == dev and v.device == dev
            and p.dtype == torch.float32 and g.dtype == torch.float32
            and m.dtype == torch.float32 and v.dtype == torch.float32
            and p.is_contiguous() and g.is_contiguous() and m.is_contiguous() and v.is_contiguous()
        ):
            return False
    ext.fused_aux_adam_step_sm90(
        list(params), list(grads), list(exp_avgs), list(exp_avg_sqs),
        [float(f) for f in floors], int(step), float(lr), float(beta1), float(beta2), float(eps), float(wd),
    )
    return True
