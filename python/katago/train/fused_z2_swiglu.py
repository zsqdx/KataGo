"""Hopper sm_90a Warp-Specialized TMA + WGMMA Fused Z2 SwiGLU & Z2 Linear GEMMs.

Drop-in replacement for:
  - `katago.train.fused_z2_swiglu`: `fused_z2_swiglu`, `is_supported_shape`
  - `katago.train.z2_equivariant`:  `z2_bmm_linear`, plus `z2_bmm_linear_qkv`

Key Hopper (sm_90a) optimizations (pure stock FP16 activations, FP32 accumulation,
0 GiB extra activation VRAM vs baseline):
  1. Interleaved weight layout `W13_int (2, N, 2, K) -> (2, 2N, K)` maps directly
     onto Hopper `wgmma.mma_async.m64n128k16.f32.f16.f16` C-fragment register pairs
     `(d[2i], d[2i+1]) = (a1, a2)`, computing both projections in a single wide WGMMA
     with zero cross-lane shuffles and 0 bytes of register spill.
  2. Persistent 3-Warp-Group architecture (1 TMA Producer WG @ 40 regs + 2 Consumer
     WGs @ 232 regs via `setmaxnreg`, 132 CTAs, 2D L2-swizzled tile schedule):
     - Forward: 6-stage SMEM ring buffer (32 KiB/stage), `L2_EVICT_LAST` on `eo`/`W13`,
       `L2_EVICT_FIRST` on TMA Store `h_eo`, algebraically simplified 1-SFU
       `tanh.approx.f32` Hadamard-SwiGLU epilogue.
     - Backward intermediates: 4-stage SMEM ring buffer + 2-stage async TMA `smem_dh`
       prefetched at tile start (`L2_EVICT_FIRST`) + 32 KiB split TMA Store (`L2_EVICT_FIRST`),
       completely eliminating the 1.66M-sector register spills of the baseline Triton kernel.
  3. Fused CUDA FP32->FP16 weight pack-cast & FP16->FP32 grad unpack-cast kernels
     (replacing 7-op cat/stack/cast chains in W13/QKV/pair linear with a single ~8 us launch)
     plus shape-adaptive dW dispatch (`torch.bmm` for `N*K >= 420_000`, `2x torch.mm`
     otherwise) for optimal split-K/Stream-K cuBLAS selection on Hopper.
  4. Full `torch.library.custom_op` + `register_fake` + `register_autograd` support,
     compatible with `torch.compile(fullgraph=True)` and CUDA Graphs (`reduce-overhead`).
"""

from __future__ import annotations

import ctypes
import fcntl
import hashlib
import os
import subprocess
import tempfile
from typing import Optional

import torch
from torch.library import triton_op, wrap_triton
import triton
import triton.language as tl

from .trainloop_helpers import env_flag

HOPPER_Z2_SWIGLU = env_flag("KATAGO_HOPPER_Z2_SWIGLU", default=True)

# Adaptive dW dispatch threshold measured on H100 SXM5 (cuBLAS 12.8):
# For N*K >= 420_000 (e.g. b15c1536z2 W13/QKV/down), batched bmm beats 2x mm by 6-17 us.
# For N*K < 420_000 (all b15c1024z2 shapes & b15c1536z2 out/convp/convq), 2x split-K mm wins.
_DW_BMM_NK_THRESHOLD = 420_000

_CUDA_SOURCE = r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <stdio.h>
#include <algorithm>
#include <mutex>

constexpr uint64_t L2_EVICT_FIRST = 0x12F0000000000000ULL;
constexpr uint64_t L2_EVICT_LAST  = 0x14F0000000000000ULL;

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}
template <int N>
__device__ __forceinline__ void warpgroup_reg_alloc() {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(N));
}
template <int N>
__device__ __forceinline__ void warpgroup_reg_dealloc() {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(N));
}
__device__ __forceinline__ void mbar_init(uint64_t* mbar, uint32_t count) {
    uint32_t addr = smem_u32(mbar);
    asm volatile("mbarrier.init.shared.b64 [%0], %1;\n" :: "r"(addr), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_arrive_expect_tx(uint64_t* mbar, uint32_t tx_bytes) {
    uint32_t addr = smem_u32(mbar);
    asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;\n" :: "r"(addr), "r"(tx_bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* mbar) {
    uint32_t addr = smem_u32(mbar);
    asm volatile("mbarrier.arrive.shared.b64 _, [%0];\n" :: "r"(addr) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* mbar, uint32_t phase) {
    uint32_t addr = smem_u32(mbar);
    asm volatile(
        "{\n"
        ".reg .pred P1;\n"
        "LAB_WAIT_%=:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1, 0x989680;\n"
        "@P1 bra DONE_%=;\n"
        "bra LAB_WAIT_%=;\n"
        "DONE_%=:\n"
        "}\n"
        :: "r"(addr), "r"(phase) : "memory");
}
__device__ __forceinline__ void tma_load_3d_hint(
    void* smem_dst, const CUtensorMap* tmap, uint64_t* mbar,
    int32_t c0, int32_t c1, int32_t c2, uint64_t cache_hint
) {
    uint32_t dst_addr = smem_u32(smem_dst);
    uint32_t mbar_addr = smem_u32(mbar);
    asm volatile(
        "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
        " [%0], [%1, {%3, %4, %5}], [%2], %6;\n"
        :: "r"(dst_addr), "l"(tmap), "r"(mbar_addr), "r"(c0), "r"(c1), "r"(c2), "l"(cache_hint)
        : "memory");
}
__device__ __forceinline__ void tma_store_3d_hint(
    const CUtensorMap* tmap, const void* smem_src,
    int32_t c0, int32_t c1, int32_t c2, uint64_t cache_hint
) {
    uint32_t src_addr = smem_u32(smem_src);
    asm volatile(
        "cp.async.bulk.tensor.3d.global.shared::cta.bulk_group.L2::cache_hint"
        " [%0, {%2, %3, %4}], [%1], %5;\n"
        :: "l"(tmap), "r"(src_addr), "r"(c0), "r"(c1), "r"(c2), "l"(cache_hint)
        : "memory");
}
__device__ __forceinline__ uint64_t make_wgmma_desc_128b(uint32_t smem_addr) {
    uint64_t desc = (uint64_t)((smem_addr & 0x3FFFF) >> 4);
    desc |= (1ULL << 16);
    desc |= (64ULL << 32);
    desc |= (1ULL << 62);
    return desc;
}
__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }

__device__ __forceinline__ void wgmma_m64n128k16_f32_f16(
    float d[64], uint64_t desc_a, uint64_t desc_b, int32_t scale_d
) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %66, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 "
        "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7,  "
        " %8,  %9,  %10, %11, %12, %13, %14, %15, "
        " %16, %17, %18, %19, %20, %21, %22, %23, "
        " %24, %25, %26, %27, %28, %29, %30, %31, "
        " %32, %33, %34, %35, %36, %37, %38, %39, "
        " %40, %41, %42, %43, %44, %45, %46, %47, "
        " %48, %49, %50, %51, %52, %53, %54, %55, "
        " %56, %57, %58, %59, %60, %61, %62, %63},"
        " %64, %65, p, 1, 1, 0, 0;\n"
        "}\n"
        : "+f"(d[0]),  "+f"(d[1]),  "+f"(d[2]),  "+f"(d[3]),
          "+f"(d[4]),  "+f"(d[5]),  "+f"(d[6]),  "+f"(d[7]),
          "+f"(d[8]),  "+f"(d[9]),  "+f"(d[10]), "+f"(d[11]),
          "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
          "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
          "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]),
          "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
          "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]),
          "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
          "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]),
          "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
          "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]),
          "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
        : "l"(desc_a), "l"(desc_b), "r"(scale_d)
        : "memory");
}

__device__ __forceinline__ void wgmma128_k64_step(
    float d[64], uint32_t smem_a_addr, uint32_t smem_b_addr, bool first_k
) {
    uint64_t da = make_wgmma_desc_128b(smem_a_addr);
    uint64_t db = make_wgmma_desc_128b(smem_b_addr);
    wgmma_m64n128k16_f32_f16(d, da + 0, db + 0, first_k ? 0 : 1);
    wgmma_m64n128k16_f32_f16(d, da + 2, db + 2, 1);
    wgmma_m64n128k16_f32_f16(d, da + 4, db + 4, 1);
    wgmma_m64n128k16_f32_f16(d, da + 6, db + 6, 1);
}

__device__ __forceinline__ void tile_to_mn(
    int tile_idx, int num_m, int num_n, int gm, int& pid_m, int& pid_n
) {
    int num_in_group = gm * num_n;
    int group_id = tile_idx / num_in_group;
    int first_m = group_id * gm;
    int group_size_m = min(num_m - first_m, gm);
    int rem = tile_idx - group_id * num_in_group;
    pid_m = first_m + (rem % group_size_m);
    pid_n = rem / group_size_m;
}

__device__ __forceinline__ float fast_tanh_f32(float x) {
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(x));
    return t;
}

// ============================================================================
// 1. HOPPER sm_90a WGMMA FUSED Z2 DUAL-GEMM + HADAMARD-SWIGLU FWD
// ============================================================================
template <int NUM_STAGES, int GROUP_M>
__global__ void __launch_bounds__(384, 1) z2_wgmma_swiglu_fwd_kernel(
    const __grid_constant__ CUtensorMap tmap_eo,
    const __grid_constant__ CUtensorMap tmap_w13,
    const __grid_constant__ CUtensorMap tmap_h,
    int T, int N, int K
) {
    constexpr int BM = 128, BN = 64, BK = 64;
    constexpr int STAGE_A_BYTES = BM * BK * 2;
    constexpr int STAGE_B_BYTES = (2 * BN) * BK * 2;
    constexpr int STAGE_BYTES   = STAGE_A_BYTES + STAGE_B_BYTES;
    constexpr int OUT_WG_BYTES  = 2 * 64 * 64 * 2;

    extern __shared__ __align__(1024) uint8_t smem_raw[];
    uint8_t* smem_stages = smem_raw;
    uint8_t* smem_out    = smem_stages + NUM_STAGES * STAGE_BYTES;
    uint64_t* mbar_full  = reinterpret_cast<uint64_t*>(smem_out + 2 * OUT_WG_BYTES);
    uint64_t* mbar_empty = mbar_full + NUM_STAGES;

    const int tid = threadIdx.x;
    const int wg_idx = tid >> 7;
    const int tid_in_wg = tid & 127;

    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < NUM_STAGES; ++s) {
            mbar_init(&mbar_full[s], 1);
            mbar_init(&mbar_empty[s], 2);
        }
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();

    const int num_m = (T + BM - 1) / BM;
    const int num_n = N / BN;
    const int total_tiles = num_m * num_n;
    const int num_k = K / BK;

    if (wg_idx == 0) {
        warpgroup_reg_dealloc<40>();
        if (tid == 0) {
            int stage = 0;
            uint32_t empty_phase = 1;
            for (int tile_idx = blockIdx.x; tile_idx < total_tiles; tile_idx += gridDim.x) {
                int pid_m, pid_n;
                tile_to_mn(tile_idx, num_m, num_n, GROUP_M, pid_m, pid_n);
                int m_off = pid_m * BM;
                int n2_off = pid_n * (2 * BN);
                for (int ki = 0; ki < num_k; ++ki) {
                    int k_off = ki * BK;
                    mbar_wait(&mbar_empty[stage], empty_phase);
                    uint8_t* dst_a = smem_stages + stage * STAGE_BYTES;
                    mbar_arrive_expect_tx(&mbar_full[stage], STAGE_BYTES);
                    tma_load_3d_hint(dst_a,                 &tmap_eo,  &mbar_full[stage], k_off, m_off,  0, L2_EVICT_LAST);
                    tma_load_3d_hint(dst_a + STAGE_A_BYTES, &tmap_w13, &mbar_full[stage], k_off, n2_off, 0, L2_EVICT_LAST);
                    if (++stage == NUM_STAGES) { stage = 0; empty_phase ^= 1; }

                    mbar_wait(&mbar_empty[stage], empty_phase);
                    dst_a = smem_stages + stage * STAGE_BYTES;
                    mbar_arrive_expect_tx(&mbar_full[stage], STAGE_BYTES);
                    tma_load_3d_hint(dst_a,                 &tmap_eo,  &mbar_full[stage], k_off, m_off,  1, L2_EVICT_LAST);
                    tma_load_3d_hint(dst_a + STAGE_A_BYTES, &tmap_w13, &mbar_full[stage], k_off, n2_off, 1, L2_EVICT_LAST);
                    if (++stage == NUM_STAGES) { stage = 0; empty_phase ^= 1; }
                }
            }
        }
    } else {
        warpgroup_reg_alloc<232>();
        const int c_wg = wg_idx - 1;
        const int warp_in_wg = tid_in_wg >> 5;
        const int lane_id = tid_in_wg & 31;
        const int r0 = warp_in_wg * 16 + (lane_id >> 2);
        const int r1 = r0 + 8;
        const int col_pair = lane_id & 3;
        const uint32_t wg_bar_id = c_wg + 1;

        half* my_he_smem = reinterpret_cast<half*>(smem_out + c_wg * OUT_WG_BYTES);
        half* my_ho_smem = my_he_smem + 64 * 64;

        int stage = 0;
        uint32_t full_phase = 0;
        bool has_pending_store = false;

        for (int tile_idx = blockIdx.x; tile_idx < total_tiles; tile_idx += gridDim.x) {
            int pid_m, pid_n;
            tile_to_mn(tile_idx, num_m, num_n, GROUP_M, pid_m, pid_n);
            int m_off = pid_m * BM + c_wg * 64;
            int n_off = pid_n * BN;

            float d_e[64], d_o[64];
            int p1 = -1;
            wgmma_fence();
            for (int ki = 0; ki < num_k; ++ki) {
                int s_e = stage;
                mbar_wait(&mbar_full[s_e], full_phase);
                if (++stage == NUM_STAGES) { stage = 0; full_phase ^= 1; }
                uint32_t a_e_addr = smem_u32(smem_stages + s_e * STAGE_BYTES + c_wg * 64 * BK * 2);
                uint32_t b_e_addr = smem_u32(smem_stages + s_e * STAGE_BYTES + STAGE_A_BYTES);
                wgmma128_k64_step(d_e, a_e_addr, b_e_addr, ki == 0);
                wgmma_commit();
                if (p1 >= 0) { wgmma_wait<1>(); if (tid_in_wg == 0) mbar_arrive(&mbar_empty[p1]); }
                p1 = s_e;

                int s_o = stage;
                mbar_wait(&mbar_full[s_o], full_phase);
                if (++stage == NUM_STAGES) { stage = 0; full_phase ^= 1; }
                uint32_t a_o_addr = smem_u32(smem_stages + s_o * STAGE_BYTES + c_wg * 64 * BK * 2);
                uint32_t b_o_addr = smem_u32(smem_stages + s_o * STAGE_BYTES + STAGE_A_BYTES);
                wgmma128_k64_step(d_o, a_o_addr, b_o_addr, ki == 0);
                wgmma_commit();
                wgmma_wait<1>();
                if (tid_in_wg == 0) mbar_arrive(&mbar_empty[p1]);
                p1 = s_o;
            }
            wgmma_wait<0>();
            if (tid_in_wg == 0 && p1 >= 0) mbar_arrive(&mbar_empty[p1]);

            if (has_pending_store) {
                if (tid_in_wg == 0) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
                asm volatile("bar.sync %0, 128;\n" :: "r"(wg_bar_id) : "memory");
            }

            constexpr float HALF_INV_S2 = 0.35355339059327373f;
            constexpr float C_OUT       = 0.17677669529663687f;
            const int swz0 = (r0 & 7) << 3;
            const int swz1 = (r1 & 7) << 3;

            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                int c = k * 4 + col_pair;
                float s1u0 = d_e[4*k+0] + d_o[4*k+0], s1v0 = d_e[4*k+0] - d_o[4*k+0];
                float s2u0 = d_e[4*k+1] + d_o[4*k+1], s2v0 = d_e[4*k+1] - d_o[4*k+1];
                float s1u1 = d_e[4*k+2] + d_o[4*k+2], s1v1 = d_e[4*k+2] - d_o[4*k+2];
                float s2u1 = d_e[4*k+3] + d_o[4*k+3], s2v1 = d_e[4*k+3] - d_o[4*k+3];

                float t0 = fast_tanh_f32(s1u0 * HALF_INV_S2);
                float t1 = fast_tanh_f32(s1v0 * HALF_INV_S2);
                float t2 = fast_tanh_f32(s1u1 * HALF_INV_S2);
                float t3 = fast_tanh_f32(s1v1 * HALF_INV_S2);

                float pu0 = s1u0 * s2u0, pv0 = s1v0 * s2v0;
                float pu1 = s1u1 * s2u1, pv1 = s1v1 * s2v1;
                float hu0 = __fmaf_rn(pu0, t0, pu0), hv0 = __fmaf_rn(pv0, t1, pv0);
                float hu1 = __fmaf_rn(pu1, t2, pu1), hv1 = __fmaf_rn(pv1, t3, pv1);

                int idx0 = r0 * 64 + (c ^ swz0);
                int idx1 = r1 * 64 + (c ^ swz1);
                my_he_smem[idx0] = __float2half_rn((hu0 + hv0) * C_OUT);
                my_ho_smem[idx0] = __float2half_rn((hu0 - hv0) * C_OUT);
                my_he_smem[idx1] = __float2half_rn((hu1 + hv1) * C_OUT);
                my_ho_smem[idx1] = __float2half_rn((hu1 - hv1) * C_OUT);
            }

            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            asm volatile("bar.sync %0, 128;\n" :: "r"(wg_bar_id) : "memory");
            if (tid_in_wg == 0) {
                tma_store_3d_hint(&tmap_h, my_he_smem, n_off, m_off, 0, L2_EVICT_FIRST);
                tma_store_3d_hint(&tmap_h, my_ho_smem, n_off, m_off, 1, L2_EVICT_FIRST);
                asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
            }
            has_pending_store = true;
        }
        if (has_pending_store && tid_in_wg == 0) {
            asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        }
    }
}

// ============================================================================
// 2. HOPPER sm_90a WGMMA FUSED Z2 DUAL-GEMM + HADAMARD-SWIGLU BWD INTERMEDIATES
// ============================================================================
template <int NUM_STAGES, int GROUP_M>
__global__ void __launch_bounds__(384, 1) z2_wgmma_swiglu_bwd_kernel(
    const __grid_constant__ CUtensorMap tmap_eo,
    const __grid_constant__ CUtensorMap tmap_w13,
    const __grid_constant__ CUtensorMap tmap_dh,
    const __grid_constant__ CUtensorMap tmap_d13,
    int T, int N, int K
) {
    constexpr int BM = 128, BN = 64, BK = 64;
    constexpr int STAGE_A_BYTES = BM * BK * 2;
    constexpr int STAGE_B_BYTES = (2 * BN) * BK * 2;
    constexpr int STAGE_BYTES   = STAGE_A_BYTES + STAGE_B_BYTES;
    constexpr int DH_STAGES     = 2;
    constexpr int DH_BYTES      = 2 * BM * BN * 2;
    constexpr int OUT_WG_BYTES  = 2 * 64 * 64 * 2;

    extern __shared__ __align__(1024) uint8_t smem_raw[];
    uint8_t* smem_stages    = smem_raw;
    uint8_t* smem_dh        = smem_stages + NUM_STAGES * STAGE_BYTES;
    uint8_t* smem_out       = smem_dh + DH_STAGES * DH_BYTES;
    uint64_t* mbar_full     = reinterpret_cast<uint64_t*>(smem_out + 2 * OUT_WG_BYTES);
    uint64_t* mbar_empty    = mbar_full + NUM_STAGES;
    uint64_t* mbar_dh_full  = mbar_empty + NUM_STAGES;
    uint64_t* mbar_dh_empty = mbar_dh_full + DH_STAGES;

    const int tid = threadIdx.x;
    const int wg_idx = tid >> 7;
    const int tid_in_wg = tid & 127;

    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < NUM_STAGES; ++s) {
            mbar_init(&mbar_full[s], 1);
            mbar_init(&mbar_empty[s], 2);
        }
        #pragma unroll
        for (int s = 0; s < DH_STAGES; ++s) {
            mbar_init(&mbar_dh_full[s], 1);
            mbar_init(&mbar_dh_empty[s], 2);
        }
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();

    const int num_m = (T + BM - 1) / BM;
    const int num_n = N / BN;
    const int total_tiles = num_m * num_n;
    const int num_k = K / BK;

    if (wg_idx == 0) {
        warpgroup_reg_dealloc<40>();
        if (tid == 0) {
            int stage = 0;
            uint32_t empty_phase = 1;
            int dh_stage = 0;
            uint32_t dh_empty_phase = 1;
            for (int tile_idx = blockIdx.x; tile_idx < total_tiles; tile_idx += gridDim.x) {
                int pid_m, pid_n;
                tile_to_mn(tile_idx, num_m, num_n, GROUP_M, pid_m, pid_n);
                int m_off = pid_m * BM;
                int n_off = pid_n * BN;
                int n2_off = pid_n * (2 * BN);

                mbar_wait(&mbar_dh_empty[dh_stage], dh_empty_phase);
                uint8_t* dh_dst = smem_dh + dh_stage * DH_BYTES;
                mbar_arrive_expect_tx(&mbar_dh_full[dh_stage], DH_BYTES);
                tma_load_3d_hint(dh_dst,               &tmap_dh, &mbar_dh_full[dh_stage], n_off, m_off, 0, L2_EVICT_FIRST);
                tma_load_3d_hint(dh_dst + BM * BN * 2, &tmap_dh, &mbar_dh_full[dh_stage], n_off, m_off, 1, L2_EVICT_FIRST);
                if (++dh_stage == DH_STAGES) { dh_stage = 0; dh_empty_phase ^= 1; }

                for (int ki = 0; ki < num_k; ++ki) {
                    int k_off = ki * BK;
                    mbar_wait(&mbar_empty[stage], empty_phase);
                    uint8_t* dst_a = smem_stages + stage * STAGE_BYTES;
                    mbar_arrive_expect_tx(&mbar_full[stage], STAGE_BYTES);
                    tma_load_3d_hint(dst_a,                 &tmap_eo,  &mbar_full[stage], k_off, m_off,  0, L2_EVICT_LAST);
                    tma_load_3d_hint(dst_a + STAGE_A_BYTES, &tmap_w13, &mbar_full[stage], k_off, n2_off, 0, L2_EVICT_LAST);
                    if (++stage == NUM_STAGES) { stage = 0; empty_phase ^= 1; }

                    mbar_wait(&mbar_empty[stage], empty_phase);
                    dst_a = smem_stages + stage * STAGE_BYTES;
                    mbar_arrive_expect_tx(&mbar_full[stage], STAGE_BYTES);
                    tma_load_3d_hint(dst_a,                 &tmap_eo,  &mbar_full[stage], k_off, m_off,  1, L2_EVICT_LAST);
                    tma_load_3d_hint(dst_a + STAGE_A_BYTES, &tmap_w13, &mbar_full[stage], k_off, n2_off, 1, L2_EVICT_LAST);
                    if (++stage == NUM_STAGES) { stage = 0; empty_phase ^= 1; }
                }
            }
        }
    } else {
        warpgroup_reg_alloc<232>();
        const int c_wg = wg_idx - 1;
        const int warp_in_wg = tid_in_wg >> 5;
        const int lane_id = tid_in_wg & 31;
        const int r0 = warp_in_wg * 16 + (lane_id >> 2);
        const int r1 = r0 + 8;
        const int col_pair = lane_id & 3;
        const uint32_t wg_bar_id = c_wg + 1;

        half* my_lo = reinterpret_cast<half*>(smem_out + c_wg * OUT_WG_BYTES);
        half* my_hi = my_lo + 64 * 64;

        int stage = 0;
        uint32_t full_phase = 0;
        int dh_stage = 0;
        uint32_t dh_full_phase = 0;
        bool has_pending_store = false;

        for (int tile_idx = blockIdx.x; tile_idx < total_tiles; tile_idx += gridDim.x) {
            int pid_m, pid_n;
            tile_to_mn(tile_idx, num_m, num_n, GROUP_M, pid_m, pid_n);
            int m_off = pid_m * BM + c_wg * 64;
            int n2_off = pid_n * (2 * BN);

            float d_e[64], d_o[64];
            int p1 = -1;
            wgmma_fence();
            for (int ki = 0; ki < num_k; ++ki) {
                int s_e = stage;
                mbar_wait(&mbar_full[s_e], full_phase);
                if (++stage == NUM_STAGES) { stage = 0; full_phase ^= 1; }
                uint32_t a_e_addr = smem_u32(smem_stages + s_e * STAGE_BYTES + c_wg * 64 * BK * 2);
                uint32_t b_e_addr = smem_u32(smem_stages + s_e * STAGE_BYTES + STAGE_A_BYTES);
                wgmma128_k64_step(d_e, a_e_addr, b_e_addr, ki == 0);
                wgmma_commit();
                if (p1 >= 0) { wgmma_wait<1>(); if (tid_in_wg == 0) mbar_arrive(&mbar_empty[p1]); }
                p1 = s_e;

                int s_o = stage;
                mbar_wait(&mbar_full[s_o], full_phase);
                if (++stage == NUM_STAGES) { stage = 0; full_phase ^= 1; }
                uint32_t a_o_addr = smem_u32(smem_stages + s_o * STAGE_BYTES + c_wg * 64 * BK * 2);
                uint32_t b_o_addr = smem_u32(smem_stages + s_o * STAGE_BYTES + STAGE_A_BYTES);
                wgmma128_k64_step(d_o, a_o_addr, b_o_addr, ki == 0);
                wgmma_commit();
                wgmma_wait<1>();
                if (tid_in_wg == 0) mbar_arrive(&mbar_empty[p1]);
                p1 = s_o;
            }
            wgmma_wait<0>();
            if (tid_in_wg == 0 && p1 >= 0) mbar_arrive(&mbar_empty[p1]);

            int cur_dh = dh_stage;
            mbar_wait(&mbar_dh_full[cur_dh], dh_full_phase);
            if (++dh_stage == DH_STAGES) { dh_stage = 0; dh_full_phase ^= 1; }

            if (has_pending_store) {
                if (tid_in_wg == 0) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
                asm volatile("bar.sync %0, 128;\n" :: "r"(wg_bar_id) : "memory");
            }

            const half* my_dhe_smem = reinterpret_cast<const half*>(smem_dh + cur_dh * DH_BYTES) + c_wg * 64 * 64;
            const half* my_dho_smem = reinterpret_cast<const half*>(smem_dh + cur_dh * DH_BYTES + BM * BN * 2) + c_wg * 64 * 64;

            constexpr float HALF_INV_S2 = 0.35355339059327373f;
            constexpr float C_DX1       = 0.17677669529663687f;
            constexpr float C_DG        = 0.5f;
            const int swz0 = (r0 & 7) << 3;
            const int swz1 = (r1 & 7) << 3;
            __half2 saved_o0[16], saved_o1[16];

            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                int c = k * 4 + col_pair;
                int dh_idx0 = r0 * 64 + (c ^ swz0);
                int dh_idx1 = r1 * 64 + (c ^ swz1);
                float dhe0 = __half2float(my_dhe_smem[dh_idx0]);
                float dho0 = __half2float(my_dho_smem[dh_idx0]);
                float dhe1 = __half2float(my_dhe_smem[dh_idx1]);
                float dho1 = __half2float(my_dho_smem[dh_idx1]);

                float s1u0 = d_e[4*k+0] + d_o[4*k+0], s1v0 = d_e[4*k+0] - d_o[4*k+0];
                float s2u0 = d_e[4*k+1] + d_o[4*k+1], s2v0 = d_e[4*k+1] - d_o[4*k+1];
                float s1u1 = d_e[4*k+2] + d_o[4*k+2], s1v1 = d_e[4*k+2] - d_o[4*k+2];
                float s2u1 = d_e[4*k+3] + d_o[4*k+3], s2v1 = d_e[4*k+3] - d_o[4*k+3];

                float hxu0 = s1u0 * HALF_INV_S2, hxv0 = s1v0 * HALF_INV_S2;
                float hxu1 = s1u1 * HALF_INV_S2, hxv1 = s1v1 * HALF_INV_S2;
                float tu0 = fast_tanh_f32(hxu0), tv0 = fast_tanh_f32(hxv0);
                float tu1 = fast_tanh_f32(hxu1), tv1 = fast_tanh_f32(hxv1);

                float sdu0 = dhe0 + dho0, sdv0 = dhe0 - dho0;
                float optu0 = 1.0f + tu0, omtu0 = 1.0f - tu0;
                float optv0 = 1.0f + tv0, omtv0 = 1.0f - tv0;
                float dx1u0 = (sdu0 * s2u0) * (optu0 * __fmaf_rn(hxu0, omtu0, 1.0f));
                float dx1v0 = (sdv0 * s2v0) * (optv0 * __fmaf_rn(hxv0, omtv0, 1.0f));
                float dgu0  = sdu0 * (hxu0 * optu0);
                float dgv0  = sdv0 * (hxv0 * optv0);
                __half2 p_e0 = __floats2half2_rn((dx1u0 + dx1v0) * C_DX1, (dgu0 + dgv0) * C_DG);
                saved_o0[k]  = __floats2half2_rn((dx1u0 - dx1v0) * C_DX1, (dgu0 - dgv0) * C_DG);

                float sdu1 = dhe1 + dho1, sdv1 = dhe1 - dho1;
                float optu1 = 1.0f + tu1, omtu1 = 1.0f - tu1;
                float optv1 = 1.0f + tv1, omtv1 = 1.0f - tv1;
                float dx1u1 = (sdu1 * s2u1) * (optu1 * __fmaf_rn(hxu1, omtu1, 1.0f));
                float dx1v1 = (sdv1 * s2v1) * (optv1 * __fmaf_rn(hxv1, omtv1, 1.0f));
                float dgu1  = sdu1 * (hxu1 * optu1);
                float dgv1  = sdv1 * (hxv1 * optv1);
                __half2 p_e1 = __floats2half2_rn((dx1u1 + dx1v1) * C_DX1, (dgu1 + dgv1) * C_DG);
                saved_o1[k]  = __floats2half2_rn((dx1u1 - dx1v1) * C_DX1, (dgu1 - dgv1) * C_DG);

                int c2_local = (k < 8) ? (2 * c) : (2 * c - 64);
                half* dst = (k < 8) ? my_lo : my_hi;
                *reinterpret_cast<__half2*>(&dst[r0 * 64 + (c2_local ^ swz0)]) = p_e0;
                *reinterpret_cast<__half2*>(&dst[r1 * 64 + (c2_local ^ swz1)]) = p_e1;
            }
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            asm volatile("bar.sync %0, 128;\n" :: "r"(wg_bar_id) : "memory");
            if (tid_in_wg == 0) {
                mbar_arrive(&mbar_dh_empty[cur_dh]);
                tma_store_3d_hint(&tmap_d13, my_lo, n2_off,      m_off, 0, L2_EVICT_FIRST);
                tma_store_3d_hint(&tmap_d13, my_hi, n2_off + 64, m_off, 0, L2_EVICT_FIRST);
                asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
                asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
            }
            asm volatile("bar.sync %0, 128;\n" :: "r"(wg_bar_id) : "memory");
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                int c = k * 4 + col_pair;
                int c2_local = (k < 8) ? (2 * c) : (2 * c - 64);
                half* dst = (k < 8) ? my_lo : my_hi;
                *reinterpret_cast<__half2*>(&dst[r0 * 64 + (c2_local ^ swz0)]) = saved_o0[k];
                *reinterpret_cast<__half2*>(&dst[r1 * 64 + (c2_local ^ swz1)]) = saved_o1[k];
            }
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            asm volatile("bar.sync %0, 128;\n" :: "r"(wg_bar_id) : "memory");
            if (tid_in_wg == 0) {
                tma_store_3d_hint(&tmap_d13, my_lo, n2_off,      m_off, 1, L2_EVICT_FIRST);
                tma_store_3d_hint(&tmap_d13, my_hi, n2_off + 64, m_off, 1, L2_EVICT_FIRST);
                asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
            }
            has_pending_store = true;
        }
        if (has_pending_store && tid_in_wg == 0) {
            asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        }
    }
}

// ============================================================================
// 3. FUSED WEIGHT PACK-CAST & GRAD UNPACK-CAST KERNELS (FP32 & FP16 weights)
// ============================================================================
template <typename TWeight>
__device__ __forceinline__ uint2 load4_to_half4(const TWeight* p);

template <>
__device__ __forceinline__ uint2 load4_to_half4<float>(const float* p) {
    float4 v = *reinterpret_cast<const float4*>(p);
    __half2 h0 = __floats2half2_rn(v.x, v.y);
    __half2 h1 = __floats2half2_rn(v.z, v.w);
    uint2 r;
    r.x = *reinterpret_cast<uint32_t*>(&h0);
    r.y = *reinterpret_cast<uint32_t*>(&h1);
    return r;
}

template <>
__device__ __forceinline__ uint2 load4_to_half4<half>(const half* p) {
    return *reinterpret_cast<const uint2*>(p);
}

template <typename TWeight>
__device__ __forceinline__ void store_half4_to(TWeight* p, uint2 u);

template <>
__device__ __forceinline__ void store_half4_to<float>(float* p, uint2 u) {
    float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
    float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
    *reinterpret_cast<float4*>(p) = make_float4(f0.x, f0.y, f1.x, f1.y);
}

template <>
__device__ __forceinline__ void store_half4_to<half>(half* p, uint2 u) {
    *reinterpret_cast<uint2*>(p) = u;
}

template <typename TWeight>
__global__ void pack_w13_interleaved_kernel(
    const TWeight* __restrict__ w1e, const TWeight* __restrict__ w2e,
    const TWeight* __restrict__ w1o, const TWeight* __restrict__ w2o,
    half* __restrict__ out, int N, int K
) {
    int total_vec = (N * K) >> 2;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_vec) return;
    int elem = idx << 2;
    int row = elem / K;
    int col = elem - row * K;
    int64_t o1 = (int64_t)(2 * row + 0) * K + col;
    int64_t o2 = (int64_t)(2 * row + 1) * K + col;
    int64_t s_off = (int64_t)2 * N * K;
    *reinterpret_cast<uint2*>(&out[o1])         = load4_to_half4(w1e + elem);
    *reinterpret_cast<uint2*>(&out[o2])         = load4_to_half4(w2e + elem);
    *reinterpret_cast<uint2*>(&out[s_off + o1]) = load4_to_half4(w1o + elem);
    *reinterpret_cast<uint2*>(&out[s_off + o2]) = load4_to_half4(w2o + elem);
}

template <typename TWeight>
__global__ void unpack_dw13_split_kernel(
    const half* __restrict__ dw13_e, const half* __restrict__ dw13_o,
    TWeight* __restrict__ dw1e, TWeight* __restrict__ dw2e,
    TWeight* __restrict__ dw1o, TWeight* __restrict__ dw2o,
    int N, int K
) {
    int total_vec = (N * K) >> 2;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_vec) return;
    int elem = idx << 2;
    int row = elem / K;
    int col = elem - row * K;
    int64_t o1 = (int64_t)(2 * row + 0) * K + col;
    int64_t o2 = (int64_t)(2 * row + 1) * K + col;
    store_half4_to(dw1e + elem, *reinterpret_cast<const uint2*>(&dw13_e[o1]));
    store_half4_to(dw2e + elem, *reinterpret_cast<const uint2*>(&dw13_e[o2]));
    store_half4_to(dw1o + elem, *reinterpret_cast<const uint2*>(&dw13_o[o1]));
    store_half4_to(dw2o + elem, *reinterpret_cast<const uint2*>(&dw13_o[o2]));
}

template <typename TWeight>
__global__ void pack_pair_kernel(
    const TWeight* __restrict__ we, const TWeight* __restrict__ wo,
    half* __restrict__ out, int total_elems
) {
    int total_vec = total_elems >> 2;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_vec) return;
    int elem = idx << 2;
    *reinterpret_cast<uint2*>(&out[elem])               = load4_to_half4(we + elem);
    *reinterpret_cast<uint2*>(&out[total_elems + elem]) = load4_to_half4(wo + elem);
}

template <typename TWeight>
__global__ void unpack_pair_split_kernel(
    const half* __restrict__ dwe_h, const half* __restrict__ dwo_h,
    TWeight* __restrict__ dwe, TWeight* __restrict__ dwo, int total_elems
) {
    int total_vec = total_elems >> 2;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_vec) return;
    int elem = idx << 2;
    store_half4_to(dwe + elem, *reinterpret_cast<const uint2*>(&dwe_h[elem]));
    store_half4_to(dwo + elem, *reinterpret_cast<const uint2*>(&dwo_h[elem]));
}

template <typename TWeight>
__global__ void pack_qkv_kernel(
    const TWeight* __restrict__ wqe, const TWeight* __restrict__ wke, const TWeight* __restrict__ wve,
    const TWeight* __restrict__ wqo, const TWeight* __restrict__ wko, const TWeight* __restrict__ wvo,
    half* __restrict__ out, int Nq, int Nk, int Nv, int K
) {
    int Ntot = Nq + Nk + Nv;
    int total_vec = (Ntot * K) >> 2;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_vec) return;
    int elem = idx << 2;
    int row = elem / K;
    int col = elem - row * K;
    const TWeight* pe; const TWeight* po;
    if (row < Nq) {
        pe = wqe + row * K + col; po = wqo + row * K + col;
    } else if (row < Nq + Nk) {
        int r = row - Nq;
        pe = wke + r * K + col; po = wko + r * K + col;
    } else {
        int r = row - Nq - Nk;
        pe = wve + r * K + col; po = wvo + r * K + col;
    }
    int64_t s_off = (int64_t)Ntot * K;
    *reinterpret_cast<uint2*>(&out[elem])         = load4_to_half4(pe);
    *reinterpret_cast<uint2*>(&out[s_off + elem]) = load4_to_half4(po);
}

template <typename TWeight>
__global__ void unpack_qkv_split_kernel(
    const half* __restrict__ dw_e, const half* __restrict__ dw_o,
    TWeight* __restrict__ dwqe, TWeight* __restrict__ dwke, TWeight* __restrict__ dwve,
    TWeight* __restrict__ dwqo, TWeight* __restrict__ dwko, TWeight* __restrict__ dwvo,
    int Nq, int Nk, int Nv, int K
) {
    int Ntot = Nq + Nk + Nv;
    int total_vec = (Ntot * K) >> 2;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_vec) return;
    int elem = idx << 2;
    int row = elem / K;
    int col = elem - row * K;
    uint2 ue = *reinterpret_cast<const uint2*>(&dw_e[elem]);
    uint2 uo = *reinterpret_cast<const uint2*>(&dw_o[elem]);
    if (row < Nq) {
        store_half4_to(dwqe + row * K + col, ue);
        store_half4_to(dwqo + row * K + col, uo);
    } else if (row < Nq + Nk) {
        int r = row - Nq;
        store_half4_to(dwke + r * K + col, ue);
        store_half4_to(dwko + r * K + col, uo);
    } else {
        int r = row - Nq - Nk;
        store_half4_to(dwve + r * K + col, ue);
        store_half4_to(dwvo + r * K + col, uo);
    }
}

static CUtensorMap make_tmap_3d_fp16(
    const void* ptr, uint64_t d0, uint64_t d1, uint64_t d2, uint32_t b0, uint32_t b1,
    CUtensorMapL2promotion l2p
) {
    CUtensorMap tmap;
    uint64_t globalDim[3] = {d0, d1, d2};
    uint64_t globalStrides[2] = {d0 * 2, d1 * d0 * 2};
    uint32_t boxDim[3] = {b0, b1, 1};
    uint32_t elemStrides[3] = {1, 1, 1};
    cuTensorMapEncodeTiled(
        &tmap, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 3, const_cast<void*>(ptr),
        globalDim, globalStrides, boxDim, elemStrides,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
        l2p, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
    );
    return tmap;
}

static void init_smem_attrs() {
    static std::once_flag flag;
    std::call_once(flag, []() {
        size_t fwd_smem = 6 * 32768 + 32768 + 1024;
        size_t bwd_smem = 4 * 32768 + 2 * 32768 + 32768 + 1024;
        cudaFuncSetAttribute(&z2_wgmma_swiglu_fwd_kernel<6, 8>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)fwd_smem);
        cudaFuncSetAttribute(&z2_wgmma_swiglu_bwd_kernel<4, 8>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bwd_smem);
    });
}

extern "C" {

int z2_sm90_init() {
    init_smem_attrs();
    return 0;
}

int z2_sm90_swiglu_fwd(const void* eo, const void* w13_int, void* h_eo, int T, int N, int K, cudaStream_t stream) {
    if (T <= 0) return 0;
    init_smem_attrs();
    CUtensorMap tmap_eo  = make_tmap_3d_fp16(eo,      K, T, 2, 64, 128, CU_TENSOR_MAP_L2_PROMOTION_L2_128B);
    CUtensorMap tmap_w13 = make_tmap_3d_fp16(w13_int, K, 2*N, 2, 64, 128, CU_TENSOR_MAP_L2_PROMOTION_L2_128B);
    CUtensorMap tmap_h   = make_tmap_3d_fp16(h_eo,    N, T, 2, 64, 64,  CU_TENSOR_MAP_L2_PROMOTION_NONE);
    int grid_x = std::min(132, ((T + 127) / 128) * (N / 64));
    size_t smem = 6 * 32768 + 32768 + 1024;
    z2_wgmma_swiglu_fwd_kernel<6, 8><<<grid_x, 384, smem, stream>>>(tmap_eo, tmap_w13, tmap_h, T, N, K);
    return (int)cudaGetLastError();
}

int z2_sm90_swiglu_bwd(const void* eo, const void* w13_int, const void* dh_eo, void* d13_eo, int T, int N, int K, cudaStream_t stream) {
    if (T <= 0) return 0;
    init_smem_attrs();
    CUtensorMap tmap_eo  = make_tmap_3d_fp16(eo,      K, T, 2, 64, 128, CU_TENSOR_MAP_L2_PROMOTION_L2_128B);
    CUtensorMap tmap_w13 = make_tmap_3d_fp16(w13_int, K, 2*N, 2, 64, 128, CU_TENSOR_MAP_L2_PROMOTION_L2_128B);
    CUtensorMap tmap_dh  = make_tmap_3d_fp16(dh_eo,   N, T, 2, 64, 128, CU_TENSOR_MAP_L2_PROMOTION_NONE);
    CUtensorMap tmap_d13 = make_tmap_3d_fp16(d13_eo,  2*N, T, 2, 64, 64, CU_TENSOR_MAP_L2_PROMOTION_NONE);
    int grid_x = std::min(132, ((T + 127) / 128) * (N / 64));
    size_t smem = 4 * 32768 + 2 * 32768 + 32768 + 1024;
    z2_wgmma_swiglu_bwd_kernel<4, 8><<<grid_x, 384, smem, stream>>>(tmap_eo, tmap_w13, tmap_dh, tmap_d13, T, N, K);
    return (int)cudaGetLastError();
}

int z2_sm90_pack_w13(const void* w1e, const void* w2e, const void* w1o, const void* w2o, void* out, int N, int K, int is_fp32, cudaStream_t stream) {
    int total_vec = (N * K) >> 2;
    int blocks = (total_vec + 255) / 256;
    if (is_fp32) pack_w13_interleaved_kernel<float><<<blocks, 256, 0, stream>>>((const float*)w1e, (const float*)w2e, (const float*)w1o, (const float*)w2o, (half*)out, N, K);
    else         pack_w13_interleaved_kernel<half> <<<blocks, 256, 0, stream>>>((const half*)w1e,  (const half*)w2e,  (const half*)w1o,  (const half*)w2o,  (half*)out, N, K);
    return (int)cudaGetLastError();
}

int z2_sm90_unpack_dw13_split(const void* dw13_e, const void* dw13_o, void* dw1e, void* dw2e, void* dw1o, void* dw2o, int N, int K, int is_fp32, cudaStream_t stream) {
    int total_vec = (N * K) >> 2;
    int blocks = (total_vec + 255) / 256;
    if (is_fp32) unpack_dw13_split_kernel<float><<<blocks, 256, 0, stream>>>((const half*)dw13_e, (const half*)dw13_o, (float*)dw1e, (float*)dw2e, (float*)dw1o, (float*)dw2o, N, K);
    else         unpack_dw13_split_kernel<half> <<<blocks, 256, 0, stream>>>((const half*)dw13_e, (const half*)dw13_o, (half*)dw1e,  (half*)dw2e,  (half*)dw1o,  (half*)dw2o,  N, K);
    return (int)cudaGetLastError();
}

int z2_sm90_pack_pair(const void* we, const void* wo, void* out, int total_elems, int is_fp32, cudaStream_t stream) {
    int total_vec = total_elems >> 2;
    int blocks = (total_vec + 255) / 256;
    if (is_fp32) pack_pair_kernel<float><<<blocks, 256, 0, stream>>>((const float*)we, (const float*)wo, (half*)out, total_elems);
    else         pack_pair_kernel<half> <<<blocks, 256, 0, stream>>>((const half*)we,  (const half*)wo,  (half*)out, total_elems);
    return (int)cudaGetLastError();
}

int z2_sm90_unpack_pair_split(const void* dwe_h, const void* dwo_h, void* dwe, void* dwo, int total_elems, int is_fp32, cudaStream_t stream) {
    int total_vec = total_elems >> 2;
    int blocks = (total_vec + 255) / 256;
    if (is_fp32) unpack_pair_split_kernel<float><<<blocks, 256, 0, stream>>>((const half*)dwe_h, (const half*)dwo_h, (float*)dwe, (float*)dwo, total_elems);
    else         unpack_pair_split_kernel<half> <<<blocks, 256, 0, stream>>>((const half*)dwe_h, (const half*)dwo_h, (half*)dwe,  (half*)dwo,  total_elems);
    return (int)cudaGetLastError();
}

int z2_sm90_pack_qkv(
    const void* wqe, const void* wke, const void* wve,
    const void* wqo, const void* wko, const void* wvo,
    void* out, int Nq, int Nk, int Nv, int K, int is_fp32, cudaStream_t stream
) {
    int total_vec = ((Nq + Nk + Nv) * K) >> 2;
    int blocks = (total_vec + 255) / 256;
    if (is_fp32) pack_qkv_kernel<float><<<blocks, 256, 0, stream>>>((const float*)wqe, (const float*)wke, (const float*)wve, (const float*)wqo, (const float*)wko, (const float*)wvo, (half*)out, Nq, Nk, Nv, K);
    else         pack_qkv_kernel<half> <<<blocks, 256, 0, stream>>>((const half*)wqe,  (const half*)wke,  (const half*)wve,  (const half*)wqo,  (const half*)wko,  (const half*)wvo,  (half*)out, Nq, Nk, Nv, K);
    return (int)cudaGetLastError();
}

int z2_sm90_unpack_qkv_split(
    const void* dw_e, const void* dw_o,
    void* dwqe, void* dwke, void* dwve,
    void* dwqo, void* dwko, void* dwvo,
    int Nq, int Nk, int Nv, int K, int is_fp32, cudaStream_t stream
) {
    int total_vec = ((Nq + Nk + Nv) * K) >> 2;
    int blocks = (total_vec + 255) / 256;
    if (is_fp32) unpack_qkv_split_kernel<float><<<blocks, 256, 0, stream>>>((const half*)dw_e, (const half*)dw_o, (float*)dwqe, (float*)dwke, (float*)dwve, (float*)dwqo, (float*)dwko, (float*)dwvo, Nq, Nk, Nv, K);
    else         unpack_qkv_split_kernel<half> <<<blocks, 256, 0, stream>>>((const half*)dw_e, (const half*)dw_o, (half*)dwqe,  (half*)dwke,  (half*)dwve,  (half*)dwqo,  (half*)dwko,  (half*)dwvo,  Nq, Nk, Nv, K);
    return (int)cudaGetLastError();
}

} // extern "C"
"""

_LIB: Optional[ctypes.CDLL] = None
_HOPPER_AVAILABLE: Optional[bool] = None


def _find_nvcc() -> Optional[str]:
    candidates = [
        os.environ.get("NVCC", ""),
        "/usr/local/cuda-13.4/bin/nvcc",
        "/usr/local/cuda/bin/nvcc",
        "nvcc",
    ]
    for path in candidates:
        if not path:
            continue
        if os.path.isfile(path) and os.access(path, os.X_OK):
            return path
        if path == "nvcc":
            try:
                out = subprocess.check_output(["which", "nvcc"], text=True).strip()
                if out:
                    return out
            except Exception:
                pass
    return None


def _load_sm90_lib() -> Optional[ctypes.CDLL]:
    global _LIB, _HOPPER_AVAILABLE
    if _HOPPER_AVAILABLE is not None:
        return _LIB
    if not torch.cuda.is_available():
        _HOPPER_AVAILABLE = False
        return None
    major, minor = torch.cuda.get_device_capability()
    if (major, minor) != (9, 0):
        _HOPPER_AVAILABLE = False
        return None
    nvcc = _find_nvcc()
    if nvcc is None:
        _HOPPER_AVAILABLE = False
        return None

    h = hashlib.sha256(_CUDA_SOURCE.encode("utf-8")).hexdigest()[:16]
    cache_root = os.environ.get("KATAGO_CUDA_CACHE_DIR", tempfile.gettempdir())
    cache_dir = os.path.join(cache_root, "katago_sm90_swiglu_cache")
    os.makedirs(cache_dir, exist_ok=True)
    so_path = os.path.join(cache_dir, f"libz2_sm90_swiglu_{h}.so")
    if not os.path.isfile(so_path):
        lock_path = os.path.join(cache_dir, f".build_{h}.lock")
        with open(lock_path, "w") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            if not os.path.isfile(so_path):
                cu_path = os.path.join(cache_dir, f"z2_sm90_swiglu_{h}.cu")
                tmp_so = so_path + f".tmp.{os.getpid()}"
                with open(cu_path, "w", encoding="utf-8") as f:
                    f.write(_CUDA_SOURCE)
                cmd = [
                    nvcc,
                    "-O3",
                    "-std=c++17",
                    "-gencode=arch=compute_90a,code=sm_90a",
                    "--shared",
                    "-Xcompiler",
                    "-fPIC",
                    cu_path,
                    "-o",
                    tmp_so,
                    "-lcuda",
                ]
                subprocess.check_call(cmd)
                os.replace(tmp_so, so_path)

    lib = ctypes.CDLL(so_path)
    lib.z2_sm90_init.argtypes = []
    lib.z2_sm90_init.restype = ctypes.c_int
    lib.z2_sm90_swiglu_fwd.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
    lib.z2_sm90_swiglu_fwd.restype = ctypes.c_int
    lib.z2_sm90_swiglu_bwd.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
    lib.z2_sm90_swiglu_bwd.restype = ctypes.c_int
    lib.z2_sm90_pack_w13.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
    lib.z2_sm90_pack_w13.restype = ctypes.c_int
    lib.z2_sm90_unpack_dw13_split.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
    lib.z2_sm90_unpack_dw13_split.restype = ctypes.c_int
    lib.z2_sm90_pack_pair.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
    lib.z2_sm90_pack_pair.restype = ctypes.c_int
    lib.z2_sm90_unpack_pair_split.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
    lib.z2_sm90_unpack_pair_split.restype = ctypes.c_int
    lib.z2_sm90_pack_qkv.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
    lib.z2_sm90_pack_qkv.restype = ctypes.c_int
    lib.z2_sm90_unpack_qkv_split.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
    lib.z2_sm90_unpack_qkv_split.restype = ctypes.c_int

    lib.z2_sm90_init()
    _LIB = lib
    _HOPPER_AVAILABLE = True
    return lib


REQUIRED_K_MULTIPLE = 32
REQUIRED_N_MULTIPLE = 64
HOPPER_K_MULTIPLE = 64
HOPPER_N_MULTIPLE = 64


def is_supported_shape(in_channels: int, ffn_channels: int) -> bool:
    return in_channels % REQUIRED_K_MULTIPLE == 0 and ffn_channels % REQUIRED_N_MULTIPLE == 0


def _is_hopper_swiglu_shape(in_channels: int, ffn_channels: int) -> bool:
    return in_channels % HOPPER_K_MULTIPLE == 0 and ffn_channels % HOPPER_N_MULTIPLE == 0


# ============================================================================
# Low-Overhead Implementation Helpers + torch.compile Custom Ops
#   - Eager mode calls *_impl directly (~3 us ctypes launch, zero custom_op
#     Python boxing overhead)
#   - torch.compile (torch.compiler.is_compiling()) traces through
#     @torch.library.custom_op for fullgraph=True & CUDA Graphs compatibility
# ============================================================================

def _raw_stream(device: torch.device) -> int:
    return torch._C._cuda_getCurrentRawStream(device.index if device.index is not None else torch.cuda.current_device())


def _z2_swiglu_wgmma_fwd_impl(
    eo: torch.Tensor,
    w1_e: torch.Tensor,
    w2_e: torch.Tensor,
    w1_o: torch.Tensor,
    w2_o: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    lib = _load_sm90_lib()
    assert lib is not None
    eo = eo.contiguous()
    w1_e = w1_e.contiguous()
    w2_e = w2_e.contiguous()
    w1_o = w1_o.contiguous()
    w2_o = w2_o.contiguous()
    t, k = eo.shape[1], eo.shape[2]
    n = w1_e.shape[0]
    w13_int = torch.empty((2, 2 * n, k), dtype=torch.float16, device=eo.device)
    h_eo = torch.empty((2, t, n), dtype=torch.float16, device=eo.device)
    stream = _raw_stream(eo.device)
    is_fp32 = 1 if w1_e.dtype == torch.float32 else 0
    err = lib.z2_sm90_pack_w13(
        w1_e.data_ptr(), w2_e.data_ptr(), w1_o.data_ptr(), w2_o.data_ptr(),
        w13_int.data_ptr(), n, k, is_fp32, stream,
    )
    if err != 0:
        raise RuntimeError(f"z2_sm90_pack_w13 failed: cudaError {err}")
    err = lib.z2_sm90_swiglu_fwd(eo.data_ptr(), w13_int.data_ptr(), h_eo.data_ptr(), t, n, k, stream)
    if err != 0:
        raise RuntimeError(f"z2_sm90_swiglu_fwd failed: cudaError {err}")
    return h_eo, w13_int


def _z2_swiglu_wgmma_bwd_inter_impl(
    eo: torch.Tensor, w13_int: torch.Tensor, dh_eo: torch.Tensor
) -> torch.Tensor:
    lib = _load_sm90_lib()
    assert lib is not None
    eo = eo.contiguous()
    w13_int = w13_int.contiguous()
    dh_eo = dh_eo.contiguous()
    t, k = eo.shape[1], eo.shape[2]
    n = w13_int.shape[1] // 2
    d13_eo = torch.empty((2, t, 2 * n), dtype=torch.float16, device=eo.device)
    stream = _raw_stream(eo.device)
    err = lib.z2_sm90_swiglu_bwd(
        eo.data_ptr(), w13_int.data_ptr(), dh_eo.data_ptr(), d13_eo.data_ptr(), t, n, k, stream
    )
    if err != 0:
        raise RuntimeError(f"z2_sm90_swiglu_bwd failed: cudaError {err}")
    return d13_eo


def _unpack_dw13_split_impl(
    dw13_e: torch.Tensor, dw13_o: torch.Tensor, out_fp32: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    lib = _load_sm90_lib()
    assert lib is not None
    dw13_e = dw13_e.contiguous()
    dw13_o = dw13_o.contiguous()
    n = dw13_e.shape[0] // 2
    k = dw13_e.shape[1]
    out_dtype = torch.float32 if out_fp32 else torch.float16
    dw1_e = torch.empty((n, k), dtype=out_dtype, device=dw13_e.device)
    dw2_e = torch.empty((n, k), dtype=out_dtype, device=dw13_e.device)
    dw1_o = torch.empty((n, k), dtype=out_dtype, device=dw13_e.device)
    dw2_o = torch.empty((n, k), dtype=out_dtype, device=dw13_e.device)
    stream = _raw_stream(dw13_e.device)
    err = lib.z2_sm90_unpack_dw13_split(
        dw13_e.data_ptr(), dw13_o.data_ptr(),
        dw1_e.data_ptr(), dw2_e.data_ptr(), dw1_o.data_ptr(), dw2_o.data_ptr(),
        n, k, 1 if out_fp32 else 0, stream,
    )
    if err != 0:
        raise RuntimeError(f"z2_sm90_unpack_dw13_split failed: cudaError {err}")
    return dw1_e, dw2_e, dw1_o, dw2_o


@torch.library.custom_op("katago_opt::z2_swiglu_wgmma_fwd_op", mutates_args=())
def _z2_swiglu_wgmma_fwd_op(
    eo: torch.Tensor,
    w1_e: torch.Tensor,
    w2_e: torch.Tensor,
    w1_o: torch.Tensor,
    w2_o: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _z2_swiglu_wgmma_fwd_impl(eo, w1_e, w2_e, w1_o, w2_o)


@_z2_swiglu_wgmma_fwd_op.register_fake
def _z2_swiglu_wgmma_fwd_op_fake(eo, w1_e, w2_e, w1_o, w2_o):
    t, k = eo.shape[1], eo.shape[2]
    n = w1_e.shape[0]
    return (
        torch.empty((2, t, n), dtype=eo.dtype, device=eo.device),
        torch.empty((2, 2 * n, k), dtype=eo.dtype, device=eo.device),
    )


@torch.library.custom_op("katago_opt::z2_swiglu_wgmma_bwd_inter_op", mutates_args=())
def _z2_swiglu_wgmma_bwd_inter_op(
    eo: torch.Tensor, w13_int: torch.Tensor, dh_eo: torch.Tensor
) -> torch.Tensor:
    return _z2_swiglu_wgmma_bwd_inter_impl(eo, w13_int, dh_eo)


@_z2_swiglu_wgmma_bwd_inter_op.register_fake
def _z2_swiglu_wgmma_bwd_inter_op_fake(eo, w13_int, dh_eo):
    t = eo.shape[1]
    n2 = w13_int.shape[1]
    return torch.empty((2, t, n2), dtype=eo.dtype, device=eo.device)


@torch.library.custom_op("katago_opt::unpack_dw13_split_op", mutates_args=())
def _unpack_dw13_split_op(
    dw13_e: torch.Tensor, dw13_o: torch.Tensor, out_fp32: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _unpack_dw13_split_impl(dw13_e, dw13_o, out_fp32)


@_unpack_dw13_split_op.register_fake
def _unpack_dw13_split_op_fake(dw13_e, dw13_o, out_fp32):
    n = dw13_e.shape[0] // 2
    k = dw13_e.shape[1]
    out_dtype = torch.float32 if out_fp32 else torch.float16
    return (
        torch.empty((n, k), dtype=out_dtype, device=dw13_e.device),
        torch.empty((n, k), dtype=out_dtype, device=dw13_e.device),
        torch.empty((n, k), dtype=out_dtype, device=dw13_e.device),
        torch.empty((n, k), dtype=out_dtype, device=dw13_e.device),
    )


def _swiglu_setup_context(ctx, inputs, output):
    eo, w1_e, _w2_e, _w1_o, _w2_o = inputs
    _h_eo, w13_int = output
    ctx.save_for_backward(eo, w13_int)
    ctx.w_fp32 = (w1_e.dtype == torch.float32)


def _swiglu_backward(ctx, dh_eo, _dw13_unused):
    eo, w13_int = ctx.saved_tensors
    d13_eo = _z2_swiglu_wgmma_bwd_inter_op(eo, w13_int, dh_eo)
    deo = torch.bmm(d13_eo, w13_int) if ctx.needs_input_grad[0] else None

    if any(ctx.needs_input_grad[1:]):
        n2, k = w13_int.shape[1], w13_int.shape[2]
        if n2 * k >= _DW_BMM_NK_THRESHOLD:
            dw13_eo = torch.bmm(d13_eo.transpose(1, 2), eo)
            dw13_e, dw13_o = dw13_eo[0], dw13_eo[1]
        else:
            dw13_e = torch.mm(d13_eo[0].t(), eo[0])
            dw13_o = torch.mm(d13_eo[1].t(), eo[1])
        dw1_e, dw2_e, dw1_o, dw2_o = _unpack_dw13_split_op(dw13_e, dw13_o, ctx.w_fp32)
    else:
        dw1_e = dw2_e = dw1_o = dw2_o = None
    return deo, dw1_e, dw2_e, dw1_o, dw2_o


_z2_swiglu_wgmma_fwd_op.register_autograd(_swiglu_backward, setup_context=_swiglu_setup_context)


class _EagerZ2SwigluWgmmaFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, eo, w1_e, w2_e, w1_o, w2_o):
        h_eo, w13_int = _z2_swiglu_wgmma_fwd_impl(eo, w1_e, w2_e, w1_o, w2_o)
        ctx.save_for_backward(eo, w13_int)
        ctx.w_fp32 = (w1_e.dtype == torch.float32)
        return h_eo

    @staticmethod
    def backward(ctx, dh_eo):
        eo, w13_int = ctx.saved_tensors
        d13_eo = _z2_swiglu_wgmma_bwd_inter_impl(eo, w13_int, dh_eo)
        deo = torch.bmm(d13_eo, w13_int) if ctx.needs_input_grad[0] else None

        if any(ctx.needs_input_grad[1:]):
            n2, k = w13_int.shape[1], w13_int.shape[2]
            if n2 * k >= _DW_BMM_NK_THRESHOLD:
                dw13_eo = torch.bmm(d13_eo.transpose(1, 2), eo)
                dw13_e, dw13_o = dw13_eo[0], dw13_eo[1]
            else:
                dw13_e = torch.mm(d13_eo[0].t(), eo[0])
                dw13_o = torch.mm(d13_eo[1].t(), eo[1])
            dw1_e, dw2_e, dw1_o, dw2_o = _unpack_dw13_split_impl(dw13_e, dw13_o, ctx.w_fp32)
        else:
            dw1_e = dw2_e = dw1_o = dw2_o = None
        return deo, dw1_e, dw2_e, dw1_o, dw2_o


@torch._dynamo.assume_constant_result
def _has_sm90_lib() -> bool:
    return HOPPER_Z2_SWIGLU and (_load_sm90_lib() is not None)


def fused_z2_swiglu(
    eo: torch.Tensor,
    w1_e: torch.Tensor,
    w2_e: torch.Tensor,
    w1_o: torch.Tensor,
    w2_o: torch.Tensor,
) -> torch.Tensor:
    """Compute Z2 Hadamard-basis SwiGLU output (h_e, h_o) of shape (2, T, N).

    Accepts EITHER FP32 master weights (recommended: avoids 4x .to(fp16) launches!)
    OR pre-cast FP16 weights. Uses Hopper sm_90a WGMMA+TMA when available on FP16
    with K%64==0, N%64==0; falls back cleanly to stock Triton otherwise.
    """
    if (
        _has_sm90_lib()
        and eo.is_cuda
        and eo.dtype == torch.float16
        and w1_e.dtype in (torch.float16, torch.float32)
        and w1_e.dtype == w2_e.dtype == w1_o.dtype == w2_o.dtype
        and _is_hopper_swiglu_shape(eo.shape[2], w1_e.shape[0])
    ):
        if torch.compiler.is_compiling():
            h_eo, _w13_int = _z2_swiglu_wgmma_fwd_op(eo, w1_e, w2_e, w1_o, w2_o)
            return h_eo
        return _EagerZ2SwigluWgmmaFn.apply(eo, w1_e, w2_e, w1_o, w2_o)

    # Fallback to stock Triton implementation for non-Hopper / non-FP16 / odd shapes
    dtype = eo.dtype
    return _triton_fused_z2_swiglu(
        eo, w1_e.to(dtype), w2_e.to(dtype), w1_o.to(dtype), w2_o.to(dtype)
    )


# ============================================================================
# Strategy C: Optimized z2_bmm_linear & z2_bmm_linear_qkv
#   - Single fused CUDA weight pack-cast (FP32/FP16 -> packed FP16)
#   - Single fused CUDA grad unpack-cast (FP16 -> FP32/FP16, zero torch.stack!)
#   - Shape-adaptive dW dispatch (bmm for N*K >= 420k, 2x split-K mm otherwise)
# ============================================================================

def _pack_pair_impl(w_e: torch.Tensor, w_o: torch.Tensor) -> torch.Tensor:
    lib = _load_sm90_lib()
    assert lib is not None
    w_e = w_e.contiguous()
    w_o = w_o.contiguous()
    n, k = w_e.shape
    out = torch.empty((2, n, k), dtype=torch.float16, device=w_e.device)
    stream = _raw_stream(w_e.device)
    err = lib.z2_sm90_pack_pair(w_e.data_ptr(), w_o.data_ptr(), out.data_ptr(), n * k, 1 if w_e.dtype == torch.float32 else 0, stream)
    if err != 0:
        raise RuntimeError(f"z2_sm90_pack_pair failed: cudaError {err}")
    return out


def _unpack_pair_split_impl(
    dw_e_h: torch.Tensor, dw_o_h: torch.Tensor, out_fp32: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    lib = _load_sm90_lib()
    assert lib is not None
    dw_e_h = dw_e_h.contiguous()
    dw_o_h = dw_o_h.contiguous()
    n, k = dw_e_h.shape
    out_dtype = torch.float32 if out_fp32 else torch.float16
    dw_e = torch.empty((n, k), dtype=out_dtype, device=dw_e_h.device)
    dw_o = torch.empty((n, k), dtype=out_dtype, device=dw_e_h.device)
    stream = _raw_stream(dw_e_h.device)
    err = lib.z2_sm90_unpack_pair_split(
        dw_e_h.data_ptr(), dw_o_h.data_ptr(), dw_e.data_ptr(), dw_o.data_ptr(), n * k, 1 if out_fp32 else 0, stream
    )
    if err != 0:
        raise RuntimeError(f"z2_sm90_unpack_pair_split failed: cudaError {err}")
    return dw_e, dw_o


@torch.library.custom_op("katago_opt::pack_pair_op", mutates_args=())
def _pack_pair_op(w_e: torch.Tensor, w_o: torch.Tensor) -> torch.Tensor:
    return _pack_pair_impl(w_e, w_o)


@_pack_pair_op.register_fake
def _pack_pair_op_fake(w_e, w_o):
    return torch.empty((2, w_e.shape[0], w_e.shape[1]), dtype=torch.float16, device=w_e.device)


@torch.library.custom_op("katago_opt::unpack_pair_split_op", mutates_args=())
def _unpack_pair_split_op(
    dw_e_h: torch.Tensor, dw_o_h: torch.Tensor, out_fp32: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    return _unpack_pair_split_impl(dw_e_h, dw_o_h, out_fp32)


@_unpack_pair_split_op.register_fake
def _unpack_pair_split_op_fake(dw_e_h, dw_o_h, out_fp32):
    out_dtype = torch.float32 if out_fp32 else torch.float16
    return (
        torch.empty(dw_e_h.shape, dtype=out_dtype, device=dw_e_h.device),
        torch.empty(dw_o_h.shape, dtype=out_dtype, device=dw_o_h.device),
    )


class _OptZ2BmmLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, eo: torch.Tensor, w_e: torch.Tensor, w_o: torch.Tensor) -> torch.Tensor:
        use_fused = (
            _has_sm90_lib()
            and eo.is_cuda
            and eo.dtype == torch.float16
            and w_e.dtype in (torch.float16, torch.float32)
            and w_e.dtype == w_o.dtype
            and (w_e.numel() % 4 == 0)
        )
        if use_fused:
            if torch.compiler.is_compiling():
                w_eo = _pack_pair_op(w_e, w_o)
            else:
                w_eo = _pack_pair_impl(w_e, w_o)
        else:
            w_eo = torch.stack((w_e, w_o), dim=0).to(eo.dtype)
        ctx.save_for_backward(eo, w_eo)
        ctx.w_dtype = w_e.dtype
        ctx.use_fused = use_fused
        return torch.bmm(eo, w_eo.transpose(1, 2))

    @staticmethod
    def backward(ctx, dy_eo: torch.Tensor):
        eo, w_eo = ctx.saved_tensors
        deo = torch.bmm(dy_eo, w_eo) if ctx.needs_input_grad[0] else None
        if ctx.needs_input_grad[1] or ctx.needs_input_grad[2]:
            n, k = w_eo.shape[1], w_eo.shape[2]
            if n * k >= _DW_BMM_NK_THRESHOLD:
                dw_eo = torch.bmm(dy_eo.transpose(1, 2), eo)
                dw_e_h, dw_o_h = dw_eo[0], dw_eo[1]
            else:
                dw_e_h = torch.mm(dy_eo[0].t(), eo[0])
                dw_o_h = torch.mm(dy_eo[1].t(), eo[1])
            if ctx.w_dtype == torch.float32 and ctx.use_fused:
                if torch.compiler.is_compiling():
                    dw_e, dw_o = _unpack_pair_split_op(dw_e_h, dw_o_h, True)
                else:
                    dw_e, dw_o = _unpack_pair_split_impl(dw_e_h, dw_o_h, True)
            elif ctx.w_dtype != dw_e_h.dtype:
                dw_e, dw_o = dw_e_h.to(ctx.w_dtype), dw_o_h.to(ctx.w_dtype)
            else:
                dw_e, dw_o = dw_e_h, dw_o_h
        else:
            dw_e = dw_o = None
        return deo, dw_e, dw_o


def z2_bmm_linear(eo: torch.Tensor, w_e: torch.Tensor, w_o: torch.Tensor) -> torch.Tensor:
    """Drop-in replacement for z2_bmm_linear: fused pack/unpack + adaptive Hopper dW."""
    return _OptZ2BmmLinearFn.apply(eo, w_e, w_o)


def _pack_qkv_impl(
    wq_e: torch.Tensor, wk_e: torch.Tensor, wv_e: torch.Tensor,
    wq_o: torch.Tensor, wk_o: torch.Tensor, wv_o: torch.Tensor,
) -> torch.Tensor:
    lib = _load_sm90_lib()
    assert lib is not None
    wq_e, wk_e, wv_e = wq_e.contiguous(), wk_e.contiguous(), wv_e.contiguous()
    wq_o, wk_o, wv_o = wq_o.contiguous(), wk_o.contiguous(), wv_o.contiguous()
    nq, nk, nv = wq_e.shape[0], wk_e.shape[0], wv_e.shape[0]
    k = wq_e.shape[1]
    out = torch.empty((2, nq + nk + nv, k), dtype=torch.float16, device=wq_e.device)
    stream = _raw_stream(wq_e.device)
    err = lib.z2_sm90_pack_qkv(
        wq_e.data_ptr(), wk_e.data_ptr(), wv_e.data_ptr(),
        wq_o.data_ptr(), wk_o.data_ptr(), wv_o.data_ptr(),
        out.data_ptr(), nq, nk, nv, k, 1 if wq_e.dtype == torch.float32 else 0, stream,
    )
    if err != 0:
        raise RuntimeError(f"z2_sm90_pack_qkv failed: cudaError {err}")
    return out


def _unpack_qkv_split_impl(
    dw_e: torch.Tensor, dw_o: torch.Tensor, nq: int, nk: int, nv: int, out_fp32: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    lib = _load_sm90_lib()
    assert lib is not None
    dw_e, dw_o = dw_e.contiguous(), dw_o.contiguous()
    k = dw_e.shape[1]
    out_dtype = torch.float32 if out_fp32 else torch.float16
    dwq_e = torch.empty((nq, k), dtype=out_dtype, device=dw_e.device)
    dwk_e = torch.empty((nk, k), dtype=out_dtype, device=dw_e.device)
    dwv_e = torch.empty((nv, k), dtype=out_dtype, device=dw_e.device)
    dwq_o = torch.empty((nq, k), dtype=out_dtype, device=dw_e.device)
    dwk_o = torch.empty((nk, k), dtype=out_dtype, device=dw_e.device)
    dwv_o = torch.empty((nv, k), dtype=out_dtype, device=dw_e.device)
    stream = _raw_stream(dw_e.device)
    err = lib.z2_sm90_unpack_qkv_split(
        dw_e.data_ptr(), dw_o.data_ptr(),
        dwq_e.data_ptr(), dwk_e.data_ptr(), dwv_e.data_ptr(),
        dwq_o.data_ptr(), dwk_o.data_ptr(), dwv_o.data_ptr(),
        nq, nk, nv, k, 1 if out_fp32 else 0, stream,
    )
    if err != 0:
        raise RuntimeError(f"z2_sm90_unpack_qkv_split failed: cudaError {err}")
    return dwq_e, dwk_e, dwv_e, dwq_o, dwk_o, dwv_o


@torch.library.custom_op("katago_opt::pack_qkv_op", mutates_args=())
def _pack_qkv_op(
    wq_e: torch.Tensor, wk_e: torch.Tensor, wv_e: torch.Tensor,
    wq_o: torch.Tensor, wk_o: torch.Tensor, wv_o: torch.Tensor,
) -> torch.Tensor:
    return _pack_qkv_impl(wq_e, wk_e, wv_e, wq_o, wk_o, wv_o)


@_pack_qkv_op.register_fake
def _pack_qkv_op_fake(wq_e, wk_e, wv_e, wq_o, wk_o, wv_o):
    ntot = wq_e.shape[0] + wk_e.shape[0] + wv_e.shape[0]
    return torch.empty((2, ntot, wq_e.shape[1]), dtype=torch.float16, device=wq_e.device)


@torch.library.custom_op("katago_opt::unpack_qkv_split_op", mutates_args=())
def _unpack_qkv_split_op(
    dw_e: torch.Tensor, dw_o: torch.Tensor, nq: int, nk: int, nv: int, out_fp32: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _unpack_qkv_split_impl(dw_e, dw_o, nq, nk, nv, out_fp32)


@_unpack_qkv_split_op.register_fake
def _unpack_qkv_split_op_fake(dw_e, dw_o, nq, nk, nv, out_fp32):
    k = dw_e.shape[1]
    out_dtype = torch.float32 if out_fp32 else torch.float16
    return (
        torch.empty((nq, k), dtype=out_dtype, device=dw_e.device),
        torch.empty((nk, k), dtype=out_dtype, device=dw_e.device),
        torch.empty((nv, k), dtype=out_dtype, device=dw_e.device),
        torch.empty((nq, k), dtype=out_dtype, device=dw_e.device),
        torch.empty((nk, k), dtype=out_dtype, device=dw_e.device),
        torch.empty((nv, k), dtype=out_dtype, device=dw_e.device),
    )


class _OptZ2BmmLinearQKVFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        eo: torch.Tensor,
        wq_e: torch.Tensor, wk_e: torch.Tensor, wv_e: torch.Tensor,
        wq_o: torch.Tensor, wk_o: torch.Tensor, wv_o: torch.Tensor,
    ) -> torch.Tensor:
        use_fused = (
            _has_sm90_lib()
            and eo.is_cuda
            and eo.dtype == torch.float16
            and wq_e.dtype in (torch.float16, torch.float32)
            and wq_e.dtype == wk_e.dtype == wv_e.dtype == wq_o.dtype == wk_o.dtype == wv_o.dtype
            and (wq_e.shape[1] % 4 == 0)
        )
        if use_fused:
            if torch.compiler.is_compiling():
                w_qkv_eo = _pack_qkv_op(wq_e, wk_e, wv_e, wq_o, wk_o, wv_o)
            else:
                w_qkv_eo = _pack_qkv_impl(wq_e, wk_e, wv_e, wq_o, wk_o, wv_o)
        else:
            w_e = torch.cat((wq_e, wk_e, wv_e), dim=0)
            w_o = torch.cat((wq_o, wk_o, wv_o), dim=0)
            w_qkv_eo = torch.stack((w_e, w_o), dim=0).to(eo.dtype)
        ctx.save_for_backward(eo, w_qkv_eo)
        ctx.shapes = (wq_e.shape[0], wk_e.shape[0], wv_e.shape[0])
        ctx.w_dtype = wq_e.dtype
        ctx.use_fused = use_fused
        return torch.bmm(eo, w_qkv_eo.transpose(1, 2))

    @staticmethod
    def backward(ctx, dy_eo: torch.Tensor):
        eo, w_qkv_eo = ctx.saved_tensors
        nq, nk, nv = ctx.shapes
        deo = torch.bmm(dy_eo, w_qkv_eo) if ctx.needs_input_grad[0] else None
        if any(ctx.needs_input_grad[1:]):
            n, k = w_qkv_eo.shape[1], w_qkv_eo.shape[2]
            if n * k >= _DW_BMM_NK_THRESHOLD:
                dw_eo = torch.bmm(dy_eo.transpose(1, 2), eo)
                dw_e, dw_o = dw_eo[0], dw_eo[1]
            else:
                dw_e = torch.mm(dy_eo[0].t(), eo[0])
                dw_o = torch.mm(dy_eo[1].t(), eo[1])
            if ctx.use_fused:
                if torch.compiler.is_compiling():
                    dwq_e, dwk_e, dwv_e, dwq_o, dwk_o, dwv_o = _unpack_qkv_split_op(
                        dw_e, dw_o, nq, nk, nv, ctx.w_dtype == torch.float32
                    )
                else:
                    dwq_e, dwk_e, dwv_e, dwq_o, dwk_o, dwv_o = _unpack_qkv_split_impl(
                        dw_e, dw_o, nq, nk, nv, ctx.w_dtype == torch.float32
                    )
            else:
                dw_e_f, dw_o_f = dw_e.to(ctx.w_dtype), dw_o.to(ctx.w_dtype)
                dwq_e, dwk_e, dwv_e = torch.split(dw_e_f, (nq, nk, nv), dim=0)
                dwq_o, dwk_o, dwv_o = torch.split(dw_o_f, (nq, nk, nv), dim=0)
        else:
            dwq_e = dwk_e = dwv_e = dwq_o = dwk_o = dwv_o = None
        return deo, dwq_e, dwk_e, dwv_e, dwq_o, dwk_o, dwv_o


def z2_bmm_linear_qkv(
    eo: torch.Tensor,
    wq_e: torch.Tensor, wk_e: torch.Tensor, wv_e: torch.Tensor,
    wq_o: torch.Tensor, wk_o: torch.Tensor, wv_o: torch.Tensor,
) -> torch.Tensor:
    """Fused QKV paired Z2 linear eliminating 2x cat + stack + to(fp16) in fwd & bwd."""
    return _OptZ2BmmLinearQKVFn.apply(eo, wq_e, wk_e, wv_e, wq_o, wk_o, wv_o)


# ============================================================================
# Stock Triton Fallback (non-Hopper / BF16 / K%64 != 0)
# ============================================================================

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

_TRITON_REQUIRED_K_MULTIPLE = max(_FWD_CONFIG["BLOCK_K"], _BWD_CONFIG["BLOCK_K"])
_TRITON_REQUIRED_N_MULTIPLE = max(_FWD_CONFIG["BLOCK_N"], _BWD_CONFIG["BLOCK_N"])


def _triton_is_supported_shape(in_channels: int, ffn_channels: int) -> bool:
    return in_channels % _TRITON_REQUIRED_K_MULTIPLE == 0 and ffn_channels % _TRITON_REQUIRED_N_MULTIPLE == 0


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


def _triton_fused_z2_swiglu(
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
