// Blackwell (sm_100a, CUDA 12.9) native CUDA + inline PTX fused SwiGLU forward
// and SwiGLU backward intermediates kernels for KataGo.
//
// Tensor layouts (all contiguous BF16):
//   x   : (M, K)    input activations (K multiple of 32; specialized K=192)
//   w13 : (2*N, K)  stacked weights [w1 (N, K); w3 (N, K)] (non-interleaved)
//   h   : (M, N)    forward output: h = (silu(x @ w1^T) * (x @ w3^T)).to(bf16)
//   dh  : (M, N)    upstream gradient dL/dh
//   d13 : (M, 2*N)  backward intermediates [du (M, N) | dg (M, N)] where:
//                     u   = x @ w1^T,  g = x @ w3^T  (FP32 accumulation)
//                     sig = 1 / (1 + exp(-u)),  silu_u = u * sig
//                     du  = (dh * g * sig * (1 + u * (1 - sig))).to(bf16)
//                     dg  = (dh * silu_u).to(bf16)
//
// Architecture:
//   - Tile BLOCK_M = 128, BLOCK_N = 64, 8 warps (4x2, 256 threads), __launch_bounds__(256, 2).
//     Each warp computes 32x32 of u and 32x32 of g (64 FP32 accumulator regs/thread,
//     ~110 live regs/thread peak -> 2 CTAs/SM, 0 register spills).
//   - Primary hot path (K % 64 == 0 && K <= 256, specialized FIXED_K_TILES = 3 for K = 192):
//       W-resident N-stationary persistent CTAs grouped across nb = 0..num_nb-1 so
//       co-located CTAs hit the exact same X tile in L2 while W1[64, K] and W3[64, K]
//       (48 KB total for K=192) stay permanently resident in SMEM (zero W reloads across
//       all M-tiles) and X streams continuously across M-tile boundaries in a 3-stage
//       cp.async.cg.shared.global.L2::128B ring buffer (96 KB total SMEM -> 2 CTAs/SM
//       on B200's 228 KB SMEM, zero inter-tile pipeline bubbles).
//   - Secondary path (K % 64 == 0 && K > 256, e.g. K=384, N=1152):
//       3-stage cp.async streaming BLOCK_K = 64 with GROUP_M = 8 L2 swizzle (96 KB SMEM).
//   - Tertiary path (K % 32 == 0 && K % 64 != 0):
//       3-stage cp.async streaming BLOCK_K = 32 with Swizzle<2,3,3> (48 KB static SMEM).
//   - Inline PTX mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 + ldmatrix.x4 with
//     CUTLASS Swizzle<3,3,3> (BLOCK_K=64) / Swizzle<2,3,3> (BLOCK_K=32) for provably
//     0-way SMEM bank conflicts, and double-buffered A/B fragments to overlap every
//     ldmatrix with 8 independent MMAs.
//   - Zero-SMEM, zero-barrier epilogue using a 4-instruction in-register quad transpose
//     (__shfl_xor_sync) for 100% coalesced 128-bit (uint4) LDG.CS (dh) and STG (h, d13),
//     plus overflow/cancellation-free ex2.approx.ftz + rcp.approx.ftz SwiGLU math.

#include "ptx_kernels.h"

#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace katago_ptx {
namespace {

constexpr int BLOCK_M = 128;
constexpr int BLOCK_N = 64;
constexpr int NUM_WARPS = 8;
constexpr int THREADS_PER_BLOCK = NUM_WARPS * 32;  // 256
constexpr int NUM_STAGES = 3;
constexpr int GROUP_M = 8;
constexpr float LOG2E = 1.44269504088896340736f;

constexpr uint32_t X_K64_STAGE_BYTES = BLOCK_M * 64 * 2;   // 16384 B
constexpr uint32_t W_K64_SLICE_BYTES = BLOCK_N * 64 * 2;   //  8192 B
constexpr uint32_t STREAM_K64_STAGE_BYTES = X_K64_STAGE_BYTES + 2 * W_K64_SLICE_BYTES;  // 32768 B

constexpr uint32_t X_K32_STAGE_BYTES = BLOCK_M * 32 * 2;   //  8192 B
constexpr uint32_t W_K32_SLICE_BYTES = BLOCK_N * 32 * 2;   //  4096 B
constexpr uint32_t STREAM_K32_STAGE_BYTES = X_K32_STAGE_BYTES + 2 * W_K32_SLICE_BYTES;  // 16384 B

// ============================================================================
// Inline PTX Primitives (sm_100a / CUDA 12.9)
// ============================================================================

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void cp_async_cg_16(uint32_t smem_addr, const void* gmem_ptr) {
    asm volatile(
        "cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n"
        :: "r"(smem_addr), "l"(gmem_ptr)
        : "memory");
}

__device__ __forceinline__ void cp_async_cg_16_zfill(
    uint32_t smem_addr, const void* gmem_ptr, int src_size) {
    asm volatile(
        "cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_size)
        : "memory");
}

__device__ __forceinline__ void cp_async_commit_group() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait_group() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr));
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

__device__ __forceinline__ uint4 ld_global_cs_u4(const void* ptr) {
    uint4 v;
    asm volatile(
        "ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr));
    return v;
}

__device__ __forceinline__ float ex2_approx_ftz(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float rcp_approx_ftz(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    // PTX cvt.rn.bf16x2.f32 d, a, b -> d[31:16] = bf16(a), d[15:0] = bf16(b)
    uint32_t out;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;\n" : "=r"(out) : "f"(lo), "f"(hi));
    return out;
#else
    __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&v);
#endif
}

__device__ __forceinline__ void unpack_bf16x2(uint32_t u, float& lo, float& hi) {
    lo = __uint_as_float(u << 16);
    hi = __uint_as_float(u & 0xFFFF0000u);
}

// ============================================================================
// SwiGLU Pointwise Math (Overflow-Free & Cancellation-Free for All Finite u)
// ============================================================================

// Evaluates silu(u) * g using e = exp2(-|u| * log2(e)) in [0, 1],
// inv = 1 / (1 + e) in [0.5, 1]:
//   u >= 0: sig = inv,       1 - sig = e * inv
//   u <  0: sig = e * inv,   1 - sig = inv
// Never overflows ex2, never hits subnormal rcp, and eliminates 1 - sig cancellation.
__device__ __forceinline__ float swiglu_fwd_scalar(float u, float g) {
    const float abs_u = fabsf(u);
    const float e = ex2_approx_ftz(-abs_u * LOG2E);
    const float inv = rcp_approx_ftz(1.0f + e);
    const float sig = (u >= 0.0f) ? inv : (e * inv);
    return (u * sig) * g;
}

__device__ __forceinline__ void swiglu_bwd_factors(
    float u, float g, float& silu_u, float& dsilu_g) {
    const float abs_u = fabsf(u);
    const float e = ex2_approx_ftz(-abs_u * LOG2E);
    const float inv = rcp_approx_ftz(1.0f + e);
    const float e_inv = e * inv;
    const float sig = (u >= 0.0f) ? inv : e_inv;
    const float one_minus_sig = (u >= 0.0f) ? e_inv : inv;
    silu_u = u * sig;
    const float dsilu = sig * fmaf(u, one_minus_sig, 1.0f);
    dsilu_g = g * dsilu;
}

// ============================================================================
// In-Register 4x4 Quad Transpose (Zero-SMEM Coalesced Epilogue)
// ============================================================================

// Self-inverse 4x4 uint32 transpose across 4 consecutive lanes (t = lane & 3).
// Converts between MMA strided layout (ni = 0..3 at cols ni*8 + 2*t..2*t+1)
// and contiguous uint4 layout (lane t owns cols 8*t..8*t+7).
// Must be invoked convergently by all 32 lanes of the warp.
__device__ __forceinline__ void quad_transpose_4x4(
    uint32_t& v0, uint32_t& v1, uint32_t& v2, uint32_t& v3, int t) {
    const uint32_t s1 = __shfl_xor_sync(0xFFFFFFFFu, (t & 1) ? v0 : v1, 1);
    const uint32_t s3 = __shfl_xor_sync(0xFFFFFFFFu, (t & 1) ? v2 : v3, 1);
    const uint32_t t0 = (t & 1) ? s1 : v0;
    const uint32_t t1 = (t & 1) ? v1 : s1;
    const uint32_t t2 = (t & 1) ? s3 : v2;
    const uint32_t t3 = (t & 1) ? v3 : s3;

    const uint32_t u0 = __shfl_xor_sync(0xFFFFFFFFu, (t & 2) ? t0 : t2, 2);
    const uint32_t u1 = __shfl_xor_sync(0xFFFFFFFFu, (t & 2) ? t1 : t3, 2);
    v0 = (t & 2) ? u0 : t0;
    v1 = (t & 2) ? u1 : t1;
    v2 = (t & 2) ? t2 : u0;
    v3 = (t & 2) ? t3 : u1;
}

// ============================================================================
// cp.async Tile Load Helpers (Swizzle<3,3,3> for K=64, Swizzle<2,3,3> for K=32)
// ============================================================================

__device__ __forceinline__ void cp_async_x_k64(
    uint32_t sX_stage,
    const __nv_bfloat16* __restrict__ x_ptr,
    int mb,
    int k_off,
    int M,
    int K,
    int cp_r0,
    int cp_c_elem,
    uint32_t cp_smem_off0) {
    const int row0 = mb * BLOCK_M;
    const int col = k_off + cp_c_elem;
    if (row0 + BLOCK_M <= M) {
        const __nv_bfloat16* g0 = x_ptr + static_cast<int64_t>(row0 + cp_r0) * K + col;
        const int64_t stride32 = static_cast<int64_t>(32) * K;
        cp_async_cg_16(sX_stage + cp_smem_off0,          g0);
        cp_async_cg_16(sX_stage + cp_smem_off0 + 4096u,  g0 + stride32);
        cp_async_cg_16(sX_stage + cp_smem_off0 + 8192u,  g0 + 2 * stride32);
        cp_async_cg_16(sX_stage + cp_smem_off0 + 12288u, g0 + 3 * stride32);
    } else {
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int gr = row0 + cp_r0 + it * 32;
            const bool valid = (gr < M);
            const int safe_r = valid ? gr : (M - 1);
            cp_async_cg_16_zfill(
                sX_stage + cp_smem_off0 + static_cast<uint32_t>(it) * 4096u,
                x_ptr + static_cast<int64_t>(safe_r) * K + col,
                valid ? 16 : 0);
        }
    }
}

template <bool MASK_N>
__device__ __forceinline__ void cp_async_w13_k64(
    uint32_t sW1_slice,
    uint32_t sW3_slice,
    const __nv_bfloat16* __restrict__ w1_ptr,
    const __nv_bfloat16* __restrict__ w3_ptr,
    int nb,
    int k_off,
    int N,
    int K,
    int cp_r0,
    int cp_c_elem,
    uint32_t cp_smem_off0) {
    const int n0 = nb * BLOCK_N + cp_r0;
    const int n1 = n0 + 32;
    const int col = k_off + cp_c_elem;
    if constexpr (!MASK_N) {
        const int64_t off0 = static_cast<int64_t>(n0) * K + col;
        const int64_t off1 = static_cast<int64_t>(n1) * K + col;
        cp_async_cg_16(sW1_slice + cp_smem_off0,         w1_ptr + off0);
        cp_async_cg_16(sW1_slice + cp_smem_off0 + 4096u, w1_ptr + off1);
        cp_async_cg_16(sW3_slice + cp_smem_off0,         w3_ptr + off0);
        cp_async_cg_16(sW3_slice + cp_smem_off0 + 4096u, w3_ptr + off1);
    } else {
        const bool v0 = (n0 < N);
        const bool v1 = (n1 < N);
        const int64_t off0 = static_cast<int64_t>(v0 ? n0 : (N - 1)) * K + col;
        const int64_t off1 = static_cast<int64_t>(v1 ? n1 : (N - 1)) * K + col;
        const int sz0 = v0 ? 16 : 0;
        const int sz1 = v1 ? 16 : 0;
        cp_async_cg_16_zfill(sW1_slice + cp_smem_off0,         w1_ptr + off0, sz0);
        cp_async_cg_16_zfill(sW1_slice + cp_smem_off0 + 4096u, w1_ptr + off1, sz1);
        cp_async_cg_16_zfill(sW3_slice + cp_smem_off0,         w3_ptr + off0, sz0);
        cp_async_cg_16_zfill(sW3_slice + cp_smem_off0 + 4096u, w3_ptr + off1, sz1);
    }
}

__device__ __forceinline__ void cp_async_x_k32(
    uint32_t sX_stage,
    const __nv_bfloat16* __restrict__ x_ptr,
    int mb,
    int k_off,
    int M,
    int K,
    int cp_r0,
    int cp_c_elem,
    uint32_t cp_smem_off0) {
    const int row0 = mb * BLOCK_M;
    const int col = k_off + cp_c_elem;
    if (row0 + BLOCK_M <= M) {
        const __nv_bfloat16* g0 = x_ptr + static_cast<int64_t>(row0 + cp_r0) * K + col;
        const int64_t stride64 = static_cast<int64_t>(64) * K;
        cp_async_cg_16(sX_stage + cp_smem_off0,         g0);
        cp_async_cg_16(sX_stage + cp_smem_off0 + 4096u, g0 + stride64);
    } else {
        const int gr0 = row0 + cp_r0;
        const int gr1 = gr0 + 64;
        const bool v0 = (gr0 < M);
        const bool v1 = (gr1 < M);
        cp_async_cg_16_zfill(
            sX_stage + cp_smem_off0,
            x_ptr + static_cast<int64_t>(v0 ? gr0 : (M - 1)) * K + col,
            v0 ? 16 : 0);
        cp_async_cg_16_zfill(
            sX_stage + cp_smem_off0 + 4096u,
            x_ptr + static_cast<int64_t>(v1 ? gr1 : (M - 1)) * K + col,
            v1 ? 16 : 0);
    }
}

template <bool MASK_N>
__device__ __forceinline__ void cp_async_w13_k32(
    uint32_t sW1_slice,
    uint32_t sW3_slice,
    const __nv_bfloat16* __restrict__ w1_ptr,
    const __nv_bfloat16* __restrict__ w3_ptr,
    int nb,
    int k_off,
    int N,
    int K,
    int cp_r0,
    int cp_c_elem,
    uint32_t cp_smem_off0) {
    const int n0 = nb * BLOCK_N + cp_r0;
    const int col = k_off + cp_c_elem;
    if constexpr (!MASK_N) {
        const int64_t off0 = static_cast<int64_t>(n0) * K + col;
        cp_async_cg_16(sW1_slice + cp_smem_off0, w1_ptr + off0);
        cp_async_cg_16(sW3_slice + cp_smem_off0, w3_ptr + off0);
    } else {
        const bool v0 = (n0 < N);
        const int64_t off0 = static_cast<int64_t>(v0 ? n0 : (N - 1)) * K + col;
        const int sz0 = v0 ? 16 : 0;
        cp_async_cg_16_zfill(sW1_slice + cp_smem_off0, w1_ptr + off0, sz0);
        cp_async_cg_16_zfill(sW3_slice + cp_smem_off0, w3_ptr + off0, sz0);
    }
}

// ============================================================================
// Double-Buffered Tensor Core MMA Slice Helpers (BLOCK_K = 64 and BLOCK_K = 32)
// ============================================================================

// Accumulates 4 k=16 sub-steps (64 MMAs/warp) for BOTH u (W1) and g (W3).
// Overlaps W3 ldmatrix with u-MMAs, and next-ks A+W1 ldmatrix with g-MMAs.
__device__ __forceinline__ void mma_k64_slice(
    float acc_u[2][4][4],
    float acc_g[2][4][4],
    uint32_t sX_stage,
    uint32_t sW1_slice,
    uint32_t sW3_slice,
    uint32_t a_off0,
    uint32_t w_off0) {
    uint32_t a_frag[2][2][4];
    uint32_t b_frag[2][4][2];

    // Prefetch ks = 0: A and W1
    ldmatrix_x4(a_frag[0][0][0], a_frag[0][0][1], a_frag[0][0][2], a_frag[0][0][3],
                sX_stage + a_off0);
    ldmatrix_x4(a_frag[0][1][0], a_frag[0][1][1], a_frag[0][1][2], a_frag[0][1][3],
                sX_stage + a_off0 + 2048u);
    ldmatrix_x4(b_frag[0][0][0], b_frag[0][1][0], b_frag[0][0][1], b_frag[0][1][1],
                sW1_slice + w_off0);
    ldmatrix_x4(b_frag[0][2][0], b_frag[0][3][0], b_frag[0][2][1], b_frag[0][3][1],
                sW1_slice + w_off0 + 2048u);

    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        const int cur = ks & 1;
        const int nxt = cur ^ 1;
        const uint32_t k_xor = static_cast<uint32_t>(ks) * 32u;

        // Overlap W3(ks) ldmatrix with u-MMAs
        const uint32_t w_cur = w_off0 ^ k_xor;
        ldmatrix_x4(b_frag[1][0][0], b_frag[1][1][0], b_frag[1][0][1], b_frag[1][1][1],
                    sW3_slice + w_cur);
        ldmatrix_x4(b_frag[1][2][0], b_frag[1][3][0], b_frag[1][2][1], b_frag[1][3][1],
                    sW3_slice + w_cur + 2048u);

        // 8 MMAs for u = x @ w1^T
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                mma_m16n8k16_bf16(
                    acc_u[mi][ni][0], acc_u[mi][ni][1], acc_u[mi][ni][2], acc_u[mi][ni][3],
                    a_frag[cur][mi][0], a_frag[cur][mi][1], a_frag[cur][mi][2], a_frag[cur][mi][3],
                    b_frag[0][ni][0], b_frag[0][ni][1],
                    acc_u[mi][ni][0], acc_u[mi][ni][1], acc_u[mi][ni][2], acc_u[mi][ni][3]);
            }
        }

        // Overlap A(ks+1) and W1(ks+1) ldmatrix with g-MMAs
        if (ks < 3) {
            const uint32_t k_xor_nxt = static_cast<uint32_t>(ks + 1) * 32u;
            const uint32_t a_nxt = a_off0 ^ k_xor_nxt;
            const uint32_t w_nxt = w_off0 ^ k_xor_nxt;
            ldmatrix_x4(a_frag[nxt][0][0], a_frag[nxt][0][1], a_frag[nxt][0][2], a_frag[nxt][0][3],
                        sX_stage + a_nxt);
            ldmatrix_x4(a_frag[nxt][1][0], a_frag[nxt][1][1], a_frag[nxt][1][2], a_frag[nxt][1][3],
                        sX_stage + a_nxt + 2048u);
            ldmatrix_x4(b_frag[0][0][0], b_frag[0][1][0], b_frag[0][0][1], b_frag[0][1][1],
                        sW1_slice + w_nxt);
            ldmatrix_x4(b_frag[0][2][0], b_frag[0][3][0], b_frag[0][2][1], b_frag[0][3][1],
                        sW1_slice + w_nxt + 2048u);
        }

        // 8 MMAs for g = x @ w3^T
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                mma_m16n8k16_bf16(
                    acc_g[mi][ni][0], acc_g[mi][ni][1], acc_g[mi][ni][2], acc_g[mi][ni][3],
                    a_frag[cur][mi][0], a_frag[cur][mi][1], a_frag[cur][mi][2], a_frag[cur][mi][3],
                    b_frag[1][ni][0], b_frag[1][ni][1],
                    acc_g[mi][ni][0], acc_g[mi][ni][1], acc_g[mi][ni][2], acc_g[mi][ni][3]);
            }
        }
    }
}

// Accumulates 2 k=16 sub-steps (32 MMAs/warp) for BLOCK_K = 32 (Swizzle<2,3,3>).
__device__ __forceinline__ void mma_k32_slice(
    float acc_u[2][4][4],
    float acc_g[2][4][4],
    uint32_t sX_stage,
    uint32_t sW1_slice,
    uint32_t sW3_slice,
    uint32_t a_off0,
    uint32_t w_off0) {
    uint32_t a_frag[2][2][4];
    uint32_t b_frag[2][4][2];

    ldmatrix_x4(a_frag[0][0][0], a_frag[0][0][1], a_frag[0][0][2], a_frag[0][0][3],
                sX_stage + a_off0);
    ldmatrix_x4(a_frag[0][1][0], a_frag[0][1][1], a_frag[0][1][2], a_frag[0][1][3],
                sX_stage + a_off0 + 1024u);
    ldmatrix_x4(b_frag[0][0][0], b_frag[0][1][0], b_frag[0][0][1], b_frag[0][1][1],
                sW1_slice + w_off0);
    ldmatrix_x4(b_frag[0][2][0], b_frag[0][3][0], b_frag[0][2][1], b_frag[0][3][1],
                sW1_slice + w_off0 + 1024u);

    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
        const int cur = ks;
        const int nxt = ks ^ 1;
        const uint32_t k_xor = static_cast<uint32_t>(ks) * 32u;

        const uint32_t w_cur = w_off0 ^ k_xor;
        ldmatrix_x4(b_frag[1][0][0], b_frag[1][1][0], b_frag[1][0][1], b_frag[1][1][1],
                    sW3_slice + w_cur);
        ldmatrix_x4(b_frag[1][2][0], b_frag[1][3][0], b_frag[1][2][1], b_frag[1][3][1],
                    sW3_slice + w_cur + 1024u);

        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                mma_m16n8k16_bf16(
                    acc_u[mi][ni][0], acc_u[mi][ni][1], acc_u[mi][ni][2], acc_u[mi][ni][3],
                    a_frag[cur][mi][0], a_frag[cur][mi][1], a_frag[cur][mi][2], a_frag[cur][mi][3],
                    b_frag[0][ni][0], b_frag[0][ni][1],
                    acc_u[mi][ni][0], acc_u[mi][ni][1], acc_u[mi][ni][2], acc_u[mi][ni][3]);
            }
        }

        if (ks == 0) {
            const uint32_t a_nxt = a_off0 ^ 32u;
            const uint32_t w_nxt = w_off0 ^ 32u;
            ldmatrix_x4(a_frag[nxt][0][0], a_frag[nxt][0][1], a_frag[nxt][0][2], a_frag[nxt][0][3],
                        sX_stage + a_nxt);
            ldmatrix_x4(a_frag[nxt][1][0], a_frag[nxt][1][1], a_frag[nxt][1][2], a_frag[nxt][1][3],
                        sX_stage + a_nxt + 1024u);
            ldmatrix_x4(b_frag[0][0][0], b_frag[0][1][0], b_frag[0][0][1], b_frag[0][1][1],
                        sW1_slice + w_nxt);
            ldmatrix_x4(b_frag[0][2][0], b_frag[0][3][0], b_frag[0][2][1], b_frag[0][3][1],
                        sW1_slice + w_nxt + 1024u);
        }

        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                mma_m16n8k16_bf16(
                    acc_g[mi][ni][0], acc_g[mi][ni][1], acc_g[mi][ni][2], acc_g[mi][ni][3],
                    a_frag[cur][mi][0], a_frag[cur][mi][1], a_frag[cur][mi][2], a_frag[cur][mi][3],
                    b_frag[1][ni][0], b_frag[1][ni][1],
                    acc_g[mi][ni][0], acc_g[mi][ni][1], acc_g[mi][ni][2], acc_g[mi][ni][3]);
            }
        }
    }
}

// ============================================================================
// Masked / Unaligned Vector I/O Helpers (Only Instantiated When MASK_N == true)
// ============================================================================

__device__ __forceinline__ void store_bf16_8_masked(
    __nv_bfloat16* __restrict__ row_ptr,
    int col,
    int N,
    uint32_t v0,
    uint32_t v1,
    uint32_t v2,
    uint32_t v3) {
    if (col + 8 <= N && ((reinterpret_cast<uintptr_t>(row_ptr + col) & 15u) == 0u)) {
        *reinterpret_cast<uint4*>(row_ptr + col) = make_uint4(v0, v1, v2, v3);
    } else if (col < N) {
        const uint32_t packed[4] = {v0, v1, v2, v3};
        uint16_t* dst = reinterpret_cast<uint16_t*>(row_ptr + col);
        const int rem = N - col;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (2 * i < rem) {
                dst[2 * i] = static_cast<uint16_t>(packed[i] & 0xFFFFu);
            }
            if (2 * i + 1 < rem) {
                dst[2 * i + 1] = static_cast<uint16_t>(packed[i] >> 16);
            }
        }
    }
}

__device__ __forceinline__ uint4 load_bf16_8_masked(
    const __nv_bfloat16* __restrict__ row_ptr,
    int col,
    int N) {
    if (col + 8 <= N && ((reinterpret_cast<uintptr_t>(row_ptr + col) & 15u) == 0u)) {
        return ld_global_cs_u4(row_ptr + col);
    }
    uint32_t packed[4] = {0u, 0u, 0u, 0u};
    if (col < N) {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(row_ptr + col);
        const int rem = N - col;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t lo = (2 * i < rem) ? static_cast<uint32_t>(src[2 * i]) : 0u;
            const uint32_t hi = (2 * i + 1 < rem) ? static_cast<uint32_t>(src[2 * i + 1]) : 0u;
            packed[i] = lo | (hi << 16);
        }
    }
    return make_uint4(packed[0], packed[1], packed[2], packed[3]);
}

// ============================================================================
// Zero-SMEM Coalesced Epilogues (Forward & Backward Intermediates)
// ============================================================================

template <bool MASK_N>
__device__ __forceinline__ void swiglu_fwd_epilogue(
    const float acc_u[2][4][4],
    const float acc_g[2][4][4],
    __nv_bfloat16* __restrict__ h_ptr,
    int mb,
    int nb,
    int M,
    int N,
    int warp_m,
    int warp_n,
    int group_id,
    int t) {
    const int base_row = mb * BLOCK_M + warp_m * 32 + group_id;
    const int col = nb * BLOCK_N + warp_n * 32 + t * 8;
    const bool is_full_m = (mb * BLOCK_M + BLOCK_M <= M);

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
            uint32_t v[4];
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const float h0 = swiglu_fwd_scalar(acc_u[mi][ni][rh * 2],
                                                   acc_g[mi][ni][rh * 2]);
                const float h1 = swiglu_fwd_scalar(acc_u[mi][ni][rh * 2 + 1],
                                                   acc_g[mi][ni][rh * 2 + 1]);
                v[ni] = pack_bf16x2(h0, h1);
            }
            // Convergent across all 32 warp lanes (must stay outside row < M branch)
            quad_transpose_4x4(v[0], v[1], v[2], v[3], t);

            const int row = base_row + mi * 16 + rh * 8;
            if (is_full_m || row < M) {
                __nv_bfloat16* row_ptr = h_ptr + static_cast<int64_t>(row) * N;
                if constexpr (!MASK_N) {
                    *reinterpret_cast<uint4*>(row_ptr + col) =
                        make_uint4(v[0], v[1], v[2], v[3]);
                } else {
                    store_bf16_8_masked(row_ptr, col, N, v[0], v[1], v[2], v[3]);
                }
            }
        }
    }
}

template <bool MASK_N>
__device__ __forceinline__ void swiglu_bwd_epilogue(
    const float acc_u[2][4][4],
    const float acc_g[2][4][4],
    const __nv_bfloat16* __restrict__ dh_ptr,
    __nv_bfloat16* __restrict__ d13_ptr,
    int mb,
    int nb,
    int M,
    int N,
    int warp_m,
    int warp_n,
    int group_id,
    int t) {
    const int base_row = mb * BLOCK_M + warp_m * 32 + group_id;
    const int col = nb * BLOCK_N + warp_n * 32 + t * 8;
    const bool is_full_m = (mb * BLOCK_M + BLOCK_M <= M);
    const int64_t d13_stride = static_cast<int64_t>(2) * N;

    // Issue all 4 cache-streaming LDG.128 for dh upfront so global load latency
    // overlaps with ex2/rcp SFU evaluation of silu and dsilu.
    uint4 dh_vec[4];
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int mi = s >> 1;
        const int rh = s & 1;
        const int row = base_row + mi * 16 + rh * 8;
        if (is_full_m || row < M) {
            const __nv_bfloat16* dh_row = dh_ptr + static_cast<int64_t>(row) * N;
            if constexpr (!MASK_N) {
                dh_vec[s] = ld_global_cs_u4(dh_row + col);
            } else {
                dh_vec[s] = load_bf16_8_masked(dh_row, col, N);
            }
        } else {
            dh_vec[s] = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int mi = s >> 1;
        const int rh = s & 1;

        // Compute silu and g * dsilu from registers first while dh_vec[s] arrives.
        float silu_r[4][2];
        float dsilu_g_r[4][2];
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            swiglu_bwd_factors(acc_u[mi][ni][rh * 2], acc_g[mi][ni][rh * 2],
                               silu_r[ni][0], dsilu_g_r[ni][0]);
            swiglu_bwd_factors(acc_u[mi][ni][rh * 2 + 1], acc_g[mi][ni][rh * 2 + 1],
                               silu_r[ni][1], dsilu_g_r[ni][1]);
        }

        // Transpose dh_vec[s] from contiguous uint4 into MMA strided layout.
        uint32_t dhp[4] = {dh_vec[s].x, dh_vec[s].y, dh_vec[s].z, dh_vec[s].w};
        quad_transpose_4x4(dhp[0], dhp[1], dhp[2], dhp[3], t);

        uint32_t du_pack[4];
        uint32_t dg_pack[4];
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            float dh0, dh1;
            unpack_bf16x2(dhp[ni], dh0, dh1);
            du_pack[ni] = pack_bf16x2(dh0 * dsilu_g_r[ni][0], dh1 * dsilu_g_r[ni][1]);
            dg_pack[ni] = pack_bf16x2(dh0 * silu_r[ni][0],    dh1 * silu_r[ni][1]);
        }

        // Transpose du and dg back to contiguous uint4 layout (convergent).
        quad_transpose_4x4(du_pack[0], du_pack[1], du_pack[2], du_pack[3], t);
        quad_transpose_4x4(dg_pack[0], dg_pack[1], dg_pack[2], dg_pack[3], t);

        const int row = base_row + mi * 16 + rh * 8;
        if (is_full_m || row < M) {
            __nv_bfloat16* d13_row = d13_ptr + static_cast<int64_t>(row) * d13_stride;
            if constexpr (!MASK_N) {
                *reinterpret_cast<uint4*>(d13_row + col) =
                    make_uint4(du_pack[0], du_pack[1], du_pack[2], du_pack[3]);
                *reinterpret_cast<uint4*>(d13_row + N + col) =
                    make_uint4(dg_pack[0], dg_pack[1], dg_pack[2], dg_pack[3]);
            } else {
                store_bf16_8_masked(d13_row,     col, N, du_pack[0], du_pack[1], du_pack[2], du_pack[3]);
                store_bf16_8_masked(d13_row + N, col, N, dg_pack[0], dg_pack[1], dg_pack[2], dg_pack[3]);
            }
        }
    }
}

// ============================================================================
// Kernel 1: W-Resident Persistent SwiGLU (K % 64 == 0 && K <= 256)
//   FIXED_K_TILES == 3 specializes K = 192 with compile-time ring slots.
//   FIXED_K_TILES == 0 supports K = 64, 128, 256 dynamically.
// ============================================================================

template <bool IS_BWD, int FIXED_K_TILES, bool MASK_N>
__global__ void __launch_bounds__(THREADS_PER_BLOCK, 2)
_swiglu_persistent_wres_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,
    const __nv_bfloat16* __restrict__ w1_ptr,
    const __nv_bfloat16* __restrict__ w3_ptr,
    const __nv_bfloat16* __restrict__ dh_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    int M,
    int N,
    int K,
    int num_mb,
    int num_nb,
    int num_groups) {
    extern __shared__ __align__(128) uint8_t smem_raw[];

    const int cta_id = static_cast<int>(blockIdx.x);
    const int nb = cta_id % num_nb;
    const int group_cta = cta_id / num_nb;

    const int base_tiles = num_mb / num_groups;
    const int rem_tiles = num_mb % num_groups;
    const int mb_start = group_cta * base_tiles + ((group_cta < rem_tiles) ? group_cta : rem_tiles);
    const int total_tiles = base_tiles + ((group_cta < rem_tiles) ? 1 : 0);
    if (total_tiles <= 0) {
        return;
    }

    const int k_tiles = (FIXED_K_TILES > 0) ? FIXED_K_TILES : (K >> 6);
    const int total_steps = total_tiles * k_tiles;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp_id >> 1;  // 0..3
    const int warp_n = warp_id & 1;   // 0..1
    const int group_id = lane >> 2;   // 0..7
    const int t = lane & 3;           // 0..3

    // cp.async indices for Swizzle<3,3,3> (128-byte rows, 8 chunks of 16B)
    const int cp_c = tid & 7;
    const int cp_r0 = tid >> 3;       // 0..31
    const int cp_c_elem = cp_c * 8;
    const uint32_t cp_smem_off0 =
        static_cast<uint32_t>(cp_r0 * 128 + ((cp_c ^ (cp_r0 & 7)) * 16));

    // ldmatrix.x4 base byte offsets for A and W (Swizzle<3,3,3>)
    const int ld_r_local = lane & 15;
    const int ld_c_local = lane >> 4;
    const int a_r = warp_m * 32 + ld_r_local;
    const int w_r = warp_n * 32 + ld_r_local;
    const uint32_t a_off0 =
        static_cast<uint32_t>(a_r * 128 + ((ld_c_local ^ (a_r & 7)) * 16));
    const uint32_t w_off0 =
        static_cast<uint32_t>(w_r * 128 + ((ld_c_local ^ (w_r & 7)) * 16));

    const uint32_t sX_base = smem_u32(smem_raw);
    const uint32_t sW1_base = sX_base + static_cast<uint32_t>(NUM_STAGES) * X_K64_STAGE_BYTES;
    const uint32_t sW3_base = sW1_base + static_cast<uint32_t>(k_tiles) * W_K64_SLICE_BYTES;

    // ---- Prologue: load W1[nb], W3[nb] ONCE for the entire CTA lifetime ----
    if constexpr (FIXED_K_TILES > 0) {
        #pragma unroll
        for (int ki = 0; ki < FIXED_K_TILES; ++ki) {
            cp_async_w13_k64<MASK_N>(
                sW1_base + static_cast<uint32_t>(ki) * W_K64_SLICE_BYTES,
                sW3_base + static_cast<uint32_t>(ki) * W_K64_SLICE_BYTES,
                w1_ptr, w3_ptr, nb, ki * 64, N, K, cp_r0, cp_c_elem, cp_smem_off0);
        }
    } else {
        for (int ki = 0; ki < k_tiles; ++ki) {
            cp_async_w13_k64<MASK_N>(
                sW1_base + static_cast<uint32_t>(ki) * W_K64_SLICE_BYTES,
                sW3_base + static_cast<uint32_t>(ki) * W_K64_SLICE_BYTES,
                w1_ptr, w3_ptr, nb, ki * 64, N, K, cp_r0, cp_c_elem, cp_smem_off0);
        }
    }
    cp_async_commit_group();

    // Prefetch X step 0 into sX[0]
    cp_async_x_k64(sX_base, x_ptr, mb_start, 0, M, K, cp_r0, cp_c_elem, cp_smem_off0);
    cp_async_commit_group();

    // Prefetch X step 1 into sX[1] (if total_steps > 1)
    if (total_steps > 1) {
        const int mb1 = mb_start + ((1 < k_tiles) ? 0 : 1);
        const int k1_off = (1 < k_tiles) ? 64 : 0;
        cp_async_x_k64(sX_base + X_K64_STAGE_BYTES, x_ptr, mb1, k1_off,
                       M, K, cp_r0, cp_c_elem, cp_smem_off0);
    }
    cp_async_commit_group();

    // Wait for W1, W3, and X step 0; step 1 stays in flight
    cp_async_wait_group<1>();
    __syncthreads();

    if constexpr (FIXED_K_TILES == 3) {
        // Specialized K = 192 (3 K-tiles == 3 ring stages): compile-time slots 0, 1, 2
        for (int tile = 0; tile < total_tiles; ++tile) {
            const int mb_cur = mb_start + tile;
            const bool has_next_tile = (tile + 1 < total_tiles);
            const int mb_next = mb_cur + 1;

            float acc_u[2][4][4];
            float acc_g[2][4][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    acc_u[mi][ni][0] = 0.0f; acc_u[mi][ni][1] = 0.0f;
                    acc_u[mi][ni][2] = 0.0f; acc_u[mi][ni][3] = 0.0f;
                    acc_g[mi][ni][0] = 0.0f; acc_g[mi][ni][1] = 0.0f;
                    acc_g[mi][ni][2] = 0.0f; acc_g[mi][ni][3] = 0.0f;
                }
            }

            // ki = 0: consume sX[0], prefetch (mb_cur, k=128) -> sX[2]
            cp_async_x_k64(sX_base + 2u * X_K64_STAGE_BYTES, x_ptr, mb_cur, 128,
                           M, K, cp_r0, cp_c_elem, cp_smem_off0);
            cp_async_commit_group();
            mma_k64_slice(acc_u, acc_g, sX_base, sW1_base, sW3_base, a_off0, w_off0);
            cp_async_wait_group<1>();
            __syncthreads();

            // ki = 1: consume sX[1], prefetch (mb_next, k=0) -> sX[0]
            if (has_next_tile) {
                cp_async_x_k64(sX_base, x_ptr, mb_next, 0,
                               M, K, cp_r0, cp_c_elem, cp_smem_off0);
            }
            cp_async_commit_group();
            mma_k64_slice(acc_u, acc_g,
                          sX_base + X_K64_STAGE_BYTES,
                          sW1_base + W_K64_SLICE_BYTES,
                          sW3_base + W_K64_SLICE_BYTES,
                          a_off0, w_off0);
            cp_async_wait_group<1>();
            __syncthreads();

            // ki = 2: consume sX[2], prefetch (mb_next, k=64) -> sX[1]
            if (has_next_tile) {
                cp_async_x_k64(sX_base + X_K64_STAGE_BYTES, x_ptr, mb_next, 64,
                               M, K, cp_r0, cp_c_elem, cp_smem_off0);
                cp_async_commit_group();
            }
            mma_k64_slice(acc_u, acc_g,
                          sX_base + 2u * X_K64_STAGE_BYTES,
                          sW1_base + 2u * W_K64_SLICE_BYTES,
                          sW3_base + 2u * W_K64_SLICE_BYTES,
                          a_off0, w_off0);
            if (has_next_tile) {
                cp_async_wait_group<1>();
                __syncthreads();
            }

            if constexpr (!IS_BWD) {
                swiglu_fwd_epilogue<MASK_N>(
                    acc_u, acc_g, out_ptr, mb_cur, nb, M, N, warp_m, warp_n, group_id, t);
            } else {
                swiglu_bwd_epilogue<MASK_N>(
                    acc_u, acc_g, dh_ptr, out_ptr, mb_cur, nb, M, N, warp_m, warp_n, group_id, t);
            }
        }
    } else {
        // Dynamic K_TILES in {1, 2, 4} (K = 64, 128, 256)
        int cur_slot = 0;
        int cur_step = 0;
        int pf_tile = 2 / k_tiles;
        int pf_ki = 2 % k_tiles;

        for (int tile = 0; tile < total_tiles; ++tile) {
            const int mb_cur = mb_start + tile;

            float acc_u[2][4][4];
            float acc_g[2][4][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    acc_u[mi][ni][0] = 0.0f; acc_u[mi][ni][1] = 0.0f;
                    acc_u[mi][ni][2] = 0.0f; acc_u[mi][ni][3] = 0.0f;
                    acc_g[mi][ni][0] = 0.0f; acc_g[mi][ni][1] = 0.0f;
                    acc_g[mi][ni][2] = 0.0f; acc_g[mi][ni][3] = 0.0f;
                }
            }

            for (int ki = 0; ki < k_tiles; ++ki) {
                const int pf_slot = (cur_slot == 0) ? 2 : (cur_slot - 1);
                if (pf_tile < total_tiles) {
                    cp_async_x_k64(
                        sX_base + static_cast<uint32_t>(pf_slot) * X_K64_STAGE_BYTES,
                        x_ptr, mb_start + pf_tile, pf_ki * 64,
                        M, K, cp_r0, cp_c_elem, cp_smem_off0);
                    ++pf_ki;
                    if (pf_ki == k_tiles) {
                        pf_ki = 0;
                        ++pf_tile;
                    }
                }
                cp_async_commit_group();

                mma_k64_slice(
                    acc_u, acc_g,
                    sX_base + static_cast<uint32_t>(cur_slot) * X_K64_STAGE_BYTES,
                    sW1_base + static_cast<uint32_t>(ki) * W_K64_SLICE_BYTES,
                    sW3_base + static_cast<uint32_t>(ki) * W_K64_SLICE_BYTES,
                    a_off0, w_off0);

                cur_slot = (cur_slot == 2) ? 0 : (cur_slot + 1);
                ++cur_step;
                if (cur_step < total_steps) {
                    cp_async_wait_group<1>();
                    __syncthreads();
                }
            }

            if constexpr (!IS_BWD) {
                swiglu_fwd_epilogue<MASK_N>(
                    acc_u, acc_g, out_ptr, mb_cur, nb, M, N, warp_m, warp_n, group_id, t);
            } else {
                swiglu_bwd_epilogue<MASK_N>(
                    acc_u, acc_g, dh_ptr, out_ptr, mb_cur, nb, M, N, warp_m, warp_n, group_id, t);
            }
        }
    }

    cp_async_wait_group<0>();
}

// ============================================================================
// Kernel 2: Streaming 3-Stage BLOCK_K = 64 (K % 64 == 0 && K > 256)
//   96 KB dynamic SMEM -> 2 CTAs/SM on B200 / H100 / H200.
// ============================================================================

template <bool IS_BWD, bool MASK_N>
__global__ void __launch_bounds__(THREADS_PER_BLOCK, 2)
_swiglu_streaming_k64_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,
    const __nv_bfloat16* __restrict__ w1_ptr,
    const __nv_bfloat16* __restrict__ w3_ptr,
    const __nv_bfloat16* __restrict__ dh_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    int M,
    int N,
    int K,
    int num_mb,
    int num_nb) {
    extern __shared__ __align__(128) uint8_t smem_raw[];

    const int pid = static_cast<int>(blockIdx.x);
    const int num_pid_in_group = GROUP_M * num_nb;
    const int group_g = pid / num_pid_in_group;
    const int first_pid_m = group_g * GROUP_M;
    const int rem_m = num_mb - first_pid_m;
    const int group_size_m = (rem_m < GROUP_M) ? rem_m : GROUP_M;
    const int in_group = pid % num_pid_in_group;
    const int mb = first_pid_m + (in_group % group_size_m);
    const int nb = in_group / group_size_m;

    const int k_tiles = K >> 6;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp_id >> 1;
    const int warp_n = warp_id & 1;
    const int group_id = lane >> 2;
    const int t = lane & 3;

    const int cp_c = tid & 7;
    const int cp_r0 = tid >> 3;
    const int cp_c_elem = cp_c * 8;
    const uint32_t cp_smem_off0 =
        static_cast<uint32_t>(cp_r0 * 128 + ((cp_c ^ (cp_r0 & 7)) * 16));

    const int ld_r_local = lane & 15;
    const int ld_c_local = lane >> 4;
    const int a_r = warp_m * 32 + ld_r_local;
    const int w_r = warp_n * 32 + ld_r_local;
    const uint32_t a_off0 =
        static_cast<uint32_t>(a_r * 128 + ((ld_c_local ^ (a_r & 7)) * 16));
    const uint32_t w_off0 =
        static_cast<uint32_t>(w_r * 128 + ((ld_c_local ^ (w_r & 7)) * 16));

    const uint32_t smem_base = smem_u32(smem_raw);

    auto load_stage = [&](int stage, int ki) {
        const uint32_t st = smem_base + static_cast<uint32_t>(stage) * STREAM_K64_STAGE_BYTES;
        const int k_off = ki * 64;
        cp_async_x_k64(st, x_ptr, mb, k_off, M, K, cp_r0, cp_c_elem, cp_smem_off0);
        cp_async_w13_k64<MASK_N>(
            st + X_K64_STAGE_BYTES,
            st + X_K64_STAGE_BYTES + W_K64_SLICE_BYTES,
            w1_ptr, w3_ptr, nb, k_off, N, K, cp_r0, cp_c_elem, cp_smem_off0);
    };

    // Prologue: stage 0 and stage 1
    load_stage(0, 0);
    cp_async_commit_group();
    if (k_tiles > 1) {
        load_stage(1, 1);
    }
    cp_async_commit_group();

    cp_async_wait_group<1>();
    __syncthreads();

    float acc_u[2][4][4];
    float acc_g[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            acc_u[mi][ni][0] = 0.0f; acc_u[mi][ni][1] = 0.0f;
            acc_u[mi][ni][2] = 0.0f; acc_u[mi][ni][3] = 0.0f;
            acc_g[mi][ni][0] = 0.0f; acc_g[mi][ni][1] = 0.0f;
            acc_g[mi][ni][2] = 0.0f; acc_g[mi][ni][3] = 0.0f;
        }
    }

    int cur_st = 0;
    for (int ki = 0; ki < k_tiles; ++ki) {
        const int pf_st = (cur_st == 0) ? 2 : (cur_st - 1);
        if (ki + 2 < k_tiles) {
            load_stage(pf_st, ki + 2);
        }
        cp_async_commit_group();

        const uint32_t st = smem_base + static_cast<uint32_t>(cur_st) * STREAM_K64_STAGE_BYTES;
        mma_k64_slice(acc_u, acc_g,
                      st,
                      st + X_K64_STAGE_BYTES,
                      st + X_K64_STAGE_BYTES + W_K64_SLICE_BYTES,
                      a_off0, w_off0);

        cur_st = (cur_st == 2) ? 0 : (cur_st + 1);
        if (ki + 1 < k_tiles) {
            cp_async_wait_group<1>();
            __syncthreads();
        }
    }
    cp_async_wait_group<0>();

    if constexpr (!IS_BWD) {
        swiglu_fwd_epilogue<MASK_N>(
            acc_u, acc_g, out_ptr, mb, nb, M, N, warp_m, warp_n, group_id, t);
    } else {
        swiglu_bwd_epilogue<MASK_N>(
            acc_u, acc_g, dh_ptr, out_ptr, mb, nb, M, N, warp_m, warp_n, group_id, t);
    }
}

// ============================================================================
// Kernel 3: Streaming 3-Stage BLOCK_K = 32 (K % 32 == 0, 48 KB static SMEM)
// ============================================================================

template <bool IS_BWD, bool MASK_N>
__global__ void __launch_bounds__(THREADS_PER_BLOCK, 2)
_swiglu_streaming_k32_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,
    const __nv_bfloat16* __restrict__ w1_ptr,
    const __nv_bfloat16* __restrict__ w3_ptr,
    const __nv_bfloat16* __restrict__ dh_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    int M,
    int N,
    int K,
    int num_mb,
    int num_nb) {
    __shared__ __align__(128) uint8_t smem_raw[NUM_STAGES * STREAM_K32_STAGE_BYTES];

    const int pid = static_cast<int>(blockIdx.x);
    const int num_pid_in_group = GROUP_M * num_nb;
    const int group_g = pid / num_pid_in_group;
    const int first_pid_m = group_g * GROUP_M;
    const int rem_m = num_mb - first_pid_m;
    const int group_size_m = (rem_m < GROUP_M) ? rem_m : GROUP_M;
    const int in_group = pid % num_pid_in_group;
    const int mb = first_pid_m + (in_group % group_size_m);
    const int nb = in_group / group_size_m;

    const int k_tiles = K >> 5;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp_id >> 1;
    const int warp_n = warp_id & 1;
    const int group_id = lane >> 2;
    const int t = lane & 3;

    // Swizzle<2,3,3> (64-byte rows, 4 chunks of 16B): sc = c ^ ((r >> 1) & 3)
    const int cp_c = tid & 3;
    const int cp_r0 = tid >> 2;  // 0..63
    const int cp_c_elem = cp_c * 8;
    const uint32_t cp_smem_off0 =
        static_cast<uint32_t>(cp_r0 * 64 + ((cp_c ^ ((cp_r0 >> 1) & 3)) * 16));

    const int ld_r_local = lane & 15;
    const int ld_c_local = lane >> 4;
    const int a_r = warp_m * 32 + ld_r_local;
    const int w_r = warp_n * 32 + ld_r_local;
    const uint32_t a_off0 =
        static_cast<uint32_t>(a_r * 64 + ((ld_c_local ^ ((a_r >> 1) & 3)) * 16));
    const uint32_t w_off0 =
        static_cast<uint32_t>(w_r * 64 + ((ld_c_local ^ ((w_r >> 1) & 3)) * 16));

    const uint32_t smem_base = smem_u32(smem_raw);

    auto load_stage = [&](int stage, int ki) {
        const uint32_t st = smem_base + static_cast<uint32_t>(stage) * STREAM_K32_STAGE_BYTES;
        const int k_off = ki * 32;
        cp_async_x_k32(st, x_ptr, mb, k_off, M, K, cp_r0, cp_c_elem, cp_smem_off0);
        cp_async_w13_k32<MASK_N>(
            st + X_K32_STAGE_BYTES,
            st + X_K32_STAGE_BYTES + W_K32_SLICE_BYTES,
            w1_ptr, w3_ptr, nb, k_off, N, K, cp_r0, cp_c_elem, cp_smem_off0);
    };

    load_stage(0, 0);
    cp_async_commit_group();
    if (k_tiles > 1) {
        load_stage(1, 1);
    }
    cp_async_commit_group();

    cp_async_wait_group<1>();
    __syncthreads();

    float acc_u[2][4][4];
    float acc_g[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            acc_u[mi][ni][0] = 0.0f; acc_u[mi][ni][1] = 0.0f;
            acc_u[mi][ni][2] = 0.0f; acc_u[mi][ni][3] = 0.0f;
            acc_g[mi][ni][0] = 0.0f; acc_g[mi][ni][1] = 0.0f;
            acc_g[mi][ni][2] = 0.0f; acc_g[mi][ni][3] = 0.0f;
        }
    }

    int cur_st = 0;
    for (int ki = 0; ki < k_tiles; ++ki) {
        const int pf_st = (cur_st == 0) ? 2 : (cur_st - 1);
        if (ki + 2 < k_tiles) {
            load_stage(pf_st, ki + 2);
        }
        cp_async_commit_group();

        const uint32_t st = smem_base + static_cast<uint32_t>(cur_st) * STREAM_K32_STAGE_BYTES;
        mma_k32_slice(acc_u, acc_g,
                      st,
                      st + X_K32_STAGE_BYTES,
                      st + X_K32_STAGE_BYTES + W_K32_SLICE_BYTES,
                      a_off0, w_off0);

        cur_st = (cur_st == 2) ? 0 : (cur_st + 1);
        if (ki + 1 < k_tiles) {
            cp_async_wait_group<1>();
            __syncthreads();
        }
    }
    cp_async_wait_group<0>();

    if constexpr (!IS_BWD) {
        swiglu_fwd_epilogue<MASK_N>(
            acc_u, acc_g, out_ptr, mb, nb, M, N, warp_m, warp_n, group_id, t);
    } else {
        swiglu_bwd_epilogue<MASK_N>(
            acc_u, acc_g, dh_ptr, out_ptr, mb, nb, M, N, warp_m, warp_n, group_id, t);
    }
}

// ============================================================================
// Host Device Property & Dynamic SMEM Attribute Cache
// ============================================================================

constexpr int MAX_CACHED_DEVICES = 64;

struct DeviceSmemInfo {
    int sm_count;
    int max_optin_smem;
};

DeviceSmemInfo get_device_smem_info(int dev) {
    static std::atomic<int> cached_sm_count[MAX_CACHED_DEVICES] = {};
    static std::atomic<int> cached_max_smem[MAX_CACHED_DEVICES] = {};

    if (dev >= 0 && dev < MAX_CACHED_DEVICES) {
        int sm = cached_sm_count[dev].load(std::memory_order_relaxed);
        int max_smem = cached_max_smem[dev].load(std::memory_order_relaxed);
        if (sm > 0 && max_smem > 0) {
            return {sm, max_smem};
        }
        C10_CUDA_CHECK(cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev));
        C10_CUDA_CHECK(cudaDeviceGetAttribute(&max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
        cached_sm_count[dev].store(sm, std::memory_order_relaxed);
        cached_max_smem[dev].store(max_smem, std::memory_order_relaxed);
        return {sm, max_smem};
    }

    int sm = 0;
    int max_smem = 0;
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
    return {sm, max_smem};
}

template <int KernelTag, typename KernelFn>
void ensure_dynamic_smem_configured(KernelFn kernel, int dev, int smem_bytes) {
    static std::atomic<int> configured_smem[MAX_CACHED_DEVICES] = {};
    if (dev >= 0 && dev < MAX_CACHED_DEVICES) {
        if (configured_smem[dev].load(std::memory_order_relaxed) >= smem_bytes) {
            return;
        }
    }
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared));
    if (dev >= 0 && dev < MAX_CACHED_DEVICES) {
        int prev = configured_smem[dev].load(std::memory_order_relaxed);
        while (prev < smem_bytes &&
               !configured_smem[dev].compare_exchange_weak(
                   prev, smem_bytes, std::memory_order_relaxed)) {
        }
    }
}

template <bool IS_BWD, bool MASK_N>
void dispatch_swiglu_kernel(
    const __nv_bfloat16* x_ptr,
    const __nv_bfloat16* w1_ptr,
    const __nv_bfloat16* w3_ptr,
    const __nv_bfloat16* dh_ptr,
    __nv_bfloat16* out_ptr,
    int M,
    int N,
    int K,
    int dev,
    cudaStream_t stream) {
    constexpr int TAG_BASE = (IS_BWD ? 8 : 0) | (MASK_N ? 4 : 0);
    const int num_mb = (M + BLOCK_M - 1) / BLOCK_M;
    const int num_nb = (N + BLOCK_N - 1) / BLOCK_N;
    const DeviceSmemInfo info = get_device_smem_info(dev);

    // Path 1: W-resident persistent kernel for K % 64 == 0 && K <= 256
    if ((K & 63) == 0 && K <= 256) {
        const int k_tiles = K >> 6;
        const int smem_bytes =
            static_cast<int>(NUM_STAGES * X_K64_STAGE_BYTES +
                             static_cast<uint32_t>(2 * k_tiles) * W_K64_SLICE_BYTES);
        if (smem_bytes <= info.max_optin_smem) {
            const int target_ctas = 2 * info.sm_count;
            const int max_groups = (target_ctas >= num_nb) ? (target_ctas / num_nb) : 1;
            const int num_groups = (num_mb < max_groups) ? num_mb : max_groups;
            const dim3 grid(static_cast<uint32_t>(num_groups) * static_cast<uint32_t>(num_nb));
            const dim3 block(THREADS_PER_BLOCK);

            if (K == 192) {
                auto* kernel = &_swiglu_persistent_wres_kernel<IS_BWD, 3, MASK_N>;
                ensure_dynamic_smem_configured<TAG_BASE | 0>(kernel, dev, smem_bytes);
                kernel<<<grid, block, static_cast<size_t>(smem_bytes), stream>>>(
                    x_ptr, w1_ptr, w3_ptr, dh_ptr, out_ptr,
                    M, N, K, num_mb, num_nb, num_groups);
            } else {
                auto* kernel = &_swiglu_persistent_wres_kernel<IS_BWD, 0, MASK_N>;
                ensure_dynamic_smem_configured<TAG_BASE | 1>(kernel, dev, smem_bytes);
                kernel<<<grid, block, static_cast<size_t>(smem_bytes), stream>>>(
                    x_ptr, w1_ptr, w3_ptr, dh_ptr, out_ptr,
                    M, N, K, num_mb, num_nb, num_groups);
            }
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return;
        }
    }

    // Path 2: 3-stage streaming BLOCK_K = 64 (e.g. K = 384, N = 1152)
    if ((K & 63) == 0) {
        const int smem_bytes = static_cast<int>(NUM_STAGES * STREAM_K64_STAGE_BYTES);
        if (smem_bytes <= info.max_optin_smem) {
            auto* kernel = &_swiglu_streaming_k64_kernel<IS_BWD, MASK_N>;
            ensure_dynamic_smem_configured<TAG_BASE | 2>(kernel, dev, smem_bytes);
            const dim3 grid(static_cast<uint32_t>(num_mb) * static_cast<uint32_t>(num_nb));
            const dim3 block(THREADS_PER_BLOCK);
            kernel<<<grid, block, static_cast<size_t>(smem_bytes), stream>>>(
                x_ptr, w1_ptr, w3_ptr, dh_ptr, out_ptr, M, N, K, num_mb, num_nb);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return;
        }
    }

    // Path 3: 3-stage streaming BLOCK_K = 32 (48 KB static SMEM, any K % 32 == 0)
    {
        auto* kernel = &_swiglu_streaming_k32_kernel<IS_BWD, MASK_N>;
        const dim3 grid(static_cast<uint32_t>(num_mb) * static_cast<uint32_t>(num_nb));
        const dim3 block(THREADS_PER_BLOCK);
        kernel<<<grid, block, 0, stream>>>(
            x_ptr, w1_ptr, w3_ptr, dh_ptr, out_ptr, M, N, K, num_mb, num_nb);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}

}  // namespace

// ============================================================================
// Public C++ Launchers (namespace katago_ptx)
// ============================================================================

void launch_swiglu_fwd_bf16(
    const at::Tensor& x,
    const at::Tensor& w13,
    at::Tensor& h,
    cudaStream_t stream) {
    TORCH_CHECK(x.is_cuda() && w13.is_cuda() && h.is_cuda(),
                "swiglu_fwd_bf16: all tensors must be on CUDA");
    TORCH_CHECK(x.device() == w13.device() && x.device() == h.device(),
                "swiglu_fwd_bf16: all tensors must be on the same CUDA device");
    TORCH_CHECK(x.dim() == 2 && w13.dim() == 2 && h.dim() == 2,
                "swiglu_fwd_bf16: x, w13, h must be 2D tensors");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 &&
                w13.scalar_type() == at::kBFloat16 &&
                h.scalar_type() == at::kBFloat16,
                "swiglu_fwd_bf16: x, w13, h must be BF16");
    TORCH_CHECK(x.is_contiguous() && w13.is_contiguous() && h.is_contiguous(),
                "swiglu_fwd_bf16: x, w13, h must be contiguous");

    const int64_t M64 = x.size(0);
    const int64_t K64 = x.size(1);
    TORCH_CHECK(w13.size(1) == K64 && (w13.size(0) & 1) == 0,
                "swiglu_fwd_bf16: w13 must have shape (2*N, K)");
    const int64_t N64 = w13.size(0) >> 1;
    TORCH_CHECK(h.size(0) == M64 && h.size(1) == N64,
                "swiglu_fwd_bf16: h must have shape (M, N)");
    TORCH_CHECK((K64 % 32) == 0,
                "swiglu_fwd_bf16: K must be a multiple of 32, got ", K64);
    TORCH_CHECK(M64 <= INT32_MAX && N64 <= INT32_MAX && K64 <= INT32_MAX,
                "swiglu_fwd_bf16: tensor dimension exceeds INT32_MAX");

    if (M64 == 0 || N64 == 0) {
        return;
    }

    const c10::cuda::CUDAGuard device_guard(x.device());
    if (K64 == 0) {
        C10_CUDA_CHECK(cudaMemsetAsync(
            h.data_ptr(), 0, static_cast<size_t>(M64) * static_cast<size_t>(N64) * 2u, stream));
        return;
    }

    TORCH_CHECK((reinterpret_cast<uintptr_t>(x.data_ptr()) & 15u) == 0u &&
                (reinterpret_cast<uintptr_t>(w13.data_ptr()) & 15u) == 0u,
                "swiglu_fwd_bf16: x and w13 must be 16-byte aligned");

    const int M = static_cast<int>(M64);
    const int N = static_cast<int>(N64);
    const int K = static_cast<int>(K64);
    int dev = static_cast<int>(x.device().index());
    if (dev < 0) {
        C10_CUDA_CHECK(cudaGetDevice(&dev));
    }

    const auto* x_ptr = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
    const auto* w1_ptr = reinterpret_cast<const __nv_bfloat16*>(w13.data_ptr());
    const auto* w3_ptr = w1_ptr + N64 * K64;
    auto* h_ptr = reinterpret_cast<__nv_bfloat16*>(h.data_ptr());

    const bool fast_n = ((N & 63) == 0) &&
                        ((reinterpret_cast<uintptr_t>(h_ptr) & 15u) == 0u);
    if (fast_n) {
        dispatch_swiglu_kernel<false, false>(
            x_ptr, w1_ptr, w3_ptr, nullptr, h_ptr, M, N, K, dev, stream);
    } else {
        dispatch_swiglu_kernel<false, true>(
            x_ptr, w1_ptr, w3_ptr, nullptr, h_ptr, M, N, K, dev, stream);
    }
}

void launch_swiglu_bwd_intermediates_bf16(
    const at::Tensor& x,
    const at::Tensor& w13,
    const at::Tensor& dh,
    at::Tensor& d13,
    cudaStream_t stream) {
    TORCH_CHECK(x.is_cuda() && w13.is_cuda() && dh.is_cuda() && d13.is_cuda(),
                "swiglu_bwd_intermediates_bf16: all tensors must be on CUDA");
    TORCH_CHECK(x.device() == w13.device() && x.device() == dh.device() &&
                x.device() == d13.device(),
                "swiglu_bwd_intermediates_bf16: all tensors must be on the same CUDA device");
    TORCH_CHECK(x.dim() == 2 && w13.dim() == 2 && dh.dim() == 2 && d13.dim() == 2,
                "swiglu_bwd_intermediates_bf16: x, w13, dh, d13 must be 2D tensors");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 &&
                w13.scalar_type() == at::kBFloat16 &&
                dh.scalar_type() == at::kBFloat16 &&
                d13.scalar_type() == at::kBFloat16,
                "swiglu_bwd_intermediates_bf16: x, w13, dh, d13 must be BF16");
    TORCH_CHECK(x.is_contiguous() && w13.is_contiguous() &&
                dh.is_contiguous() && d13.is_contiguous(),
                "swiglu_bwd_intermediates_bf16: x, w13, dh, d13 must be contiguous");

    const int64_t M64 = x.size(0);
    const int64_t K64 = x.size(1);
    TORCH_CHECK(w13.size(1) == K64 && (w13.size(0) & 1) == 0,
                "swiglu_bwd_intermediates_bf16: w13 must have shape (2*N, K)");
    const int64_t N64 = w13.size(0) >> 1;
    TORCH_CHECK(dh.size(0) == M64 && dh.size(1) == N64,
                "swiglu_bwd_intermediates_bf16: dh must have shape (M, N)");
    TORCH_CHECK(d13.size(0) == M64 && d13.size(1) == 2 * N64,
                "swiglu_bwd_intermediates_bf16: d13 must have shape (M, 2*N)");
    TORCH_CHECK((K64 % 32) == 0,
                "swiglu_bwd_intermediates_bf16: K must be a multiple of 32, got ", K64);
    TORCH_CHECK(M64 <= INT32_MAX && N64 <= INT32_MAX && K64 <= INT32_MAX,
                "swiglu_bwd_intermediates_bf16: tensor dimension exceeds INT32_MAX");

    if (M64 == 0 || N64 == 0) {
        return;
    }

    const c10::cuda::CUDAGuard device_guard(x.device());
    if (K64 == 0) {
        C10_CUDA_CHECK(cudaMemsetAsync(
            d13.data_ptr(), 0,
            static_cast<size_t>(M64) * static_cast<size_t>(2 * N64) * 2u, stream));
        return;
    }

    TORCH_CHECK((reinterpret_cast<uintptr_t>(x.data_ptr()) & 15u) == 0u &&
                (reinterpret_cast<uintptr_t>(w13.data_ptr()) & 15u) == 0u,
                "swiglu_bwd_intermediates_bf16: x and w13 must be 16-byte aligned");

    const int M = static_cast<int>(M64);
    const int N = static_cast<int>(N64);
    const int K = static_cast<int>(K64);
    int dev = static_cast<int>(x.device().index());
    if (dev < 0) {
        C10_CUDA_CHECK(cudaGetDevice(&dev));
    }

    const auto* x_ptr = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
    const auto* w1_ptr = reinterpret_cast<const __nv_bfloat16*>(w13.data_ptr());
    const auto* w3_ptr = w1_ptr + N64 * K64;
    const auto* dh_ptr = reinterpret_cast<const __nv_bfloat16*>(dh.data_ptr());
    auto* d13_ptr = reinterpret_cast<__nv_bfloat16*>(d13.data_ptr());

    const bool fast_n = ((N & 63) == 0) &&
                        ((reinterpret_cast<uintptr_t>(dh_ptr) & 15u) == 0u) &&
                        ((reinterpret_cast<uintptr_t>(d13_ptr) & 15u) == 0u);
    if (fast_n) {
        dispatch_swiglu_kernel<true, false>(
            x_ptr, w1_ptr, w3_ptr, dh_ptr, d13_ptr, M, N, K, dev, stream);
    } else {
        dispatch_swiglu_kernel<true, true>(
            x_ptr, w1_ptr, w3_ptr, dh_ptr, d13_ptr, M, N, K, dev, stream);
    }
}

}  // namespace katago_ptx
