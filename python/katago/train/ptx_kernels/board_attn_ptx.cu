// Blackwell (sm_100a, CUDA 12.9) native CUDA + inline PTX variable-length
// FlashAttention forward & 2-pass zero-atomic backward for KataGo packed Go boards.
//
// Tensor layouts:
//   q, k, v, o, do_, dq, dk, dv : (1, H, T, 32) contiguous BF16
//   lse                         : (1, H, T)     contiguous FP32 (log2 domain)
//   cu_seqlens                  : (num_seqs + 1,) contiguous INT32 on CUDA
//
// Architecture:
//   - D = 32 specialized: full Q (fwd, bwd-dQ) or K+V (bwd-dKV) warp tiles stay
//     100% in registers (8 uint32 regs per [16, 32] BF16 tile).
//   - Inline PTX mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 (FP32 acc).
//   - Inline PTX ldmatrix.sync.aligned.m8n8.x4{.trans}.shared.b16 with
//     CUTLASS Swizzle<2,3,3> XOR swizzling (chunk ^ ((row >> 1) & 3)) for
//     provably 0-way shared memory bank conflicts across all ldmatrix & cp.async waves.
//   - 3-stage cp.async.cg.shared.global.L2::128B pipeline (only 1 __syncthreads()
//     per tile, 24 KB / 25.5 KB static SMEM, zero register spilling).
//   - Peeled full-tile fast path (zero mask_n / mask_m branches) + masked tail tile
//     with cp.async zero-fill for exact variable-length boundaries (seq_len in [1..361]).
//   - Backward Pass 1: fused delta = sum(o * do) + zero-atomic BF16 dQ.
//   - Backward Pass 2: transposed S^T = K @ Q^T, dV += P^T @ dO, dP^T = V @ dO^T,
//     dK += dS^T @ Q (zero P / dS SMEM transpose, 16-col sub-tiles for low reg usage).

#include "ptx_kernels.h"

#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace katago_ptx {
namespace {

constexpr int HEAD_DIM = 32;
constexpr int BLOCK_M = 64;
constexpr int BLOCK_N = 64;
constexpr int NUM_WARPS = 4;
constexpr int THREADS_PER_BLOCK = NUM_WARPS * 32;  // 128
constexpr int NUM_STAGES = 3;
constexpr float LOG2E = 1.44269504088896340736f;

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

__device__ __forceinline__ void cp_async_ca_4(uint32_t smem_addr, const void* gmem_ptr) {
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 4;\n"
        :: "r"(smem_addr), "l"(gmem_ptr)
        : "memory");
}

__device__ __forceinline__ void cp_async_ca_4_zfill(
    uint32_t smem_addr, const void* gmem_ptr, int src_size) {
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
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

__device__ __forceinline__ void ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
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
// Shared Memory Staging Layouts (128B-aligned, Swizzle<2,3,3>)
// ============================================================================

struct __align__(128) KvStageSmem {
    uint16_t k[BLOCK_N * HEAD_DIM];  // 4096 B (BF16 storage, trivial POD)
    uint16_t v[BLOCK_N * HEAD_DIM];  // 4096 B
};
static_assert(sizeof(KvStageSmem) == 8192, "KvStageSmem must be 8192 bytes");

struct __align__(128) DkvStageSmem {
    uint16_t q[BLOCK_M * HEAD_DIM];    // 4096 B (BF16 storage, trivial POD)
    uint16_t do_[BLOCK_M * HEAD_DIM];  // 4096 B
    float lse[BLOCK_M];                // 256 B
    float delta[BLOCK_M];              // 256 B
};
static_assert(sizeof(DkvStageSmem) == 8704, "DkvStageSmem must be 8704 bytes");
static_assert(offsetof(DkvStageSmem, lse) == 8192, "lse offset mismatch");
static_assert(offsetof(DkvStageSmem, delta) == 8448, "delta offset mismatch");

// ============================================================================
// Direct Register Load / Store & cp.async Tile Helpers
// ============================================================================

// Loads a [16, 32] BF16 slice starting at row `row_warp` directly into
// mma.m16n8k16 A-operand layout: frag[2][4] (k=0..15, k=16..31).
// Out-of-bounds rows (>= seq_len) are zero-filled.
__device__ __forceinline__ void load_warp_A_bf16_d32(
    uint32_t frag[2][4],
    const __nv_bfloat16* __restrict__ mat_base,
    int row_warp,
    int seq_len,
    int group_id,
    int t) {
    const int r0 = row_warp + group_id;
    const int r1 = r0 + 8;
    const int c_off = t * 2;
    if (r0 < seq_len) {
        const uint32_t* p0 = reinterpret_cast<const uint32_t*>(mat_base + r0 * HEAD_DIM + c_off);
        frag[0][0] = p0[0];
        frag[0][2] = p0[4];
        frag[1][0] = p0[8];
        frag[1][2] = p0[12];
    } else {
        frag[0][0] = 0u;
        frag[0][2] = 0u;
        frag[1][0] = 0u;
        frag[1][2] = 0u;
    }
    if (r1 < seq_len) {
        const uint32_t* p1 = reinterpret_cast<const uint32_t*>(mat_base + r1 * HEAD_DIM + c_off);
        frag[0][1] = p1[0];
        frag[0][3] = p1[4];
        frag[1][1] = p1[8];
        frag[1][3] = p1[12];
    } else {
        frag[0][1] = 0u;
        frag[0][3] = 0u;
        frag[1][1] = 0u;
        frag[1][3] = 0u;
    }
}

// Stores a [16, 32] FP32 accumulator acc[4][4] (4 m16n8 tiles along D=32) as BF16,
// scaling row r0 by scale0 and row r1 by scale1.
__device__ __forceinline__ void store_warp_acc_bf16_d32(
    __nv_bfloat16* __restrict__ out_base,
    const float acc[4][4],
    int row_warp,
    int seq_len,
    int group_id,
    int t,
    float scale0,
    float scale1) {
    const int r0 = row_warp + group_id;
    const int r1 = r0 + 8;
    const int c_off = t * 2;
    if (r0 < seq_len) {
        uint32_t* p0 = reinterpret_cast<uint32_t*>(out_base + r0 * HEAD_DIM + c_off);
        p0[0]  = pack_bf16x2(acc[0][0] * scale0, acc[0][1] * scale0);
        p0[4]  = pack_bf16x2(acc[1][0] * scale0, acc[1][1] * scale0);
        p0[8]  = pack_bf16x2(acc[2][0] * scale0, acc[2][1] * scale0);
        p0[12] = pack_bf16x2(acc[3][0] * scale0, acc[3][1] * scale0);
    }
    if (r1 < seq_len) {
        uint32_t* p1 = reinterpret_cast<uint32_t*>(out_base + r1 * HEAD_DIM + c_off);
        p1[0]  = pack_bf16x2(acc[0][2] * scale1, acc[0][3] * scale1);
        p1[4]  = pack_bf16x2(acc[1][2] * scale1, acc[1][3] * scale1);
        p1[8]  = pack_bf16x2(acc[2][2] * scale1, acc[2][3] * scale1);
        p1[12] = pack_bf16x2(acc[3][2] * scale1, acc[3][3] * scale1);
    }
}

__device__ __forceinline__ void cp_async_kv_full(
    uint32_t smem_base,
    int st,
    int row0,
    const __nv_bfloat16* __restrict__ K_b,
    const __nv_bfloat16* __restrict__ V_b,
    int r0_cp,
    int r1_cp,
    int c_elem,
    uint32_t cp_smem_off0,
    uint32_t cp_smem_off1) {
    const uint32_t sK = smem_base + static_cast<uint32_t>(st) * sizeof(KvStageSmem);
    const uint32_t sV = sK + 4096u;
    const int g0 = (row0 + r0_cp) * HEAD_DIM + c_elem;
    const int g1 = (row0 + r1_cp) * HEAD_DIM + c_elem;
    cp_async_cg_16(sK + cp_smem_off0, K_b + g0);
    cp_async_cg_16(sK + cp_smem_off1, K_b + g1);
    cp_async_cg_16(sV + cp_smem_off0, V_b + g0);
    cp_async_cg_16(sV + cp_smem_off1, V_b + g1);
}

__device__ __forceinline__ void cp_async_kv_tail(
    uint32_t smem_base,
    int st,
    int row0,
    int rem,
    int seq_len,
    const __nv_bfloat16* __restrict__ K_b,
    const __nv_bfloat16* __restrict__ V_b,
    int r0_cp,
    int r1_cp,
    int c_elem,
    uint32_t cp_smem_off0,
    uint32_t cp_smem_off1) {
    const uint32_t sK = smem_base + static_cast<uint32_t>(st) * sizeof(KvStageSmem);
    const uint32_t sV = sK + 4096u;
    const int sz0 = (r0_cp < rem) ? 16 : 0;
    const int sz1 = (r1_cp < rem) ? 16 : 0;
    const int safe_r0 = (r0_cp < rem) ? (row0 + r0_cp) : (seq_len - 1);
    const int safe_r1 = (r1_cp < rem) ? (row0 + r1_cp) : (seq_len - 1);
    const int g0 = safe_r0 * HEAD_DIM + c_elem;
    const int g1 = safe_r1 * HEAD_DIM + c_elem;
    cp_async_cg_16_zfill(sK + cp_smem_off0, K_b + g0, sz0);
    cp_async_cg_16_zfill(sK + cp_smem_off1, K_b + g1, sz1);
    cp_async_cg_16_zfill(sV + cp_smem_off0, V_b + g0, sz0);
    cp_async_cg_16_zfill(sV + cp_smem_off1, V_b + g1, sz1);
}

__device__ __forceinline__ void cp_async_qdo_full(
    uint32_t smem_base,
    int st,
    int row0,
    const __nv_bfloat16* __restrict__ Q_b,
    const __nv_bfloat16* __restrict__ DO_b,
    const float* __restrict__ vec_gmem_base,
    int r0_cp,
    int r1_cp,
    int c_elem,
    uint32_t cp_smem_off0,
    uint32_t cp_smem_off1,
    int vec_idx,
    uint32_t vec_smem_off) {
    const uint32_t st_base = smem_base + static_cast<uint32_t>(st) * sizeof(DkvStageSmem);
    const uint32_t sQ = st_base;
    const uint32_t sdO = st_base + 4096u;
    const int g0 = (row0 + r0_cp) * HEAD_DIM + c_elem;
    const int g1 = (row0 + r1_cp) * HEAD_DIM + c_elem;
    cp_async_cg_16(sQ + cp_smem_off0, Q_b + g0);
    cp_async_cg_16(sQ + cp_smem_off1, Q_b + g1);
    cp_async_cg_16(sdO + cp_smem_off0, DO_b + g0);
    cp_async_cg_16(sdO + cp_smem_off1, DO_b + g1);
    cp_async_ca_4(st_base + vec_smem_off, vec_gmem_base + row0 + vec_idx);
}

__device__ __forceinline__ void cp_async_qdo_tail(
    uint32_t smem_base,
    int st,
    int row0,
    int rem,
    int seq_len,
    const __nv_bfloat16* __restrict__ Q_b,
    const __nv_bfloat16* __restrict__ DO_b,
    const float* __restrict__ vec_gmem_base,
    int r0_cp,
    int r1_cp,
    int c_elem,
    uint32_t cp_smem_off0,
    uint32_t cp_smem_off1,
    int vec_idx,
    uint32_t vec_smem_off) {
    const uint32_t st_base = smem_base + static_cast<uint32_t>(st) * sizeof(DkvStageSmem);
    const uint32_t sQ = st_base;
    const uint32_t sdO = st_base + 4096u;
    const int sz0 = (r0_cp < rem) ? 16 : 0;
    const int sz1 = (r1_cp < rem) ? 16 : 0;
    const int safe_r0 = (r0_cp < rem) ? (row0 + r0_cp) : (seq_len - 1);
    const int safe_r1 = (r1_cp < rem) ? (row0 + r1_cp) : (seq_len - 1);
    const int g0 = safe_r0 * HEAD_DIM + c_elem;
    const int g1 = safe_r1 * HEAD_DIM + c_elem;
    cp_async_cg_16_zfill(sQ + cp_smem_off0, Q_b + g0, sz0);
    cp_async_cg_16_zfill(sQ + cp_smem_off1, Q_b + g1, sz1);
    cp_async_cg_16_zfill(sdO + cp_smem_off0, DO_b + g0, sz0);
    cp_async_cg_16_zfill(sdO + cp_smem_off1, DO_b + g1, sz1);
    const int sz_v = (vec_idx < rem) ? 4 : 0;
    const int safe_v = (vec_idx < rem) ? (row0 + vec_idx) : (seq_len - 1);
    cp_async_ca_4_zfill(st_base + vec_smem_off, vec_gmem_base + safe_v, sz_v);
}

// ============================================================================
// Backward Sub-tile Compute Helpers (Compile-Time IS_TAIL Specialization)
// ============================================================================

template <bool IS_TAIL>
__device__ __forceinline__ void bwd_dq_subtile(
    float dq_acc[4][4],
    const uint32_t q_frag[2][4],
    const uint32_t do_frag[2][4],
    uint32_t sK,
    uint32_t sV,
    uint32_t ldm_off_c0,
    uint32_t ldm_off_c16,
    int n_sub,
    int rem,
    int t,
    float scale_log2,
    float neg_lse0,
    float neg_lse1,
    float delta0,
    float delta1) {
    const uint32_t row_bytes = static_cast<uint32_t>(n_sub) * 1024u;

    // 1. S[16, 16] = Q[16, 32] @ K[n_off:n_off+16, 0:32]^T
    float s0[4], s1[4];
    {
        uint32_t k00, k10, k01, k11;
        ldmatrix_x4(k00, k10, k01, k11, sK + row_bytes + ldm_off_c0);
        mma_m16n8k16_bf16(
            s0[0], s0[1], s0[2], s0[3],
            q_frag[0][0], q_frag[0][1], q_frag[0][2], q_frag[0][3],
            k00, k01, 0.0f, 0.0f, 0.0f, 0.0f);
        mma_m16n8k16_bf16(
            s1[0], s1[1], s1[2], s1[3],
            q_frag[0][0], q_frag[0][1], q_frag[0][2], q_frag[0][3],
            k10, k11, 0.0f, 0.0f, 0.0f, 0.0f);

        ldmatrix_x4(k00, k10, k01, k11, sK + row_bytes + ldm_off_c16);
        mma_m16n8k16_bf16(
            s0[0], s0[1], s0[2], s0[3],
            q_frag[1][0], q_frag[1][1], q_frag[1][2], q_frag[1][3],
            k00, k01, s0[0], s0[1], s0[2], s0[3]);
        mma_m16n8k16_bf16(
            s1[0], s1[1], s1[2], s1[3],
            q_frag[1][0], q_frag[1][1], q_frag[1][2], q_frag[1][3],
            k10, k11, s1[0], s1[1], s1[2], s1[3]);
    }

    // 2. P[16, 16] = exp2(S * scale_log2 - lse) (SFU ops overlap with step 3 MMAs)
    float p0[4], p1[4];
    if constexpr (!IS_TAIL) {
        (void)rem;
        (void)t;
        p0[0] = ex2_approx_ftz(fmaf(s0[0], scale_log2, neg_lse0));
        p0[1] = ex2_approx_ftz(fmaf(s0[1], scale_log2, neg_lse0));
        p0[2] = ex2_approx_ftz(fmaf(s0[2], scale_log2, neg_lse1));
        p0[3] = ex2_approx_ftz(fmaf(s0[3], scale_log2, neg_lse1));
        p1[0] = ex2_approx_ftz(fmaf(s1[0], scale_log2, neg_lse0));
        p1[1] = ex2_approx_ftz(fmaf(s1[1], scale_log2, neg_lse0));
        p1[2] = ex2_approx_ftz(fmaf(s1[2], scale_log2, neg_lse1));
        p1[3] = ex2_approx_ftz(fmaf(s1[3], scale_log2, neg_lse1));
    } else {
        const int n_off = n_sub * 16;
        const int c0 = n_off + t * 2;
        const int c1 = c0 + 1;
        const int c2 = n_off + 8 + t * 2;
        const int c3 = c2 + 1;
        const bool v0 = (c0 < rem);
        const bool v1 = (c1 < rem);
        const bool v2 = (c2 < rem);
        const bool v3 = (c3 < rem);
        p0[0] = v0 ? ex2_approx_ftz(fmaf(s0[0], scale_log2, neg_lse0)) : 0.0f;
        p0[1] = v1 ? ex2_approx_ftz(fmaf(s0[1], scale_log2, neg_lse0)) : 0.0f;
        p0[2] = v0 ? ex2_approx_ftz(fmaf(s0[2], scale_log2, neg_lse1)) : 0.0f;
        p0[3] = v1 ? ex2_approx_ftz(fmaf(s0[3], scale_log2, neg_lse1)) : 0.0f;
        p1[0] = v2 ? ex2_approx_ftz(fmaf(s1[0], scale_log2, neg_lse0)) : 0.0f;
        p1[1] = v3 ? ex2_approx_ftz(fmaf(s1[1], scale_log2, neg_lse0)) : 0.0f;
        p1[2] = v2 ? ex2_approx_ftz(fmaf(s1[2], scale_log2, neg_lse1)) : 0.0f;
        p1[3] = v3 ? ex2_approx_ftz(fmaf(s1[3], scale_log2, neg_lse1)) : 0.0f;
    }

    // 3. dP[16, 16] = dO[16, 32] @ V[n_off:n_off+16, 0:32]^T
    float dp0[4], dp1[4];
    {
        uint32_t v00, v10, v01, v11;
        ldmatrix_x4(v00, v10, v01, v11, sV + row_bytes + ldm_off_c0);
        mma_m16n8k16_bf16(
            dp0[0], dp0[1], dp0[2], dp0[3],
            do_frag[0][0], do_frag[0][1], do_frag[0][2], do_frag[0][3],
            v00, v01, 0.0f, 0.0f, 0.0f, 0.0f);
        mma_m16n8k16_bf16(
            dp1[0], dp1[1], dp1[2], dp1[3],
            do_frag[0][0], do_frag[0][1], do_frag[0][2], do_frag[0][3],
            v10, v11, 0.0f, 0.0f, 0.0f, 0.0f);

        ldmatrix_x4(v00, v10, v01, v11, sV + row_bytes + ldm_off_c16);
        mma_m16n8k16_bf16(
            dp0[0], dp0[1], dp0[2], dp0[3],
            do_frag[1][0], do_frag[1][1], do_frag[1][2], do_frag[1][3],
            v00, v01, dp0[0], dp0[1], dp0[2], dp0[3]);
        mma_m16n8k16_bf16(
            dp1[0], dp1[1], dp1[2], dp1[3],
            do_frag[1][0], do_frag[1][1], do_frag[1][2], do_frag[1][3],
            v10, v11, dp1[0], dp1[1], dp1[2], dp1[3]);
    }

    // 4. dS = P * (dP - delta) -> pack BF16 A-fragment
    const uint32_t ds0 = pack_bf16x2(p0[0] * (dp0[0] - delta0), p0[1] * (dp0[1] - delta0));
    const uint32_t ds1 = pack_bf16x2(p0[2] * (dp0[2] - delta1), p0[3] * (dp0[3] - delta1));
    const uint32_t ds2 = pack_bf16x2(p1[0] * (dp1[0] - delta0), p1[1] * (dp1[1] - delta0));
    const uint32_t ds3 = pack_bf16x2(p1[2] * (dp1[2] - delta1), p1[3] * (dp1[3] - delta1));

    // 5. dQ_acc[16, 32] += dS[16, 16] @ K[n_off:n_off+16, 0:32]
    uint32_t kt00, kt01, kt10, kt11;
    ldmatrix_x4_trans(kt00, kt01, kt10, kt11, sK + row_bytes + ldm_off_c0);
    mma_m16n8k16_bf16(
        dq_acc[0][0], dq_acc[0][1], dq_acc[0][2], dq_acc[0][3],
        ds0, ds1, ds2, ds3, kt00, kt01,
        dq_acc[0][0], dq_acc[0][1], dq_acc[0][2], dq_acc[0][3]);
    mma_m16n8k16_bf16(
        dq_acc[1][0], dq_acc[1][1], dq_acc[1][2], dq_acc[1][3],
        ds0, ds1, ds2, ds3, kt10, kt11,
        dq_acc[1][0], dq_acc[1][1], dq_acc[1][2], dq_acc[1][3]);

    ldmatrix_x4_trans(kt00, kt01, kt10, kt11, sK + row_bytes + ldm_off_c16);
    mma_m16n8k16_bf16(
        dq_acc[2][0], dq_acc[2][1], dq_acc[2][2], dq_acc[2][3],
        ds0, ds1, ds2, ds3, kt00, kt01,
        dq_acc[2][0], dq_acc[2][1], dq_acc[2][2], dq_acc[2][3]);
    mma_m16n8k16_bf16(
        dq_acc[3][0], dq_acc[3][1], dq_acc[3][2], dq_acc[3][3],
        ds0, ds1, ds2, ds3, kt10, kt11,
        dq_acc[3][0], dq_acc[3][1], dq_acc[3][2], dq_acc[3][3]);
}

template <bool IS_TAIL>
__device__ __forceinline__ void bwd_dkv_subtile(
    float dk_acc[4][4],
    float dv_acc[4][4],
    const uint32_t k_frag[2][4],
    const uint32_t v_frag[2][4],
    uint32_t sQ,
    uint32_t sdO,
    const float* sLSE,
    const float* sDELTA,
    uint32_t ldm_off_c0,
    uint32_t ldm_off_c16,
    int m_sub,
    int rem,
    int t,
    float scale_log2) {
    const int m_off = m_sub * 16;
    const uint32_t row_bytes = static_cast<uint32_t>(m_sub) * 1024u;

    // 1. S^T[16, 16] = K[16, 32] @ Q[m_off:m_off+16, 0:32]^T
    float st0[4], st1[4];
    {
        uint32_t q00, q10, q01, q11;
        ldmatrix_x4(q00, q10, q01, q11, sQ + row_bytes + ldm_off_c0);
        mma_m16n8k16_bf16(
            st0[0], st0[1], st0[2], st0[3],
            k_frag[0][0], k_frag[0][1], k_frag[0][2], k_frag[0][3],
            q00, q01, 0.0f, 0.0f, 0.0f, 0.0f);
        mma_m16n8k16_bf16(
            st1[0], st1[1], st1[2], st1[3],
            k_frag[0][0], k_frag[0][1], k_frag[0][2], k_frag[0][3],
            q10, q11, 0.0f, 0.0f, 0.0f, 0.0f);

        ldmatrix_x4(q00, q10, q01, q11, sQ + row_bytes + ldm_off_c16);
        mma_m16n8k16_bf16(
            st0[0], st0[1], st0[2], st0[3],
            k_frag[1][0], k_frag[1][1], k_frag[1][2], k_frag[1][3],
            q00, q01, st0[0], st0[1], st0[2], st0[3]);
        mma_m16n8k16_bf16(
            st1[0], st1[1], st1[2], st1[3],
            k_frag[1][0], k_frag[1][1], k_frag[1][2], k_frag[1][3],
            q10, q11, st1[0], st1[1], st1[2], st1[3]);
    }

    // 2. P^T[16, 16] = exp2(S^T * scale_log2 - lse[None, :])
    //    8B float2 broadcast loads from SMEM -> 0 bank conflicts
    const float2 lse01 = *reinterpret_cast<const float2*>(&sLSE[m_off + t * 2]);
    const float2 lse23 = *reinterpret_cast<const float2*>(&sLSE[m_off + 8 + t * 2]);
    const float nl0 = -lse01.x;
    const float nl1 = -lse01.y;
    const float nl2 = -lse23.x;
    const float nl3 = -lse23.y;

    float pt0[4], pt1[4];
    if constexpr (!IS_TAIL) {
        (void)rem;
        pt0[0] = ex2_approx_ftz(fmaf(st0[0], scale_log2, nl0));
        pt0[1] = ex2_approx_ftz(fmaf(st0[1], scale_log2, nl1));
        pt0[2] = ex2_approx_ftz(fmaf(st0[2], scale_log2, nl0));
        pt0[3] = ex2_approx_ftz(fmaf(st0[3], scale_log2, nl1));
        pt1[0] = ex2_approx_ftz(fmaf(st1[0], scale_log2, nl2));
        pt1[1] = ex2_approx_ftz(fmaf(st1[1], scale_log2, nl3));
        pt1[2] = ex2_approx_ftz(fmaf(st1[2], scale_log2, nl2));
        pt1[3] = ex2_approx_ftz(fmaf(st1[3], scale_log2, nl3));
    } else {
        const int c0 = m_off + t * 2;
        const int c1 = c0 + 1;
        const int c2 = m_off + 8 + t * 2;
        const int c3 = c2 + 1;
        const bool v0 = (c0 < rem);
        const bool v1 = (c1 < rem);
        const bool v2 = (c2 < rem);
        const bool v3 = (c3 < rem);
        pt0[0] = v0 ? ex2_approx_ftz(fmaf(st0[0], scale_log2, nl0)) : 0.0f;
        pt0[1] = v1 ? ex2_approx_ftz(fmaf(st0[1], scale_log2, nl1)) : 0.0f;
        pt0[2] = v0 ? ex2_approx_ftz(fmaf(st0[2], scale_log2, nl0)) : 0.0f;
        pt0[3] = v1 ? ex2_approx_ftz(fmaf(st0[3], scale_log2, nl1)) : 0.0f;
        pt1[0] = v2 ? ex2_approx_ftz(fmaf(st1[0], scale_log2, nl2)) : 0.0f;
        pt1[1] = v3 ? ex2_approx_ftz(fmaf(st1[1], scale_log2, nl3)) : 0.0f;
        pt1[2] = v2 ? ex2_approx_ftz(fmaf(st1[2], scale_log2, nl2)) : 0.0f;
        pt1[3] = v3 ? ex2_approx_ftz(fmaf(st1[3], scale_log2, nl3)) : 0.0f;
    }

    // 3. dP^T[16, 16] = V[16, 32] @ dO[m_off:m_off+16, 0:32]^T
    //    (independent of P^T -> overlaps with SFU ex2 above)
    float dpt0[4], dpt1[4];
    {
        uint32_t do00, do10, do01, do11;
        ldmatrix_x4(do00, do10, do01, do11, sdO + row_bytes + ldm_off_c0);
        mma_m16n8k16_bf16(
            dpt0[0], dpt0[1], dpt0[2], dpt0[3],
            v_frag[0][0], v_frag[0][1], v_frag[0][2], v_frag[0][3],
            do00, do01, 0.0f, 0.0f, 0.0f, 0.0f);
        mma_m16n8k16_bf16(
            dpt1[0], dpt1[1], dpt1[2], dpt1[3],
            v_frag[0][0], v_frag[0][1], v_frag[0][2], v_frag[0][3],
            do10, do11, 0.0f, 0.0f, 0.0f, 0.0f);

        ldmatrix_x4(do00, do10, do01, do11, sdO + row_bytes + ldm_off_c16);
        mma_m16n8k16_bf16(
            dpt0[0], dpt0[1], dpt0[2], dpt0[3],
            v_frag[1][0], v_frag[1][1], v_frag[1][2], v_frag[1][3],
            do00, do01, dpt0[0], dpt0[1], dpt0[2], dpt0[3]);
        mma_m16n8k16_bf16(
            dpt1[0], dpt1[1], dpt1[2], dpt1[3],
            v_frag[1][0], v_frag[1][1], v_frag[1][2], v_frag[1][3],
            do10, do11, dpt1[0], dpt1[1], dpt1[2], dpt1[3]);
    }

    // 4. Pack P^T and dS^T = P^T * (dP^T - delta[None, :]) into BF16 A-fragments
    const float2 del01 = *reinterpret_cast<const float2*>(&sDELTA[m_off + t * 2]);
    const float2 del23 = *reinterpret_cast<const float2*>(&sDELTA[m_off + 8 + t * 2]);

    const uint32_t pt_a0 = pack_bf16x2(pt0[0], pt0[1]);
    const uint32_t pt_a1 = pack_bf16x2(pt0[2], pt0[3]);
    const uint32_t pt_a2 = pack_bf16x2(pt1[0], pt1[1]);
    const uint32_t pt_a3 = pack_bf16x2(pt1[2], pt1[3]);

    const uint32_t dst_a0 =
        pack_bf16x2(pt0[0] * (dpt0[0] - del01.x), pt0[1] * (dpt0[1] - del01.y));
    const uint32_t dst_a1 =
        pack_bf16x2(pt0[2] * (dpt0[2] - del01.x), pt0[3] * (dpt0[3] - del01.y));
    const uint32_t dst_a2 =
        pack_bf16x2(pt1[0] * (dpt1[0] - del23.x), pt1[1] * (dpt1[1] - del23.y));
    const uint32_t dst_a3 =
        pack_bf16x2(pt1[2] * (dpt1[2] - del23.x), pt1[3] * (dpt1[3] - del23.y));

    // 5. dV_acc[16, 32] += P^T[16, 16] @ dO[m_off:m_off+16, 0:32]
    {
        uint32_t dot00, dot01, dot10, dot11;
        ldmatrix_x4_trans(dot00, dot01, dot10, dot11, sdO + row_bytes + ldm_off_c0);
        mma_m16n8k16_bf16(
            dv_acc[0][0], dv_acc[0][1], dv_acc[0][2], dv_acc[0][3],
            pt_a0, pt_a1, pt_a2, pt_a3, dot00, dot01,
            dv_acc[0][0], dv_acc[0][1], dv_acc[0][2], dv_acc[0][3]);
        mma_m16n8k16_bf16(
            dv_acc[1][0], dv_acc[1][1], dv_acc[1][2], dv_acc[1][3],
            pt_a0, pt_a1, pt_a2, pt_a3, dot10, dot11,
            dv_acc[1][0], dv_acc[1][1], dv_acc[1][2], dv_acc[1][3]);

        ldmatrix_x4_trans(dot00, dot01, dot10, dot11, sdO + row_bytes + ldm_off_c16);
        mma_m16n8k16_bf16(
            dv_acc[2][0], dv_acc[2][1], dv_acc[2][2], dv_acc[2][3],
            pt_a0, pt_a1, pt_a2, pt_a3, dot00, dot01,
            dv_acc[2][0], dv_acc[2][1], dv_acc[2][2], dv_acc[2][3]);
        mma_m16n8k16_bf16(
            dv_acc[3][0], dv_acc[3][1], dv_acc[3][2], dv_acc[3][3],
            pt_a0, pt_a1, pt_a2, pt_a3, dot10, dot11,
            dv_acc[3][0], dv_acc[3][1], dv_acc[3][2], dv_acc[3][3]);
    }

    // 6. dK_acc[16, 32] += dS^T[16, 16] @ Q[m_off:m_off+16, 0:32]
    {
        uint32_t qt00, qt01, qt10, qt11;
        ldmatrix_x4_trans(qt00, qt01, qt10, qt11, sQ + row_bytes + ldm_off_c0);
        mma_m16n8k16_bf16(
            dk_acc[0][0], dk_acc[0][1], dk_acc[0][2], dk_acc[0][3],
            dst_a0, dst_a1, dst_a2, dst_a3, qt00, qt01,
            dk_acc[0][0], dk_acc[0][1], dk_acc[0][2], dk_acc[0][3]);
        mma_m16n8k16_bf16(
            dk_acc[1][0], dk_acc[1][1], dk_acc[1][2], dk_acc[1][3],
            dst_a0, dst_a1, dst_a2, dst_a3, qt10, qt11,
            dk_acc[1][0], dk_acc[1][1], dk_acc[1][2], dk_acc[1][3]);

        ldmatrix_x4_trans(qt00, qt01, qt10, qt11, sQ + row_bytes + ldm_off_c16);
        mma_m16n8k16_bf16(
            dk_acc[2][0], dk_acc[2][1], dk_acc[2][2], dk_acc[2][3],
            dst_a0, dst_a1, dst_a2, dst_a3, qt00, qt01,
            dk_acc[2][0], dk_acc[2][1], dk_acc[2][2], dk_acc[2][3]);
        mma_m16n8k16_bf16(
            dk_acc[3][0], dk_acc[3][1], dk_acc[3][2], dk_acc[3][3],
            dst_a0, dst_a1, dst_a2, dst_a3, qt10, qt11,
            dk_acc[3][0], dk_acc[3][1], dk_acc[3][2], dk_acc[3][3]);
    }
}

// ============================================================================
// Forward Kernel: BLOCK_M=64, BLOCK_N=64, D=32, 4 warps, 3-stage cp.async
// ============================================================================

__global__ void __launch_bounds__(THREADS_PER_BLOCK, 4)
_board_attn_varlen_fwd_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    __nv_bfloat16* __restrict__ O,
    float* __restrict__ LSE,
    const int32_t* __restrict__ cu_seqlens,
    float scale_log2,
    int T,
    int num_qblocks) {
    const int bx = static_cast<int>(blockIdx.x);
    const int b = bx / num_qblocks;
    const int qb = bx - b * num_qblocks;
    const int h = static_cast<int>(blockIdx.y);

    const int start = cu_seqlens[b];
    const int seq_len = cu_seqlens[b + 1] - start;
    const int m_block = qb * BLOCK_M;
    if (m_block >= seq_len) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int t = lane & 3;
    const int m_warp = m_block + warp_id * 16;

    const int64_t row_base = static_cast<int64_t>(h) * T + start;
    const int64_t elem_base = row_base * HEAD_DIM;
    const __nv_bfloat16* Q_b = Q + elem_base;
    const __nv_bfloat16* K_b = K + elem_base;
    const __nv_bfloat16* V_b = V + elem_base;
    __nv_bfloat16* O_b = O + elem_base;
    float* LSE_b = LSE + row_base;

    __shared__ __align__(128) KvStageSmem smem[NUM_STAGES];
    const uint32_t smem_base = smem_u32(&smem[0]);

    // Precompute cp.async swizzled SMEM offsets (Swizzle<2,3,3>: chunk ^ ((r >> 1) & 3))
    const int r0_cp = tid >> 2;  // 0..31
    const int r1_cp = r0_cp + 32;
    const int c_cp = tid & 3;    // 0..3 (16B chunk = 8 BF16s)
    const int c_elem = c_cp << 3;
    const uint32_t cp_smem_off0 =
        static_cast<uint32_t>((r0_cp << 6) + ((c_cp ^ ((r0_cp >> 1) & 3)) << 4));
    const uint32_t cp_smem_off1 = cp_smem_off0 + 2048u;

    // Precompute ldmatrix swizzled SMEM offsets (for col_off = 0 and col_off = 16)
    const int row_local = lane & 15;
    const int swiz_c0 = (lane >> 4) ^ ((row_local >> 1) & 3);
    const uint32_t ldm_off_c0 = static_cast<uint32_t>((row_local << 6) + (swiz_c0 << 4));
    const uint32_t ldm_off_c16 = static_cast<uint32_t>((row_local << 6) + ((swiz_c0 ^ 2) << 4));

    const int full_tiles = seq_len >> 6;
    const int rem = seq_len & 63;
    const bool has_tail = (rem != 0);
    const int num_tiles = full_tiles + (has_tail ? 1 : 0);

    // Prologue: launch cp.async for tiles 0 and 1 BEFORE loading Q into registers
    if (full_tiles > 0) {
        cp_async_kv_full(smem_base, 0, 0, K_b, V_b, r0_cp, r1_cp, c_elem, cp_smem_off0, cp_smem_off1);
    } else {
        cp_async_kv_tail(smem_base, 0, 0, rem, seq_len, K_b, V_b, r0_cp, r1_cp, c_elem, cp_smem_off0, cp_smem_off1);
    }
    cp_async_commit_group();

    if (num_tiles > 1) {
        if (full_tiles > 1) {
            cp_async_kv_full(smem_base, 1, BLOCK_N, K_b, V_b, r0_cp, r1_cp, c_elem, cp_smem_off0, cp_smem_off1);
        } else {
            cp_async_kv_tail(smem_base, 1, BLOCK_N, rem, seq_len, K_b, V_b, r0_cp, r1_cp, c_elem, cp_smem_off0, cp_smem_off1);
        }
        cp_async_commit_group();
    }

    // Load Q[16, 32] into registers (overlaps with initial K/V cp.async)
    uint32_t q_frag[2][4];
    load_warp_A_bf16_d32(q_frag, Q_b, m_warp, seq_len, group_id, t);

    float o_acc[4][4];
#pragma unroll
    for (int di = 0; di < 4; ++di) {
        o_acc[di][0] = 0.0f;
        o_acc[di][1] = 0.0f;
        o_acc[di][2] = 0.0f;
        o_acc[di][3] = 0.0f;
    }
    float m0 = -INFINITY;
    float m1 = -INFINITY;
    float l0 = 0.0f;
    float l1 = 0.0f;

    int stage = 0;

    // ------------------------------------------------------------------------
    // Peeled Full-Tile Main Loop (zero tail masks / branches)
    // ------------------------------------------------------------------------
    for (int nb = 0; nb < full_tiles; ++nb) {
        if (nb + 1 < num_tiles) {
            cp_async_wait_group<1>();
        } else {
            cp_async_wait_group<0>();
        }
        __syncthreads();

        const int pf_tile = nb + 2;
        if (pf_tile < num_tiles) {
            int pf_stage = stage + 2;
            if (pf_stage >= NUM_STAGES) pf_stage -= NUM_STAGES;
            if (pf_tile < full_tiles) {
                cp_async_kv_full(smem_base, pf_stage, pf_tile * BLOCK_N, K_b, V_b,
                                 r0_cp, r1_cp, c_elem, cp_smem_off0, cp_smem_off1);
            } else {
                cp_async_kv_tail(smem_base, pf_stage, pf_tile * BLOCK_N, rem, seq_len, K_b, V_b,
                                 r0_cp, r1_cp, c_elem, cp_smem_off0, cp_smem_off1);
            }
            cp_async_commit_group();
        }

        const uint32_t sK = smem_base + static_cast<uint32_t>(stage) * sizeof(KvStageSmem);
        const uint32_t sV = sK + 4096u;

        // 1. S[16, 64] = Q[16, 32] @ K^T[32, 64]
        float s[8][4];
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const uint32_t row_bytes = static_cast<uint32_t>(ni) * 1024u;
            uint32_t k00, k10, k01, k11;
            ldmatrix_x4(k00, k10, k01, k11, sK + row_bytes + ldm_off_c0);
            mma_m16n8k16_bf16(
                s[2 * ni][0], s[2 * ni][1], s[2 * ni][2], s[2 * ni][3],
                q_frag[0][0], q_frag[0][1], q_frag[0][2], q_frag[0][3],
                k00, k01,
                0.0f, 0.0f, 0.0f, 0.0f);
            mma_m16n8k16_bf16(
                s[2 * ni + 1][0], s[2 * ni + 1][1], s[2 * ni + 1][2], s[2 * ni + 1][3],
                q_frag[0][0], q_frag[0][1], q_frag[0][2], q_frag[0][3],
                k10, k11,
                0.0f, 0.0f, 0.0f, 0.0f);

            ldmatrix_x4(k00, k10, k01, k11, sK + row_bytes + ldm_off_c16);
            mma_m16n8k16_bf16(
                s[2 * ni][0], s[2 * ni][1], s[2 * ni][2], s[2 * ni][3],
                q_frag[1][0], q_frag[1][1], q_frag[1][2], q_frag[1][3],
                k00, k01,
                s[2 * ni][0], s[2 * ni][1], s[2 * ni][2], s[2 * ni][3]);
            mma_m16n8k16_bf16(
                s[2 * ni + 1][0], s[2 * ni + 1][1], s[2 * ni + 1][2], s[2 * ni + 1][3],
                q_frag[1][0], q_frag[1][1], q_frag[1][2], q_frag[1][3],
                k10, k11,
                s[2 * ni + 1][0], s[2 * ni + 1][1], s[2 * ni + 1][2], s[2 * ni + 1][3]);
        }

        // 2. Online softmax (row max across 4-lane group; row sum deferred to epilogue)
        float m0_tile = fmaxf(s[0][0], s[0][1]);
        float m1_tile = fmaxf(s[0][2], s[0][3]);
#pragma unroll
        for (int j = 1; j < 8; ++j) {
            m0_tile = fmaxf(m0_tile, fmaxf(s[j][0], s[j][1]));
            m1_tile = fmaxf(m1_tile, fmaxf(s[j][2], s[j][3]));
        }
        m0_tile = fmaxf(m0_tile, __shfl_xor_sync(0xffffffffu, m0_tile, 1));
        m0_tile = fmaxf(m0_tile, __shfl_xor_sync(0xffffffffu, m0_tile, 2));
        m1_tile = fmaxf(m1_tile, __shfl_xor_sync(0xffffffffu, m1_tile, 1));
        m1_tile = fmaxf(m1_tile, __shfl_xor_sync(0xffffffffu, m1_tile, 2));

        const float m0_new = fmaxf(m0, m0_tile * scale_log2);
        const float m1_new = fmaxf(m1, m1_tile * scale_log2);
        const float alpha0 = ex2_approx_ftz(m0 - m0_new);
        const float alpha1 = ex2_approx_ftz(m1 - m1_new);
        m0 = m0_new;
        m1 = m1_new;

        l0 *= alpha0;
        l1 *= alpha1;
#pragma unroll
        for (int di = 0; di < 4; ++di) {
            o_acc[di][0] *= alpha0;
            o_acc[di][1] *= alpha0;
            o_acc[di][2] *= alpha1;
            o_acc[di][3] *= alpha1;
        }

        const float neg_m0 = -m0;
        const float neg_m1 = -m1;
        uint32_t p_frag[4][4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float p00 = ex2_approx_ftz(fmaf(s[2 * j][0], scale_log2, neg_m0));
            const float p01 = ex2_approx_ftz(fmaf(s[2 * j][1], scale_log2, neg_m0));
            const float p02 = ex2_approx_ftz(fmaf(s[2 * j][2], scale_log2, neg_m1));
            const float p03 = ex2_approx_ftz(fmaf(s[2 * j][3], scale_log2, neg_m1));
            const float p10 = ex2_approx_ftz(fmaf(s[2 * j + 1][0], scale_log2, neg_m0));
            const float p11 = ex2_approx_ftz(fmaf(s[2 * j + 1][1], scale_log2, neg_m0));
            const float p12 = ex2_approx_ftz(fmaf(s[2 * j + 1][2], scale_log2, neg_m1));
            const float p13 = ex2_approx_ftz(fmaf(s[2 * j + 1][3], scale_log2, neg_m1));

            l0 += (p00 + p01) + (p10 + p11);
            l1 += (p02 + p03) + (p12 + p13);

            p_frag[j][0] = pack_bf16x2(p00, p01);
            p_frag[j][1] = pack_bf16x2(p02, p03);
            p_frag[j][2] = pack_bf16x2(p10, p11);
            p_frag[j][3] = pack_bf16x2(p12, p13);
        }

        // 3. O_acc[16, 32] += P[16, 64] @ V[64, 32]
#pragma unroll
        for (int k_sub = 0; k_sub < 4; ++k_sub) {
            const uint32_t row_bytes = static_cast<uint32_t>(k_sub) * 1024u;
            uint32_t v00, v01, v10, v11;
            ldmatrix_x4_trans(v00, v01, v10, v11, sV + row_bytes + ldm_off_c0);
            mma_m16n8k16_bf16(
                o_acc[0][0], o_acc[0][1], o_acc[0][2], o_acc[0][3],
                p_frag[k_sub][0], p_frag[k_sub][1], p_frag[k_sub][2], p_frag[k_sub][3],
                v00, v01,
                o_acc[0][0], o_acc[0][1], o_acc[0][2], o_acc[0][3]);
            mma_m16n8k16_bf16(
                o_acc[1][0], o_acc[1][1], o_acc[1][2], o_acc[1][3],
                p_frag[k_sub][0], p_frag[k_sub][1], p_frag[k_sub][2], p_frag[k_sub][3],
                v10, v11,
                o_acc[1][0], o_acc[1][1], o_acc[1][2], o_acc[1][3]);

            ldmatrix_x4_trans(v00, v01, v10, v11, sV + row_bytes + ldm_off_c16);
            mma_m16n8k16_bf16(
                o_acc[2][0], o_acc[2][1], o_acc[2][2], o_acc[2][3],
                p_frag[k_sub][0], p_frag[k_sub][1], p_frag[k_sub][2], p_frag[k_sub][3],
                v00, v01,
                o_acc[2][0], o_acc[2][1], o_acc[2][2], o_acc[2][3]);
            mma_m16n8k16_bf16(
                o_acc[3][0], o_acc[3][1], o_acc[3][2], o_acc[3][3],
                p_frag[k_sub][0], p_frag[k_sub][1], p_frag[k_sub][2], p_frag[k_sub][3],
                v10, v11,
                o_acc[3][0], o_acc[3][1], o_acc[3][2], o_acc[3][3]);
        }

        if (++stage == NUM_STAGES) stage = 0;
    }

    // ------------------------------------------------------------------------
    // Optional Masked Tail Tile (rem in 1..63)
    // ------------------------------------------------------------------------
    if (has_tail) {
        cp_async_wait_group<0>();
        __syncthreads();

        const uint32_t sK = smem_base + static_cast<uint32_t>(stage) * sizeof(KvStageSmem);
        const uint32_t sV = sK + 4096u;

        float s[8][4];
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const uint32_t row_bytes = static_cast<uint32_t>(ni) * 1024u;
            uint32_t k00, k10, k01, k11;
            ldmatrix_x4(k00, k10, k01, k11, sK + row_bytes + ldm_off_c0);
            mma_m16n8k16_bf16(
                s[2 * ni][0], s[2 * ni][1], s[2 * ni][2], s[2 * ni][3],
                q_frag[0][0], q_frag[0][1], q_frag[0][2], q_frag[0][3],
                k00, k01,
                0.0f, 0.0f, 0.0f, 0.0f);
            mma_m16n8k16_bf16(
                s[2 * ni + 1][0], s[2 * ni + 1][1], s[2 * ni + 1][2], s[2 * ni + 1][3],
                q_frag[0][0], q_frag[0][1], q_frag[0][2], q_frag[0][3],
                k10, k11,
                0.0f, 0.0f, 0.0f, 0.0f);

            ldmatrix_x4(k00, k10, k01, k11, sK + row_bytes + ldm_off_c16);
            mma_m16n8k16_bf16(
                s[2 * ni][0], s[2 * ni][1], s[2 * ni][2], s[2 * ni][3],
                q_frag[1][0], q_frag[1][1], q_frag[1][2], q_frag[1][3],
                k00, k01,
                s[2 * ni][0], s[2 * ni][1], s[2 * ni][2], s[2 * ni][3]);
            mma_m16n8k16_bf16(
                s[2 * ni + 1][0], s[2 * ni + 1][1], s[2 * ni + 1][2], s[2 * ni + 1][3],
                q_frag[1][0], q_frag[1][1], q_frag[1][2], q_frag[1][3],
                k10, k11,
                s[2 * ni + 1][0], s[2 * ni + 1][1], s[2 * ni + 1][2], s[2 * ni + 1][3]);
        }

        // Apply scale_log2 and mask invalid tail columns to -INFINITY
        float m0_tile = -INFINITY;
        float m1_tile = -INFINITY;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int c0 = j * 8 + t * 2;
            const int c1 = c0 + 1;
            const bool v0 = (c0 < rem);
            const bool v1 = (c1 < rem);
            s[j][0] = v0 ? (s[j][0] * scale_log2) : -INFINITY;
            s[j][1] = v1 ? (s[j][1] * scale_log2) : -INFINITY;
            s[j][2] = v0 ? (s[j][2] * scale_log2) : -INFINITY;
            s[j][3] = v1 ? (s[j][3] * scale_log2) : -INFINITY;
            m0_tile = fmaxf(m0_tile, fmaxf(s[j][0], s[j][1]));
            m1_tile = fmaxf(m1_tile, fmaxf(s[j][2], s[j][3]));
        }
        m0_tile = fmaxf(m0_tile, __shfl_xor_sync(0xffffffffu, m0_tile, 1));
        m0_tile = fmaxf(m0_tile, __shfl_xor_sync(0xffffffffu, m0_tile, 2));
        m1_tile = fmaxf(m1_tile, __shfl_xor_sync(0xffffffffu, m1_tile, 1));
        m1_tile = fmaxf(m1_tile, __shfl_xor_sync(0xffffffffu, m1_tile, 2));

        const float m0_new = fmaxf(m0, m0_tile);
        const float m1_new = fmaxf(m1, m1_tile);
        const float m0_sub = (m0_new == -INFINITY) ? 0.0f : m0_new;
        const float m1_sub = (m1_new == -INFINITY) ? 0.0f : m1_new;
        const float alpha0 = ex2_approx_ftz(m0 - m0_sub);
        const float alpha1 = ex2_approx_ftz(m1 - m1_sub);
        m0 = m0_new;
        m1 = m1_new;

        l0 *= alpha0;
        l1 *= alpha1;
#pragma unroll
        for (int di = 0; di < 4; ++di) {
            o_acc[di][0] *= alpha0;
            o_acc[di][1] *= alpha0;
            o_acc[di][2] *= alpha1;
            o_acc[di][3] *= alpha1;
        }

        uint32_t p_frag[4][4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float p00 = ex2_approx_ftz(s[2 * j][0] - m0_sub);
            const float p01 = ex2_approx_ftz(s[2 * j][1] - m0_sub);
            const float p02 = ex2_approx_ftz(s[2 * j][2] - m1_sub);
            const float p03 = ex2_approx_ftz(s[2 * j][3] - m1_sub);
            const float p10 = ex2_approx_ftz(s[2 * j + 1][0] - m0_sub);
            const float p11 = ex2_approx_ftz(s[2 * j + 1][1] - m0_sub);
            const float p12 = ex2_approx_ftz(s[2 * j + 1][2] - m1_sub);
            const float p13 = ex2_approx_ftz(s[2 * j + 1][3] - m1_sub);

            l0 += (p00 + p01) + (p10 + p11);
            l1 += (p02 + p03) + (p12 + p13);

            p_frag[j][0] = pack_bf16x2(p00, p01);
            p_frag[j][1] = pack_bf16x2(p02, p03);
            p_frag[j][2] = pack_bf16x2(p10, p11);
            p_frag[j][3] = pack_bf16x2(p12, p13);
        }

#pragma unroll
        for (int k_sub = 0; k_sub < 4; ++k_sub) {
            if (k_sub * 16 >= rem) break;
            const uint32_t row_bytes = static_cast<uint32_t>(k_sub) * 1024u;
            uint32_t v00, v01, v10, v11;
            ldmatrix_x4_trans(v00, v01, v10, v11, sV + row_bytes + ldm_off_c0);
            mma_m16n8k16_bf16(
                o_acc[0][0], o_acc[0][1], o_acc[0][2], o_acc[0][3],
                p_frag[k_sub][0], p_frag[k_sub][1], p_frag[k_sub][2], p_frag[k_sub][3],
                v00, v01,
                o_acc[0][0], o_acc[0][1], o_acc[0][2], o_acc[0][3]);
            mma_m16n8k16_bf16(
                o_acc[1][0], o_acc[1][1], o_acc[1][2], o_acc[1][3],
                p_frag[k_sub][0], p_frag[k_sub][1], p_frag[k_sub][2], p_frag[k_sub][3],
                v10, v11,
                o_acc[1][0], o_acc[1][1], o_acc[1][2], o_acc[1][3]);

            ldmatrix_x4_trans(v00, v01, v10, v11, sV + row_bytes + ldm_off_c16);
            mma_m16n8k16_bf16(
                o_acc[2][0], o_acc[2][1], o_acc[2][2], o_acc[2][3],
                p_frag[k_sub][0], p_frag[k_sub][1], p_frag[k_sub][2], p_frag[k_sub][3],
                v00, v01,
                o_acc[2][0], o_acc[2][1], o_acc[2][2], o_acc[2][3]);
            mma_m16n8k16_bf16(
                o_acc[3][0], o_acc[3][1], o_acc[3][2], o_acc[3][3],
                p_frag[k_sub][0], p_frag[k_sub][1], p_frag[k_sub][2], p_frag[k_sub][3],
                v10, v11,
                o_acc[3][0], o_acc[3][1], o_acc[3][2], o_acc[3][3]);
        }
    }

    // ------------------------------------------------------------------------
    // Epilogue: finalize row sum l_i, write BF16 O and FP32 log2 LSE
    // ------------------------------------------------------------------------
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);

    const float inv_l0 = rcp_approx_ftz(l0);
    const float inv_l1 = rcp_approx_ftz(l1);
    store_warp_acc_bf16_d32(O_b, o_acc, m_warp, seq_len, group_id, t, inv_l0, inv_l1);

    if (t == 0) {
        const int r0 = m_warp + group_id;
        const int r1 = r0 + 8;
        if (r0 < seq_len) LSE_b[r0] = m0 + log2f(l0);
        if (r1 < seq_len) LSE_b[r1] = m1 + log2f(l1);
    }
}

// ============================================================================
// Backward Pass 1: Fused DELTA + Zero-Atomic dQ
// BLOCK_M=64, BLOCK_N=64 (4x16 sub-tiles), D=32, 4 warps, 3-stage cp.async
// ============================================================================

__global__ void __launch_bounds__(THREADS_PER_BLOCK, 4)
_board_attn_varlen_bwd_dq_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ O,
    const __nv_bfloat16* __restrict__ DO,
    const float* __restrict__ LSE,
    float* __restrict__ DELTA,
    __nv_bfloat16* __restrict__ DQ,
    const int32_t* __restrict__ cu_seqlens,
    float scale,
    float scale_log2,
    int T,
    int num_qblocks) {
    const int bx = static_cast<int>(blockIdx.x);
    const int b = bx / num_qblocks;
    const int qb = bx - b * num_qblocks;
    const int h = static_cast<int>(blockIdx.y);

    const int start = cu_seqlens[b];
    const int seq_len = cu_seqlens[b + 1] - start;
    const int m_block = qb * BLOCK_M;
    if (m_block >= seq_len) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int t = lane & 3;
    const int m_warp = m_block + warp_id * 16;

    const int64_t row_base = static_cast<int64_t>(h) * T + start;
    const int64_t elem_base = row_base * HEAD_DIM;
    const __nv_bfloat16* Q_b = Q + elem_base;
    const __nv_bfloat16* K_b = K + elem_base;
    const __nv_bfloat16* V_b = V + elem_base;
    const __nv_bfloat16* O_b = O + elem_base;
    const __nv_bfloat16* DO_b = DO + elem_base;
    const float* LSE_b = LSE + row_base;
    float* DELTA_b = DELTA + row_base;
    __nv_bfloat16* DQ_b = DQ + elem_base;

    __shared__ __align__(128) KvStageSmem smem[NUM_STAGES];
    const uint32_t smem_base = smem_u32(&smem[0]);

    const int r0_cp = tid >> 2;
    const int r1_cp = r0_cp + 32;
    const int c_cp = tid & 3;
    const int c_elem = c_cp << 3;
    const uint32_t cp_smem_off0 =
        static_cast<uint32_t>((r0_cp << 6) + ((c_cp ^ ((r0_cp >> 1) & 3)) << 4));
    const uint32_t cp_smem_off1 = cp_smem_off0 + 2048u;

    const int row_local = lane & 15;
    const int swiz_c0 = (lane >> 4) ^ ((row_local >> 1) & 3);
    const uint32_t ldm_off_c0 = static_cast<uint32_t>((row_local << 6) + (swiz_c0 << 4));
    const uint32_t ldm_off_c16 = static_cast<uint32_t>((row_local << 6) + ((swiz_c0 ^ 2) << 4));

    const int full_tiles = seq_len >> 6;
    const int rem = seq_len & 63;
    const bool has_tail = (rem != 0);
    const int num_tiles = full_tiles + (has_tail ? 1 : 0);

    // Prologue: prefetch K/V tiles 0 and 1 while computing delta & loading Q, dO, LSE
    if (full_tiles > 0) {
        cp_async_kv_full(smem_base, 0, 0, K_b, V_b, r0_cp, r1_cp, c_elem, cp_smem_off0, cp_smem_off1);
    } else {
        cp_async_kv_tail(smem_base, 0, 0, rem, seq_len, K_b, V_b, r0_cp, r1_cp, c_elem, cp_smem_off0, cp_smem_off1);
    }
    cp_async_commit_group();

    if (num_tiles > 1) {
        if (full_tiles > 1) {
            cp_async_kv_full(smem_base, 1, BLOCK_N, K_b, V_b, r0_cp, r1_cp, c_elem, cp_smem_off0, cp_smem_off1);
        } else {
            cp_async_kv_tail(smem_base, 1, BLOCK_N, rem, seq_len, K_b, V_b, r0_cp, r1_cp, c_elem, cp_smem_off0, cp_smem_off1);
        }
        cp_async_commit_group();
    }

    uint32_t q_frag[2][4];
    uint32_t do_frag[2][4];
    load_warp_A_bf16_d32(q_frag, Q_b, m_warp, seq_len, group_id, t);
    load_warp_A_bf16_d32(do_frag, DO_b, m_warp, seq_len, group_id, t);

    // Compute delta = rowsum(O * dO) in registers, write DELTA for Pass 2, discard O regs
    float delta0 = 0.0f;
    float delta1 = 0.0f;
    {
        uint32_t o_frag[2][4];
        load_warp_A_bf16_d32(o_frag, O_b, m_warp, seq_len, group_id, t);
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            float ol, oh, dl, dh;
            unpack_bf16x2(o_frag[ks][0], ol, oh);
            unpack_bf16x2(do_frag[ks][0], dl, dh);
            delta0 = fmaf(ol, dl, fmaf(oh, dh, delta0));
            unpack_bf16x2(o_frag[ks][2], ol, oh);
            unpack_bf16x2(do_frag[ks][2], dl, dh);
            delta0 = fmaf(ol, dl, fmaf(oh, dh, delta0));

            unpack_bf16x2(o_frag[ks][1], ol, oh);
            unpack_bf16x2(do_frag[ks][1], dl, dh);
            delta1 = fmaf(ol, dl, fmaf(oh, dh, delta1));
            unpack_bf16x2(o_frag[ks][3], ol, oh);
            unpack_bf16x2(do_frag[ks][3], dl, dh);
            delta1 = fmaf(ol, dl, fmaf(oh, dh, delta1));
        }
    }
    delta0 += __shfl_xor_sync(0xffffffffu, delta0, 1);
    delta0 += __shfl_xor_sync(0xffffffffu, delta0, 2);
    delta1 += __shfl_xor_sync(0xffffffffu, delta1, 1);
    delta1 += __shfl_xor_sync(0xffffffffu, delta1, 2);

    const int r0 = m_warp + group_id;
    const int r1 = r0 + 8;
    const float neg_lse0 = (r0 < seq_len) ? -LSE_b[r0] : 0.0f;
    const float neg_lse1 = (r1 < seq_len) ? -LSE_b[r1] : 0.0f;
    if (t == 0) {
        if (r0 < seq_len) DELTA_b[r0] = delta0;
        if (r1 < seq_len) DELTA_b[r1] = delta1;
    }

    float dq_acc[4][4];
#pragma unroll
    for (int di = 0; di < 4; ++di) {
        dq_acc[di][0] = 0.0f;
        dq_acc[di][1] = 0.0f;
        dq_acc[di][2] = 0.0f;
        dq_acc[di][3] = 0.0f;
    }

    int stage = 0;

    // Peeled full-tile loop
    for (int nb = 0; nb < full_tiles; ++nb) {
        if (nb + 1 < num_tiles) {
            cp_async_wait_group<1>();
        } else {
            cp_async_wait_group<0>();
        }
        __syncthreads();

        const int pf_tile = nb + 2;
        if (pf_tile < num_tiles) {
            int pf_stage = stage + 2;
            if (pf_stage >= NUM_STAGES) pf_stage -= NUM_STAGES;
            if (pf_tile < full_tiles) {
                cp_async_kv_full(smem_base, pf_stage, pf_tile * BLOCK_N, K_b, V_b,
                                 r0_cp, r1_cp, c_elem, cp_smem_off0, cp_smem_off1);
            } else {
                cp_async_kv_tail(smem_base, pf_stage, pf_tile * BLOCK_N, rem, seq_len, K_b, V_b,
                                 r0_cp, r1_cp, c_elem, cp_smem_off0, cp_smem_off1);
            }
            cp_async_commit_group();
        }

        const uint32_t sK = smem_base + static_cast<uint32_t>(stage) * sizeof(KvStageSmem);
        const uint32_t sV = sK + 4096u;
#pragma unroll
        for (int n_sub = 0; n_sub < 4; ++n_sub) {
            bwd_dq_subtile<false>(
                dq_acc, q_frag, do_frag, sK, sV, ldm_off_c0, ldm_off_c16,
                n_sub, rem, t, scale_log2, neg_lse0, neg_lse1, delta0, delta1);
        }

        if (++stage == NUM_STAGES) stage = 0;
    }

    // Optional tail tile
    if (has_tail) {
        cp_async_wait_group<0>();
        __syncthreads();

        const uint32_t sK = smem_base + static_cast<uint32_t>(stage) * sizeof(KvStageSmem);
        const uint32_t sV = sK + 4096u;
#pragma unroll
        for (int n_sub = 0; n_sub < 4; ++n_sub) {
            if (n_sub * 16 >= rem) break;
            bwd_dq_subtile<true>(
                dq_acc, q_frag, do_frag, sK, sV, ldm_off_c0, ldm_off_c16,
                n_sub, rem, t, scale_log2, neg_lse0, neg_lse1, delta0, delta1);
        }
    }

    // Epilogue: store BF16 dQ = dq_acc * scale
    store_warp_acc_bf16_d32(DQ_b, dq_acc, m_warp, seq_len, group_id, t, scale, scale);
}

// ============================================================================
// Backward Pass 2: Transposed dKV (Zero P/dS SMEM Transpose)
// BLOCK_N=64, BLOCK_M=64 (4x16 sub-tiles), D=32, 4 warps, 3-stage cp.async
// ============================================================================

__global__ void __launch_bounds__(THREADS_PER_BLOCK, 4)
_board_attn_varlen_bwd_dkv_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ DO,
    const float* __restrict__ LSE,
    const float* __restrict__ DELTA,
    __nv_bfloat16* __restrict__ DK,
    __nv_bfloat16* __restrict__ DV,
    const int32_t* __restrict__ cu_seqlens,
    float scale,
    float scale_log2,
    int T,
    int num_nblocks) {
    const int bx = static_cast<int>(blockIdx.x);
    const int b = bx / num_nblocks;
    const int nb = bx - b * num_nblocks;
    const int h = static_cast<int>(blockIdx.y);

    const int start = cu_seqlens[b];
    const int seq_len = cu_seqlens[b + 1] - start;
    const int n_block = nb * BLOCK_N;
    if (n_block >= seq_len) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int t = lane & 3;
    const int n_warp = n_block + warp_id * 16;

    const int64_t row_base = static_cast<int64_t>(h) * T + start;
    const int64_t elem_base = row_base * HEAD_DIM;
    const __nv_bfloat16* Q_b = Q + elem_base;
    const __nv_bfloat16* K_b = K + elem_base;
    const __nv_bfloat16* V_b = V + elem_base;
    const __nv_bfloat16* DO_b = DO + elem_base;
    const float* LSE_b = LSE + row_base;
    const float* DELTA_b = DELTA + row_base;
    __nv_bfloat16* DK_b = DK + elem_base;
    __nv_bfloat16* DV_b = DV + elem_base;

    __shared__ __align__(128) DkvStageSmem smem[NUM_STAGES];
    const uint32_t smem_base = smem_u32(&smem[0]);

    const int r0_cp = tid >> 2;
    const int r1_cp = r0_cp + 32;
    const int c_cp = tid & 3;
    const int c_elem = c_cp << 3;
    const uint32_t cp_smem_off0 =
        static_cast<uint32_t>((r0_cp << 6) + ((c_cp ^ ((r0_cp >> 1) & 3)) << 4));
    const uint32_t cp_smem_off1 = cp_smem_off0 + 2048u;

    const int row_local = lane & 15;
    const int swiz_c0 = (lane >> 4) ^ ((row_local >> 1) & 3);
    const uint32_t ldm_off_c0 = static_cast<uint32_t>((row_local << 6) + (swiz_c0 << 4));
    const uint32_t ldm_off_c16 = static_cast<uint32_t>((row_local << 6) + ((swiz_c0 ^ 2) << 4));

    const int full_tiles = seq_len >> 6;
    const int rem = seq_len & 63;
    const bool has_tail = (rem != 0);
    const int num_tiles = full_tiles + (has_tail ? 1 : 0);

    // 4-byte cp.async.ca for LSE (threads 0..63) & DELTA (threads 64..127) because
    // cu_seqlens[b] can be odd (e.g. 49, 361) -> 4B-aligned, not 16B-aligned.
    const bool is_lse_thread = (tid < BLOCK_M);
    const int vec_idx = tid & (BLOCK_M - 1);
    const uint32_t vec_smem_off =
        (is_lse_thread ? 8192u : 8448u) + static_cast<uint32_t>(vec_idx) * 4u;
    const float* vec_gmem_base = is_lse_thread ? LSE_b : DELTA_b;

    // Prologue: prefetch tiles 0 and 1 BEFORE loading K, V into registers
    if (full_tiles > 0) {
        cp_async_qdo_full(smem_base, 0, 0, Q_b, DO_b, vec_gmem_base,
                          r0_cp, r1_cp, c_elem, cp_smem_off0, cp_smem_off1, vec_idx, vec_smem_off);
    } else {
        cp_async_qdo_tail(smem_base, 0, 0, rem, seq_len, Q_b, DO_b, vec_gmem_base,
                          r0_cp, r1_cp, c_elem, cp_smem_off0, cp_smem_off1, vec_idx, vec_smem_off);
    }
    cp_async_commit_group();

    if (num_tiles > 1) {
        if (full_tiles > 1) {
            cp_async_qdo_full(smem_base, 1, BLOCK_M, Q_b, DO_b, vec_gmem_base,
                              r0_cp, r1_cp, c_elem, cp_smem_off0, cp_smem_off1, vec_idx, vec_smem_off);
        } else {
            cp_async_qdo_tail(smem_base, 1, BLOCK_M, rem, seq_len, Q_b, DO_b, vec_gmem_base,
                              r0_cp, r1_cp, c_elem, cp_smem_off0, cp_smem_off1, vec_idx, vec_smem_off);
        }
        cp_async_commit_group();
    }

    // Load K[16, 32] and V[16, 32] into registers (persistent across loop)
    uint32_t k_frag[2][4];
    uint32_t v_frag[2][4];
    load_warp_A_bf16_d32(k_frag, K_b, n_warp, seq_len, group_id, t);
    load_warp_A_bf16_d32(v_frag, V_b, n_warp, seq_len, group_id, t);

    float dk_acc[4][4];
    float dv_acc[4][4];
#pragma unroll
    for (int di = 0; di < 4; ++di) {
        dk_acc[di][0] = 0.0f;
        dk_acc[di][1] = 0.0f;
        dk_acc[di][2] = 0.0f;
        dk_acc[di][3] = 0.0f;
        dv_acc[di][0] = 0.0f;
        dv_acc[di][1] = 0.0f;
        dv_acc[di][2] = 0.0f;
        dv_acc[di][3] = 0.0f;
    }

    int stage = 0;

    // Peeled full-tile loop
    for (int mb = 0; mb < full_tiles; ++mb) {
        if (mb + 1 < num_tiles) {
            cp_async_wait_group<1>();
        } else {
            cp_async_wait_group<0>();
        }
        __syncthreads();

        const int pf_tile = mb + 2;
        if (pf_tile < num_tiles) {
            int pf_stage = stage + 2;
            if (pf_stage >= NUM_STAGES) pf_stage -= NUM_STAGES;
            if (pf_tile < full_tiles) {
                cp_async_qdo_full(smem_base, pf_stage, pf_tile * BLOCK_M, Q_b, DO_b, vec_gmem_base,
                                  r0_cp, r1_cp, c_elem, cp_smem_off0, cp_smem_off1, vec_idx, vec_smem_off);
            } else {
                cp_async_qdo_tail(smem_base, pf_stage, pf_tile * BLOCK_M, rem, seq_len, Q_b, DO_b, vec_gmem_base,
                                  r0_cp, r1_cp, c_elem, cp_smem_off0, cp_smem_off1, vec_idx, vec_smem_off);
            }
            cp_async_commit_group();
        }

        const uint32_t sQ = smem_base + static_cast<uint32_t>(stage) * sizeof(DkvStageSmem);
        const uint32_t sdO = sQ + 4096u;
        const float* sLSE = smem[stage].lse;
        const float* sDELTA = smem[stage].delta;
#pragma unroll
        for (int m_sub = 0; m_sub < 4; ++m_sub) {
            bwd_dkv_subtile<false>(
                dk_acc, dv_acc, k_frag, v_frag, sQ, sdO, sLSE, sDELTA,
                ldm_off_c0, ldm_off_c16, m_sub, rem, t, scale_log2);
        }

        if (++stage == NUM_STAGES) stage = 0;
    }

    // Optional tail tile
    if (has_tail) {
        cp_async_wait_group<0>();
        __syncthreads();

        const uint32_t sQ = smem_base + static_cast<uint32_t>(stage) * sizeof(DkvStageSmem);
        const uint32_t sdO = sQ + 4096u;
        const float* sLSE = smem[stage].lse;
        const float* sDELTA = smem[stage].delta;
#pragma unroll
        for (int m_sub = 0; m_sub < 4; ++m_sub) {
            if (m_sub * 16 >= rem) break;
            bwd_dkv_subtile<true>(
                dk_acc, dv_acc, k_frag, v_frag, sQ, sdO, sLSE, sDELTA,
                ldm_off_c0, ldm_off_c16, m_sub, rem, t, scale_log2);
        }
    }

    // Epilogue: store BF16 dK = dk_acc * scale and dV = dv_acc
    store_warp_acc_bf16_d32(DK_b, dk_acc, n_warp, seq_len, group_id, t, scale, scale);
    store_warp_acc_bf16_d32(DV_b, dv_acc, n_warp, seq_len, group_id, t, 1.0f, 1.0f);
}

}  // namespace

// ============================================================================
// C++ Launch Wrappers
// ============================================================================

void launch_board_attn_varlen_fwd_bf16(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& cu_seqlens,
    int max_seqlen,
    float scale,
    at::Tensor& o,
    at::Tensor& lse,
    cudaStream_t stream) {
    TORCH_CHECK(q.is_cuda() && k.is_cuda() && v.is_cuda() && o.is_cuda() && lse.is_cuda() &&
                cu_seqlens.is_cuda(),
                "board_attn_varlen_fwd_bf16: all tensors must be on CUDA");
    TORCH_CHECK(q.dim() == 4 && q.size(0) == 1 && q.size(3) == HEAD_DIM,
                "board_attn_varlen_fwd_bf16: q must have shape (1, H, T, 32)");
    TORCH_CHECK(q.sizes() == k.sizes() && q.sizes() == v.sizes() && q.sizes() == o.sizes(),
                "board_attn_varlen_fwd_bf16: q, k, v, o shape mismatch");
    TORCH_CHECK(q.scalar_type() == at::kBFloat16 && k.scalar_type() == at::kBFloat16 &&
                v.scalar_type() == at::kBFloat16 && o.scalar_type() == at::kBFloat16,
                "board_attn_varlen_fwd_bf16: q, k, v, o must be BF16");
    TORCH_CHECK(lse.scalar_type() == at::kFloat && lse.is_contiguous() &&
                lse.dim() == 3 && lse.size(0) == 1 && lse.size(1) == q.size(1) &&
                lse.size(2) == q.size(2),
                "board_attn_varlen_fwd_bf16: lse must be contiguous FP32 (1, H, T)");
    TORCH_CHECK(cu_seqlens.dim() == 1 && cu_seqlens.scalar_type() == at::kInt &&
                cu_seqlens.is_contiguous() && cu_seqlens.size(0) >= 1,
                "board_attn_varlen_fwd_bf16: cu_seqlens must be contiguous INT32 1D");
    TORCH_CHECK(q.is_contiguous() && k.is_contiguous() && v.is_contiguous() && o.is_contiguous(),
                "board_attn_varlen_fwd_bf16: q, k, v, o must be contiguous");

    const int H = static_cast<int>(q.size(1));
    const int T = static_cast<int>(q.size(2));
    const int num_seqs = static_cast<int>(cu_seqlens.size(0)) - 1;
    if (T == 0 || num_seqs <= 0 || max_seqlen <= 0 || H == 0) {
        return;
    }

    TORCH_CHECK((reinterpret_cast<uintptr_t>(q.data_ptr()) & 3) == 0 &&
                (reinterpret_cast<uintptr_t>(o.data_ptr()) & 3) == 0 &&
                (reinterpret_cast<uintptr_t>(k.data_ptr()) & 15) == 0 &&
                (reinterpret_cast<uintptr_t>(v.data_ptr()) & 15) == 0,
                "board_attn_varlen_fwd_bf16: invalid pointer alignment (k, v need 16B; q, o need 4B)");

    const c10::cuda::CUDAGuard device_guard(q.device());
    const int num_qblocks = (max_seqlen + BLOCK_M - 1) / BLOCK_M;
    const dim3 grid(static_cast<uint32_t>(num_seqs) * static_cast<uint32_t>(num_qblocks),
                    static_cast<uint32_t>(H));
    const dim3 block(THREADS_PER_BLOCK);

    _board_attn_varlen_fwd_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(k.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(v.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(o.data_ptr()),
        lse.data_ptr<float>(),
        cu_seqlens.data_ptr<int32_t>(),
        scale * LOG2E,
        T,
        num_qblocks);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_board_attn_varlen_bwd_bf16(
    const at::Tensor& do_,
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& o,
    const at::Tensor& lse,
    const at::Tensor& cu_seqlens,
    int max_seqlen,
    float scale,
    at::Tensor& dq,
    at::Tensor& dk,
    at::Tensor& dv,
    cudaStream_t stream) {
    TORCH_CHECK(do_.is_cuda() && q.is_cuda() && k.is_cuda() && v.is_cuda() && o.is_cuda() &&
                lse.is_cuda() && cu_seqlens.is_cuda() && dq.is_cuda() && dk.is_cuda() &&
                dv.is_cuda(),
                "board_attn_varlen_bwd_bf16: all tensors must be on CUDA");
    TORCH_CHECK(q.dim() == 4 && q.size(0) == 1 && q.size(3) == HEAD_DIM,
                "board_attn_varlen_bwd_bf16: q must have shape (1, H, T, 32)");
    TORCH_CHECK(q.sizes() == k.sizes() && q.sizes() == v.sizes() && q.sizes() == o.sizes() &&
                q.sizes() == do_.sizes() && q.sizes() == dq.sizes() && q.sizes() == dk.sizes() &&
                q.sizes() == dv.sizes(),
                "board_attn_varlen_bwd_bf16: tensor shape mismatch");
    TORCH_CHECK(do_.scalar_type() == at::kBFloat16 && q.scalar_type() == at::kBFloat16 &&
                k.scalar_type() == at::kBFloat16 && v.scalar_type() == at::kBFloat16 &&
                o.scalar_type() == at::kBFloat16 && dq.scalar_type() == at::kBFloat16 &&
                dk.scalar_type() == at::kBFloat16 && dv.scalar_type() == at::kBFloat16,
                "board_attn_varlen_bwd_bf16: activations and grads must be BF16");
    TORCH_CHECK(lse.scalar_type() == at::kFloat && lse.is_contiguous() &&
                lse.dim() == 3 && lse.size(0) == 1 && lse.size(1) == q.size(1) &&
                lse.size(2) == q.size(2),
                "board_attn_varlen_bwd_bf16: lse must be contiguous FP32 (1, H, T)");
    TORCH_CHECK(cu_seqlens.dim() == 1 && cu_seqlens.scalar_type() == at::kInt &&
                cu_seqlens.is_contiguous() && cu_seqlens.size(0) >= 1,
                "board_attn_varlen_bwd_bf16: cu_seqlens must be contiguous INT32 1D");
    TORCH_CHECK(do_.is_contiguous() && q.is_contiguous() && k.is_contiguous() &&
                v.is_contiguous() && o.is_contiguous() && dq.is_contiguous() &&
                dk.is_contiguous() && dv.is_contiguous(),
                "board_attn_varlen_bwd_bf16: all BF16 tensors must be contiguous");

    const int H = static_cast<int>(q.size(1));
    const int T = static_cast<int>(q.size(2));
    const int num_seqs = static_cast<int>(cu_seqlens.size(0)) - 1;
    if (T == 0 || num_seqs <= 0 || max_seqlen <= 0 || H == 0) {
        return;
    }

    TORCH_CHECK((reinterpret_cast<uintptr_t>(q.data_ptr()) & 15) == 0 &&
                (reinterpret_cast<uintptr_t>(k.data_ptr()) & 15) == 0 &&
                (reinterpret_cast<uintptr_t>(v.data_ptr()) & 15) == 0 &&
                (reinterpret_cast<uintptr_t>(do_.data_ptr()) & 15) == 0 &&
                (reinterpret_cast<uintptr_t>(o.data_ptr()) & 3) == 0 &&
                (reinterpret_cast<uintptr_t>(dq.data_ptr()) & 3) == 0 &&
                (reinterpret_cast<uintptr_t>(dk.data_ptr()) & 3) == 0 &&
                (reinterpret_cast<uintptr_t>(dv.data_ptr()) & 3) == 0,
                "board_attn_varlen_bwd_bf16: invalid pointer alignment");

    const c10::cuda::CUDAGuard device_guard(q.device());
    at::Tensor delta = at::empty({1, H, T}, lse.options());

    const float scale_log2 = scale * LOG2E;
    const int num_blocks = (max_seqlen + BLOCK_M - 1) / BLOCK_M;
    const dim3 grid(static_cast<uint32_t>(num_seqs) * static_cast<uint32_t>(num_blocks),
                    static_cast<uint32_t>(H));
    const dim3 block(THREADS_PER_BLOCK);

    // Pass 1: fused DELTA + zero-atomic dQ
    _board_attn_varlen_bwd_dq_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(k.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(v.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(o.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(do_.data_ptr()),
        lse.data_ptr<float>(),
        delta.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(dq.data_ptr()),
        cu_seqlens.data_ptr<int32_t>(),
        scale,
        scale_log2,
        T,
        num_blocks);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    // Pass 2: transposed dK + dV (ordered after Pass 1 on the same stream)
    _board_attn_varlen_bwd_dkv_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(k.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(v.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(do_.data_ptr()),
        lse.data_ptr<float>(),
        delta.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(dk.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(dv.data_ptr()),
        cu_seqlens.data_ptr<int32_t>(),
        scale,
        scale_log2,
        T,
        num_blocks);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace katago_ptx
