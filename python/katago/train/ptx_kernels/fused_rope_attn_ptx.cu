// Blackwell (sm_100a, CUDA 12.9) Fused 2D Learnable RoPE + Optional QK-RMSNorm +
// Variable-Length Packed Attention Forward & 2-Pass Zero-Atomic Backward (HD = 32, BF16 I/O, FP32 acc).
//
// Eliminates the entire Q, K, V, dQ, dK, dV HBM round-trip AND the
// attn_output.permute(0, 2, 1, 3).contiguous() transpose by writing O directly in THD layout
// (1, T, H, 32) and reading dO / O directly in THD layout.
//
// Architecture:
//   - Primary hot path (max_seqlen <= 384, covering 100% of Go 19x19 boards S <= 361):
//       1 CTA per (board b, head h), grid(num_seqs * H) with h fastest for L2 sharing across heads.
//       8 warps/CTA (256 threads), __launch_bounds__(256, 2) -> 16 warps/SM, <= 128 regs/thread, 0 spills.
//       * Forward: loads raw Q/K/V once via 128-bit cp.async.cg into Swizzle<2,3,3> SMEM, transforms
//         Q and K in-place sharing a single __sincosf per (row, pair) (+ optional QK-RMSNorm and
//         optional qn2/kn2 squared norms), runs software-pipelined mma.sync.m16n8k16 online softmax
//         with ex2 <-> PV overlap, and writes O directly to (1, T, H, 32) via transpose4x4 + uint4.
//       * Backward Pass 1 (dQ + DELTA): loads K/V/Q once into SMEM, transforms K & Q sharing __sincosf
//         (caching q_inv_rms in SMEM when USE_QKN), computes delta = sum(O * dO), runs pipelined
//         S = Q@K^T, dP = dO@V^T, dQ_rot += dS@K, immediately applies Q RoPE (+ QK-RMSNorm + gqn2)
//         backward with exact orthogonal cancellation in registers, writes grad_qkv[:, Q] directly,
//         and reduces dfx/dfy/dqw across warps -> 1 CTA-level FP32 atomicAdd per (b, h).
//       * Backward Pass 2 (dKV): loads Q/dO/(-LSE,-DELTA) once into SMEM, transforms Q in-place,
//         keeps K_rot & V in registers (caching K_raw & k_inv_rms per warp in SMEM), runs pipelined
//         transposed S^T = K@Q^T, dP^T = V@dO^T, dV += P^T@dO, dK_rot += dS^T@Q with zero mask
//         branches (padded Q rows have -1e30 LSE and 0 Q/dO), writes dV directly to grad_qkv[:, V],
//         applies K RoPE (+ QK-RMSNorm + gkn2) backward in registers, writes grad_qkv[:, K],
//         and reduces dfx/dfy/dkw across warps -> 1 CTA-level FP32 atomicAdd per (b, h).
//   - General tiled streaming fallback (max_seqlen > 384):
//       BLOCK_M = 64, BLOCK_N = 64, 4 warps/CTA (128 threads), 2-stage double-buffered SMEM
//       (~17-24 KB static SMEM), sharing the exact same device RoPE+QKN forward/backward math helpers.
//
// Compile-time specializations:
//   <bool USE_QKN, bool HAS_NORMS> (fwd) / <bool USE_QKN, bool HAS_NORM_GRAD> (bwd Pass 1 & 2)
//   so both QK-RMSNorm models and plain RoPE models run at peak speed with zero runtime branches.

#include "ptx_kernels.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace katago_ptx {
namespace {

constexpr int HEAD_DIM = 32;
constexpr int P_DIM = HEAD_DIM / 2;       // 16 RoPE pairs
constexpr int C_CHUNKS = HEAD_DIM / 8;    // 4 x 16B chunks per row
constexpr int ROW_BYTES = HEAD_DIM * 2;   // 64 B
constexpr int TILE16_BYTES = 16 * ROW_BYTES;  // 1024 B
constexpr int SP_MAX = 384;               // Full-board SMEM capacity (covers 19x19 = 361)
constexpr int NW_FULL = 8;                // 8 warps = 256 threads for full-board kernels
constexpr int NT_FULL = NW_FULL * 32;     // 256

// Tiled fallback constants (for max_seqlen > 384)
constexpr int BLOCK_M_TILED = 64;
constexpr int BLOCK_N_TILED = 64;
constexpr int NW_TILED = 4;
constexpr int NT_TILED = NW_TILED * 32;   // 128
constexpr int NUM_STAGES_TILED = 2;

constexpr float LOG2E = 1.44269504088896340736f;
constexpr float NEG_INF = -1.0e30f;

#define KATAGO_FUSED_CUDA_CHECK(call)                                          \
    do {                                                                       \
        cudaError_t err__ = (call);                                            \
        TORCH_CHECK(err__ == cudaSuccess,                                      \
                    "CUDA error in fused_rope_attn_ptx.cu: ",                  \
                    cudaGetErrorString(err__));                                \
    } while (0)

// ============================================================================
// Inline PTX Primitives (sm_100a / CUDA 12.9)
// ============================================================================

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ uint32_t smem_off_d32(int r, int c) {
    // CUTLASS Swizzle<2,3,3>: provably 0-way bank conflicts for cp.async, ld/st.v4, and ldmatrix.
    return static_cast<uint32_t>((r << 6) + ((c ^ ((r >> 1) & 3)) << 4));
}

__device__ __forceinline__ void ld_shared_v4_u32(
    uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d, uint32_t addr) {
    asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(a), "=r"(b), "=r"(c), "=r"(d)
                 : "r"(addr));
}

__device__ __forceinline__ void st_shared_v4_u32(
    uint32_t addr, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};\n"
                 :: "r"(addr), "r"(a), "r"(b), "r"(c), "r"(d)
                 : "memory");
}

__device__ __forceinline__ uint4 ld_global_ca_v4_u32(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.ca.v4.b32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ void st_global_wb_v4_u32(void* ptr, uint4 v) {
    asm volatile("st.global.wb.v4.b32 [%0], {%1, %2, %3, %4};\n"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
}

__device__ __forceinline__ void cp_async_cg_16_zfill(
    uint32_t smem_addr, const void* gmem_ptr, int src_bytes) {
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes)
                 : "memory");
}

__device__ __forceinline__ void cp_async_ca_4_zfill(
    uint32_t smem_addr, const void* gmem_ptr, int src_bytes) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes)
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
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_m16n8k16_bf16_zero(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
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

__device__ __forceinline__ void transpose4x4_u32(
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, int t) {
    const uint32_t r0 = __shfl_xor_sync(0xffffffffu, (t & 1) ? a0 : a1, 1);
    const uint32_t r2 = __shfl_xor_sync(0xffffffffu, (t & 1) ? a2 : a3, 1);
    if (t & 1) {
        a0 = r0;
        a2 = r2;
    } else {
        a1 = r0;
        a3 = r2;
    }
    const uint32_t q0 = __shfl_xor_sync(0xffffffffu, (t & 2) ? a0 : a2, 2);
    const uint32_t q1 = __shfl_xor_sync(0xffffffffu, (t & 2) ? a1 : a3, 2);
    if (t & 2) {
        a0 = q0;
        a1 = q1;
    } else {
        a2 = q0;
        a3 = q1;
    }
}

__device__ __forceinline__ void transpose4x4_f32(
    float& a0, float& a1, float& a2, float& a3, int t) {
    const float r0 = __shfl_xor_sync(0xffffffffu, (t & 1) ? a0 : a1, 1);
    const float r2 = __shfl_xor_sync(0xffffffffu, (t & 1) ? a2 : a3, 1);
    if (t & 1) {
        a0 = r0;
        a2 = r2;
    } else {
        a1 = r0;
        a3 = r2;
    }
    const float q0 = __shfl_xor_sync(0xffffffffu, (t & 2) ? a0 : a2, 2);
    const float q1 = __shfl_xor_sync(0xffffffffu, (t & 2) ? a1 : a3, 2);
    if (t & 2) {
        a0 = q0;
        a1 = q1;
    } else {
        a2 = q0;
        a3 = q1;
    }
}

// Exact ceiling reciprocal for 0 <= bp < W*W when 2 <= W <= 1625:
//   q = __umulhi(bp, inv_W) == bp / W, r = bp - q * W == bp % W.
static inline uint32_t compute_inv_w(int W) {
    if (W >= 2 && W <= 1625) {
        return static_cast<uint32_t>(((1ULL << 32) + static_cast<uint64_t>(W - 1)) /
                                     static_cast<uint64_t>(W));
    }
    return 0u;
}

__device__ __forceinline__ void decode_board_xy(
    int bp, int W, uint32_t inv_W, int& sx, int& sy) {
    if (inv_W != 0u) {
        sy = static_cast<int>(__umulhi(static_cast<uint32_t>(bp), inv_W));
        sx = bp - sy * W;
    } else if (W > 1) {
        sy = bp / W;
        sx = bp - sy * W;
    } else {
        sy = 0;
        sx = 0;
    }
}

template <int KernelTag, typename KernelFn>
static inline void configure_smem_for_kernel(KernelFn fn, int dev_idx, size_t smem_bytes) {
    static std::atomic<size_t> configured_max[64] = {};
    const size_t desired = std::max(smem_bytes, static_cast<size_t>(1));
    if (dev_idx >= 0 && dev_idx < 64) {
        const size_t prev = configured_max[dev_idx].load(std::memory_order_relaxed);
        if (prev >= desired) {
            return;
        }
        KATAGO_FUSED_CUDA_CHECK(cudaFuncSetAttribute(
            reinterpret_cast<const void*>(fn),
            cudaFuncAttributePreferredSharedMemoryCarveout,
            cudaSharedmemCarveoutMaxShared));
        if (smem_bytes > 46u * 1024u) {
            KATAGO_FUSED_CUDA_CHECK(cudaFuncSetAttribute(
                reinterpret_cast<const void*>(fn),
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(smem_bytes)));
        }
        configured_max[dev_idx].store(desired, std::memory_order_relaxed);
    } else {
        KATAGO_FUSED_CUDA_CHECK(cudaFuncSetAttribute(
            reinterpret_cast<const void*>(fn),
            cudaFuncAttributePreferredSharedMemoryCarveout,
            cudaSharedmemCarveoutMaxShared));
        if (smem_bytes > 46u * 1024u) {
            KATAGO_FUSED_CUDA_CHECK(cudaFuncSetAttribute(
                reinterpret_cast<const void*>(fn),
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(smem_bytes)));
        }
    }
}

// ============================================================================
// Shared RoPE + Optional QK-RMSNorm Device Helpers (Forward & Backward)
// ============================================================================

// Jointly transforms Q and K row `r` in-place in Swizzle<2,3,3> SMEM sharing a single
// __sincosf per pair. Must be called warp-convergently (4 lanes c_ld=0..3 per row).
template <bool USE_QKN, bool HAS_NORMS, bool SAVE_Q_IRMS>
__device__ __forceinline__ void transform_qk_smem_inplace(
    uint32_t k_base,
    uint32_t q_base,
    int r,
    int seq_len,
    const int32_t* __restrict__ pos_bp_b,
    const int32_t* __restrict__ pos_nb_b,
    const int32_t* __restrict__ s_bp,
    const float* __restrict__ s_fx,
    const float* __restrict__ s_fy,
    const float* __restrict__ s_kw,
    const float* __restrict__ s_qw,
    float* __restrict__ s_q_irms,
    float* __restrict__ qn2,
    float* __restrict__ kn2,
    int h,
    int H,
    int W,
    uint32_t inv_W,
    int norm_batch,
    float eps,
    int c_ld) {
    const bool ok = (r < seq_len);
    const uint32_t off = smem_off_d32(r, c_ld);
    float fk0[4], fk1[4], fq0[4], fq1[4];
    float ssk = 0.0f;
    float ssq = 0.0f;

    if (ok) {
        uint32_t w0, w1, w2, w3;
        ld_shared_v4_u32(w0, w1, w2, w3, k_base + off);
        unpack_bf16x2(w0, fk0[0], fk1[0]);
        unpack_bf16x2(w1, fk0[1], fk1[1]);
        unpack_bf16x2(w2, fk0[2], fk1[2]);
        unpack_bf16x2(w3, fk0[3], fk1[3]);
        ld_shared_v4_u32(w0, w1, w2, w3, q_base + off);
        unpack_bf16x2(w0, fq0[0], fq1[0]);
        unpack_bf16x2(w1, fq0[1], fq1[1]);
        unpack_bf16x2(w2, fq0[2], fq1[2]);
        unpack_bf16x2(w3, fq0[3], fq1[3]);
        if constexpr (USE_QKN) {
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                ssk = fmaf(fk0[u], fk0[u], fmaf(fk1[u], fk1[u], ssk));
                ssq = fmaf(fq0[u], fq0[u], fmaf(fq1[u], fq1[u], ssq));
            }
        }
    }
    if constexpr (USE_QKN) {
        ssk += __shfl_xor_sync(0xffffffffu, ssk, 1);
        ssk += __shfl_xor_sync(0xffffffffu, ssk, 2);
        ssq += __shfl_xor_sync(0xffffffffu, ssq, 1);
        ssq += __shfl_xor_sync(0xffffffffu, ssq, 2);
    }

    float yk2 = 0.0f;
    float yq2 = 0.0f;
    int bp = 0;
    if (ok) {
        bp = (s_bp != nullptr) ? s_bp[r] : pos_bp_b[r];
        int sx_i, sy_i;
        decode_board_xy(bp, W, inv_W, sx_i, sy_i);
        const float sx = static_cast<float>(sx_i);
        const float sy = static_cast<float>(sy_i);

        float ik = 1.0f;
        float iq = 1.0f;
        if constexpr (USE_QKN) {
            ik = rsqrtf(fmaf(ssk, 0.03125f, eps));
            iq = rsqrtf(fmaf(ssq, 0.03125f, eps));
            if constexpr (SAVE_Q_IRMS) {
                if (c_ld == 0) {
                    s_q_irms[r] = iq;
                }
            }
        }

        uint32_t ok_u[4], oq_u[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int p = c_ld * 4 + u;
            float sn, cs;
            __sincosf(fmaf(sx, s_fx[p], sy * s_fy[p]), &sn, &cs);
            const float rk0 = fmaf(fk0[u], cs, -fk1[u] * sn);
            const float rk1 = fmaf(fk0[u], sn, fk1[u] * cs);
            const float rq0 = fmaf(fq0[u], cs, -fq1[u] * sn);
            const float rq1 = fmaf(fq0[u], sn, fq1[u] * cs);
            float yk0, yk1, yq0, yq1;
            if constexpr (USE_QKN) {
                yk0 = (rk0 * ik) * s_kw[2 * p];
                yk1 = (rk1 * ik) * s_kw[2 * p + 1];
                yq0 = (rq0 * iq) * s_qw[2 * p];
                yq1 = (rq1 * iq) * s_qw[2 * p + 1];
            } else {
                yk0 = rk0;
                yk1 = rk1;
                yq0 = rq0;
                yq1 = rq1;
            }
            ok_u[u] = pack_bf16x2(yk0, yk1);
            oq_u[u] = pack_bf16x2(yq0, yq1);
            if constexpr (HAS_NORMS) {
                yk2 = fmaf(yk0, yk0, fmaf(yk1, yk1, yk2));
                yq2 = fmaf(yq0, yq0, fmaf(yq1, yq1, yq2));
            }
        }
        st_shared_v4_u32(k_base + off, ok_u[0], ok_u[1], ok_u[2], ok_u[3]);
        st_shared_v4_u32(q_base + off, oq_u[0], oq_u[1], oq_u[2], oq_u[3]);
    }

    if constexpr (HAS_NORMS) {
        yk2 += __shfl_xor_sync(0xffffffffu, yk2, 1);
        yk2 += __shfl_xor_sync(0xffffffffu, yk2, 2);
        yq2 += __shfl_xor_sync(0xffffffffu, yq2, 1);
        yq2 += __shfl_xor_sync(0xffffffffu, yq2, 2);
        if (ok && c_ld == 0) {
            const int nb_val = pos_nb_b[r];
            if (static_cast<uint32_t>(nb_val) < static_cast<uint32_t>(norm_batch)) {
                const int64_t n_off =
                    (static_cast<int64_t>(nb_val) * H + h) *
                        (static_cast<int64_t>(W) * W) +
                    bp;
                qn2[n_off] = yq2;
                kn2[n_off] = yk2;
            }
        }
    }
}

// Transforms a single matrix row (`r_smem` in SMEM, corresponding to sequence row `r_seq`)
// in-place in Swizzle<2,3,3> SMEM. Optionally writes squared output norm `n2` when
// HAS_NORMS && write_norm. Must be called warp-convergently.
template <bool USE_QKN, bool HAS_NORMS>
__device__ __forceinline__ void transform_single_smem_inplace(
    uint32_t smem_base,
    int r_smem,
    int r_seq,
    int seq_len,
    const int32_t* __restrict__ pos_bp_b,
    const int32_t* __restrict__ pos_nb_b,
    const int32_t* __restrict__ s_bp,
    const float* __restrict__ s_fx,
    const float* __restrict__ s_fy,
    const float* __restrict__ s_w,
    float* __restrict__ n2,
    bool write_norm,
    int h,
    int H,
    int W,
    uint32_t inv_W,
    int norm_batch,
    float eps,
    int c_ld) {
    const bool ok = (r_seq < seq_len);
    const uint32_t addr = smem_base + smem_off_d32(r_smem, c_ld);
    float f0[4], f1[4];
    float ss = 0.0f;

    if (ok) {
        uint32_t w0, w1, w2, w3;
        ld_shared_v4_u32(w0, w1, w2, w3, addr);
        unpack_bf16x2(w0, f0[0], f1[0]);
        unpack_bf16x2(w1, f0[1], f1[1]);
        unpack_bf16x2(w2, f0[2], f1[2]);
        unpack_bf16x2(w3, f0[3], f1[3]);
        if constexpr (USE_QKN) {
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                ss = fmaf(f0[u], f0[u], fmaf(f1[u], f1[u], ss));
            }
        }
    }
    if constexpr (USE_QKN) {
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    }

    float y2 = 0.0f;
    int bp = 0;
    if (ok) {
        bp = (s_bp != nullptr) ? s_bp[r_seq] : pos_bp_b[r_seq];
        int sx_i, sy_i;
        decode_board_xy(bp, W, inv_W, sx_i, sy_i);
        const float sx = static_cast<float>(sx_i);
        const float sy = static_cast<float>(sy_i);

        float inv_rms = 1.0f;
        if constexpr (USE_QKN) {
            inv_rms = rsqrtf(fmaf(ss, 0.03125f, eps));
        }

        uint32_t o[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int p = c_ld * 4 + u;
            float sn, cs;
            __sincosf(fmaf(sx, s_fx[p], sy * s_fy[p]), &sn, &cs);
            const float r0 = fmaf(f0[u], cs, -f1[u] * sn);
            const float r1 = fmaf(f0[u], sn, f1[u] * cs);
            float y0, y1;
            if constexpr (USE_QKN) {
                y0 = (r0 * inv_rms) * s_w[2 * p];
                y1 = (r1 * inv_rms) * s_w[2 * p + 1];
            } else {
                y0 = r0;
                y1 = r1;
            }
            o[u] = pack_bf16x2(y0, y1);
            if constexpr (HAS_NORMS) {
                y2 = fmaf(y0, y0, fmaf(y1, y1, y2));
            }
        }
        st_shared_v4_u32(addr, o[0], o[1], o[2], o[3]);
    }

    if constexpr (HAS_NORMS) {
        if (write_norm) {
            y2 += __shfl_xor_sync(0xffffffffu, y2, 1);
            y2 += __shfl_xor_sync(0xffffffffu, y2, 2);
            if (ok && c_ld == 0) {
                const int nb_val = pos_nb_b[r_seq];
                if (static_cast<uint32_t>(nb_val) < static_cast<uint32_t>(norm_batch)) {
                    const int64_t n_off =
                        (static_cast<int64_t>(nb_val) * H + h) *
                            (static_cast<int64_t>(W) * W) +
                        bp;
                    n2[n_off] = y2;
                }
            }
        }
    }
}

// Transforms a raw uint4 BF16 row directly in registers into mma.m16n8k16 A-fragment layout
// (returning inv_rms when USE_QKN). Optionally writes squared norm to `n2`.
template <bool USE_QKN, bool HAS_NORMS>
__device__ __forceinline__ float rope_qkn_u4_to_mma_hd32(
    uint4 raw,
    int bp,
    int nb_val,
    bool valid,
    int t,
    const float* __restrict__ s_fx,
    const float* __restrict__ s_fy,
    const float* __restrict__ s_w,
    float* __restrict__ n2,
    int h,
    int H,
    int W,
    uint32_t inv_W,
    int norm_batch,
    float eps,
    uint32_t& m0,
    uint32_t& m1,
    uint32_t& m2,
    uint32_t& m3) {
    float f0[4], f1[4];
    float ss = 0.0f;
    if (valid) {
        unpack_bf16x2(raw.x, f0[0], f1[0]);
        unpack_bf16x2(raw.y, f0[1], f1[1]);
        unpack_bf16x2(raw.z, f0[2], f1[2]);
        unpack_bf16x2(raw.w, f0[3], f1[3]);
        if constexpr (USE_QKN) {
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                ss = fmaf(f0[u], f0[u], fmaf(f1[u], f1[u], ss));
            }
        }
    }
    if constexpr (USE_QKN) {
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    }

    uint32_t o0 = 0u, o1 = 0u, o2 = 0u, o3 = 0u;
    float inv_rms = 1.0f;
    float y2 = 0.0f;
    if (valid) {
        if constexpr (USE_QKN) {
            inv_rms = rsqrtf(fmaf(ss, 0.03125f, eps));
        }
        int sx_i, sy_i;
        decode_board_xy(bp, W, inv_W, sx_i, sy_i);
        const float sx = static_cast<float>(sx_i);
        const float sy = static_cast<float>(sy_i);
        uint32_t o[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int p = t * 4 + u;
            float sn, cs;
            __sincosf(fmaf(sx, s_fx[p], sy * s_fy[p]), &sn, &cs);
            const float r0 = fmaf(f0[u], cs, -f1[u] * sn);
            const float r1 = fmaf(f0[u], sn, f1[u] * cs);
            float y0, y1;
            if constexpr (USE_QKN) {
                y0 = (r0 * inv_rms) * s_w[2 * p];
                y1 = (r1 * inv_rms) * s_w[2 * p + 1];
            } else {
                y0 = r0;
                y1 = r1;
            }
            o[u] = pack_bf16x2(y0, y1);
            if constexpr (HAS_NORMS) {
                y2 = fmaf(y0, y0, fmaf(y1, y1, y2));
            }
        }
        o0 = o[0];
        o1 = o[1];
        o2 = o[2];
        o3 = o[3];
    }

    if constexpr (HAS_NORMS) {
        y2 += __shfl_xor_sync(0xffffffffu, y2, 1);
        y2 += __shfl_xor_sync(0xffffffffu, y2, 2);
        if (valid && t == 0 &&
            static_cast<uint32_t>(nb_val) < static_cast<uint32_t>(norm_batch)) {
            const int64_t n_off =
                (static_cast<int64_t>(nb_val) * H + h) *
                    (static_cast<int64_t>(W) * W) +
                bp;
            n2[n_off] = y2;
        }
    }

    transpose4x4_u32(o0, o1, o2, o3, t);
    m0 = o0;
    m1 = o1;
    m2 = o2;
    m3 = o3;
    return inv_rms;
}

// Fused RoPE (+ optional QK-RMSNorm + optional penalty norm grad) backward for 1 row.
// Takes unscaled MMA accumulator row (g0_0..g1_3), scales by `sc`, transposes into
// contiguous 4-pair lane layout, computes exact orthogonal-cancellation gradients,
// stores BF16 grad_qkv row via 128-bit store, and accumulates into acc_dfx/dfy/dw0/dw1.
template <bool USE_QKN, bool HAS_NORM_GRAD>
__device__ __forceinline__ void apply_rope_qkn_bwd_acc_hd32(
    uint4 raw,
    float inv_rms_cached,
    __nv_bfloat16* __restrict__ gqkv_row_head_ptr,
    int bp,
    bool valid,
    bool apply_norm_grad,
    float gn_val,
    int t,
    const float* __restrict__ s_fx,
    const float* __restrict__ s_fy,
    const float* __restrict__ s_w,
    int W,
    uint32_t inv_W,
    float sc,
    float g0_0, float g1_0,
    float g0_1, float g1_1,
    float g0_2, float g1_2,
    float g0_3, float g1_3,
    float acc_dfx[4],
    float acc_dfy[4],
    float acc_dw0[4],
    float acc_dw1[4]) {
    g0_0 *= sc;
    g0_1 *= sc;
    g0_2 *= sc;
    g0_3 *= sc;
    g1_0 *= sc;
    g1_1 *= sc;
    g1_2 *= sc;
    g1_3 *= sc;
    transpose4x4_f32(g0_0, g0_1, g0_2, g0_3, t);
    transpose4x4_f32(g1_0, g1_1, g1_2, g1_3, t);
    const float g0[4] = {g0_0, g0_1, g0_2, g0_3};
    const float g1[4] = {g1_0, g1_1, g1_2, g1_3};

    if constexpr (USE_QKN) {
        const float n = inv_rms_cached;
        const float s_gn = (HAS_NORM_GRAD && apply_norm_grad) ? (2.0f * gn_val * n) : 0.0f;
        float x0[4], x1[4], u0[4], u1[4];
        float dot_ux = 0.0f;

        if (valid) {
            int sx_i, sy_i;
            decode_board_xy(bp, W, inv_W, sx_i, sy_i);
            const float sx = static_cast<float>(sx_i);
            const float sy = static_cast<float>(sy_i);

            unpack_bf16x2(raw.x, x0[0], x1[0]);
            unpack_bf16x2(raw.y, x0[1], x1[1]);
            unpack_bf16x2(raw.z, x0[2], x1[2]);
            unpack_bf16x2(raw.w, x0[3], x1[3]);

#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int p = t * 4 + u;
                float sn, cs;
                __sincosf(fmaf(sx, s_fx[p], sy * s_fy[p]), &sn, &cs);
                const float r0 = fmaf(x0[u], cs, -x1[u] * sn);
                const float r1 = fmaf(x0[u], sn, x1[u] * cs);
                const float w0 = s_w[2 * p];
                const float w1 = s_w[2 * p + 1];
                float gk0 = g0[u];
                float gk1 = g1[u];
                if constexpr (HAS_NORM_GRAD) {
                    if (apply_norm_grad) {
                        gk0 = fmaf(s_gn * r0, w0, gk0);
                        gk1 = fmaf(s_gn * r1, w1, gk1);
                    }
                }
                acc_dw0[u] = fmaf(gk0 * r0, n, acc_dw0[u]);
                acc_dw1[u] = fmaf(gk1 * r1, n, acc_dw1[u]);

                const float gw0 = gk0 * w0;
                const float gw1 = gk1 * w1;
                const float dt = n * fmaf(gw1, r0, -gw0 * r1);
                acc_dfx[u] = fmaf(dt, sx, acc_dfx[u]);
                acc_dfy[u] = fmaf(dt, sy, acc_dfy[u]);

                u0[u] = fmaf(gw0, cs, gw1 * sn);
                u1[u] = fmaf(gw1, cs, -gw0 * sn);
                dot_ux = fmaf(u0[u], x0[u], fmaf(u1[u], x1[u], dot_ux));
            }
        }

        // Warp-convergent 4-lane subwarp reduction
        dot_ux += __shfl_xor_sync(0xffffffffu, dot_ux, 1);
        dot_ux += __shfl_xor_sync(0xffffffffu, dot_ux, 2);

        if (valid) {
            const float coef = (n * n * n) * (dot_ux * 0.03125f);
            uint4 out_v;
            out_v.x = pack_bf16x2(fmaf(n, u0[0], -coef * x0[0]), fmaf(n, u1[0], -coef * x1[0]));
            out_v.y = pack_bf16x2(fmaf(n, u0[1], -coef * x0[1]), fmaf(n, u1[1], -coef * x1[1]));
            out_v.z = pack_bf16x2(fmaf(n, u0[2], -coef * x0[2]), fmaf(n, u1[2], -coef * x1[2]));
            out_v.w = pack_bf16x2(fmaf(n, u0[3], -coef * x0[3]), fmaf(n, u1[3], -coef * x1[3]));
            st_global_wb_v4_u32(gqkv_row_head_ptr + t * 8, out_v);
        }
    } else {
        (void)inv_rms_cached;
        (void)s_w;
        (void)acc_dw0;
        (void)acc_dw1;
        if (valid) {
            int sx_i, sy_i;
            decode_board_xy(bp, W, inv_W, sx_i, sy_i);
            const float sx = static_cast<float>(sx_i);
            const float sy = static_cast<float>(sy_i);
            const float s_gn = (HAS_NORM_GRAD && apply_norm_grad) ? (2.0f * gn_val) : 0.0f;

            float x0[4], x1[4];
            unpack_bf16x2(raw.x, x0[0], x1[0]);
            unpack_bf16x2(raw.y, x0[1], x1[1]);
            unpack_bf16x2(raw.z, x0[2], x1[2]);
            unpack_bf16x2(raw.w, x0[3], x1[3]);

            uint32_t out_u[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int p = t * 4 + u;
                float sn, cs;
                __sincosf(fmaf(sx, s_fx[p], sy * s_fy[p]), &sn, &cs);
                const float r0 = fmaf(x0[u], cs, -x1[u] * sn);
                const float r1 = fmaf(x0[u], sn, x1[u] * cs);
                float gk0 = g0[u];
                float gk1 = g1[u];
                if constexpr (HAS_NORM_GRAD) {
                    if (apply_norm_grad) {
                        gk0 = fmaf(s_gn, r0, gk0);
                        gk1 = fmaf(s_gn, r1, gk1);
                    }
                }
                const float dt = fmaf(gk1, r0, -gk0 * r1);
                acc_dfx[u] = fmaf(dt, sx, acc_dfx[u]);
                acc_dfy[u] = fmaf(dt, sy, acc_dfy[u]);
                out_u[u] = pack_bf16x2(fmaf(gk0, cs, gk1 * sn), fmaf(gk1, cs, -gk0 * sn));
            }
            st_global_wb_v4_u32(
                gqkv_row_head_ptr + t * 8,
                make_uint4(out_u[0], out_u[1], out_u[2], out_u[3]));
        }
    }
}

template <bool USE_QKN>
__device__ __forceinline__ void flush_wacc_hd32(
    float acc_dfx[4],
    float acc_dfy[4],
    float acc_dw0[4],
    float acc_dw1[4],
    int g,
    int t,
    float* __restrict__ my_wacc) {
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int p = t * 4 + u;
        float dfx = acc_dfx[u];
        float dfy = acc_dfy[u];
        dfx += __shfl_xor_sync(0xffffffffu, dfx, 4);
        dfx += __shfl_xor_sync(0xffffffffu, dfx, 8);
        dfx += __shfl_xor_sync(0xffffffffu, dfx, 16);
        dfy += __shfl_xor_sync(0xffffffffu, dfy, 4);
        dfy += __shfl_xor_sync(0xffffffffu, dfy, 8);
        dfy += __shfl_xor_sync(0xffffffffu, dfy, 16);
        if constexpr (USE_QKN) {
            float dw0 = acc_dw0[u];
            float dw1 = acc_dw1[u];
            dw0 += __shfl_xor_sync(0xffffffffu, dw0, 4);
            dw0 += __shfl_xor_sync(0xffffffffu, dw0, 8);
            dw0 += __shfl_xor_sync(0xffffffffu, dw0, 16);
            dw1 += __shfl_xor_sync(0xffffffffu, dw1, 4);
            dw1 += __shfl_xor_sync(0xffffffffu, dw1, 8);
            dw1 += __shfl_xor_sync(0xffffffffu, dw1, 16);
            if (g == 0) {
                my_wacc[p] += dfx;
                my_wacc[P_DIM + p] += dfy;
                my_wacc[2 * P_DIM + 2 * p] += dw0;
                my_wacc[2 * P_DIM + 2 * p + 1] += dw1;
            }
        } else {
            (void)acc_dw0;
            (void)acc_dw1;
            if (g == 0) {
                my_wacc[p] += dfx;
                my_wacc[P_DIM + p] += dfy;
            }
        }
    }
}

// ============================================================================
// Utility Kernel: Single-Launch Zero for FP32 Parameter Gradients
// ============================================================================

__global__ void _zero_fused_rope_grads_kernel(
    float* __restrict__ grad_freqs,
    float* __restrict__ grad_qw,
    float* __restrict__ grad_kw,
    int n_freqs) {
    const int tid = static_cast<int>(threadIdx.x);
    for (int i = tid; i < n_freqs; i += static_cast<int>(blockDim.x)) {
        grad_freqs[i] = 0.0f;
    }
    if (tid < HEAD_DIM) {
        if (grad_qw != nullptr) grad_qw[tid] = 0.0f;
        if (grad_kw != nullptr) grad_kw[tid] = 0.0f;
    }
}

// ============================================================================
// PART 1: FULL-BOARD SMEM-RESIDENT KERNELS (max_seqlen <= 384, Go 19x19 hot path)
// ============================================================================

// ---- Full-Board Forward ----
// Dynamic SMEM: 3 * (384 * 64) + 384 = 74,112 B (72.4 KB, 128B aligned).
// 2 CTAs/SM = 144.8 KB <= 228 KB SMEM on Blackwell B200, 16 warps/SM, <= 128 regs/thread.

constexpr size_t FULL_FWD_SMEM_BYTES = 3u * SP_MAX * ROW_BYTES + 384u;

template <bool USE_QKN, bool HAS_NORMS>
__global__ __launch_bounds__(NT_FULL, 2) void _fused_rope_attn_fwd_fullboard_kernel(
    const __nv_bfloat16* __restrict__ QKV,
    const float* __restrict__ FREQS,
    const float* __restrict__ QW,
    const float* __restrict__ KW,
    const int32_t* __restrict__ POS,
    const int32_t* __restrict__ cu_seqlens,
    __nv_bfloat16* __restrict__ O_thd,
    float* __restrict__ LSE,
    float* __restrict__ QN2,
    float* __restrict__ KN2,
    int T,
    int H,
    int W,
    uint32_t inv_W,
    int norm_batch,
    float eps,
    float scale_log2) {
    extern __shared__ __align__(128) unsigned char smem[];
    constexpr uint32_t MAT_BYTES = SP_MAX * ROW_BYTES;  // 24,576 B
    constexpr uint32_t K_OFF = 0u;
    constexpr uint32_t V_OFF = MAT_BYTES;
    constexpr uint32_t Q_OFF = 2u * MAT_BYTES;
    constexpr uint32_t FX_OFF = 3u * MAT_BYTES;
    constexpr uint32_t FY_OFF = FX_OFF + P_DIM * 4u;
    constexpr uint32_t QW_OFF = FY_OFF + P_DIM * 4u;
    constexpr uint32_t KW_OFF = QW_OFF + HEAD_DIM * 4u;

    const int bh = static_cast<int>(blockIdx.x);
    const int b = bh / H;
    const int h = bh - b * H;

    const int start = cu_seqlens[b];
    const int seq_len = cu_seqlens[b + 1] - start;
    if (seq_len <= 0) return;

    const int tid = static_cast<int>(threadIdx.x);
    const uint32_t smem_base = smem_u32(smem);
    const uint32_t k_base = smem_base + K_OFF;
    const uint32_t v_base = smem_base + V_OFF;
    const uint32_t q_base = smem_base + Q_OFF;

    {
        float* s_fx = reinterpret_cast<float*>(smem + FX_OFF);
        float* s_fy = reinterpret_cast<float*>(smem + FY_OFF);
        float* s_qw = reinterpret_cast<float*>(smem + QW_OFF);
        float* s_kw = reinterpret_cast<float*>(smem + KW_OFF);

        if (tid < P_DIM) {
            const int64_t f_off = static_cast<int64_t>(h) * HEAD_DIM + tid * 2;
            s_fx[tid] = FREQS[f_off];
            s_fy[tid] = FREQS[f_off + 1];
        }
        if constexpr (USE_QKN) {
            if (tid < HEAD_DIM) {
                s_qw[tid] = QW[tid];
                s_kw[tid] = KW[tid];
            }
        }

        const int64_t C = static_cast<int64_t>(H) * 96;
        const __nv_bfloat16* qkv_b = QKV + static_cast<int64_t>(start) * C;
        const int q_col = h * HEAD_DIM;
        const int k_col = (H + h) * HEAD_DIM;
        const int v_col = (2 * H + h) * HEAD_DIM;
        const int N_load = (seq_len + 15) & ~15;
        const int c_ld = tid & (C_CHUNKS - 1);
        const int r_ld0 = tid >> 2;

        for (int r = r_ld0; r < N_load; r += (NT_FULL / C_CHUNKS)) {
            const int safe_r = (r < seq_len) ? r : 0;
            const int bytes = (r < seq_len) ? 16 : 0;
            const uint32_t off = smem_off_d32(r, c_ld);
            const __nv_bfloat16* row_p = qkv_b + static_cast<int64_t>(safe_r) * C + c_ld * 8;
            cp_async_cg_16_zfill(k_base + off, row_p + k_col, bytes);
            cp_async_cg_16_zfill(v_base + off, row_p + v_col, bytes);
            cp_async_cg_16_zfill(q_base + off, row_p + q_col, bytes);
        }
        cp_async_commit_group();
        cp_async_wait_group<0>();
        __syncthreads();

        const int32_t* pos_bp_b = POS + start;
        const int32_t* pos_nb_b = HAS_NORMS ? (POS + static_cast<int64_t>(T) + start) : nullptr;
        for (int r = r_ld0; r < N_load; r += (NT_FULL / C_CHUNKS)) {
            transform_qk_smem_inplace<USE_QKN, HAS_NORMS, false>(
                k_base, q_base, r, seq_len,
                pos_bp_b, pos_nb_b, nullptr,
                s_fx, s_fy, s_kw, s_qw, nullptr,
                QN2, KN2, h, H, W, inv_W, norm_batch, eps, c_ld);
        }
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const uint32_t tr_off = smem_off_d32(lane & 15, lane >> 4);

    const int num_q_tiles = (seq_len + 15) >> 4;
    const int N_full64 = seq_len & ~63;

    for (int ti = warp; ti < num_q_tiles; ti += NW_FULL) {
        uint32_t qa[2][4];
        {
            const uint32_t qp = q_base + static_cast<uint32_t>(ti) * TILE16_BYTES + tr_off;
            ldmatrix_x4(qa[0][0], qa[0][1], qa[0][2], qa[0][3], qp);
            ldmatrix_x4(qa[1][0], qa[1][1], qa[1][2], qa[1][3], qp ^ 32u);
        }

        float o[4][4] = {};
        float m0 = -INFINITY;
        float m1 = -INFINITY;
        float l0 = 0.0f;
        float l1 = 0.0f;

        uint32_t kp = k_base + tr_off;
        uint32_t vp = v_base + tr_off;

        uint32_t k00 = 0u, k01 = 0u, k10 = 0u, k11 = 0u;
        uint32_t kn00 = 0u, kn01 = 0u, kn10 = 0u, kn11 = 0u;
        if (N_full64 > 0) {
            ldmatrix_x4(k00, k10, k01, k11, kp);
        }

        // Peeled full-64 K/V tiles with fully software-pipelined ldmatrix <-> mma <-> ex2
        for (int j0 = 0; j0 < N_full64; j0 += 64) {
            float s[8][4];
#pragma unroll
            for (int kc = 0; kc < 4; ++kc) {
                const uint32_t kaddr = kp + static_cast<uint32_t>(kc) * TILE16_BYTES;
                ldmatrix_x4(kn00, kn10, kn01, kn11, kaddr ^ 32u);
                mma_m16n8k16_bf16_zero(
                    s[kc * 2][0], s[kc * 2][1], s[kc * 2][2], s[kc * 2][3],
                    qa[0][0], qa[0][1], qa[0][2], qa[0][3], k00, k01);
                mma_m16n8k16_bf16_zero(
                    s[kc * 2 + 1][0], s[kc * 2 + 1][1], s[kc * 2 + 1][2], s[kc * 2 + 1][3],
                    qa[0][0], qa[0][1], qa[0][2], qa[0][3], k10, k11);
                if (kc < 3) {
                    ldmatrix_x4(k00, k10, k01, k11, kp + static_cast<uint32_t>(kc + 1) * TILE16_BYTES);
                } else {
                    ldmatrix_x4_trans(k00, k01, k10, k11, vp);
                }
                mma_m16n8k16_bf16(
                    s[kc * 2][0], s[kc * 2][1], s[kc * 2][2], s[kc * 2][3],
                    qa[1][0], qa[1][1], qa[1][2], qa[1][3], kn00, kn01);
                mma_m16n8k16_bf16(
                    s[kc * 2 + 1][0], s[kc * 2 + 1][1], s[kc * 2 + 1][2], s[kc * 2 + 1][3],
                    qa[1][0], qa[1][1], qa[1][2], qa[1][3], kn10, kn11);
            }
            kp += 4u * TILE16_BYTES;

            float rm0 = fmaxf(s[0][0], s[0][1]);
            float rm1 = fmaxf(s[0][2], s[0][3]);
#pragma unroll
            for (int k = 1; k < 8; ++k) {
                rm0 = fmaxf(rm0, fmaxf(s[k][0], s[k][1]));
                rm1 = fmaxf(rm1, fmaxf(s[k][2], s[k][3]));
            }
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));

            rm0 *= scale_log2;
            rm1 *= scale_log2;
            if (j0 == 0) {
                m0 = rm0;
                m1 = rm1;
            } else {
                const float nm0 = fmaxf(m0, rm0);
                const float nm1 = fmaxf(m1, rm1);
                const float a0 = ex2_approx_ftz(m0 - nm0);
                const float a1 = ex2_approx_ftz(m1 - nm1);
                l0 *= a0;
                l1 *= a1;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    o[nt][0] *= a0;
                    o[nt][1] *= a0;
                    o[nt][2] *= a1;
                    o[nt][3] *= a1;
                }
                m0 = nm0;
                m1 = nm1;
            }
            const float neg_m0 = -m0;
            const float neg_m1 = -m1;

            float p0 = ex2_approx_ftz(fmaf(s[0][0], scale_log2, neg_m0));
            float p1 = ex2_approx_ftz(fmaf(s[0][1], scale_log2, neg_m0));
            float p2 = ex2_approx_ftz(fmaf(s[0][2], scale_log2, neg_m1));
            float p3 = ex2_approx_ftz(fmaf(s[0][3], scale_log2, neg_m1));
            float p4 = ex2_approx_ftz(fmaf(s[1][0], scale_log2, neg_m0));
            float p5 = ex2_approx_ftz(fmaf(s[1][1], scale_log2, neg_m0));
            float p6 = ex2_approx_ftz(fmaf(s[1][2], scale_log2, neg_m1));
            float p7 = ex2_approx_ftz(fmaf(s[1][3], scale_log2, neg_m1));

#pragma unroll
            for (int kc = 0; kc < 4; ++kc) {
                l0 += (p0 + p1) + (p4 + p5);
                l1 += (p2 + p3) + (p6 + p7);
                const uint32_t pa0 = pack_bf16x2(p0, p1);
                const uint32_t pa1 = pack_bf16x2(p2, p3);
                const uint32_t pa2 = pack_bf16x2(p4, p5);
                const uint32_t pa3 = pack_bf16x2(p6, p7);
                const uint32_t vaddr = vp + static_cast<uint32_t>(kc) * TILE16_BYTES;
                ldmatrix_x4_trans(kn00, kn01, kn10, kn11, vaddr ^ 32u);
                if (kc < 3) {
                    p0 = ex2_approx_ftz(fmaf(s[(kc + 1) * 2][0], scale_log2, neg_m0));
                    p1 = ex2_approx_ftz(fmaf(s[(kc + 1) * 2][1], scale_log2, neg_m0));
                }
                mma_m16n8k16_bf16(o[0][0], o[0][1], o[0][2], o[0][3], pa0, pa1, pa2, pa3, k00, k01);
                if (kc < 3) {
                    p2 = ex2_approx_ftz(fmaf(s[(kc + 1) * 2][2], scale_log2, neg_m1));
                    p3 = ex2_approx_ftz(fmaf(s[(kc + 1) * 2][3], scale_log2, neg_m1));
                }
                mma_m16n8k16_bf16(o[1][0], o[1][1], o[1][2], o[1][3], pa0, pa1, pa2, pa3, k10, k11);
                if (kc < 3) {
                    ldmatrix_x4_trans(k00, k01, k10, k11, vp + static_cast<uint32_t>(kc + 1) * TILE16_BYTES);
                } else if (j0 + 64 < N_full64) {
                    ldmatrix_x4(k00, k10, k01, k11, kp);
                }
                if (kc < 3) {
                    p4 = ex2_approx_ftz(fmaf(s[(kc + 1) * 2 + 1][0], scale_log2, neg_m0));
                    p5 = ex2_approx_ftz(fmaf(s[(kc + 1) * 2 + 1][1], scale_log2, neg_m0));
                }
                mma_m16n8k16_bf16(o[2][0], o[2][1], o[2][2], o[2][3], pa0, pa1, pa2, pa3, kn00, kn01);
                if (kc < 3) {
                    p6 = ex2_approx_ftz(fmaf(s[(kc + 1) * 2 + 1][2], scale_log2, neg_m1));
                    p7 = ex2_approx_ftz(fmaf(s[(kc + 1) * 2 + 1][3], scale_log2, neg_m1));
                }
                mma_m16n8k16_bf16(o[3][0], o[3][1], o[3][2], o[3][3], pa0, pa1, pa2, pa3, kn10, kn11);
            }
            vp += 4u * TILE16_BYTES;
        }

        // Optional masked tail (rem in 1..63 -> n_rem in 1..4 16-col tiles)
        if (N_full64 < seq_len) {
            const int n_rem = (seq_len - N_full64 + 15) >> 4;
            float s0[4] = {}, s1[4] = {}, s2[4] = {}, s3[4] = {};
            float s4[4] = {}, s5[4] = {}, s6[4] = {}, s7[4] = {};
            float rm0 = -INFINITY;
            float rm1 = -INFINITY;

            auto do_k_tail = [&](int kc, float sa[4], float sb[4]) {
                const uint32_t kaddr = kp + static_cast<uint32_t>(kc) * TILE16_BYTES;
                uint32_t b00, b10, b01, b11, bn_00, bn_10, bn_01, bn_11;
                ldmatrix_x4(b00, b10, b01, b11, kaddr);
                ldmatrix_x4(bn_00, bn_10, bn_01, bn_11, kaddr ^ 32u);
                mma_m16n8k16_bf16_zero(sa[0], sa[1], sa[2], sa[3],
                                       qa[0][0], qa[0][1], qa[0][2], qa[0][3], b00, b01);
                mma_m16n8k16_bf16_zero(sb[0], sb[1], sb[2], sb[3],
                                       qa[0][0], qa[0][1], qa[0][2], qa[0][3], b10, b11);
                mma_m16n8k16_bf16(sa[0], sa[1], sa[2], sa[3],
                                  qa[1][0], qa[1][1], qa[1][2], qa[1][3], bn_00, bn_01);
                mma_m16n8k16_bf16(sb[0], sb[1], sb[2], sb[3],
                                  qa[1][0], qa[1][1], qa[1][2], qa[1][3], bn_10, bn_11);
                const int c0 = N_full64 + kc * 16 + 2 * t;
                const bool v0 = (c0 < seq_len);
                const bool v1 = (c0 + 1 < seq_len);
                const bool v4 = (c0 + 8 < seq_len);
                const bool v5 = (c0 + 9 < seq_len);
                sa[0] = v0 ? (sa[0] * scale_log2) : -INFINITY;
                sa[1] = v1 ? (sa[1] * scale_log2) : -INFINITY;
                sa[2] = v0 ? (sa[2] * scale_log2) : -INFINITY;
                sa[3] = v1 ? (sa[3] * scale_log2) : -INFINITY;
                sb[0] = v4 ? (sb[0] * scale_log2) : -INFINITY;
                sb[1] = v5 ? (sb[1] * scale_log2) : -INFINITY;
                sb[2] = v4 ? (sb[2] * scale_log2) : -INFINITY;
                sb[3] = v5 ? (sb[3] * scale_log2) : -INFINITY;
                rm0 = fmaxf(rm0, fmaxf(fmaxf(sa[0], sa[1]), fmaxf(sb[0], sb[1])));
                rm1 = fmaxf(rm1, fmaxf(fmaxf(sa[2], sa[3]), fmaxf(sb[2], sb[3])));
            };

            do_k_tail(0, s0, s1);
            if (n_rem > 1) do_k_tail(1, s2, s3);
            if (n_rem > 2) do_k_tail(2, s4, s5);
            if (n_rem > 3) do_k_tail(3, s6, s7);

            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));

            if (N_full64 == 0) {
                m0 = rm0;
                m1 = rm1;
            } else {
                const float nm0 = fmaxf(m0, rm0);
                const float nm1 = fmaxf(m1, rm1);
                const float a0 = ex2_approx_ftz(m0 - nm0);
                const float a1 = ex2_approx_ftz(m1 - nm1);
                l0 *= a0;
                l1 *= a1;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    o[nt][0] *= a0;
                    o[nt][1] *= a0;
                    o[nt][2] *= a1;
                    o[nt][3] *= a1;
                }
                m0 = nm0;
                m1 = nm1;
            }
            const float m0_sub = (m0 == -INFINITY) ? 0.0f : m0;
            const float m1_sub = (m1 == -INFINITY) ? 0.0f : m1;

            auto do_v_tail = [&](int kc, const float sa[4], const float sb[4]) {
                const uint32_t vaddr = vp + static_cast<uint32_t>(kc) * TILE16_BYTES;
                uint32_t vb00, vb01, vb10, vb11, vbn00, vbn01, vbn10, vbn11;
                ldmatrix_x4_trans(vb00, vb01, vb10, vb11, vaddr);
                const int c0 = N_full64 + kc * 16 + 2 * t;
                const bool v0 = (c0 < seq_len);
                const bool v1 = (c0 + 1 < seq_len);
                const bool v4 = (c0 + 8 < seq_len);
                const bool v5 = (c0 + 9 < seq_len);
                const float p0 = v0 ? ex2_approx_ftz(sa[0] - m0_sub) : 0.0f;
                const float p1 = v1 ? ex2_approx_ftz(sa[1] - m0_sub) : 0.0f;
                const float p2 = v0 ? ex2_approx_ftz(sa[2] - m1_sub) : 0.0f;
                const float p3 = v1 ? ex2_approx_ftz(sa[3] - m1_sub) : 0.0f;
                ldmatrix_x4_trans(vbn00, vbn01, vbn10, vbn11, vaddr ^ 32u);
                const float p4 = v4 ? ex2_approx_ftz(sb[0] - m0_sub) : 0.0f;
                const float p5 = v5 ? ex2_approx_ftz(sb[1] - m0_sub) : 0.0f;
                const float p6 = v4 ? ex2_approx_ftz(sb[2] - m1_sub) : 0.0f;
                const float p7 = v5 ? ex2_approx_ftz(sb[3] - m1_sub) : 0.0f;
                l0 += (p0 + p1) + (p4 + p5);
                l1 += (p2 + p3) + (p6 + p7);
                const uint32_t pa0 = pack_bf16x2(p0, p1);
                const uint32_t pa1 = pack_bf16x2(p2, p3);
                const uint32_t pa2 = pack_bf16x2(p4, p5);
                const uint32_t pa3 = pack_bf16x2(p6, p7);
                mma_m16n8k16_bf16(o[0][0], o[0][1], o[0][2], o[0][3], pa0, pa1, pa2, pa3, vb00, vb01);
                mma_m16n8k16_bf16(o[1][0], o[1][1], o[1][2], o[1][3], pa0, pa1, pa2, pa3, vb10, vb11);
                mma_m16n8k16_bf16(o[2][0], o[2][1], o[2][2], o[2][3], pa0, pa1, pa2, pa3, vbn00, vbn01);
                mma_m16n8k16_bf16(o[3][0], o[3][1], o[3][2], o[3][3], pa0, pa1, pa2, pa3, vbn10, vbn11);
            };

            do_v_tail(0, s0, s1);
            if (n_rem > 1) do_v_tail(1, s2, s3);
            if (n_rem > 2) do_v_tail(2, s4, s5);
            if (n_rem > 3) do_v_tail(3, s6, s7);
        }

        // Epilogue: finalize row sum l, write directly to O_thd (1, T, H, 32) & LSE (1, H, T)
        l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
        l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
        l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
        l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
        const float il0 = rcp_approx_ftz(l0);
        const float il1 = rcp_approx_ftz(l1);

        const int q0_pos = ti * 16 + g;
        const int q1_pos = q0_pos + 8;
        const int64_t lse_base = static_cast<int64_t>(h) * T + start;

        uint32_t u0 = pack_bf16x2(o[0][0] * il0, o[0][1] * il0);
        uint32_t u1 = pack_bf16x2(o[1][0] * il0, o[1][1] * il0);
        uint32_t u2 = pack_bf16x2(o[2][0] * il0, o[2][1] * il0);
        uint32_t u3 = pack_bf16x2(o[3][0] * il0, o[3][1] * il0);
        transpose4x4_u32(u0, u1, u2, u3, t);
        if (q0_pos < seq_len) {
            const int64_t o_off0 =
                (static_cast<int64_t>(start + q0_pos) * H + h) * HEAD_DIM + t * 8;
            st_global_wb_v4_u32(O_thd + o_off0, make_uint4(u0, u1, u2, u3));
            if (t == 0) {
                LSE[lse_base + q0_pos] = m0 + log2f(l0);
            }
        }

        u0 = pack_bf16x2(o[0][2] * il1, o[0][3] * il1);
        u1 = pack_bf16x2(o[1][2] * il1, o[1][3] * il1);
        u2 = pack_bf16x2(o[2][2] * il1, o[2][3] * il1);
        u3 = pack_bf16x2(o[3][2] * il1, o[3][3] * il1);
        transpose4x4_u32(u0, u1, u2, u3, t);
        if (q1_pos < seq_len) {
            const int64_t o_off1 =
                (static_cast<int64_t>(start + q1_pos) * H + h) * HEAD_DIM + t * 8;
            st_global_wb_v4_u32(O_thd + o_off1, make_uint4(u0, u1, u2, u3));
            if (t == 0) {
                LSE[lse_base + q1_pos] = m1 + log2f(l1);
            }
        }
    }
}

// ---- Full-Board Backward Pass 1: Fused DELTA + dQ + Q RoPE/QKN Backward ----
// Dynamic SMEM: 3*24576 + 1536 (q_irms) + 1536 (bp) + 2048 (wacc) + 384 (params) = 79,232 B (77.4 KB).
// 2 CTAs/SM = 154.8 KB <= 228 KB SMEM on Blackwell B200, 16 warps/SM, <= 128 regs/thread.

constexpr int WACC_STRIDE = 4 * P_DIM;  // 64 floats per warp: [16 dfx | 16 dfy | 32 dw]
constexpr size_t FULL_BWD_DQ_SMEM_BYTES =
    3u * SP_MAX * ROW_BYTES + SP_MAX * 4u + SP_MAX * 4u + NW_FULL * WACC_STRIDE * 4u + 384u;

template <bool USE_QKN, bool HAS_QNORM>
__global__ __launch_bounds__(NT_FULL, 2) void _fused_rope_attn_bwd_dq_fullboard_kernel(
    const __nv_bfloat16* __restrict__ QKV,
    const float* __restrict__ FREQS,
    const float* __restrict__ QW,
    const float* __restrict__ KW,
    const int32_t* __restrict__ POS,
    const int32_t* __restrict__ cu_seqlens,
    const __nv_bfloat16* __restrict__ O_thd,
    const __nv_bfloat16* __restrict__ DO_thd,
    const float* __restrict__ LSE,
    const float* __restrict__ GQN2,
    float* __restrict__ DELTA,
    __nv_bfloat16* __restrict__ GRAD_QKV,
    float* __restrict__ GRAD_FREQS,
    float* __restrict__ GRAD_QW,
    int T,
    int H,
    int W,
    uint32_t inv_W,
    int norm_batch,
    float eps,
    float scale_log2,
    float scale) {
    extern __shared__ __align__(128) unsigned char smem[];
    constexpr uint32_t MAT_BYTES = SP_MAX * ROW_BYTES;  // 24,576 B
    constexpr uint32_t K_OFF = 0u;
    constexpr uint32_t V_OFF = MAT_BYTES;
    constexpr uint32_t Q_OFF = 2u * MAT_BYTES;
    constexpr uint32_t IRMS_OFF = 3u * MAT_BYTES;
    constexpr uint32_t BP_OFF = IRMS_OFF + SP_MAX * 4u;
    constexpr uint32_t WACC_OFF = BP_OFF + SP_MAX * 4u;
    constexpr uint32_t FX_OFF = WACC_OFF + NW_FULL * WACC_STRIDE * 4u;
    constexpr uint32_t FY_OFF = FX_OFF + P_DIM * 4u;
    constexpr uint32_t QW_OFF = FY_OFF + P_DIM * 4u;
    constexpr uint32_t KW_OFF = QW_OFF + HEAD_DIM * 4u;

    const int bh = static_cast<int>(blockIdx.x);
    const int b = bh / H;
    const int h = bh - b * H;

    const int start = cu_seqlens[b];
    const int seq_len = cu_seqlens[b + 1] - start;
    if (seq_len <= 0) return;

    const int tid = static_cast<int>(threadIdx.x);
    const uint32_t smem_base = smem_u32(smem);
    const uint32_t k_base = smem_base + K_OFF;
    const uint32_t v_base = smem_base + V_OFF;
    const uint32_t q_base = smem_base + Q_OFF;

    {
        float* s_fx = reinterpret_cast<float*>(smem + FX_OFF);
        float* s_fy = reinterpret_cast<float*>(smem + FY_OFF);
        float* s_qw = reinterpret_cast<float*>(smem + QW_OFF);
        float* s_kw = reinterpret_cast<float*>(smem + KW_OFF);
        float* s_irms = reinterpret_cast<float*>(smem + IRMS_OFF);
        int32_t* s_bp = reinterpret_cast<int32_t*>(smem + BP_OFF);
        float* s_wacc = reinterpret_cast<float*>(smem + WACC_OFF);

        if (tid < P_DIM) {
            const int64_t f_off = static_cast<int64_t>(h) * HEAD_DIM + tid * 2;
            s_fx[tid] = FREQS[f_off];
            s_fy[tid] = FREQS[f_off + 1];
        }
        if constexpr (USE_QKN) {
            if (tid < HEAD_DIM) {
                s_qw[tid] = QW[tid];
                s_kw[tid] = KW[tid];
            }
        }
        for (int i = tid; i < NW_FULL * WACC_STRIDE; i += NT_FULL) {
            s_wacc[i] = 0.0f;
        }

        const int64_t C = static_cast<int64_t>(H) * 96;
        const __nv_bfloat16* qkv_b = QKV + static_cast<int64_t>(start) * C;
        const int q_col = h * HEAD_DIM;
        const int k_col = (H + h) * HEAD_DIM;
        const int v_col = (2 * H + h) * HEAD_DIM;
        const int N_load = (seq_len + 15) & ~15;
        const int c_ld = tid & (C_CHUNKS - 1);
        const int r_ld0 = tid >> 2;

        for (int r = r_ld0; r < N_load; r += (NT_FULL / C_CHUNKS)) {
            const int safe_r = (r < seq_len) ? r : 0;
            const int bytes = (r < seq_len) ? 16 : 0;
            const uint32_t off = smem_off_d32(r, c_ld);
            const __nv_bfloat16* row_p = qkv_b + static_cast<int64_t>(safe_r) * C + c_ld * 8;
            cp_async_cg_16_zfill(k_base + off, row_p + k_col, bytes);
            cp_async_cg_16_zfill(v_base + off, row_p + v_col, bytes);
            cp_async_cg_16_zfill(q_base + off, row_p + q_col, bytes);
        }
        cp_async_commit_group();

        // Load board positions while cp.async runs
        const int32_t* pos_bp_b = POS + start;
        for (int r = tid; r < seq_len; r += NT_FULL) {
            s_bp[r] = pos_bp_b[r];
        }

        cp_async_wait_group<0>();
        __syncthreads();

        for (int r = r_ld0; r < N_load; r += (NT_FULL / C_CHUNKS)) {
            transform_qk_smem_inplace<USE_QKN, false, USE_QKN>(
                k_base, q_base, r, seq_len,
                pos_bp_b, nullptr, s_bp,
                s_fx, s_fy, s_kw, s_qw, s_irms,
                nullptr, nullptr, h, H, W, inv_W, 0, eps, c_ld);
        }
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const uint32_t tr_off = smem_off_d32(lane & 15, lane >> 4);

    const int N_full16 = seq_len & ~15;
    const int64_t lse_base = static_cast<int64_t>(h) * T + start;
    const int64_t num_pos = static_cast<int64_t>(W) * W;

    for (int ti = warp; ti * 16 < seq_len; ti += NW_FULL) {
        uint32_t qa[2][4], da[2][4];
        float nl0, nl1, nD0, nD1;
        {
            const int q0_pos = ti * 16 + g;
            const int q1_pos = q0_pos + 8;
            const bool vq0 = (q0_pos < seq_len);
            const bool vq1 = (q1_pos < seq_len);
            const int64_t ooff0 =
                (static_cast<int64_t>(start + (vq0 ? q0_pos : 0)) * H + h) * HEAD_DIM + t * 8;
            const int64_t ooff1 =
                (static_cast<int64_t>(start + (vq1 ? q1_pos : 0)) * H + h) * HEAD_DIM + t * 8;

            // Issue global dO, O, LSE loads first; load qa from SMEM while they return
            uint4 do0 = vq0 ? ld_global_ca_v4_u32(DO_thd + ooff0) : make_uint4(0u, 0u, 0u, 0u);
            uint4 do1 = vq1 ? ld_global_ca_v4_u32(DO_thd + ooff1) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 oo0 = vq0 ? ld_global_ca_v4_u32(O_thd + ooff0) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 oo1 = vq1 ? ld_global_ca_v4_u32(O_thd + ooff1) : make_uint4(0u, 0u, 0u, 0u);
            nl0 = vq0 ? -LSE[lse_base + q0_pos] : NEG_INF;
            nl1 = vq1 ? -LSE[lse_base + q1_pos] : NEG_INF;

            const uint32_t qp_sm = q_base + static_cast<uint32_t>(ti) * TILE16_BYTES + tr_off;
            ldmatrix_x4(qa[0][0], qa[0][1], qa[0][2], qa[0][3], qp_sm);
            ldmatrix_x4(qa[1][0], qa[1][1], qa[1][2], qa[1][3], qp_sm ^ 32u);

            float D0 = 0.0f;
            float D1 = 0.0f;
            const uint32_t* d0u = reinterpret_cast<const uint32_t*>(&do0);
            const uint32_t* o0u = reinterpret_cast<const uint32_t*>(&oo0);
            const uint32_t* d1u = reinterpret_cast<const uint32_t*>(&do1);
            const uint32_t* o1u = reinterpret_cast<const uint32_t*>(&oo1);
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                float dl, dh, ol, oh;
                unpack_bf16x2(d0u[u], dl, dh);
                unpack_bf16x2(o0u[u], ol, oh);
                D0 = fmaf(dl, ol, fmaf(dh, oh, D0));
                unpack_bf16x2(d1u[u], dl, dh);
                unpack_bf16x2(o1u[u], ol, oh);
                D1 = fmaf(dl, ol, fmaf(dh, oh, D1));
            }
            D0 += __shfl_xor_sync(0xffffffffu, D0, 1);
            D0 += __shfl_xor_sync(0xffffffffu, D0, 2);
            D1 += __shfl_xor_sync(0xffffffffu, D1, 1);
            D1 += __shfl_xor_sync(0xffffffffu, D1, 2);
            if (t == 0) {
                if (vq0) DELTA[lse_base + q0_pos] = D0;
                if (vq1) DELTA[lse_base + q1_pos] = D1;
            }
            nD0 = -D0;
            nD1 = -D1;

            transpose4x4_u32(do0.x, do0.y, do0.z, do0.w, t);
            transpose4x4_u32(do1.x, do1.y, do1.z, do1.w, t);
            da[0][0] = do0.x;
            da[0][1] = do1.x;
            da[0][2] = do0.y;
            da[0][3] = do1.y;
            da[1][0] = do0.z;
            da[1][1] = do1.z;
            da[1][2] = do0.w;
            da[1][3] = do1.w;
        }

        float dq[4][4] = {};
        uint32_t step = 0u;

        // Software-pipelined full-16 K/V loop
        if (N_full16 > 0) {
            uint32_t b00, b01, b10, b11, bn00, bn01, bn10, bn11;
            const uint32_t kp0 = k_base + tr_off;
            const uint32_t vp0 = v_base + tr_off;
            ldmatrix_x4(b00, b10, b01, b11, kp0);
            ldmatrix_x4(bn00, bn10, bn01, bn11, kp0 ^ 32u);
            float s0, s1, s2, s3, s4, s5, s6, s7;
            mma_m16n8k16_bf16_zero(s0, s1, s2, s3, qa[0][0], qa[0][1], qa[0][2], qa[0][3], b00, b01);
            mma_m16n8k16_bf16_zero(s4, s5, s6, s7, qa[0][0], qa[0][1], qa[0][2], qa[0][3], b10, b11);
            ldmatrix_x4(b00, b10, b01, b11, vp0);
            mma_m16n8k16_bf16(s0, s1, s2, s3, qa[1][0], qa[1][1], qa[1][2], qa[1][3], bn00, bn01);
            mma_m16n8k16_bf16(s4, s5, s6, s7, qa[1][0], qa[1][1], qa[1][2], qa[1][3], bn10, bn11);
            ldmatrix_x4(bn00, bn10, bn01, bn11, vp0 ^ 32u);

            float dp0 = nD0, dp1 = nD0, dp2 = nD1, dp3 = nD1;
            float dp4 = nD0, dp5 = nD0, dp6 = nD1, dp7 = nD1;
            float p0 = ex2_approx_ftz(fmaf(s0, scale_log2, nl0));
            float p1 = ex2_approx_ftz(fmaf(s1, scale_log2, nl0));
            mma_m16n8k16_bf16(dp0, dp1, dp2, dp3, da[0][0], da[0][1], da[0][2], da[0][3], b00, b01);
            float p2 = ex2_approx_ftz(fmaf(s2, scale_log2, nl1));
            float p3 = ex2_approx_ftz(fmaf(s3, scale_log2, nl1));
            mma_m16n8k16_bf16(dp4, dp5, dp6, dp7, da[0][0], da[0][1], da[0][2], da[0][3], b10, b11);
            if (N_full16 > 16) {
                ldmatrix_x4(b00, b10, b01, b11, kp0 + TILE16_BYTES);
            }
            float p4 = ex2_approx_ftz(fmaf(s4, scale_log2, nl0));
            float p5 = ex2_approx_ftz(fmaf(s5, scale_log2, nl0));
            mma_m16n8k16_bf16(dp0, dp1, dp2, dp3, da[1][0], da[1][1], da[1][2], da[1][3], bn00, bn01);
            float p6 = ex2_approx_ftz(fmaf(s6, scale_log2, nl1));
            float p7 = ex2_approx_ftz(fmaf(s7, scale_log2, nl1));
            mma_m16n8k16_bf16(dp4, dp5, dp6, dp7, da[1][0], da[1][1], da[1][2], da[1][3], bn10, bn11);

            step = TILE16_BYTES;
            for (int j0 = 16; j0 < N_full16; j0 += 16) {
                const uint32_t kp = k_base + tr_off + step;
                const uint32_t vp = v_base + tr_off + step;
                const uint32_t ktp_prev = kp - TILE16_BYTES;

                ldmatrix_x4(bn00, bn10, bn01, bn11, kp ^ 32u);
                mma_m16n8k16_bf16_zero(s0, s1, s2, s3, qa[0][0], qa[0][1], qa[0][2], qa[0][3], b00, b01);
                mma_m16n8k16_bf16_zero(s4, s5, s6, s7, qa[0][0], qa[0][1], qa[0][2], qa[0][3], b10, b11);
                ldmatrix_x4_trans(b00, b01, b10, b11, ktp_prev);
                mma_m16n8k16_bf16(s0, s1, s2, s3, qa[1][0], qa[1][1], qa[1][2], qa[1][3], bn00, bn01);
                mma_m16n8k16_bf16(s4, s5, s6, s7, qa[1][0], qa[1][1], qa[1][2], qa[1][3], bn10, bn11);

                const uint32_t ds0 = pack_bf16x2(p0 * dp0, p1 * dp1);
                const uint32_t ds1 = pack_bf16x2(p2 * dp2, p3 * dp3);
                const uint32_t ds2 = pack_bf16x2(p4 * dp4, p5 * dp5);
                const uint32_t ds3 = pack_bf16x2(p6 * dp6, p7 * dp7);
                ldmatrix_x4_trans(bn00, bn01, bn10, bn11, ktp_prev ^ 32u);
                mma_m16n8k16_bf16(dq[0][0], dq[0][1], dq[0][2], dq[0][3], ds0, ds1, ds2, ds3, b00, b01);
                mma_m16n8k16_bf16(dq[1][0], dq[1][1], dq[1][2], dq[1][3], ds0, ds1, ds2, ds3, b10, b11);
                ldmatrix_x4(b00, b10, b01, b11, vp);
                mma_m16n8k16_bf16(dq[2][0], dq[2][1], dq[2][2], dq[2][3], ds0, ds1, ds2, ds3, bn00, bn01);
                mma_m16n8k16_bf16(dq[3][0], dq[3][1], dq[3][2], dq[3][3], ds0, ds1, ds2, ds3, bn10, bn11);

                ldmatrix_x4(bn00, bn10, bn01, bn11, vp ^ 32u);
                dp0 = nD0; dp1 = nD0; dp2 = nD1; dp3 = nD1;
                dp4 = nD0; dp5 = nD0; dp6 = nD1; dp7 = nD1;
                p0 = ex2_approx_ftz(fmaf(s0, scale_log2, nl0));
                p1 = ex2_approx_ftz(fmaf(s1, scale_log2, nl0));
                mma_m16n8k16_bf16(dp0, dp1, dp2, dp3, da[0][0], da[0][1], da[0][2], da[0][3], b00, b01);
                p2 = ex2_approx_ftz(fmaf(s2, scale_log2, nl1));
                p3 = ex2_approx_ftz(fmaf(s3, scale_log2, nl1));
                mma_m16n8k16_bf16(dp4, dp5, dp6, dp7, da[0][0], da[0][1], da[0][2], da[0][3], b10, b11);
                if (j0 + 16 < N_full16) {
                    ldmatrix_x4(b00, b10, b01, b11, kp + TILE16_BYTES);
                }
                p4 = ex2_approx_ftz(fmaf(s4, scale_log2, nl0));
                p5 = ex2_approx_ftz(fmaf(s5, scale_log2, nl0));
                mma_m16n8k16_bf16(dp0, dp1, dp2, dp3, da[1][0], da[1][1], da[1][2], da[1][3], bn00, bn01);
                p6 = ex2_approx_ftz(fmaf(s6, scale_log2, nl1));
                p7 = ex2_approx_ftz(fmaf(s7, scale_log2, nl1));
                mma_m16n8k16_bf16(dp4, dp5, dp6, dp7, da[1][0], da[1][1], da[1][2], da[1][3], bn10, bn11);
                step += TILE16_BYTES;
            }

            const uint32_t ktp_last = k_base + tr_off + step - TILE16_BYTES;
            ldmatrix_x4_trans(b00, b01, b10, b11, ktp_last);
            ldmatrix_x4_trans(bn00, bn01, bn10, bn11, ktp_last ^ 32u);
            const uint32_t ds0 = pack_bf16x2(p0 * dp0, p1 * dp1);
            const uint32_t ds1 = pack_bf16x2(p2 * dp2, p3 * dp3);
            const uint32_t ds2 = pack_bf16x2(p4 * dp4, p5 * dp5);
            const uint32_t ds3 = pack_bf16x2(p6 * dp6, p7 * dp7);
            mma_m16n8k16_bf16(dq[0][0], dq[0][1], dq[0][2], dq[0][3], ds0, ds1, ds2, ds3, b00, b01);
            mma_m16n8k16_bf16(dq[1][0], dq[1][1], dq[1][2], dq[1][3], ds0, ds1, ds2, ds3, b10, b11);
            mma_m16n8k16_bf16(dq[2][0], dq[2][1], dq[2][2], dq[2][3], ds0, ds1, ds2, ds3, bn00, bn01);
            mma_m16n8k16_bf16(dq[3][0], dq[3][1], dq[3][2], dq[3][3], ds0, ds1, ds2, ds3, bn10, bn11);
        }

        // Optional masked partial 16-col K/V tail
        if (N_full16 < seq_len) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
            float dp0 = nD0, dp1 = nD0, dp2 = nD1, dp3 = nD1;
            float dp4 = nD0, dp5 = nD0, dp6 = nD1, dp7 = nD1;
            uint32_t b00, b01, b10, b11;
            const uint32_t kp = k_base + tr_off + step;
            const uint32_t vp = v_base + tr_off + step;
#pragma unroll
            for (int dh = 0; dh < 2; ++dh) {
                ldmatrix_x4(b00, b10, b01, b11, kp ^ static_cast<uint32_t>(dh * 32));
                mma_m16n8k16_bf16(s0, s1, s2, s3, qa[dh][0], qa[dh][1], qa[dh][2], qa[dh][3], b00, b01);
                mma_m16n8k16_bf16(s4, s5, s6, s7, qa[dh][0], qa[dh][1], qa[dh][2], qa[dh][3], b10, b11);
                ldmatrix_x4(b00, b10, b01, b11, vp ^ static_cast<uint32_t>(dh * 32));
                mma_m16n8k16_bf16(dp0, dp1, dp2, dp3, da[dh][0], da[dh][1], da[dh][2], da[dh][3], b00, b01);
                mma_m16n8k16_bf16(dp4, dp5, dp6, dp7, da[dh][0], da[dh][1], da[dh][2], da[dh][3], b10, b11);
            }
            const int c0 = N_full16 + 2 * t;
            const bool v0 = (c0 < seq_len);
            const bool v1 = (c0 + 1 < seq_len);
            const bool v4 = (c0 + 8 < seq_len);
            const bool v5 = (c0 + 9 < seq_len);
            const float p0 = v0 ? ex2_approx_ftz(fmaf(s0, scale_log2, nl0)) : 0.0f;
            const float p1 = v1 ? ex2_approx_ftz(fmaf(s1, scale_log2, nl0)) : 0.0f;
            const float p2 = v0 ? ex2_approx_ftz(fmaf(s2, scale_log2, nl1)) : 0.0f;
            const float p3 = v1 ? ex2_approx_ftz(fmaf(s3, scale_log2, nl1)) : 0.0f;
            const float p4 = v4 ? ex2_approx_ftz(fmaf(s4, scale_log2, nl0)) : 0.0f;
            const float p5 = v5 ? ex2_approx_ftz(fmaf(s5, scale_log2, nl0)) : 0.0f;
            const float p6 = v4 ? ex2_approx_ftz(fmaf(s6, scale_log2, nl1)) : 0.0f;
            const float p7 = v5 ? ex2_approx_ftz(fmaf(s7, scale_log2, nl1)) : 0.0f;
            const uint32_t ds0 = pack_bf16x2(p0 * dp0, p1 * dp1);
            const uint32_t ds1 = pack_bf16x2(p2 * dp2, p3 * dp3);
            const uint32_t ds2 = pack_bf16x2(p4 * dp4, p5 * dp5);
            const uint32_t ds3 = pack_bf16x2(p6 * dp6, p7 * dp7);
#pragma unroll
            for (int dc = 0; dc < 2; ++dc) {
                ldmatrix_x4_trans(b00, b01, b10, b11, kp ^ static_cast<uint32_t>(dc * 32));
                mma_m16n8k16_bf16(
                    dq[dc * 2][0], dq[dc * 2][1], dq[dc * 2][2], dq[dc * 2][3],
                    ds0, ds1, ds2, ds3, b00, b01);
                mma_m16n8k16_bf16(
                    dq[dc * 2 + 1][0], dq[dc * 2 + 1][1], dq[dc * 2 + 1][2], dq[dc * 2 + 1][3],
                    ds0, ds1, ds2, ds3, b10, b11);
            }
        }

        // Epilogue: Q RoPE (+ optional QK-RMSNorm + optional gqn2) backward -> grad_qkv[:, Q]
        {
            const int64_t C = static_cast<int64_t>(H) * 96;
            const __nv_bfloat16* qkv_b = QKV + static_cast<int64_t>(start) * C;
            __nv_bfloat16* gqkv_b = GRAD_QKV + static_cast<int64_t>(start) * C;
            const int q_col = h * HEAD_DIM;

            const float* s_fx = reinterpret_cast<const float*>(smem + FX_OFF);
            const float* s_fy = reinterpret_cast<const float*>(smem + FY_OFF);
            const float* s_qw = reinterpret_cast<const float*>(smem + QW_OFF);
            const float* s_irms = reinterpret_cast<const float*>(smem + IRMS_OFF);
            const int32_t* s_bp = reinterpret_cast<const int32_t*>(smem + BP_OFF);
            float* my_wacc = reinterpret_cast<float*>(smem + WACC_OFF) + warp * WACC_STRIDE;

            const int q0_pos = ti * 16 + g;
            const int q1_pos = q0_pos + 8;
            const bool vq0 = (q0_pos < seq_len);
            const bool vq1 = (q1_pos < seq_len);
            const int bp0 = vq0 ? s_bp[q0_pos] : 0;
            const int bp1 = vq1 ? s_bp[q1_pos] : 0;

            const uint4 raw0 = vq0
                ? ld_global_ca_v4_u32(qkv_b + static_cast<int64_t>(q0_pos) * C + q_col + t * 8)
                : make_uint4(0u, 0u, 0u, 0u);
            const uint4 raw1 = vq1
                ? ld_global_ca_v4_u32(qkv_b + static_cast<int64_t>(q1_pos) * C + q_col + t * 8)
                : make_uint4(0u, 0u, 0u, 0u);
            const float ir0 = (USE_QKN && vq0) ? s_irms[q0_pos] : 1.0f;
            const float ir1 = (USE_QKN && vq1) ? s_irms[q1_pos] : 1.0f;

            bool has_gn0 = false;
            bool has_gn1 = false;
            float gn0 = 0.0f;
            float gn1 = 0.0f;
            if constexpr (HAS_QNORM) {
                const int32_t* pos_nb_b = POS + static_cast<int64_t>(T) + start;
                if (vq0) {
                    const int nb0 = pos_nb_b[q0_pos];
                    if (static_cast<uint32_t>(nb0) < static_cast<uint32_t>(norm_batch)) {
                        has_gn0 = true;
                        if (t == 0) {
                            gn0 = GQN2[(static_cast<int64_t>(nb0) * H + h) * num_pos + bp0];
                        }
                    }
                }
                if (vq1) {
                    const int nb1 = pos_nb_b[q1_pos];
                    if (static_cast<uint32_t>(nb1) < static_cast<uint32_t>(norm_batch)) {
                        has_gn1 = true;
                        if (t == 0) {
                            gn1 = GQN2[(static_cast<int64_t>(nb1) * H + h) * num_pos + bp1];
                        }
                    }
                }
                gn0 = __shfl_sync(0xffffffffu, gn0, g * 4);
                gn1 = __shfl_sync(0xffffffffu, gn1, g * 4);
            }

            float acc_dfx[4] = {}, acc_dfy[4] = {}, acc_dw0[4] = {}, acc_dw1[4] = {};
            apply_rope_qkn_bwd_acc_hd32<USE_QKN, HAS_QNORM>(
                raw0, ir0, gqkv_b + static_cast<int64_t>(vq0 ? q0_pos : 0) * C + q_col,
                bp0, vq0, has_gn0, gn0, t, s_fx, s_fy, s_qw, W, inv_W, scale,
                dq[0][0], dq[0][1], dq[1][0], dq[1][1], dq[2][0], dq[2][1], dq[3][0], dq[3][1],
                acc_dfx, acc_dfy, acc_dw0, acc_dw1);
            apply_rope_qkn_bwd_acc_hd32<USE_QKN, HAS_QNORM>(
                raw1, ir1, gqkv_b + static_cast<int64_t>(vq1 ? q1_pos : 0) * C + q_col,
                bp1, vq1, has_gn1, gn1, t, s_fx, s_fy, s_qw, W, inv_W, scale,
                dq[0][2], dq[0][3], dq[1][2], dq[1][3], dq[2][2], dq[2][3], dq[3][2], dq[3][3],
                acc_dfx, acc_dfy, acc_dw0, acc_dw1);
            flush_wacc_hd32<USE_QKN>(acc_dfx, acc_dfy, acc_dw0, acc_dw1, g, t, my_wacc);
        }
    }

    // CTA-level reduction across 8 warps -> 1 FP32 atomicAdd per CTA
    __syncthreads();
    const float* s_wacc = reinterpret_cast<const float*>(smem + WACC_OFF);
    if (tid < P_DIM) {
        float sx = 0.0f;
        float sy = 0.0f;
#pragma unroll
        for (int w = 0; w < NW_FULL; ++w) {
            sx += s_wacc[w * WACC_STRIDE + tid];
            sy += s_wacc[w * WACC_STRIDE + P_DIM + tid];
        }
        atomicAdd(&GRAD_FREQS[(static_cast<int64_t>(h) * P_DIM + tid) * 2], sx);
        atomicAdd(&GRAD_FREQS[(static_cast<int64_t>(h) * P_DIM + tid) * 2 + 1], sy);
    }
    if constexpr (USE_QKN) {
        if (tid < HEAD_DIM) {
            float sw = 0.0f;
#pragma unroll
            for (int w = 0; w < NW_FULL; ++w) {
                sw += s_wacc[w * WACC_STRIDE + 2 * P_DIM + tid];
            }
            atomicAdd(&GRAD_QW[tid], sw);
        }
    } else {
        (void)GRAD_QW;
    }
}

// ---- Full-Board Backward Pass 2: Transposed dKV + K RoPE/QKN Backward ----
// Dynamic SMEM: 2*24576 (Q, dO) + 3072 (meta) + 8192 (k_raw) + 2048 (wacc)
//             + 512 (k_irms) + 1536 (bp) + 384 (params) = 64,896 B (63.4 KB).
// 2 CTAs/SM = 126.8 KB <= 228 KB SMEM on Blackwell B200, 16 warps/SM, <= 128 regs/thread.

constexpr size_t FULL_BWD_DKV_SMEM_BYTES =
    2u * SP_MAX * ROW_BYTES + SP_MAX * 8u + NW_FULL * 64u * 16u +
    NW_FULL * WACC_STRIDE * 4u + NW_FULL * 16u * 4u + SP_MAX * 4u + 384u;

template <bool USE_QKN, bool HAS_KNORM>
__global__ __launch_bounds__(NT_FULL, 2) void _fused_rope_attn_bwd_dkv_fullboard_kernel(
    const __nv_bfloat16* __restrict__ QKV,
    const float* __restrict__ FREQS,
    const float* __restrict__ QW,
    const float* __restrict__ KW,
    const int32_t* __restrict__ POS,
    const int32_t* __restrict__ cu_seqlens,
    const __nv_bfloat16* __restrict__ DO_thd,
    const float* __restrict__ LSE,
    const float* __restrict__ DELTA,
    const float* __restrict__ GKN2,
    __nv_bfloat16* __restrict__ GRAD_QKV,
    float* __restrict__ GRAD_FREQS,
    float* __restrict__ GRAD_KW,
    int T,
    int H,
    int W,
    uint32_t inv_W,
    int norm_batch,
    float eps,
    float scale_log2,
    float scale) {
    extern __shared__ __align__(128) unsigned char smem[];
    constexpr uint32_t MAT_BYTES = SP_MAX * ROW_BYTES;  // 24,576 B
    constexpr uint32_t Q_OFF = 0u;
    constexpr uint32_t DO_OFF = MAT_BYTES;
    constexpr uint32_t META_OFF = 2u * MAT_BYTES;                     // 49,152 B (128B aligned)
    constexpr uint32_t RAW_OFF = META_OFF + SP_MAX * 8u;              // 52,224 B (128B aligned)
    constexpr uint32_t WACC_OFF = RAW_OFF + NW_FULL * 64u * 16u;      // 60,416 B
    constexpr uint32_t IRMS_OFF = WACC_OFF + NW_FULL * WACC_STRIDE * 4u;  // 62,464 B
    constexpr uint32_t BP_OFF = IRMS_OFF + NW_FULL * 16u * 4u;        // 62,976 B
    constexpr uint32_t FX_OFF = BP_OFF + SP_MAX * 4u;                 // 64,512 B
    constexpr uint32_t FY_OFF = FX_OFF + P_DIM * 4u;
    constexpr uint32_t QW_OFF = FY_OFF + P_DIM * 4u;
    constexpr uint32_t KW_OFF = QW_OFF + HEAD_DIM * 4u;

    const int bh = static_cast<int>(blockIdx.x);
    const int b = bh / H;
    const int h = bh - b * H;

    const int start = cu_seqlens[b];
    const int seq_len = cu_seqlens[b + 1] - start;
    if (seq_len <= 0) return;

    const int tid = static_cast<int>(threadIdx.x);
    const uint32_t smem_base = smem_u32(smem);
    const uint32_t q_base = smem_base + Q_OFF;
    const uint32_t do_base = smem_base + DO_OFF;
    const int N_load = (seq_len + 15) & ~15;

    {
        float2* s_meta = reinterpret_cast<float2*>(smem + META_OFF);
        float* s_fx = reinterpret_cast<float*>(smem + FX_OFF);
        float* s_fy = reinterpret_cast<float*>(smem + FY_OFF);
        float* s_qw = reinterpret_cast<float*>(smem + QW_OFF);
        float* s_kw = reinterpret_cast<float*>(smem + KW_OFF);
        int32_t* s_bp = reinterpret_cast<int32_t*>(smem + BP_OFF);
        float* s_wacc = reinterpret_cast<float*>(smem + WACC_OFF);

        if (tid < P_DIM) {
            const int64_t f_off = static_cast<int64_t>(h) * HEAD_DIM + tid * 2;
            s_fx[tid] = FREQS[f_off];
            s_fy[tid] = FREQS[f_off + 1];
        }
        if constexpr (USE_QKN) {
            if (tid < HEAD_DIM) {
                s_qw[tid] = QW[tid];
                s_kw[tid] = KW[tid];
            }
        }
        for (int i = tid; i < NW_FULL * WACC_STRIDE; i += NT_FULL) {
            s_wacc[i] = 0.0f;
        }

        const int64_t C = static_cast<int64_t>(H) * 96;
        const __nv_bfloat16* qkv_b = QKV + static_cast<int64_t>(start) * C;
        const int q_col = h * HEAD_DIM;
        const int c_ld = tid & (C_CHUNKS - 1);
        const int r_ld0 = tid >> 2;

        for (int r = r_ld0; r < N_load; r += (NT_FULL / C_CHUNKS)) {
            const int safe_r = (r < seq_len) ? r : 0;
            const int bytes = (r < seq_len) ? 16 : 0;
            const uint32_t off = smem_off_d32(r, c_ld);
            cp_async_cg_16_zfill(
                q_base + off,
                qkv_b + static_cast<int64_t>(safe_r) * C + q_col + c_ld * 8,
                bytes);
            cp_async_cg_16_zfill(
                do_base + off,
                DO_thd + (static_cast<int64_t>(start + safe_r) * H + h) * HEAD_DIM + c_ld * 8,
                bytes);
        }
        cp_async_commit_group();

        const int64_t lse_base = static_cast<int64_t>(h) * T + start;
        const int32_t* pos_bp_b = POS + start;
        for (int r = tid; r < N_load; r += NT_FULL) {
            if (r < seq_len) {
                s_meta[r] = make_float2(-LSE[lse_base + r], -DELTA[lse_base + r]);
                s_bp[r] = pos_bp_b[r];
            } else {
                s_meta[r] = make_float2(NEG_INF, 0.0f);
                s_bp[r] = 0;
            }
        }
        cp_async_wait_group<0>();
        __syncthreads();

        for (int r = r_ld0; r < N_load; r += (NT_FULL / C_CHUNKS)) {
            transform_single_smem_inplace<USE_QKN, false>(
                q_base, r, r, seq_len,
                pos_bp_b, nullptr, s_bp,
                s_fx, s_fy, s_qw, nullptr, false,
                h, H, W, inv_W, 0, eps, c_ld);
        }
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const uint32_t tr_off = smem_off_d32(lane & 15, lane >> 4);
    const int num_tiles = N_load >> 4;
    const int64_t num_pos = static_cast<int64_t>(W) * W;

    for (int ti = warp; ti < num_tiles; ti += NW_FULL) {
        uint32_t ka[2][4], va[2][4];
        {
            const int64_t C = static_cast<int64_t>(H) * 96;
            const __nv_bfloat16* qkv_b = QKV + static_cast<int64_t>(start) * C;
            const int k_col = (H + h) * HEAD_DIM;
            const int v_col = (2 * H + h) * HEAD_DIM;
            const int32_t* s_bp = reinterpret_cast<const int32_t*>(smem + BP_OFF);
            const float* s_fx = reinterpret_cast<const float*>(smem + FX_OFF);
            const float* s_fy = reinterpret_cast<const float*>(smem + FY_OFF);
            const float* s_kw = reinterpret_cast<const float*>(smem + KW_OFF);

            const int k0_pos = ti * 16 + g;
            const int k1_pos = k0_pos + 8;
            const bool vk0 = (k0_pos < seq_len);
            const bool vk1 = (k1_pos < seq_len);
            const int bp0 = vk0 ? s_bp[k0_pos] : 0;
            const int bp1 = vk1 ? s_bp[k1_pos] : 0;

            const uint4 rk0 = vk0
                ? ld_global_ca_v4_u32(qkv_b + static_cast<int64_t>(k0_pos) * C + k_col + t * 8)
                : make_uint4(0u, 0u, 0u, 0u);
            const uint4 rk1 = vk1
                ? ld_global_ca_v4_u32(qkv_b + static_cast<int64_t>(k1_pos) * C + k_col + t * 8)
                : make_uint4(0u, 0u, 0u, 0u);
            uint4 rv0 = vk0
                ? ld_global_ca_v4_u32(qkv_b + static_cast<int64_t>(k0_pos) * C + v_col + t * 8)
                : make_uint4(0u, 0u, 0u, 0u);
            uint4 rv1 = vk1
                ? ld_global_ca_v4_u32(qkv_b + static_cast<int64_t>(k1_pos) * C + v_col + t * 8)
                : make_uint4(0u, 0u, 0u, 0u);

            const float ir0 = rope_qkn_u4_to_mma_hd32<USE_QKN, false>(
                rk0, bp0, 0, vk0, t, s_fx, s_fy, s_kw, nullptr, h, H, W, inv_W, 0, eps,
                ka[0][0], ka[0][2], ka[1][0], ka[1][2]);
            const float ir1 = rope_qkn_u4_to_mma_hd32<USE_QKN, false>(
                rk1, bp1, 0, vk1, t, s_fx, s_fy, s_kw, nullptr, h, H, W, inv_W, 0, eps,
                ka[0][1], ka[0][3], ka[1][1], ka[1][3]);

            uint4* my_raw = reinterpret_cast<uint4*>(smem + RAW_OFF) + warp * 64;
            my_raw[lane] = rk0;
            my_raw[32 + lane] = rk1;
            if constexpr (USE_QKN) {
                float* my_irms = reinterpret_cast<float*>(smem + IRMS_OFF) + warp * 16;
                if (t == 0) {
                    my_irms[g] = ir0;
                    my_irms[8 + g] = ir1;
                }
            }

            transpose4x4_u32(rv0.x, rv0.y, rv0.z, rv0.w, t);
            transpose4x4_u32(rv1.x, rv1.y, rv1.z, rv1.w, t);
            va[0][0] = rv0.x;
            va[0][1] = rv1.x;
            va[0][2] = rv0.y;
            va[0][3] = rv1.y;
            va[1][0] = rv0.z;
            va[1][1] = rv1.z;
            va[1][2] = rv0.w;
            va[1][3] = rv1.w;
        }

        float dk[4][4] = {};
        float dv[4][4] = {};
        const float2* s_meta = reinterpret_cast<const float2*>(smem + META_OFF);

        // Software-pipelined Q/dO loop (zero tail branches: padded Q rows have -1e30 LSE & 0 Q/dO)
        {
            uint32_t b00, b01, b10, b11, bn00, bn01, bn10, bn11;
            uint32_t ds0, ds1, ds2, ds3;

            // Prologue: i0 = 0
            {
                const uint32_t qp = q_base + tr_off;
                const uint32_t dop = do_base + tr_off;
                ldmatrix_x4(b00, b10, b01, b11, qp);
                ldmatrix_x4(bn00, bn10, bn01, bn11, qp ^ 32u);
                float s0, s1, s2, s3, s4, s5, s6, s7;
                mma_m16n8k16_bf16_zero(s0, s1, s2, s3, ka[0][0], ka[0][1], ka[0][2], ka[0][3], b00, b01);
                mma_m16n8k16_bf16_zero(s4, s5, s6, s7, ka[0][0], ka[0][1], ka[0][2], ka[0][3], b10, b11);
                const float4 m01 = *reinterpret_cast<const float4*>(s_meta + 2 * t);
                const float4 m45 = *reinterpret_cast<const float4*>(s_meta + 8 + 2 * t);
                ldmatrix_x4(b00, b10, b01, b11, dop);
                mma_m16n8k16_bf16(s0, s1, s2, s3, ka[1][0], ka[1][1], ka[1][2], ka[1][3], bn00, bn01);
                mma_m16n8k16_bf16(s4, s5, s6, s7, ka[1][0], ka[1][1], ka[1][2], ka[1][3], bn10, bn11);
                ldmatrix_x4(bn00, bn10, bn01, bn11, dop ^ 32u);

                float dp0 = m01.y, dp1 = m01.w, dp2 = m01.y, dp3 = m01.w;
                float dp4 = m45.y, dp5 = m45.w, dp6 = m45.y, dp7 = m45.w;
                const float p0 = ex2_approx_ftz(fmaf(s0, scale_log2, m01.x));
                const float p1 = ex2_approx_ftz(fmaf(s1, scale_log2, m01.z));
                mma_m16n8k16_bf16(dp0, dp1, dp2, dp3, va[0][0], va[0][1], va[0][2], va[0][3], b00, b01);
                const float p2 = ex2_approx_ftz(fmaf(s2, scale_log2, m01.x));
                const float p3 = ex2_approx_ftz(fmaf(s3, scale_log2, m01.z));
                mma_m16n8k16_bf16(dp4, dp5, dp6, dp7, va[0][0], va[0][1], va[0][2], va[0][3], b10, b11);
                ldmatrix_x4_trans(b00, b01, b10, b11, dop);
                const float p4 = ex2_approx_ftz(fmaf(s4, scale_log2, m45.x));
                const float p5 = ex2_approx_ftz(fmaf(s5, scale_log2, m45.z));
                mma_m16n8k16_bf16(dp0, dp1, dp2, dp3, va[1][0], va[1][1], va[1][2], va[1][3], bn00, bn01);
                const float p6 = ex2_approx_ftz(fmaf(s6, scale_log2, m45.x));
                const float p7 = ex2_approx_ftz(fmaf(s7, scale_log2, m45.z));
                mma_m16n8k16_bf16(dp4, dp5, dp6, dp7, va[1][0], va[1][1], va[1][2], va[1][3], bn10, bn11);

                const uint32_t pp0 = pack_bf16x2(p0, p1);
                const uint32_t pp1 = pack_bf16x2(p2, p3);
                const uint32_t pp2 = pack_bf16x2(p4, p5);
                const uint32_t pp3 = pack_bf16x2(p6, p7);
                ldmatrix_x4_trans(bn00, bn01, bn10, bn11, dop ^ 32u);
                mma_m16n8k16_bf16(dv[0][0], dv[0][1], dv[0][2], dv[0][3], pp0, pp1, pp2, pp3, b00, b01);
                mma_m16n8k16_bf16(dv[1][0], dv[1][1], dv[1][2], dv[1][3], pp0, pp1, pp2, pp3, b10, b11);
                if (N_load > 16) {
                    ldmatrix_x4(b00, b10, b01, b11, qp + TILE16_BYTES);
                }
                ds0 = pack_bf16x2(p0 * dp0, p1 * dp1);
                ds1 = pack_bf16x2(p2 * dp2, p3 * dp3);
                ds2 = pack_bf16x2(p4 * dp4, p5 * dp5);
                ds3 = pack_bf16x2(p6 * dp6, p7 * dp7);
                mma_m16n8k16_bf16(dv[2][0], dv[2][1], dv[2][2], dv[2][3], pp0, pp1, pp2, pp3, bn00, bn01);
                mma_m16n8k16_bf16(dv[3][0], dv[3][1], dv[3][2], dv[3][3], pp0, pp1, pp2, pp3, bn10, bn11);
            }

            uint32_t step = TILE16_BYTES;
            for (int i0 = 16; i0 < N_load; i0 += 16) {
                const uint32_t qp = q_base + tr_off + step;
                const uint32_t dop = do_base + tr_off + step;
                const uint32_t qtp_prev = qp - TILE16_BYTES;

                ldmatrix_x4(bn00, bn10, bn01, bn11, qp ^ 32u);
                float s0, s1, s2, s3, s4, s5, s6, s7;
                mma_m16n8k16_bf16_zero(s0, s1, s2, s3, ka[0][0], ka[0][1], ka[0][2], ka[0][3], b00, b01);
                mma_m16n8k16_bf16_zero(s4, s5, s6, s7, ka[0][0], ka[0][1], ka[0][2], ka[0][3], b10, b11);
                ldmatrix_x4_trans(b00, b01, b10, b11, qtp_prev);
                mma_m16n8k16_bf16(s0, s1, s2, s3, ka[1][0], ka[1][1], ka[1][2], ka[1][3], bn00, bn01);
                mma_m16n8k16_bf16(s4, s5, s6, s7, ka[1][0], ka[1][1], ka[1][2], ka[1][3], bn10, bn11);

                ldmatrix_x4_trans(bn00, bn01, bn10, bn11, qtp_prev ^ 32u);
                const float4 m01 = *reinterpret_cast<const float4*>(s_meta + i0 + 2 * t);
                const float4 m45 = *reinterpret_cast<const float4*>(s_meta + i0 + 8 + 2 * t);
                mma_m16n8k16_bf16(dk[0][0], dk[0][1], dk[0][2], dk[0][3], ds0, ds1, ds2, ds3, b00, b01);
                mma_m16n8k16_bf16(dk[1][0], dk[1][1], dk[1][2], dk[1][3], ds0, ds1, ds2, ds3, b10, b11);
                ldmatrix_x4(b00, b10, b01, b11, dop);
                mma_m16n8k16_bf16(dk[2][0], dk[2][1], dk[2][2], dk[2][3], ds0, ds1, ds2, ds3, bn00, bn01);
                mma_m16n8k16_bf16(dk[3][0], dk[3][1], dk[3][2], dk[3][3], ds0, ds1, ds2, ds3, bn10, bn11);

                ldmatrix_x4(bn00, bn10, bn01, bn11, dop ^ 32u);
                float dp0 = m01.y, dp1 = m01.w, dp2 = m01.y, dp3 = m01.w;
                float dp4 = m45.y, dp5 = m45.w, dp6 = m45.y, dp7 = m45.w;
                const float p0 = ex2_approx_ftz(fmaf(s0, scale_log2, m01.x));
                const float p1 = ex2_approx_ftz(fmaf(s1, scale_log2, m01.z));
                mma_m16n8k16_bf16(dp0, dp1, dp2, dp3, va[0][0], va[0][1], va[0][2], va[0][3], b00, b01);
                const float p2 = ex2_approx_ftz(fmaf(s2, scale_log2, m01.x));
                const float p3 = ex2_approx_ftz(fmaf(s3, scale_log2, m01.z));
                mma_m16n8k16_bf16(dp4, dp5, dp6, dp7, va[0][0], va[0][1], va[0][2], va[0][3], b10, b11);
                ldmatrix_x4_trans(b00, b01, b10, b11, dop);
                const float p4 = ex2_approx_ftz(fmaf(s4, scale_log2, m45.x));
                const float p5 = ex2_approx_ftz(fmaf(s5, scale_log2, m45.z));
                mma_m16n8k16_bf16(dp0, dp1, dp2, dp3, va[1][0], va[1][1], va[1][2], va[1][3], bn00, bn01);
                const float p6 = ex2_approx_ftz(fmaf(s6, scale_log2, m45.x));
                const float p7 = ex2_approx_ftz(fmaf(s7, scale_log2, m45.z));
                mma_m16n8k16_bf16(dp4, dp5, dp6, dp7, va[1][0], va[1][1], va[1][2], va[1][3], bn10, bn11);

                const uint32_t pp0 = pack_bf16x2(p0, p1);
                const uint32_t pp1 = pack_bf16x2(p2, p3);
                const uint32_t pp2 = pack_bf16x2(p4, p5);
                const uint32_t pp3 = pack_bf16x2(p6, p7);
                ldmatrix_x4_trans(bn00, bn01, bn10, bn11, dop ^ 32u);
                mma_m16n8k16_bf16(dv[0][0], dv[0][1], dv[0][2], dv[0][3], pp0, pp1, pp2, pp3, b00, b01);
                mma_m16n8k16_bf16(dv[1][0], dv[1][1], dv[1][2], dv[1][3], pp0, pp1, pp2, pp3, b10, b11);
                if (i0 + 16 < N_load) {
                    ldmatrix_x4(b00, b10, b01, b11, qp + TILE16_BYTES);
                }
                ds0 = pack_bf16x2(p0 * dp0, p1 * dp1);
                ds1 = pack_bf16x2(p2 * dp2, p3 * dp3);
                ds2 = pack_bf16x2(p4 * dp4, p5 * dp5);
                ds3 = pack_bf16x2(p6 * dp6, p7 * dp7);
                mma_m16n8k16_bf16(dv[2][0], dv[2][1], dv[2][2], dv[2][3], pp0, pp1, pp2, pp3, bn00, bn01);
                mma_m16n8k16_bf16(dv[3][0], dv[3][1], dv[3][2], dv[3][3], pp0, pp1, pp2, pp3, bn10, bn11);
                step += TILE16_BYTES;
            }

            // Epilogue: finish dK for last Q tile
            const uint32_t qtp_last = q_base + tr_off + step - TILE16_BYTES;
            ldmatrix_x4_trans(b00, b01, b10, b11, qtp_last);
            ldmatrix_x4_trans(bn00, bn01, bn10, bn11, qtp_last ^ 32u);
            mma_m16n8k16_bf16(dk[0][0], dk[0][1], dk[0][2], dk[0][3], ds0, ds1, ds2, ds3, b00, b01);
            mma_m16n8k16_bf16(dk[1][0], dk[1][1], dk[1][2], dk[1][3], ds0, ds1, ds2, ds3, b10, b11);
            mma_m16n8k16_bf16(dk[2][0], dk[2][1], dk[2][2], dk[2][3], ds0, ds1, ds2, ds3, bn00, bn01);
            mma_m16n8k16_bf16(dk[3][0], dk[3][1], dk[3][2], dk[3][3], ds0, ds1, ds2, ds3, bn10, bn11);
        }

        // Epilogue: write dV directly to grad_qkv[:, V], run K RoPE/QKN bwd -> grad_qkv[:, K]
        {
            const int64_t C = static_cast<int64_t>(H) * 96;
            __nv_bfloat16* gqkv_b = GRAD_QKV + static_cast<int64_t>(start) * C;
            const int k_col = (H + h) * HEAD_DIM;
            const int v_col = (2 * H + h) * HEAD_DIM;

            const int32_t* s_bp = reinterpret_cast<const int32_t*>(smem + BP_OFF);
            const float* s_fx = reinterpret_cast<const float*>(smem + FX_OFF);
            const float* s_fy = reinterpret_cast<const float*>(smem + FY_OFF);
            const float* s_kw = reinterpret_cast<const float*>(smem + KW_OFF);
            float* my_wacc = reinterpret_cast<float*>(smem + WACC_OFF) + warp * WACC_STRIDE;

            const int k0_pos = ti * 16 + g;
            const int k1_pos = k0_pos + 8;
            const bool vk0 = (k0_pos < seq_len);
            const bool vk1 = (k1_pos < seq_len);
            const int bp0 = vk0 ? s_bp[k0_pos] : 0;
            const int bp1 = vk1 ? s_bp[k1_pos] : 0;

            uint32_t u0 = pack_bf16x2(dv[0][0], dv[0][1]);
            uint32_t u1 = pack_bf16x2(dv[1][0], dv[1][1]);
            uint32_t u2 = pack_bf16x2(dv[2][0], dv[2][1]);
            uint32_t u3 = pack_bf16x2(dv[3][0], dv[3][1]);
            transpose4x4_u32(u0, u1, u2, u3, t);
            if (vk0) {
                st_global_wb_v4_u32(
                    gqkv_b + static_cast<int64_t>(k0_pos) * C + v_col + t * 8,
                    make_uint4(u0, u1, u2, u3));
            }
            u0 = pack_bf16x2(dv[0][2], dv[0][3]);
            u1 = pack_bf16x2(dv[1][2], dv[1][3]);
            u2 = pack_bf16x2(dv[2][2], dv[2][3]);
            u3 = pack_bf16x2(dv[3][2], dv[3][3]);
            transpose4x4_u32(u0, u1, u2, u3, t);
            if (vk1) {
                st_global_wb_v4_u32(
                    gqkv_b + static_cast<int64_t>(k1_pos) * C + v_col + t * 8,
                    make_uint4(u0, u1, u2, u3));
            }

            const uint4* my_raw = reinterpret_cast<const uint4*>(smem + RAW_OFF) + warp * 64;
            const uint4 raw0 = my_raw[lane];
            const uint4 raw1 = my_raw[32 + lane];
            float ir0 = 1.0f;
            float ir1 = 1.0f;
            if constexpr (USE_QKN) {
                const float* my_irms = reinterpret_cast<const float*>(smem + IRMS_OFF) + warp * 16;
                ir0 = my_irms[g];
                ir1 = my_irms[8 + g];
            }

            bool has_gn0 = false;
            bool has_gn1 = false;
            float gn0 = 0.0f;
            float gn1 = 0.0f;
            if constexpr (HAS_KNORM) {
                const int32_t* pos_nb_b = POS + static_cast<int64_t>(T) + start;
                if (vk0) {
                    const int nb0 = pos_nb_b[k0_pos];
                    if (static_cast<uint32_t>(nb0) < static_cast<uint32_t>(norm_batch)) {
                        has_gn0 = true;
                        if (t == 0) {
                            gn0 = GKN2[(static_cast<int64_t>(nb0) * H + h) * num_pos + bp0];
                        }
                    }
                }
                if (vk1) {
                    const int nb1 = pos_nb_b[k1_pos];
                    if (static_cast<uint32_t>(nb1) < static_cast<uint32_t>(norm_batch)) {
                        has_gn1 = true;
                        if (t == 0) {
                            gn1 = GKN2[(static_cast<int64_t>(nb1) * H + h) * num_pos + bp1];
                        }
                    }
                }
                gn0 = __shfl_sync(0xffffffffu, gn0, g * 4);
                gn1 = __shfl_sync(0xffffffffu, gn1, g * 4);
            }

            float acc_dfx[4] = {}, acc_dfy[4] = {}, acc_dw0[4] = {}, acc_dw1[4] = {};
            apply_rope_qkn_bwd_acc_hd32<USE_QKN, HAS_KNORM>(
                raw0, ir0, gqkv_b + static_cast<int64_t>(vk0 ? k0_pos : 0) * C + k_col,
                bp0, vk0, has_gn0, gn0, t, s_fx, s_fy, s_kw, W, inv_W, scale,
                dk[0][0], dk[0][1], dk[1][0], dk[1][1], dk[2][0], dk[2][1], dk[3][0], dk[3][1],
                acc_dfx, acc_dfy, acc_dw0, acc_dw1);
            apply_rope_qkn_bwd_acc_hd32<USE_QKN, HAS_KNORM>(
                raw1, ir1, gqkv_b + static_cast<int64_t>(vk1 ? k1_pos : 0) * C + k_col,
                bp1, vk1, has_gn1, gn1, t, s_fx, s_fy, s_kw, W, inv_W, scale,
                dk[0][2], dk[0][3], dk[1][2], dk[1][3], dk[2][2], dk[2][3], dk[3][2], dk[3][3],
                acc_dfx, acc_dfy, acc_dw0, acc_dw1);
            flush_wacc_hd32<USE_QKN>(acc_dfx, acc_dfy, acc_dw0, acc_dw1, g, t, my_wacc);
        }
    }

    // CTA-level reduction across 8 warps -> 1 FP32 atomicAdd per CTA
    __syncthreads();
    const float* s_wacc = reinterpret_cast<const float*>(smem + WACC_OFF);
    if (tid < P_DIM) {
        float sx = 0.0f;
        float sy = 0.0f;
#pragma unroll
        for (int w = 0; w < NW_FULL; ++w) {
            sx += s_wacc[w * WACC_STRIDE + tid];
            sy += s_wacc[w * WACC_STRIDE + P_DIM + tid];
        }
        atomicAdd(&GRAD_FREQS[(static_cast<int64_t>(h) * P_DIM + tid) * 2], sx);
        atomicAdd(&GRAD_FREQS[(static_cast<int64_t>(h) * P_DIM + tid) * 2 + 1], sy);
    }
    if constexpr (USE_QKN) {
        if (tid < HEAD_DIM) {
            float sw = 0.0f;
#pragma unroll
            for (int w = 0; w < NW_FULL; ++w) {
                sw += s_wacc[w * WACC_STRIDE + 2 * P_DIM + tid];
            }
            atomicAdd(&GRAD_KW[tid], sw);
        }
    } else {
        (void)GRAD_KW;
    }
}

// ============================================================================
// PART 2: TILED STREAMING FALLBACK KERNELS (arbitrary max_seqlen > 384)
// ============================================================================

struct __align__(128) TiledKvStage {
    uint16_t k[BLOCK_N_TILED * HEAD_DIM];  // 4096 B
    uint16_t v[BLOCK_N_TILED * HEAD_DIM];  // 4096 B
};
static_assert(sizeof(TiledKvStage) == 8192, "TiledKvStage must be 8192 B");

struct __align__(128) TiledDkvStage {
    uint16_t q[BLOCK_M_TILED * HEAD_DIM];    // 4096 B
    uint16_t do_[BLOCK_M_TILED * HEAD_DIM];  // 4096 B
    float lse[BLOCK_M_TILED];                // 256 B
    float delta[BLOCK_M_TILED];              // 256 B
};
static_assert(sizeof(TiledDkvStage) == 8704, "TiledDkvStage must be 8704 B");

__device__ __forceinline__ void tiled_cp_async_kv(
    uint32_t smem_base,
    int st,
    int row0,
    int seq_len,
    const __nv_bfloat16* __restrict__ qkv_b,
    int64_t C,
    int k_col,
    int v_col,
    int r0_cp,
    int r1_cp,
    int c_elem,
    uint32_t cp_off0,
    uint32_t cp_off1) {
    const uint32_t sK = smem_base + static_cast<uint32_t>(st) * sizeof(TiledKvStage);
    const uint32_t sV = sK + 4096u;
    const int g_r0 = row0 + r0_cp;
    const int g_r1 = row0 + r1_cp;
    const int sz0 = (g_r0 < seq_len) ? 16 : 0;
    const int sz1 = (g_r1 < seq_len) ? 16 : 0;
    const int64_t off0 = static_cast<int64_t>((g_r0 < seq_len) ? g_r0 : 0) * C + c_elem;
    const int64_t off1 = static_cast<int64_t>((g_r1 < seq_len) ? g_r1 : 0) * C + c_elem;
    cp_async_cg_16_zfill(sK + cp_off0, qkv_b + off0 + k_col, sz0);
    cp_async_cg_16_zfill(sK + cp_off1, qkv_b + off1 + k_col, sz1);
    cp_async_cg_16_zfill(sV + cp_off0, qkv_b + off0 + v_col, sz0);
    cp_async_cg_16_zfill(sV + cp_off1, qkv_b + off1 + v_col, sz1);
}

__device__ __forceinline__ void tiled_cp_async_qdo(
    uint32_t smem_base,
    int st,
    int row0,
    int seq_len,
    const __nv_bfloat16* __restrict__ qkv_b,
    const __nv_bfloat16* __restrict__ do_b,
    const float* __restrict__ vec_gmem_base,
    int64_t C,
    int q_col,
    int H,
    int h,
    int r0_cp,
    int r1_cp,
    int c_elem,
    uint32_t cp_off0,
    uint32_t cp_off1,
    int vec_idx,
    uint32_t vec_smem_off) {
    const uint32_t st_base = smem_base + static_cast<uint32_t>(st) * sizeof(TiledDkvStage);
    const uint32_t sQ = st_base;
    const uint32_t sdO = st_base + 4096u;
    const int g_r0 = row0 + r0_cp;
    const int g_r1 = row0 + r1_cp;
    const int sz0 = (g_r0 < seq_len) ? 16 : 0;
    const int sz1 = (g_r1 < seq_len) ? 16 : 0;
    const int sr0 = (g_r0 < seq_len) ? g_r0 : 0;
    const int sr1 = (g_r1 < seq_len) ? g_r1 : 0;
    cp_async_cg_16_zfill(sQ + cp_off0, qkv_b + static_cast<int64_t>(sr0) * C + q_col + c_elem, sz0);
    cp_async_cg_16_zfill(sQ + cp_off1, qkv_b + static_cast<int64_t>(sr1) * C + q_col + c_elem, sz1);
    cp_async_cg_16_zfill(
        sdO + cp_off0, do_b + (static_cast<int64_t>(sr0) * H + h) * HEAD_DIM + c_elem, sz0);
    cp_async_cg_16_zfill(
        sdO + cp_off1, do_b + (static_cast<int64_t>(sr1) * H + h) * HEAD_DIM + c_elem, sz1);
    const int g_v = row0 + vec_idx;
    const int sz_v = (g_v < seq_len) ? 4 : 0;
    const int sv = (g_v < seq_len) ? g_v : 0;
    cp_async_ca_4_zfill(st_base + vec_smem_off, vec_gmem_base + sv, sz_v);
}

// ---- Tiled Forward Fallback ----
template <bool USE_QKN, bool HAS_NORMS>
__global__ __launch_bounds__(NT_TILED, 4) void _fused_rope_attn_fwd_tiled_kernel(
    const __nv_bfloat16* __restrict__ QKV,
    const float* __restrict__ FREQS,
    const float* __restrict__ QW,
    const float* __restrict__ KW,
    const int32_t* __restrict__ POS,
    const int32_t* __restrict__ cu_seqlens,
    __nv_bfloat16* __restrict__ O_thd,
    float* __restrict__ LSE,
    float* __restrict__ QN2,
    float* __restrict__ KN2,
    int T,
    int H,
    int W,
    uint32_t inv_W,
    int norm_batch,
    int num_qblocks,
    float eps,
    float scale_log2) {
    const int bx = static_cast<int>(blockIdx.x);
    const int b = bx / num_qblocks;
    const int qb = bx - b * num_qblocks;
    const int h = static_cast<int>(blockIdx.y);

    const int start = cu_seqlens[b];
    const int seq_len = cu_seqlens[b + 1] - start;
    const int m_block = qb * BLOCK_M_TILED;
    if (m_block >= seq_len || seq_len <= 0) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int m_warp = m_block + warp * 16;

    __shared__ __align__(128) TiledKvStage smem[NUM_STAGES_TILED];
    __shared__ float s_fx[P_DIM];
    __shared__ float s_fy[P_DIM];
    __shared__ float s_qw[HEAD_DIM];
    __shared__ float s_kw[HEAD_DIM];

    if (tid < P_DIM) {
        const int64_t f_off = static_cast<int64_t>(h) * HEAD_DIM + tid * 2;
        s_fx[tid] = FREQS[f_off];
        s_fy[tid] = FREQS[f_off + 1];
    }
    if constexpr (USE_QKN) {
        if (tid < HEAD_DIM) {
            s_qw[tid] = QW[tid];
            s_kw[tid] = KW[tid];
        }
    }
    __syncthreads();

    const uint32_t smem_base = smem_u32(&smem[0]);
    const int64_t C = static_cast<int64_t>(H) * 96;
    const __nv_bfloat16* qkv_b = QKV + static_cast<int64_t>(start) * C;
    const int q_col = h * HEAD_DIM;
    const int k_col = (H + h) * HEAD_DIM;
    const int v_col = (2 * H + h) * HEAD_DIM;
    const int32_t* pos_bp_b = POS + start;
    const int32_t* pos_nb_b = HAS_NORMS ? (POS + static_cast<int64_t>(T) + start) : nullptr;

    const int r0_cp = tid >> 2;  // 0..31
    const int r1_cp = r0_cp + 32;
    const int c_cp = tid & 3;
    const int c_elem = c_cp << 3;
    const uint32_t cp_off0 = smem_off_d32(r0_cp, c_cp);
    const uint32_t cp_off1 = cp_off0 + 2048u;
    const uint32_t tr_off = smem_off_d32(lane & 15, lane >> 4);

    const int num_tiles = (seq_len + BLOCK_N_TILED - 1) / BLOCK_N_TILED;

    // Prefetch K/V tile 0 before transforming Q in registers
    tiled_cp_async_kv(smem_base, 0, 0, seq_len, qkv_b, C, k_col, v_col,
                      r0_cp, r1_cp, c_elem, cp_off0, cp_off1);
    cp_async_commit_group();

    // Load and transform Q[16, 32] into registers (+ write qn2 if HAS_NORMS)
    uint32_t qa[2][4];
    {
        const int r0 = m_warp + g;
        const int r1 = r0 + 8;
        const bool v0 = (r0 < seq_len);
        const bool v1 = (r1 < seq_len);
        const uint4 rq0 = v0
            ? ld_global_ca_v4_u32(qkv_b + static_cast<int64_t>(r0) * C + q_col + t * 8)
            : make_uint4(0u, 0u, 0u, 0u);
        const uint4 rq1 = v1
            ? ld_global_ca_v4_u32(qkv_b + static_cast<int64_t>(r1) * C + q_col + t * 8)
            : make_uint4(0u, 0u, 0u, 0u);
        const int bp0 = v0 ? pos_bp_b[r0] : 0;
        const int bp1 = v1 ? pos_bp_b[r1] : 0;
        const int nb0 = (HAS_NORMS && v0) ? pos_nb_b[r0] : norm_batch;
        const int nb1 = (HAS_NORMS && v1) ? pos_nb_b[r1] : norm_batch;
        rope_qkn_u4_to_mma_hd32<USE_QKN, HAS_NORMS>(
            rq0, bp0, nb0, v0, t, s_fx, s_fy, s_qw, QN2, h, H, W, inv_W, norm_batch, eps,
            qa[0][0], qa[0][2], qa[1][0], qa[1][2]);
        rope_qkn_u4_to_mma_hd32<USE_QKN, HAS_NORMS>(
            rq1, bp1, nb1, v1, t, s_fx, s_fy, s_qw, QN2, h, H, W, inv_W, norm_batch, eps,
            qa[0][1], qa[0][3], qa[1][1], qa[1][3]);
    }

    float o[4][4] = {};
    float m0 = -INFINITY;
    float m1 = -INFINITY;
    float l0 = 0.0f;
    float l1 = 0.0f;

    int stage = 0;
    for (int nb = 0; nb < num_tiles; ++nb) {
        cp_async_wait_group<0>();
        __syncthreads();

        const int row0 = nb * BLOCK_N_TILED;
        const int rem = seq_len - row0;
        const bool is_tail = (rem < BLOCK_N_TILED);
        const uint32_t sK = smem_base + static_cast<uint32_t>(stage) * sizeof(TiledKvStage);
        const uint32_t sV = sK + 4096u;

        // Transform K tile in-place in SMEM (write kn2 only from qb == 0 so zero races)
        const bool write_kn = HAS_NORMS && (qb == 0);
        transform_single_smem_inplace<USE_QKN, HAS_NORMS>(
            sK, r0_cp, row0 + r0_cp, seq_len, pos_bp_b, pos_nb_b, nullptr,
            s_fx, s_fy, s_kw, KN2, write_kn, h, H, W, inv_W, norm_batch, eps, c_cp);
        transform_single_smem_inplace<USE_QKN, HAS_NORMS>(
            sK, r1_cp, row0 + r1_cp, seq_len, pos_bp_b, pos_nb_b, nullptr,
            s_fx, s_fy, s_kw, KN2, write_kn, h, H, W, inv_W, norm_batch, eps, c_cp);
        __syncthreads();

        // Prefetch next K/V tile into alternate buffer while computing current tile
        if (nb + 1 < num_tiles) {
            const int next_st = stage ^ 1;
            tiled_cp_async_kv(smem_base, next_st, (nb + 1) * BLOCK_N_TILED, seq_len,
                              qkv_b, C, k_col, v_col, r0_cp, r1_cp, c_elem, cp_off0, cp_off1);
            cp_async_commit_group();
        }

        float s[8][4];
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const uint32_t row_bytes = static_cast<uint32_t>(ni) * TILE16_BYTES;
            uint32_t k00, k10, k01, k11;
            ldmatrix_x4(k00, k10, k01, k11, sK + row_bytes + tr_off);
            mma_m16n8k16_bf16_zero(
                s[2 * ni][0], s[2 * ni][1], s[2 * ni][2], s[2 * ni][3],
                qa[0][0], qa[0][1], qa[0][2], qa[0][3], k00, k01);
            mma_m16n8k16_bf16_zero(
                s[2 * ni + 1][0], s[2 * ni + 1][1], s[2 * ni + 1][2], s[2 * ni + 1][3],
                qa[0][0], qa[0][1], qa[0][2], qa[0][3], k10, k11);
            ldmatrix_x4(k00, k10, k01, k11, sK + row_bytes + (tr_off ^ 32u));
            mma_m16n8k16_bf16(
                s[2 * ni][0], s[2 * ni][1], s[2 * ni][2], s[2 * ni][3],
                qa[1][0], qa[1][1], qa[1][2], qa[1][3], k00, k01);
            mma_m16n8k16_bf16(
                s[2 * ni + 1][0], s[2 * ni + 1][1], s[2 * ni + 1][2], s[2 * ni + 1][3],
                qa[1][0], qa[1][1], qa[1][2], qa[1][3], k10, k11);
        }

        float m0_tile = -INFINITY;
        float m1_tile = -INFINITY;
        if (!is_tail) {
            m0_tile = fmaxf(s[0][0], s[0][1]);
            m1_tile = fmaxf(s[0][2], s[0][3]);
#pragma unroll
            for (int j = 1; j < 8; ++j) {
                m0_tile = fmaxf(m0_tile, fmaxf(s[j][0], s[j][1]));
                m1_tile = fmaxf(m1_tile, fmaxf(s[j][2], s[j][3]));
            }
            m0_tile *= scale_log2;
            m1_tile *= scale_log2;
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int c0 = j * 8 + t * 2;
                const bool v0 = (c0 < rem);
                const bool v1 = (c0 + 1 < rem);
                s[j][0] = v0 ? (s[j][0] * scale_log2) : -INFINITY;
                s[j][1] = v1 ? (s[j][1] * scale_log2) : -INFINITY;
                s[j][2] = v0 ? (s[j][2] * scale_log2) : -INFINITY;
                s[j][3] = v1 ? (s[j][3] * scale_log2) : -INFINITY;
                m0_tile = fmaxf(m0_tile, fmaxf(s[j][0], s[j][1]));
                m1_tile = fmaxf(m1_tile, fmaxf(s[j][2], s[j][3]));
            }
        }
        m0_tile = fmaxf(m0_tile, __shfl_xor_sync(0xffffffffu, m0_tile, 1));
        m0_tile = fmaxf(m0_tile, __shfl_xor_sync(0xffffffffu, m0_tile, 2));
        m1_tile = fmaxf(m1_tile, __shfl_xor_sync(0xffffffffu, m1_tile, 1));
        m1_tile = fmaxf(m1_tile, __shfl_xor_sync(0xffffffffu, m1_tile, 2));

        if (nb == 0) {
            m0 = m0_tile;
            m1 = m1_tile;
        } else {
            const float m0_new = fmaxf(m0, m0_tile);
            const float m1_new = fmaxf(m1, m1_tile);
            const float a0 = ex2_approx_ftz(m0 - m0_new);
            const float a1 = ex2_approx_ftz(m1 - m1_new);
            l0 *= a0;
            l1 *= a1;
#pragma unroll
            for (int di = 0; di < 4; ++di) {
                o[di][0] *= a0;
                o[di][1] *= a0;
                o[di][2] *= a1;
                o[di][3] *= a1;
            }
            m0 = m0_new;
            m1 = m1_new;
        }
        const float m0_sub = (m0 == -INFINITY) ? 0.0f : m0;
        const float m1_sub = (m1 == -INFINITY) ? 0.0f : m1;

        uint32_t p_frag[4][4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float p00, p01, p02, p03, p10, p11, p12, p13;
            if (!is_tail) {
                p00 = ex2_approx_ftz(fmaf(s[2 * j][0], scale_log2, -m0_sub));
                p01 = ex2_approx_ftz(fmaf(s[2 * j][1], scale_log2, -m0_sub));
                p02 = ex2_approx_ftz(fmaf(s[2 * j][2], scale_log2, -m1_sub));
                p03 = ex2_approx_ftz(fmaf(s[2 * j][3], scale_log2, -m1_sub));
                p10 = ex2_approx_ftz(fmaf(s[2 * j + 1][0], scale_log2, -m0_sub));
                p11 = ex2_approx_ftz(fmaf(s[2 * j + 1][1], scale_log2, -m0_sub));
                p12 = ex2_approx_ftz(fmaf(s[2 * j + 1][2], scale_log2, -m1_sub));
                p13 = ex2_approx_ftz(fmaf(s[2 * j + 1][3], scale_log2, -m1_sub));
            } else {
                const int c0 = j * 16 + t * 2;
                const bool v0 = (c0 < rem);
                const bool v1 = (c0 + 1 < rem);
                const bool v2 = (c0 + 8 < rem);
                const bool v3 = (c0 + 9 < rem);
                p00 = v0 ? ex2_approx_ftz(s[2 * j][0] - m0_sub) : 0.0f;
                p01 = v1 ? ex2_approx_ftz(s[2 * j][1] - m0_sub) : 0.0f;
                p02 = v0 ? ex2_approx_ftz(s[2 * j][2] - m1_sub) : 0.0f;
                p03 = v1 ? ex2_approx_ftz(s[2 * j][3] - m1_sub) : 0.0f;
                p10 = v2 ? ex2_approx_ftz(s[2 * j + 1][0] - m0_sub) : 0.0f;
                p11 = v3 ? ex2_approx_ftz(s[2 * j + 1][1] - m0_sub) : 0.0f;
                p12 = v2 ? ex2_approx_ftz(s[2 * j + 1][2] - m1_sub) : 0.0f;
                p13 = v3 ? ex2_approx_ftz(s[2 * j + 1][3] - m1_sub) : 0.0f;
            }
            l0 += (p00 + p01) + (p10 + p11);
            l1 += (p02 + p03) + (p12 + p13);
            p_frag[j][0] = pack_bf16x2(p00, p01);
            p_frag[j][1] = pack_bf16x2(p02, p03);
            p_frag[j][2] = pack_bf16x2(p10, p11);
            p_frag[j][3] = pack_bf16x2(p12, p13);
        }

#pragma unroll
        for (int k_sub = 0; k_sub < 4; ++k_sub) {
            if (is_tail && k_sub * 16 >= rem) break;
            const uint32_t row_bytes = static_cast<uint32_t>(k_sub) * TILE16_BYTES;
            uint32_t v00, v01, v10, v11;
            ldmatrix_x4_trans(v00, v01, v10, v11, sV + row_bytes + tr_off);
            mma_m16n8k16_bf16(o[0][0], o[0][1], o[0][2], o[0][3],
                              p_frag[k_sub][0], p_frag[k_sub][1], p_frag[k_sub][2], p_frag[k_sub][3],
                              v00, v01);
            mma_m16n8k16_bf16(o[1][0], o[1][1], o[1][2], o[1][3],
                              p_frag[k_sub][0], p_frag[k_sub][1], p_frag[k_sub][2], p_frag[k_sub][3],
                              v10, v11);
            ldmatrix_x4_trans(v00, v01, v10, v11, sV + row_bytes + (tr_off ^ 32u));
            mma_m16n8k16_bf16(o[2][0], o[2][1], o[2][2], o[2][3],
                              p_frag[k_sub][0], p_frag[k_sub][1], p_frag[k_sub][2], p_frag[k_sub][3],
                              v00, v01);
            mma_m16n8k16_bf16(o[3][0], o[3][1], o[3][2], o[3][3],
                              p_frag[k_sub][0], p_frag[k_sub][1], p_frag[k_sub][2], p_frag[k_sub][3],
                              v10, v11);
        }

        stage ^= 1;
    }

    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    const float il0 = rcp_approx_ftz(l0);
    const float il1 = rcp_approx_ftz(l1);

    const int q0_pos = m_warp + g;
    const int q1_pos = q0_pos + 8;
    const int64_t lse_base = static_cast<int64_t>(h) * T + start;

    uint32_t u0 = pack_bf16x2(o[0][0] * il0, o[0][1] * il0);
    uint32_t u1 = pack_bf16x2(o[1][0] * il0, o[1][1] * il0);
    uint32_t u2 = pack_bf16x2(o[2][0] * il0, o[2][1] * il0);
    uint32_t u3 = pack_bf16x2(o[3][0] * il0, o[3][1] * il0);
    transpose4x4_u32(u0, u1, u2, u3, t);
    if (q0_pos < seq_len) {
        st_global_wb_v4_u32(
            O_thd + (static_cast<int64_t>(start + q0_pos) * H + h) * HEAD_DIM + t * 8,
            make_uint4(u0, u1, u2, u3));
        if (t == 0) LSE[lse_base + q0_pos] = m0 + log2f(l0);
    }

    u0 = pack_bf16x2(o[0][2] * il1, o[0][3] * il1);
    u1 = pack_bf16x2(o[1][2] * il1, o[1][3] * il1);
    u2 = pack_bf16x2(o[2][2] * il1, o[2][3] * il1);
    u3 = pack_bf16x2(o[3][2] * il1, o[3][3] * il1);
    transpose4x4_u32(u0, u1, u2, u3, t);
    if (q1_pos < seq_len) {
        st_global_wb_v4_u32(
            O_thd + (static_cast<int64_t>(start + q1_pos) * H + h) * HEAD_DIM + t * 8,
            make_uint4(u0, u1, u2, u3));
        if (t == 0) LSE[lse_base + q1_pos] = m1 + log2f(l1);
    }
}

// ---- Tiled Backward Pass 1 Fallback (dQ + DELTA) ----
template <bool USE_QKN, bool HAS_QNORM>
__global__ __launch_bounds__(NT_TILED, 3) void _fused_rope_attn_bwd_dq_tiled_kernel(
    const __nv_bfloat16* __restrict__ QKV,
    const float* __restrict__ FREQS,
    const float* __restrict__ QW,
    const float* __restrict__ KW,
    const int32_t* __restrict__ POS,
    const int32_t* __restrict__ cu_seqlens,
    const __nv_bfloat16* __restrict__ O_thd,
    const __nv_bfloat16* __restrict__ DO_thd,
    const float* __restrict__ LSE,
    const float* __restrict__ GQN2,
    float* __restrict__ DELTA,
    __nv_bfloat16* __restrict__ GRAD_QKV,
    float* __restrict__ GRAD_FREQS,
    float* __restrict__ GRAD_QW,
    int T,
    int H,
    int W,
    uint32_t inv_W,
    int norm_batch,
    int num_qblocks,
    float eps,
    float scale_log2,
    float scale) {
    const int bx = static_cast<int>(blockIdx.x);
    const int b = bx / num_qblocks;
    const int qb = bx - b * num_qblocks;
    const int h = static_cast<int>(blockIdx.y);

    const int start = cu_seqlens[b];
    const int seq_len = cu_seqlens[b + 1] - start;
    const int m_block = qb * BLOCK_M_TILED;
    if (m_block >= seq_len || seq_len <= 0) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int m_warp = m_block + warp * 16;

    __shared__ __align__(128) TiledKvStage smem[NUM_STAGES_TILED];
    __shared__ uint4 s_q_raw[NW_TILED * 64];
    __shared__ float s_q_irms[NW_TILED * 16];
    __shared__ float s_wacc[NW_TILED * WACC_STRIDE];
    __shared__ float s_fx[P_DIM];
    __shared__ float s_fy[P_DIM];
    __shared__ float s_qw[HEAD_DIM];
    __shared__ float s_kw[HEAD_DIM];

    if (tid < P_DIM) {
        const int64_t f_off = static_cast<int64_t>(h) * HEAD_DIM + tid * 2;
        s_fx[tid] = FREQS[f_off];
        s_fy[tid] = FREQS[f_off + 1];
    }
    if constexpr (USE_QKN) {
        if (tid < HEAD_DIM) {
            s_qw[tid] = QW[tid];
            s_kw[tid] = KW[tid];
        }
    }
    for (int i = tid; i < NW_TILED * WACC_STRIDE; i += NT_TILED) {
        s_wacc[i] = 0.0f;
    }
    __syncthreads();

    const uint32_t smem_base = smem_u32(&smem[0]);
    const int64_t C = static_cast<int64_t>(H) * 96;
    const __nv_bfloat16* qkv_b = QKV + static_cast<int64_t>(start) * C;
    const int q_col = h * HEAD_DIM;
    const int k_col = (H + h) * HEAD_DIM;
    const int v_col = (2 * H + h) * HEAD_DIM;
    const int32_t* pos_bp_b = POS + start;
    const int64_t lse_base = static_cast<int64_t>(h) * T + start;

    const int r0_cp = tid >> 2;
    const int r1_cp = r0_cp + 32;
    const int c_cp = tid & 3;
    const int c_elem = c_cp << 3;
    const uint32_t cp_off0 = smem_off_d32(r0_cp, c_cp);
    const uint32_t cp_off1 = cp_off0 + 2048u;
    const uint32_t tr_off = smem_off_d32(lane & 15, lane >> 4);

    const int num_tiles = (seq_len + BLOCK_N_TILED - 1) / BLOCK_N_TILED;

    tiled_cp_async_kv(smem_base, 0, 0, seq_len, qkv_b, C, k_col, v_col,
                      r0_cp, r1_cp, c_elem, cp_off0, cp_off1);
    cp_async_commit_group();

    uint32_t qa[2][4], da[2][4];
    float nl0, nl1, nD0, nD1;
    const int q0_pos = m_warp + g;
    const int q1_pos = q0_pos + 8;
    const bool vq0 = (q0_pos < seq_len);
    const bool vq1 = (q1_pos < seq_len);
    const int bp0 = vq0 ? pos_bp_b[q0_pos] : 0;
    const int bp1 = vq1 ? pos_bp_b[q1_pos] : 0;
    {
        const uint4 rq0 = vq0
            ? ld_global_ca_v4_u32(qkv_b + static_cast<int64_t>(q0_pos) * C + q_col + t * 8)
            : make_uint4(0u, 0u, 0u, 0u);
        const uint4 rq1 = vq1
            ? ld_global_ca_v4_u32(qkv_b + static_cast<int64_t>(q1_pos) * C + q_col + t * 8)
            : make_uint4(0u, 0u, 0u, 0u);
        s_q_raw[warp * 64 + lane] = rq0;
        s_q_raw[warp * 64 + 32 + lane] = rq1;

        const float ir0 = rope_qkn_u4_to_mma_hd32<USE_QKN, false>(
            rq0, bp0, 0, vq0, t, s_fx, s_fy, s_qw, nullptr, h, H, W, inv_W, 0, eps,
            qa[0][0], qa[0][2], qa[1][0], qa[1][2]);
        const float ir1 = rope_qkn_u4_to_mma_hd32<USE_QKN, false>(
            rq1, bp1, 0, vq1, t, s_fx, s_fy, s_qw, nullptr, h, H, W, inv_W, 0, eps,
            qa[0][1], qa[0][3], qa[1][1], qa[1][3]);
        if constexpr (USE_QKN) {
            if (t == 0) {
                s_q_irms[warp * 16 + g] = ir0;
                s_q_irms[warp * 16 + 8 + g] = ir1;
            }
        }

        const int64_t ooff0 =
            (static_cast<int64_t>(start + (vq0 ? q0_pos : 0)) * H + h) * HEAD_DIM + t * 8;
        const int64_t ooff1 =
            (static_cast<int64_t>(start + (vq1 ? q1_pos : 0)) * H + h) * HEAD_DIM + t * 8;
        uint4 do0 = vq0 ? ld_global_ca_v4_u32(DO_thd + ooff0) : make_uint4(0u, 0u, 0u, 0u);
        uint4 do1 = vq1 ? ld_global_ca_v4_u32(DO_thd + ooff1) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 oo0 = vq0 ? ld_global_ca_v4_u32(O_thd + ooff0) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 oo1 = vq1 ? ld_global_ca_v4_u32(O_thd + ooff1) : make_uint4(0u, 0u, 0u, 0u);
        nl0 = vq0 ? -LSE[lse_base + q0_pos] : NEG_INF;
        nl1 = vq1 ? -LSE[lse_base + q1_pos] : NEG_INF;

        float D0 = 0.0f;
        float D1 = 0.0f;
        const uint32_t* d0u = reinterpret_cast<const uint32_t*>(&do0);
        const uint32_t* o0u = reinterpret_cast<const uint32_t*>(&oo0);
        const uint32_t* d1u = reinterpret_cast<const uint32_t*>(&do1);
        const uint32_t* o1u = reinterpret_cast<const uint32_t*>(&oo1);
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            float dl, dh, ol, oh;
            unpack_bf16x2(d0u[u], dl, dh);
            unpack_bf16x2(o0u[u], ol, oh);
            D0 = fmaf(dl, ol, fmaf(dh, oh, D0));
            unpack_bf16x2(d1u[u], dl, dh);
            unpack_bf16x2(o1u[u], ol, oh);
            D1 = fmaf(dl, ol, fmaf(dh, oh, D1));
        }
        D0 += __shfl_xor_sync(0xffffffffu, D0, 1);
        D0 += __shfl_xor_sync(0xffffffffu, D0, 2);
        D1 += __shfl_xor_sync(0xffffffffu, D1, 1);
        D1 += __shfl_xor_sync(0xffffffffu, D1, 2);
        if (t == 0) {
            if (vq0) DELTA[lse_base + q0_pos] = D0;
            if (vq1) DELTA[lse_base + q1_pos] = D1;
        }
        nD0 = -D0;
        nD1 = -D1;

        transpose4x4_u32(do0.x, do0.y, do0.z, do0.w, t);
        transpose4x4_u32(do1.x, do1.y, do1.z, do1.w, t);
        da[0][0] = do0.x; da[0][1] = do1.x; da[0][2] = do0.y; da[0][3] = do1.y;
        da[1][0] = do0.z; da[1][1] = do1.z; da[1][2] = do0.w; da[1][3] = do1.w;
    }

    float dq[4][4] = {};
    int stage = 0;
    for (int nb = 0; nb < num_tiles; ++nb) {
        cp_async_wait_group<0>();
        __syncthreads();

        const int row0 = nb * BLOCK_N_TILED;
        const int rem = seq_len - row0;
        const bool is_tail = (rem < BLOCK_N_TILED);
        const uint32_t sK = smem_base + static_cast<uint32_t>(stage) * sizeof(TiledKvStage);
        const uint32_t sV = sK + 4096u;

        transform_single_smem_inplace<USE_QKN, false>(
            sK, r0_cp, row0 + r0_cp, seq_len, pos_bp_b, nullptr, nullptr,
            s_fx, s_fy, s_kw, nullptr, false, h, H, W, inv_W, 0, eps, c_cp);
        transform_single_smem_inplace<USE_QKN, false>(
            sK, r1_cp, row0 + r1_cp, seq_len, pos_bp_b, nullptr, nullptr,
            s_fx, s_fy, s_kw, nullptr, false, h, H, W, inv_W, 0, eps, c_cp);
        __syncthreads();

        if (nb + 1 < num_tiles) {
            tiled_cp_async_kv(smem_base, stage ^ 1, (nb + 1) * BLOCK_N_TILED, seq_len,
                              qkv_b, C, k_col, v_col, r0_cp, r1_cp, c_elem, cp_off0, cp_off1);
            cp_async_commit_group();
        }

#pragma unroll
        for (int n_sub = 0; n_sub < 4; ++n_sub) {
            if (is_tail && n_sub * 16 >= rem) break;
            const uint32_t row_bytes = static_cast<uint32_t>(n_sub) * TILE16_BYTES;
            float s0, s1, s2, s3, s4, s5, s6, s7;
            uint32_t b00, b10, b01, b11;
            ldmatrix_x4(b00, b10, b01, b11, sK + row_bytes + tr_off);
            mma_m16n8k16_bf16_zero(s0, s1, s2, s3, qa[0][0], qa[0][1], qa[0][2], qa[0][3], b00, b01);
            mma_m16n8k16_bf16_zero(s4, s5, s6, s7, qa[0][0], qa[0][1], qa[0][2], qa[0][3], b10, b11);
            ldmatrix_x4(b00, b10, b01, b11, sK + row_bytes + (tr_off ^ 32u));
            mma_m16n8k16_bf16(s0, s1, s2, s3, qa[1][0], qa[1][1], qa[1][2], qa[1][3], b00, b01);
            mma_m16n8k16_bf16(s4, s5, s6, s7, qa[1][0], qa[1][1], qa[1][2], qa[1][3], b10, b11);

            float p0, p1, p2, p3, p4, p5, p6, p7;
            if (!is_tail) {
                p0 = ex2_approx_ftz(fmaf(s0, scale_log2, nl0));
                p1 = ex2_approx_ftz(fmaf(s1, scale_log2, nl0));
                p2 = ex2_approx_ftz(fmaf(s2, scale_log2, nl1));
                p3 = ex2_approx_ftz(fmaf(s3, scale_log2, nl1));
                p4 = ex2_approx_ftz(fmaf(s4, scale_log2, nl0));
                p5 = ex2_approx_ftz(fmaf(s5, scale_log2, nl0));
                p6 = ex2_approx_ftz(fmaf(s6, scale_log2, nl1));
                p7 = ex2_approx_ftz(fmaf(s7, scale_log2, nl1));
            } else {
                const int c0 = n_sub * 16 + t * 2;
                const bool v0 = (c0 < rem);
                const bool v1 = (c0 + 1 < rem);
                const bool v2 = (c0 + 8 < rem);
                const bool v3 = (c0 + 9 < rem);
                p0 = v0 ? ex2_approx_ftz(fmaf(s0, scale_log2, nl0)) : 0.0f;
                p1 = v1 ? ex2_approx_ftz(fmaf(s1, scale_log2, nl0)) : 0.0f;
                p2 = v0 ? ex2_approx_ftz(fmaf(s2, scale_log2, nl1)) : 0.0f;
                p3 = v1 ? ex2_approx_ftz(fmaf(s3, scale_log2, nl1)) : 0.0f;
                p4 = v2 ? ex2_approx_ftz(fmaf(s4, scale_log2, nl0)) : 0.0f;
                p5 = v3 ? ex2_approx_ftz(fmaf(s5, scale_log2, nl0)) : 0.0f;
                p6 = v2 ? ex2_approx_ftz(fmaf(s6, scale_log2, nl1)) : 0.0f;
                p7 = v3 ? ex2_approx_ftz(fmaf(s7, scale_log2, nl1)) : 0.0f;
            }

            float dp0 = nD0, dp1 = nD0, dp2 = nD1, dp3 = nD1;
            float dp4 = nD0, dp5 = nD0, dp6 = nD1, dp7 = nD1;
            ldmatrix_x4(b00, b10, b01, b11, sV + row_bytes + tr_off);
            mma_m16n8k16_bf16(dp0, dp1, dp2, dp3, da[0][0], da[0][1], da[0][2], da[0][3], b00, b01);
            mma_m16n8k16_bf16(dp4, dp5, dp6, dp7, da[0][0], da[0][1], da[0][2], da[0][3], b10, b11);
            ldmatrix_x4(b00, b10, b01, b11, sV + row_bytes + (tr_off ^ 32u));
            mma_m16n8k16_bf16(dp0, dp1, dp2, dp3, da[1][0], da[1][1], da[1][2], da[1][3], b00, b01);
            mma_m16n8k16_bf16(dp4, dp5, dp6, dp7, da[1][0], da[1][1], da[1][2], da[1][3], b10, b11);

            const uint32_t ds0 = pack_bf16x2(p0 * dp0, p1 * dp1);
            const uint32_t ds1 = pack_bf16x2(p2 * dp2, p3 * dp3);
            const uint32_t ds2 = pack_bf16x2(p4 * dp4, p5 * dp5);
            const uint32_t ds3 = pack_bf16x2(p6 * dp6, p7 * dp7);

            uint32_t kt00, kt01, kt10, kt11;
            ldmatrix_x4_trans(kt00, kt01, kt10, kt11, sK + row_bytes + tr_off);
            mma_m16n8k16_bf16(dq[0][0], dq[0][1], dq[0][2], dq[0][3], ds0, ds1, ds2, ds3, kt00, kt01);
            mma_m16n8k16_bf16(dq[1][0], dq[1][1], dq[1][2], dq[1][3], ds0, ds1, ds2, ds3, kt10, kt11);
            ldmatrix_x4_trans(kt00, kt01, kt10, kt11, sK + row_bytes + (tr_off ^ 32u));
            mma_m16n8k16_bf16(dq[2][0], dq[2][1], dq[2][2], dq[2][3], ds0, ds1, ds2, ds3, kt00, kt01);
            mma_m16n8k16_bf16(dq[3][0], dq[3][1], dq[3][2], dq[3][3], ds0, ds1, ds2, ds3, kt10, kt11);
        }

        stage ^= 1;
    }

    // Epilogue: Q RoPE/QKN backward
    {
        __nv_bfloat16* gqkv_b = GRAD_QKV + static_cast<int64_t>(start) * C;
        const uint4 raw0 = s_q_raw[warp * 64 + lane];
        const uint4 raw1 = s_q_raw[warp * 64 + 32 + lane];
        const float ir0 = USE_QKN ? s_q_irms[warp * 16 + g] : 1.0f;
        const float ir1 = USE_QKN ? s_q_irms[warp * 16 + 8 + g] : 1.0f;
        const int64_t num_pos = static_cast<int64_t>(W) * W;

        bool has_gn0 = false;
        bool has_gn1 = false;
        float gn0 = 0.0f;
        float gn1 = 0.0f;
        if constexpr (HAS_QNORM) {
            const int32_t* pos_nb_b = POS + static_cast<int64_t>(T) + start;
            if (vq0) {
                const int nb0 = pos_nb_b[q0_pos];
                if (static_cast<uint32_t>(nb0) < static_cast<uint32_t>(norm_batch)) {
                    has_gn0 = true;
                    if (t == 0) gn0 = GQN2[(static_cast<int64_t>(nb0) * H + h) * num_pos + bp0];
                }
            }
            if (vq1) {
                const int nb1 = pos_nb_b[q1_pos];
                if (static_cast<uint32_t>(nb1) < static_cast<uint32_t>(norm_batch)) {
                    has_gn1 = true;
                    if (t == 0) gn1 = GQN2[(static_cast<int64_t>(nb1) * H + h) * num_pos + bp1];
                }
            }
            gn0 = __shfl_sync(0xffffffffu, gn0, g * 4);
            gn1 = __shfl_sync(0xffffffffu, gn1, g * 4);
        }

        float acc_dfx[4] = {}, acc_dfy[4] = {}, acc_dw0[4] = {}, acc_dw1[4] = {};
        apply_rope_qkn_bwd_acc_hd32<USE_QKN, HAS_QNORM>(
            raw0, ir0, gqkv_b + static_cast<int64_t>(vq0 ? q0_pos : 0) * C + q_col,
            bp0, vq0, has_gn0, gn0, t, s_fx, s_fy, s_qw, W, inv_W, scale,
            dq[0][0], dq[0][1], dq[1][0], dq[1][1], dq[2][0], dq[2][1], dq[3][0], dq[3][1],
            acc_dfx, acc_dfy, acc_dw0, acc_dw1);
        apply_rope_qkn_bwd_acc_hd32<USE_QKN, HAS_QNORM>(
            raw1, ir1, gqkv_b + static_cast<int64_t>(vq1 ? q1_pos : 0) * C + q_col,
            bp1, vq1, has_gn1, gn1, t, s_fx, s_fy, s_qw, W, inv_W, scale,
            dq[0][2], dq[0][3], dq[1][2], dq[1][3], dq[2][2], dq[2][3], dq[3][2], dq[3][3],
            acc_dfx, acc_dfy, acc_dw0, acc_dw1);
        flush_wacc_hd32<USE_QKN>(acc_dfx, acc_dfy, acc_dw0, acc_dw1, g, t, s_wacc + warp * WACC_STRIDE);
    }

    __syncthreads();
    if (tid < P_DIM) {
        float sx = 0.0f;
        float sy = 0.0f;
#pragma unroll
        for (int w = 0; w < NW_TILED; ++w) {
            sx += s_wacc[w * WACC_STRIDE + tid];
            sy += s_wacc[w * WACC_STRIDE + P_DIM + tid];
        }
        atomicAdd(&GRAD_FREQS[(static_cast<int64_t>(h) * P_DIM + tid) * 2], sx);
        atomicAdd(&GRAD_FREQS[(static_cast<int64_t>(h) * P_DIM + tid) * 2 + 1], sy);
    }
    if constexpr (USE_QKN) {
        if (tid < HEAD_DIM) {
            float sw = 0.0f;
#pragma unroll
            for (int w = 0; w < NW_TILED; ++w) {
                sw += s_wacc[w * WACC_STRIDE + 2 * P_DIM + tid];
            }
            atomicAdd(&GRAD_QW[tid], sw);
        }
    } else {
        (void)GRAD_QW;
    }
}

// ---- Tiled Backward Pass 2 Fallback (dKV) ----
template <bool USE_QKN, bool HAS_KNORM>
__global__ __launch_bounds__(NT_TILED, 3) void _fused_rope_attn_bwd_dkv_tiled_kernel(
    const __nv_bfloat16* __restrict__ QKV,
    const float* __restrict__ FREQS,
    const float* __restrict__ QW,
    const float* __restrict__ KW,
    const int32_t* __restrict__ POS,
    const int32_t* __restrict__ cu_seqlens,
    const __nv_bfloat16* __restrict__ DO_thd,
    const float* __restrict__ LSE,
    const float* __restrict__ DELTA,
    const float* __restrict__ GKN2,
    __nv_bfloat16* __restrict__ GRAD_QKV,
    float* __restrict__ GRAD_FREQS,
    float* __restrict__ GRAD_KW,
    int T,
    int H,
    int W,
    uint32_t inv_W,
    int norm_batch,
    int num_nblocks,
    float eps,
    float scale_log2,
    float scale) {
    const int bx = static_cast<int>(blockIdx.x);
    const int b = bx / num_nblocks;
    const int nb = bx - b * num_nblocks;
    const int h = static_cast<int>(blockIdx.y);

    const int start = cu_seqlens[b];
    const int seq_len = cu_seqlens[b + 1] - start;
    const int n_block = nb * BLOCK_N_TILED;
    if (n_block >= seq_len || seq_len <= 0) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n_warp = n_block + warp * 16;

    __shared__ __align__(128) TiledDkvStage smem[NUM_STAGES_TILED];
    __shared__ uint4 s_k_raw[NW_TILED * 64];
    __shared__ float s_k_irms[NW_TILED * 16];
    __shared__ float s_wacc[NW_TILED * WACC_STRIDE];
    __shared__ float s_fx[P_DIM];
    __shared__ float s_fy[P_DIM];
    __shared__ float s_qw[HEAD_DIM];
    __shared__ float s_kw[HEAD_DIM];

    if (tid < P_DIM) {
        const int64_t f_off = static_cast<int64_t>(h) * HEAD_DIM + tid * 2;
        s_fx[tid] = FREQS[f_off];
        s_fy[tid] = FREQS[f_off + 1];
    }
    if constexpr (USE_QKN) {
        if (tid < HEAD_DIM) {
            s_qw[tid] = QW[tid];
            s_kw[tid] = KW[tid];
        }
    }
    for (int i = tid; i < NW_TILED * WACC_STRIDE; i += NT_TILED) {
        s_wacc[i] = 0.0f;
    }
    __syncthreads();

    const uint32_t smem_base = smem_u32(&smem[0]);
    const int64_t C = static_cast<int64_t>(H) * 96;
    const __nv_bfloat16* qkv_b = QKV + static_cast<int64_t>(start) * C;
    const __nv_bfloat16* do_b = DO_thd + static_cast<int64_t>(start) * H * HEAD_DIM;
    const int q_col = h * HEAD_DIM;
    const int k_col = (H + h) * HEAD_DIM;
    const int v_col = (2 * H + h) * HEAD_DIM;
    const int32_t* pos_bp_b = POS + start;
    const int64_t lse_base = static_cast<int64_t>(h) * T + start;

    const int r0_cp = tid >> 2;
    const int r1_cp = r0_cp + 32;
    const int c_cp = tid & 3;
    const int c_elem = c_cp << 3;
    const uint32_t cp_off0 = smem_off_d32(r0_cp, c_cp);
    const uint32_t cp_off1 = cp_off0 + 2048u;
    const uint32_t tr_off = smem_off_d32(lane & 15, lane >> 4);

    const bool is_lse_thread = (tid < BLOCK_M_TILED);
    const int vec_idx = tid & (BLOCK_M_TILED - 1);
    const uint32_t vec_smem_off =
        (is_lse_thread ? 8192u : 8448u) + static_cast<uint32_t>(vec_idx) * 4u;
    const float* vec_gmem_base = is_lse_thread ? (LSE + lse_base) : (DELTA + lse_base);

    const int num_tiles = (seq_len + BLOCK_M_TILED - 1) / BLOCK_M_TILED;

    tiled_cp_async_qdo(smem_base, 0, 0, seq_len, qkv_b, do_b, vec_gmem_base,
                       C, q_col, H, h, r0_cp, r1_cp, c_elem, cp_off0, cp_off1,
                       vec_idx, vec_smem_off);
    cp_async_commit_group();

    uint32_t ka[2][4], va[2][4];
    const int k0_pos = n_warp + g;
    const int k1_pos = k0_pos + 8;
    const bool vk0 = (k0_pos < seq_len);
    const bool vk1 = (k1_pos < seq_len);
    const int bp0 = vk0 ? pos_bp_b[k0_pos] : 0;
    const int bp1 = vk1 ? pos_bp_b[k1_pos] : 0;
    {
        const uint4 rk0 = vk0
            ? ld_global_ca_v4_u32(qkv_b + static_cast<int64_t>(k0_pos) * C + k_col + t * 8)
            : make_uint4(0u, 0u, 0u, 0u);
        const uint4 rk1 = vk1
            ? ld_global_ca_v4_u32(qkv_b + static_cast<int64_t>(k1_pos) * C + k_col + t * 8)
            : make_uint4(0u, 0u, 0u, 0u);
        uint4 rv0 = vk0
            ? ld_global_ca_v4_u32(qkv_b + static_cast<int64_t>(k0_pos) * C + v_col + t * 8)
            : make_uint4(0u, 0u, 0u, 0u);
        uint4 rv1 = vk1
            ? ld_global_ca_v4_u32(qkv_b + static_cast<int64_t>(k1_pos) * C + v_col + t * 8)
            : make_uint4(0u, 0u, 0u, 0u);
        s_k_raw[warp * 64 + lane] = rk0;
        s_k_raw[warp * 64 + 32 + lane] = rk1;

        const float ir0 = rope_qkn_u4_to_mma_hd32<USE_QKN, false>(
            rk0, bp0, 0, vk0, t, s_fx, s_fy, s_kw, nullptr, h, H, W, inv_W, 0, eps,
            ka[0][0], ka[0][2], ka[1][0], ka[1][2]);
        const float ir1 = rope_qkn_u4_to_mma_hd32<USE_QKN, false>(
            rk1, bp1, 0, vk1, t, s_fx, s_fy, s_kw, nullptr, h, H, W, inv_W, 0, eps,
            ka[0][1], ka[0][3], ka[1][1], ka[1][3]);
        if constexpr (USE_QKN) {
            if (t == 0) {
                s_k_irms[warp * 16 + g] = ir0;
                s_k_irms[warp * 16 + 8 + g] = ir1;
            }
        }

        transpose4x4_u32(rv0.x, rv0.y, rv0.z, rv0.w, t);
        transpose4x4_u32(rv1.x, rv1.y, rv1.z, rv1.w, t);
        va[0][0] = rv0.x; va[0][1] = rv1.x; va[0][2] = rv0.y; va[0][3] = rv1.y;
        va[1][0] = rv0.z; va[1][1] = rv1.z; va[1][2] = rv0.w; va[1][3] = rv1.w;
    }

    float dk[4][4] = {};
    float dv[4][4] = {};
    int stage = 0;

    for (int mb = 0; mb < num_tiles; ++mb) {
        cp_async_wait_group<0>();
        __syncthreads();

        const int row0 = mb * BLOCK_M_TILED;
        const int rem = seq_len - row0;
        const bool is_tail = (rem < BLOCK_M_TILED);
        const uint32_t sQ = smem_base + static_cast<uint32_t>(stage) * sizeof(TiledDkvStage);
        const uint32_t sdO = sQ + 4096u;
        const float* sLSE = smem[stage].lse;
        const float* sDELTA = smem[stage].delta;

        transform_single_smem_inplace<USE_QKN, false>(
            sQ, r0_cp, row0 + r0_cp, seq_len, pos_bp_b, nullptr, nullptr,
            s_fx, s_fy, s_qw, nullptr, false, h, H, W, inv_W, 0, eps, c_cp);
        transform_single_smem_inplace<USE_QKN, false>(
            sQ, r1_cp, row0 + r1_cp, seq_len, pos_bp_b, nullptr, nullptr,
            s_fx, s_fy, s_qw, nullptr, false, h, H, W, inv_W, 0, eps, c_cp);
        __syncthreads();

        if (mb + 1 < num_tiles) {
            tiled_cp_async_qdo(smem_base, stage ^ 1, (mb + 1) * BLOCK_M_TILED, seq_len,
                               qkv_b, do_b, vec_gmem_base, C, q_col, H, h,
                               r0_cp, r1_cp, c_elem, cp_off0, cp_off1, vec_idx, vec_smem_off);
            cp_async_commit_group();
        }

#pragma unroll
        for (int m_sub = 0; m_sub < 4; ++m_sub) {
            if (is_tail && m_sub * 16 >= rem) break;
            const int m_off = m_sub * 16;
            const uint32_t row_bytes = static_cast<uint32_t>(m_sub) * TILE16_BYTES;

            float st0, st1, st2, st3, st4, st5, st6, st7;
            uint32_t b00, b10, b01, b11;
            ldmatrix_x4(b00, b10, b01, b11, sQ + row_bytes + tr_off);
            mma_m16n8k16_bf16_zero(st0, st1, st2, st3, ka[0][0], ka[0][1], ka[0][2], ka[0][3], b00, b01);
            mma_m16n8k16_bf16_zero(st4, st5, st6, st7, ka[0][0], ka[0][1], ka[0][2], ka[0][3], b10, b11);
            ldmatrix_x4(b00, b10, b01, b11, sQ + row_bytes + (tr_off ^ 32u));
            mma_m16n8k16_bf16(st0, st1, st2, st3, ka[1][0], ka[1][1], ka[1][2], ka[1][3], b00, b01);
            mma_m16n8k16_bf16(st4, st5, st6, st7, ka[1][0], ka[1][1], ka[1][2], ka[1][3], b10, b11);

            const float2 lse01 = *reinterpret_cast<const float2*>(&sLSE[m_off + t * 2]);
            const float2 lse23 = *reinterpret_cast<const float2*>(&sLSE[m_off + 8 + t * 2]);
            float pt0, pt1, pt2, pt3, pt4, pt5, pt6, pt7;
            if (!is_tail) {
                pt0 = ex2_approx_ftz(fmaf(st0, scale_log2, -lse01.x));
                pt1 = ex2_approx_ftz(fmaf(st1, scale_log2, -lse01.y));
                pt2 = ex2_approx_ftz(fmaf(st2, scale_log2, -lse01.x));
                pt3 = ex2_approx_ftz(fmaf(st3, scale_log2, -lse01.y));
                pt4 = ex2_approx_ftz(fmaf(st4, scale_log2, -lse23.x));
                pt5 = ex2_approx_ftz(fmaf(st5, scale_log2, -lse23.y));
                pt6 = ex2_approx_ftz(fmaf(st6, scale_log2, -lse23.x));
                pt7 = ex2_approx_ftz(fmaf(st7, scale_log2, -lse23.y));
            } else {
                const int c0 = m_off + t * 2;
                const bool v0 = (c0 < rem);
                const bool v1 = (c0 + 1 < rem);
                const bool v2 = (c0 + 8 < rem);
                const bool v3 = (c0 + 9 < rem);
                pt0 = v0 ? ex2_approx_ftz(fmaf(st0, scale_log2, -lse01.x)) : 0.0f;
                pt1 = v1 ? ex2_approx_ftz(fmaf(st1, scale_log2, -lse01.y)) : 0.0f;
                pt2 = v0 ? ex2_approx_ftz(fmaf(st2, scale_log2, -lse01.x)) : 0.0f;
                pt3 = v1 ? ex2_approx_ftz(fmaf(st3, scale_log2, -lse01.y)) : 0.0f;
                pt4 = v2 ? ex2_approx_ftz(fmaf(st4, scale_log2, -lse23.x)) : 0.0f;
                pt5 = v3 ? ex2_approx_ftz(fmaf(st5, scale_log2, -lse23.y)) : 0.0f;
                pt6 = v2 ? ex2_approx_ftz(fmaf(st6, scale_log2, -lse23.x)) : 0.0f;
                pt7 = v3 ? ex2_approx_ftz(fmaf(st7, scale_log2, -lse23.y)) : 0.0f;
            }

            const float2 del01 = *reinterpret_cast<const float2*>(&sDELTA[m_off + t * 2]);
            const float2 del23 = *reinterpret_cast<const float2*>(&sDELTA[m_off + 8 + t * 2]);
            float dpt0 = -del01.x, dpt1 = -del01.y, dpt2 = -del01.x, dpt3 = -del01.y;
            float dpt4 = -del23.x, dpt5 = -del23.y, dpt6 = -del23.x, dpt7 = -del23.y;
            ldmatrix_x4(b00, b10, b01, b11, sdO + row_bytes + tr_off);
            mma_m16n8k16_bf16(dpt0, dpt1, dpt2, dpt3, va[0][0], va[0][1], va[0][2], va[0][3], b00, b01);
            mma_m16n8k16_bf16(dpt4, dpt5, dpt6, dpt7, va[0][0], va[0][1], va[0][2], va[0][3], b10, b11);
            ldmatrix_x4(b00, b10, b01, b11, sdO + row_bytes + (tr_off ^ 32u));
            mma_m16n8k16_bf16(dpt0, dpt1, dpt2, dpt3, va[1][0], va[1][1], va[1][2], va[1][3], b00, b01);
            mma_m16n8k16_bf16(dpt4, dpt5, dpt6, dpt7, va[1][0], va[1][1], va[1][2], va[1][3], b10, b11);

            const uint32_t pp0 = pack_bf16x2(pt0, pt1);
            const uint32_t pp1 = pack_bf16x2(pt2, pt3);
            const uint32_t pp2 = pack_bf16x2(pt4, pt5);
            const uint32_t pp3 = pack_bf16x2(pt6, pt7);

            const uint32_t ds0 = pack_bf16x2(pt0 * dpt0, pt1 * dpt1);
            const uint32_t ds1 = pack_bf16x2(pt2 * dpt2, pt3 * dpt3);
            const uint32_t ds2 = pack_bf16x2(pt4 * dpt4, pt5 * dpt5);
            const uint32_t ds3 = pack_bf16x2(pt6 * dpt6, pt7 * dpt7);

            uint32_t t00, t01, t10, t11;
            ldmatrix_x4_trans(t00, t01, t10, t11, sdO + row_bytes + tr_off);
            mma_m16n8k16_bf16(dv[0][0], dv[0][1], dv[0][2], dv[0][3], pp0, pp1, pp2, pp3, t00, t01);
            mma_m16n8k16_bf16(dv[1][0], dv[1][1], dv[1][2], dv[1][3], pp0, pp1, pp2, pp3, t10, t11);
            ldmatrix_x4_trans(t00, t01, t10, t11, sdO + row_bytes + (tr_off ^ 32u));
            mma_m16n8k16_bf16(dv[2][0], dv[2][1], dv[2][2], dv[2][3], pp0, pp1, pp2, pp3, t00, t01);
            mma_m16n8k16_bf16(dv[3][0], dv[3][1], dv[3][2], dv[3][3], pp0, pp1, pp2, pp3, t10, t11);

            ldmatrix_x4_trans(t00, t01, t10, t11, sQ + row_bytes + tr_off);
            mma_m16n8k16_bf16(dk[0][0], dk[0][1], dk[0][2], dk[0][3], ds0, ds1, ds2, ds3, t00, t01);
            mma_m16n8k16_bf16(dk[1][0], dk[1][1], dk[1][2], dk[1][3], ds0, ds1, ds2, ds3, t10, t11);
            ldmatrix_x4_trans(t00, t01, t10, t11, sQ + row_bytes + (tr_off ^ 32u));
            mma_m16n8k16_bf16(dk[2][0], dk[2][1], dk[2][2], dk[2][3], ds0, ds1, ds2, ds3, t00, t01);
            mma_m16n8k16_bf16(dk[3][0], dk[3][1], dk[3][2], dk[3][3], ds0, ds1, ds2, ds3, t10, t11);
        }

        stage ^= 1;
    }

    // Epilogue: store dV and apply K RoPE/QKN backward
    {
        __nv_bfloat16* gqkv_b = GRAD_QKV + static_cast<int64_t>(start) * C;
        uint32_t u0 = pack_bf16x2(dv[0][0], dv[0][1]);
        uint32_t u1 = pack_bf16x2(dv[1][0], dv[1][1]);
        uint32_t u2 = pack_bf16x2(dv[2][0], dv[2][1]);
        uint32_t u3 = pack_bf16x2(dv[3][0], dv[3][1]);
        transpose4x4_u32(u0, u1, u2, u3, t);
        if (vk0) {
            st_global_wb_v4_u32(
                gqkv_b + static_cast<int64_t>(k0_pos) * C + v_col + t * 8,
                make_uint4(u0, u1, u2, u3));
        }
        u0 = pack_bf16x2(dv[0][2], dv[0][3]);
        u1 = pack_bf16x2(dv[1][2], dv[1][3]);
        u2 = pack_bf16x2(dv[2][2], dv[2][3]);
        u3 = pack_bf16x2(dv[3][2], dv[3][3]);
        transpose4x4_u32(u0, u1, u2, u3, t);
        if (vk1) {
            st_global_wb_v4_u32(
                gqkv_b + static_cast<int64_t>(k1_pos) * C + v_col + t * 8,
                make_uint4(u0, u1, u2, u3));
        }

        const uint4 raw0 = s_k_raw[warp * 64 + lane];
        const uint4 raw1 = s_k_raw[warp * 64 + 32 + lane];
        const float ir0 = USE_QKN ? s_k_irms[warp * 16 + g] : 1.0f;
        const float ir1 = USE_QKN ? s_k_irms[warp * 16 + 8 + g] : 1.0f;
        const int64_t num_pos = static_cast<int64_t>(W) * W;

        bool has_gn0 = false;
        bool has_gn1 = false;
        float gn0 = 0.0f;
        float gn1 = 0.0f;
        if constexpr (HAS_KNORM) {
            const int32_t* pos_nb_b = POS + static_cast<int64_t>(T) + start;
            if (vk0) {
                const int nb0 = pos_nb_b[k0_pos];
                if (static_cast<uint32_t>(nb0) < static_cast<uint32_t>(norm_batch)) {
                    has_gn0 = true;
                    if (t == 0) gn0 = GKN2[(static_cast<int64_t>(nb0) * H + h) * num_pos + bp0];
                }
            }
            if (vk1) {
                const int nb1 = pos_nb_b[k1_pos];
                if (static_cast<uint32_t>(nb1) < static_cast<uint32_t>(norm_batch)) {
                    has_gn1 = true;
                    if (t == 0) gn1 = GKN2[(static_cast<int64_t>(nb1) * H + h) * num_pos + bp1];
                }
            }
            gn0 = __shfl_sync(0xffffffffu, gn0, g * 4);
            gn1 = __shfl_sync(0xffffffffu, gn1, g * 4);
        }

        float acc_dfx[4] = {}, acc_dfy[4] = {}, acc_dw0[4] = {}, acc_dw1[4] = {};
        apply_rope_qkn_bwd_acc_hd32<USE_QKN, HAS_KNORM>(
            raw0, ir0, gqkv_b + static_cast<int64_t>(vk0 ? k0_pos : 0) * C + k_col,
            bp0, vk0, has_gn0, gn0, t, s_fx, s_fy, s_kw, W, inv_W, scale,
            dk[0][0], dk[0][1], dk[1][0], dk[1][1], dk[2][0], dk[2][1], dk[3][0], dk[3][1],
            acc_dfx, acc_dfy, acc_dw0, acc_dw1);
        apply_rope_qkn_bwd_acc_hd32<USE_QKN, HAS_KNORM>(
            raw1, ir1, gqkv_b + static_cast<int64_t>(vk1 ? k1_pos : 0) * C + k_col,
            bp1, vk1, has_gn1, gn1, t, s_fx, s_fy, s_kw, W, inv_W, scale,
            dk[0][2], dk[0][3], dk[1][2], dk[1][3], dk[2][2], dk[2][3], dk[3][2], dk[3][3],
            acc_dfx, acc_dfy, acc_dw0, acc_dw1);
        flush_wacc_hd32<USE_QKN>(acc_dfx, acc_dfy, acc_dw0, acc_dw1, g, t, s_wacc + warp * WACC_STRIDE);
    }

    __syncthreads();
    if (tid < P_DIM) {
        float sx = 0.0f;
        float sy = 0.0f;
#pragma unroll
        for (int w = 0; w < NW_TILED; ++w) {
            sx += s_wacc[w * WACC_STRIDE + tid];
            sy += s_wacc[w * WACC_STRIDE + P_DIM + tid];
        }
        atomicAdd(&GRAD_FREQS[(static_cast<int64_t>(h) * P_DIM + tid) * 2], sx);
        atomicAdd(&GRAD_FREQS[(static_cast<int64_t>(h) * P_DIM + tid) * 2 + 1], sy);
    }
    if constexpr (USE_QKN) {
        if (tid < HEAD_DIM) {
            float sw = 0.0f;
#pragma unroll
            for (int w = 0; w < NW_TILED; ++w) {
                sw += s_wacc[w * WACC_STRIDE + 2 * P_DIM + tid];
            }
            atomicAdd(&GRAD_KW[tid], sw);
        }
    } else {
        (void)GRAD_KW;
    }
}

static inline bool is_ptr_16b_aligned(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

}  // namespace

// ============================================================================
// C++ Launch Wrappers
// ============================================================================

void launch_fused_rope_attn_packed_fwd_bf16(
    const at::Tensor& qkv,
    const at::Tensor& freqs,
    const c10::optional<at::Tensor>& qw,
    const c10::optional<at::Tensor>& kw,
    const at::Tensor& pos,
    const at::Tensor& cu_seqlens,
    float eps,
    int pos_len,
    int num_heads,
    int max_seqlen,
    float scale,
    int norm_batch,
    at::Tensor& o_thd,
    at::Tensor& lse,
    at::Tensor& qn2,
    at::Tensor& kn2,
    cudaStream_t stream) {
    TORCH_CHECK(qkv.is_cuda() && freqs.is_cuda() && pos.is_cuda() && cu_seqlens.is_cuda() &&
                o_thd.is_cuda() && lse.is_cuda(),
                "fused_rope_attn_packed_fwd_bf16: all tensors must be on CUDA");
    const c10::cuda::CUDAGuard device_guard(qkv.device());
    const c10::DeviceIndex dev_idx = qkv.device().index();
    c10::cuda::OptionalCUDAStreamGuard stream_guard;
    if (stream != nullptr && stream != at::cuda::getCurrentCUDAStream(dev_idx).stream()) {
        stream_guard.reset_stream(c10::cuda::getStreamFromExternal(stream, dev_idx));
    }

    TORCH_CHECK(qkv.dim() == 3 && qkv.size(0) == 1 && qkv.scalar_type() == at::kBFloat16,
                "fused_rope_attn_packed_fwd_bf16: qkv must be BF16 (1, T, 3*H*32)");
    const int64_t T64 = qkv.size(1);
    const int H = num_heads;
    const int W = pos_len;
    TORCH_CHECK(H > 0 && W > 0, "fused_rope_attn_packed_fwd_bf16: H and pos_len must be > 0");
    TORCH_CHECK(qkv.size(2) == static_cast<int64_t>(3 * H * HEAD_DIM),
                "fused_rope_attn_packed_fwd_bf16: qkv last dim must equal 3*H*32");
    TORCH_CHECK(freqs.dim() == 3 && freqs.size(0) == H && freqs.size(1) == P_DIM &&
                freqs.size(2) == 2 && freqs.scalar_type() == at::kFloat,
                "fused_rope_attn_packed_fwd_bf16: freqs must be FP32 (H, 16, 2)");
    TORCH_CHECK(pos.dim() == 2 && pos.size(0) == 2 && pos.size(1) == T64 &&
                pos.scalar_type() == at::kInt,
                "fused_rope_attn_packed_fwd_bf16: pos must be INT32 (2, T)");
    TORCH_CHECK(cu_seqlens.dim() == 1 && cu_seqlens.scalar_type() == at::kInt &&
                cu_seqlens.size(0) >= 1,
                "fused_rope_attn_packed_fwd_bf16: cu_seqlens must be 1D INT32");
    TORCH_CHECK(o_thd.dim() == 4 && o_thd.size(0) == 1 && o_thd.size(1) == T64 &&
                o_thd.size(2) == H && o_thd.size(3) == HEAD_DIM &&
                o_thd.scalar_type() == at::kBFloat16 && o_thd.is_contiguous(),
                "fused_rope_attn_packed_fwd_bf16: o_thd must be contiguous BF16 (1, T, H, 32)");
    TORCH_CHECK(lse.dim() == 3 && lse.size(0) == 1 && lse.size(1) == H && lse.size(2) == T64 &&
                lse.scalar_type() == at::kFloat && lse.is_contiguous(),
                "fused_rope_attn_packed_fwd_bf16: lse must be contiguous FP32 (1, H, T)");

    const bool has_qw = qw.has_value() && qw->defined();
    const bool has_kw = kw.has_value() && kw->defined();
    TORCH_CHECK(has_qw == has_kw,
                "fused_rope_attn_packed_fwd_bf16: qw and kw must both be provided or both omitted");
    const bool use_qk_norm = has_qw;
    at::Tensor qw_c, kw_c;
    if (use_qk_norm) {
        TORCH_CHECK(qw->is_cuda() && kw->is_cuda(),
                    "fused_rope_attn_packed_fwd_bf16: qw and kw must be on CUDA");
        TORCH_CHECK(qw->dim() == 1 && qw->size(0) == HEAD_DIM && qw->scalar_type() == at::kFloat &&
                    kw->dim() == 1 && kw->size(0) == HEAD_DIM && kw->scalar_type() == at::kFloat,
                    "fused_rope_attn_packed_fwd_bf16: qw and kw must be FP32 (32,)");
        qw_c = qw->is_contiguous() ? *qw : qw->contiguous();
        kw_c = kw->is_contiguous() ? *kw : kw->contiguous();
    }

    const int64_t num_pos = static_cast<int64_t>(W) * W;
    float* qn2_ptr = nullptr;
    float* kn2_ptr = nullptr;
    if (norm_batch > 0) {
        TORCH_CHECK(qn2.defined() && kn2.defined() && qn2.is_cuda() && kn2.is_cuda(),
                    "fused_rope_attn_packed_fwd_bf16: qn2/kn2 must be defined CUDA tensors");
        TORCH_CHECK(qn2.scalar_type() == at::kFloat && kn2.scalar_type() == at::kFloat &&
                    qn2.is_contiguous() && kn2.is_contiguous(),
                    "fused_rope_attn_packed_fwd_bf16: qn2/kn2 must be contiguous FP32");
        const int64_t expected_norm_numel = static_cast<int64_t>(norm_batch) * H * num_pos;
        TORCH_CHECK(qn2.numel() == expected_norm_numel && kn2.numel() == expected_norm_numel,
                    "fused_rope_attn_packed_fwd_bf16: qn2/kn2 shape mismatch");
        qn2_ptr = qn2.data_ptr<float>();
        kn2_ptr = kn2.data_ptr<float>();
        KATAGO_FUSED_CUDA_CHECK(cudaMemsetAsync(
            qn2_ptr, 0, static_cast<size_t>(expected_norm_numel) * sizeof(float), stream));
        KATAGO_FUSED_CUDA_CHECK(cudaMemsetAsync(
            kn2_ptr, 0, static_cast<size_t>(expected_norm_numel) * sizeof(float), stream));
    }

    const int num_seqs = static_cast<int>(cu_seqlens.size(0)) - 1;
    if (T64 == 0 || num_seqs <= 0 || max_seqlen <= 0) {
        return;
    }
    TORCH_CHECK(T64 <= INT32_MAX, "fused_rope_attn_packed_fwd_bf16: T exceeds int32 range");
    const int T = static_cast<int>(T64);

    const at::Tensor qkv_c = qkv.is_contiguous() ? qkv : qkv.contiguous();
    const at::Tensor freqs_c = freqs.is_contiguous() ? freqs : freqs.contiguous();
    const at::Tensor pos_c = pos.is_contiguous() ? pos : pos.contiguous();
    const at::Tensor cu_c = cu_seqlens.is_contiguous() ? cu_seqlens : cu_seqlens.contiguous();

    const auto* qkv_ptr = reinterpret_cast<const __nv_bfloat16*>(qkv_c.data_ptr());
    const float* freqs_ptr = freqs_c.data_ptr<float>();
    const float* qw_ptr = use_qk_norm ? qw_c.data_ptr<float>() : nullptr;
    const float* kw_ptr = use_qk_norm ? kw_c.data_ptr<float>() : nullptr;
    const int32_t* pos_ptr = pos_c.data_ptr<int32_t>();
    const int32_t* cu_ptr = cu_c.data_ptr<int32_t>();
    auto* o_ptr = reinterpret_cast<__nv_bfloat16*>(o_thd.data_ptr());
    float* lse_ptr = lse.data_ptr<float>();

    TORCH_CHECK(is_ptr_16b_aligned(qkv_ptr) && is_ptr_16b_aligned(o_ptr),
                "fused_rope_attn_packed_fwd_bf16: qkv and o_thd must be 16-byte aligned");

    const uint32_t inv_W = compute_inv_w(W);
    const float scale_log2 = scale * LOG2E;
    const bool has_norms = (norm_batch > 0);
    const bool use_fullboard = (max_seqlen <= SP_MAX);

    auto dispatch = [&](auto use_qkn_tag, auto has_norms_tag) {
        constexpr bool kUseQkn = decltype(use_qkn_tag)::value;
        constexpr bool kHasNorms = decltype(has_norms_tag)::value;
        if (use_fullboard) {
            constexpr int kTag = (kUseQkn ? 2 : 0) + (kHasNorms ? 1 : 0);
            configure_smem_for_kernel<kTag>(
                &_fused_rope_attn_fwd_fullboard_kernel<kUseQkn, kHasNorms>,
                dev_idx,
                FULL_FWD_SMEM_BYTES);
            const dim3 grid(static_cast<uint32_t>(num_seqs) * static_cast<uint32_t>(H));
            const dim3 block(NT_FULL);
            _fused_rope_attn_fwd_fullboard_kernel<kUseQkn, kHasNorms>
                <<<grid, block, FULL_FWD_SMEM_BYTES, stream>>>(
                    qkv_ptr, freqs_ptr, qw_ptr, kw_ptr, pos_ptr, cu_ptr,
                    o_ptr, lse_ptr, qn2_ptr, kn2_ptr,
                    T, H, W, inv_W, norm_batch, eps, scale_log2);
        } else {
            const int num_qblocks = (max_seqlen + BLOCK_M_TILED - 1) / BLOCK_M_TILED;
            const dim3 grid(
                static_cast<uint32_t>(num_seqs) * static_cast<uint32_t>(num_qblocks),
                static_cast<uint32_t>(H));
            const dim3 block(NT_TILED);
            _fused_rope_attn_fwd_tiled_kernel<kUseQkn, kHasNorms><<<grid, block, 0, stream>>>(
                qkv_ptr, freqs_ptr, qw_ptr, kw_ptr, pos_ptr, cu_ptr,
                o_ptr, lse_ptr, qn2_ptr, kn2_ptr,
                T, H, W, inv_W, norm_batch, num_qblocks, eps, scale_log2);
        }
    };

    if (use_qk_norm) {
        if (has_norms) {
            dispatch(std::true_type{}, std::true_type{});
        } else {
            dispatch(std::true_type{}, std::false_type{});
        }
    } else {
        if (has_norms) {
            dispatch(std::false_type{}, std::true_type{});
        } else {
            dispatch(std::false_type{}, std::false_type{});
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_fused_rope_attn_packed_bwd_bf16(
    const at::Tensor& do_thd,
    const at::Tensor& qkv,
    const at::Tensor& freqs,
    const c10::optional<at::Tensor>& qw,
    const c10::optional<at::Tensor>& kw,
    const at::Tensor& pos,
    const at::Tensor& cu_seqlens,
    const at::Tensor& o_thd,
    const at::Tensor& lse,
    const c10::optional<at::Tensor>& gqn2,
    const c10::optional<at::Tensor>& gkn2,
    float eps,
    int pos_len,
    int num_heads,
    int max_seqlen,
    float scale,
    at::Tensor& grad_qkv,
    at::Tensor& grad_freqs,
    c10::optional<at::Tensor>& grad_qw,
    c10::optional<at::Tensor>& grad_kw,
    cudaStream_t stream) {
    TORCH_CHECK(do_thd.is_cuda() && qkv.is_cuda() && freqs.is_cuda() && pos.is_cuda() &&
                cu_seqlens.is_cuda() && o_thd.is_cuda() && lse.is_cuda() &&
                grad_qkv.is_cuda() && grad_freqs.is_cuda(),
                "fused_rope_attn_packed_bwd_bf16: all tensors must be on CUDA");
    const c10::cuda::CUDAGuard device_guard(qkv.device());
    const c10::DeviceIndex dev_idx = qkv.device().index();
    c10::cuda::OptionalCUDAStreamGuard stream_guard;
    if (stream != nullptr && stream != at::cuda::getCurrentCUDAStream(dev_idx).stream()) {
        stream_guard.reset_stream(c10::cuda::getStreamFromExternal(stream, dev_idx));
    }

    TORCH_CHECK(qkv.dim() == 3 && qkv.size(0) == 1 && qkv.scalar_type() == at::kBFloat16,
                "fused_rope_attn_packed_bwd_bf16: qkv must be BF16 (1, T, 3*H*32)");
    const int64_t T64 = qkv.size(1);
    const int H = num_heads;
    const int W = pos_len;
    const int64_t num_pos = static_cast<int64_t>(W) * W;
    TORCH_CHECK(H > 0 && W > 0, "fused_rope_attn_packed_bwd_bf16: H and pos_len must be > 0");
    TORCH_CHECK(qkv.size(2) == static_cast<int64_t>(3 * H * HEAD_DIM),
                "fused_rope_attn_packed_bwd_bf16: qkv last dim must equal 3*H*32");
    TORCH_CHECK(grad_qkv.sizes() == qkv.sizes() && grad_qkv.scalar_type() == at::kBFloat16 &&
                grad_qkv.is_contiguous(),
                "fused_rope_attn_packed_bwd_bf16: grad_qkv must be contiguous BF16 matching qkv");
    TORCH_CHECK(freqs.dim() == 3 && freqs.size(0) == H && freqs.size(1) == P_DIM &&
                freqs.size(2) == 2 && freqs.scalar_type() == at::kFloat,
                "fused_rope_attn_packed_bwd_bf16: freqs must be FP32 (H, 16, 2)");
    TORCH_CHECK(grad_freqs.sizes() == freqs.sizes() && grad_freqs.scalar_type() == at::kFloat &&
                grad_freqs.is_contiguous(),
                "fused_rope_attn_packed_bwd_bf16: grad_freqs must be contiguous FP32 (H, 16, 2)");
    TORCH_CHECK(pos.dim() == 2 && pos.size(0) == 2 && pos.size(1) == T64 &&
                pos.scalar_type() == at::kInt,
                "fused_rope_attn_packed_bwd_bf16: pos must be INT32 (2, T)");
    TORCH_CHECK(cu_seqlens.dim() == 1 && cu_seqlens.scalar_type() == at::kInt &&
                cu_seqlens.size(0) >= 1,
                "fused_rope_attn_packed_bwd_bf16: cu_seqlens must be 1D INT32");
    TORCH_CHECK(o_thd.dim() == 4 && o_thd.size(0) == 1 && o_thd.size(1) == T64 &&
                o_thd.size(2) == H && o_thd.size(3) == HEAD_DIM &&
                o_thd.scalar_type() == at::kBFloat16,
                "fused_rope_attn_packed_bwd_bf16: o_thd must be BF16 (1, T, H, 32)");
    TORCH_CHECK(do_thd.sizes() == o_thd.sizes() && do_thd.scalar_type() == at::kBFloat16,
                "fused_rope_attn_packed_bwd_bf16: do_thd must be BF16 matching o_thd");
    TORCH_CHECK(lse.dim() == 3 && lse.size(0) == 1 && lse.size(1) == H && lse.size(2) == T64 &&
                lse.scalar_type() == at::kFloat,
                "fused_rope_attn_packed_bwd_bf16: lse must be FP32 (1, H, T)");

    const bool has_qw = qw.has_value() && qw->defined();
    const bool has_kw = kw.has_value() && kw->defined();
    TORCH_CHECK(has_qw == has_kw,
                "fused_rope_attn_packed_bwd_bf16: qw and kw must both be provided or both omitted");
    const bool use_qk_norm = has_qw;

    at::Tensor qw_c, kw_c;
    float* grad_qw_ptr = nullptr;
    float* grad_kw_ptr = nullptr;
    if (use_qk_norm) {
        TORCH_CHECK(qw->is_cuda() && kw->is_cuda(),
                    "fused_rope_attn_packed_bwd_bf16: qw and kw must be on CUDA");
        TORCH_CHECK(qw->dim() == 1 && qw->size(0) == HEAD_DIM && qw->scalar_type() == at::kFloat &&
                    kw->dim() == 1 && kw->size(0) == HEAD_DIM && kw->scalar_type() == at::kFloat,
                    "fused_rope_attn_packed_bwd_bf16: qw and kw must be FP32 (32,)");
        TORCH_CHECK(grad_qw.has_value() && grad_qw->defined() && grad_qw->is_cuda() &&
                    grad_kw.has_value() && grad_kw->defined() && grad_kw->is_cuda(),
                    "fused_rope_attn_packed_bwd_bf16: grad_qw and grad_kw required when qw/kw set");
        TORCH_CHECK(grad_qw->dim() == 1 && grad_qw->size(0) == HEAD_DIM &&
                    grad_qw->scalar_type() == at::kFloat && grad_qw->is_contiguous() &&
                    grad_kw->dim() == 1 && grad_kw->size(0) == HEAD_DIM &&
                    grad_kw->scalar_type() == at::kFloat && grad_kw->is_contiguous(),
                    "fused_rope_attn_packed_bwd_bf16: grad_qw and grad_kw must be contiguous FP32 (32,)");
        qw_c = qw->is_contiguous() ? *qw : qw->contiguous();
        kw_c = kw->is_contiguous() ? *kw : kw->contiguous();
        grad_qw_ptr = grad_qw->data_ptr<float>();
        grad_kw_ptr = grad_kw->data_ptr<float>();
    }

    float* grad_freqs_ptr = grad_freqs.data_ptr<float>();
    const int num_seqs = static_cast<int>(cu_seqlens.size(0)) - 1;
    if (T64 == 0 || num_seqs <= 0 || max_seqlen <= 0) {
        KATAGO_FUSED_CUDA_CHECK(cudaMemsetAsync(
            grad_freqs_ptr, 0, static_cast<size_t>(grad_freqs.numel()) * sizeof(float), stream));
        if (use_qk_norm) {
            KATAGO_FUSED_CUDA_CHECK(cudaMemsetAsync(
                grad_qw_ptr, 0, static_cast<size_t>(HEAD_DIM) * sizeof(float), stream));
            KATAGO_FUSED_CUDA_CHECK(cudaMemsetAsync(
                grad_kw_ptr, 0, static_cast<size_t>(HEAD_DIM) * sizeof(float), stream));
        }
        return;
    }
    TORCH_CHECK(T64 <= INT32_MAX, "fused_rope_attn_packed_bwd_bf16: T exceeds int32 range");
    const int T = static_cast<int>(T64);

    // Optional penalty squared-norm gradients gqn2, gkn2
    const bool has_gqn2 = gqn2.has_value() && gqn2->defined() && gqn2->numel() > 0 && gqn2->size(0) > 0;
    const bool has_gkn2 = gkn2.has_value() && gkn2->defined() && gkn2->numel() > 0 && gkn2->size(0) > 0;
    int norm_batch = 0;
    at::Tensor gqn2_c, gkn2_c;
    if (has_gqn2) {
        TORCH_CHECK(gqn2->is_cuda(), "fused_rope_attn_packed_bwd_bf16: gqn2 must be on CUDA");
        gqn2_c = (gqn2->scalar_type() == at::kFloat && gqn2->is_contiguous())
                     ? *gqn2
                     : gqn2->to(at::kFloat).contiguous();
        TORCH_CHECK(gqn2_c.dim() == 3 && gqn2_c.size(1) == H && gqn2_c.size(2) == num_pos,
                    "fused_rope_attn_packed_bwd_bf16: gqn2 shape mismatch");
        norm_batch = static_cast<int>(gqn2_c.size(0));
    }
    if (has_gkn2) {
        TORCH_CHECK(gkn2->is_cuda(), "fused_rope_attn_packed_bwd_bf16: gkn2 must be on CUDA");
        gkn2_c = (gkn2->scalar_type() == at::kFloat && gkn2->is_contiguous())
                     ? *gkn2
                     : gkn2->to(at::kFloat).contiguous();
        TORCH_CHECK(gkn2_c.dim() == 3 && gkn2_c.size(1) == H && gkn2_c.size(2) == num_pos,
                    "fused_rope_attn_packed_bwd_bf16: gkn2 shape mismatch");
        if (has_gqn2) {
            TORCH_CHECK(gkn2_c.size(0) == norm_batch,
                        "fused_rope_attn_packed_bwd_bf16: gqn2 and gkn2 batch size mismatch");
        } else {
            norm_batch = static_cast<int>(gkn2_c.size(0));
        }
    }
    const float* gqn2_ptr = (has_gqn2 && norm_batch > 0) ? gqn2_c.data_ptr<float>() : nullptr;
    const float* gkn2_ptr = (has_gkn2 && norm_batch > 0) ? gkn2_c.data_ptr<float>() : nullptr;
    const bool has_qnorm_grad = (gqn2_ptr != nullptr);
    const bool has_knorm_grad = (gkn2_ptr != nullptr);

    const at::Tensor do_c = do_thd.is_contiguous() ? do_thd : do_thd.contiguous();
    const at::Tensor qkv_c = qkv.is_contiguous() ? qkv : qkv.contiguous();
    const at::Tensor freqs_c = freqs.is_contiguous() ? freqs : freqs.contiguous();
    const at::Tensor pos_c = pos.is_contiguous() ? pos : pos.contiguous();
    const at::Tensor cu_c = cu_seqlens.is_contiguous() ? cu_seqlens : cu_seqlens.contiguous();
    const at::Tensor o_c = o_thd.is_contiguous() ? o_thd : o_thd.contiguous();
    const at::Tensor lse_c = lse.is_contiguous() ? lse : lse.contiguous();

    const auto* do_ptr = reinterpret_cast<const __nv_bfloat16*>(do_c.data_ptr());
    const auto* qkv_ptr = reinterpret_cast<const __nv_bfloat16*>(qkv_c.data_ptr());
    const float* freqs_ptr = freqs_c.data_ptr<float>();
    const float* qw_ptr = use_qk_norm ? qw_c.data_ptr<float>() : nullptr;
    const float* kw_ptr = use_qk_norm ? kw_c.data_ptr<float>() : nullptr;
    const int32_t* pos_ptr = pos_c.data_ptr<int32_t>();
    const int32_t* cu_ptr = cu_c.data_ptr<int32_t>();
    const auto* o_ptr = reinterpret_cast<const __nv_bfloat16*>(o_c.data_ptr());
    const float* lse_ptr = lse_c.data_ptr<float>();
    auto* grad_qkv_ptr = reinterpret_cast<__nv_bfloat16*>(grad_qkv.data_ptr());

    TORCH_CHECK(is_ptr_16b_aligned(qkv_ptr) && is_ptr_16b_aligned(grad_qkv_ptr) &&
                is_ptr_16b_aligned(o_ptr) && is_ptr_16b_aligned(do_ptr),
                "fused_rope_attn_packed_bwd_bf16: BF16 tensors must be 16-byte aligned");

    at::Tensor delta = at::empty({1, H, T}, lse_c.options());
    float* delta_ptr = delta.data_ptr<float>();

    // Single-launch zeroing of grad_freqs (+ grad_qw, grad_kw if use_qk_norm)
    _zero_fused_rope_grads_kernel<<<1, 256, 0, stream>>>(
        grad_freqs_ptr, grad_qw_ptr, grad_kw_ptr, H * HEAD_DIM);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    const uint32_t inv_W = compute_inv_w(W);
    const float scale_log2 = scale * LOG2E;
    const bool use_fullboard = (max_seqlen <= SP_MAX);

    // Pass 1: Fused DELTA + dQ + Q RoPE/QKN backward
    auto dispatch_dq = [&](auto use_qkn_tag, auto has_qnorm_tag) {
        constexpr bool kUseQkn = decltype(use_qkn_tag)::value;
        constexpr bool kHasQnorm = decltype(has_qnorm_tag)::value;
        if (use_fullboard) {
            constexpr int kTag = 10 + (kUseQkn ? 2 : 0) + (kHasQnorm ? 1 : 0);
            configure_smem_for_kernel<kTag>(
                &_fused_rope_attn_bwd_dq_fullboard_kernel<kUseQkn, kHasQnorm>,
                dev_idx,
                FULL_BWD_DQ_SMEM_BYTES);
            const dim3 grid(static_cast<uint32_t>(num_seqs) * static_cast<uint32_t>(H));
            const dim3 block(NT_FULL);
            _fused_rope_attn_bwd_dq_fullboard_kernel<kUseQkn, kHasQnorm>
                <<<grid, block, FULL_BWD_DQ_SMEM_BYTES, stream>>>(
                    qkv_ptr, freqs_ptr, qw_ptr, kw_ptr, pos_ptr, cu_ptr,
                    o_ptr, do_ptr, lse_ptr, gqn2_ptr, delta_ptr,
                    grad_qkv_ptr, grad_freqs_ptr, grad_qw_ptr,
                    T, H, W, inv_W, norm_batch, eps, scale_log2, scale);
        } else {
            const int num_qblocks = (max_seqlen + BLOCK_M_TILED - 1) / BLOCK_M_TILED;
            const dim3 grid(
                static_cast<uint32_t>(num_seqs) * static_cast<uint32_t>(num_qblocks),
                static_cast<uint32_t>(H));
            const dim3 block(NT_TILED);
            _fused_rope_attn_bwd_dq_tiled_kernel<kUseQkn, kHasQnorm><<<grid, block, 0, stream>>>(
                qkv_ptr, freqs_ptr, qw_ptr, kw_ptr, pos_ptr, cu_ptr,
                o_ptr, do_ptr, lse_ptr, gqn2_ptr, delta_ptr,
                grad_qkv_ptr, grad_freqs_ptr, grad_qw_ptr,
                T, H, W, inv_W, norm_batch, num_qblocks, eps, scale_log2, scale);
        }
    };

    if (use_qk_norm) {
        if (has_qnorm_grad) {
            dispatch_dq(std::true_type{}, std::true_type{});
        } else {
            dispatch_dq(std::true_type{}, std::false_type{});
        }
    } else {
        if (has_qnorm_grad) {
            dispatch_dq(std::false_type{}, std::true_type{});
        } else {
            dispatch_dq(std::false_type{}, std::false_type{});
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    // Pass 2: Transposed dKV + K RoPE/QKN backward (ordered after Pass 1 on stream)
    auto dispatch_dkv = [&](auto use_qkn_tag, auto has_knorm_tag) {
        constexpr bool kUseQkn = decltype(use_qkn_tag)::value;
        constexpr bool kHasKnorm = decltype(has_knorm_tag)::value;
        if (use_fullboard) {
            constexpr int kTag = 20 + (kUseQkn ? 2 : 0) + (kHasKnorm ? 1 : 0);
            configure_smem_for_kernel<kTag>(
                &_fused_rope_attn_bwd_dkv_fullboard_kernel<kUseQkn, kHasKnorm>,
                dev_idx,
                FULL_BWD_DKV_SMEM_BYTES);
            const dim3 grid(static_cast<uint32_t>(num_seqs) * static_cast<uint32_t>(H));
            const dim3 block(NT_FULL);
            _fused_rope_attn_bwd_dkv_fullboard_kernel<kUseQkn, kHasKnorm>
                <<<grid, block, FULL_BWD_DKV_SMEM_BYTES, stream>>>(
                    qkv_ptr, freqs_ptr, qw_ptr, kw_ptr, pos_ptr, cu_ptr,
                    do_ptr, lse_ptr, delta_ptr, gkn2_ptr,
                    grad_qkv_ptr, grad_freqs_ptr, grad_kw_ptr,
                    T, H, W, inv_W, norm_batch, eps, scale_log2, scale);
        } else {
            const int num_nblocks = (max_seqlen + BLOCK_N_TILED - 1) / BLOCK_N_TILED;
            const dim3 grid(
                static_cast<uint32_t>(num_seqs) * static_cast<uint32_t>(num_nblocks),
                static_cast<uint32_t>(H));
            const dim3 block(NT_TILED);
            _fused_rope_attn_bwd_dkv_tiled_kernel<kUseQkn, kHasKnorm><<<grid, block, 0, stream>>>(
                qkv_ptr, freqs_ptr, qw_ptr, kw_ptr, pos_ptr, cu_ptr,
                do_ptr, lse_ptr, delta_ptr, gkn2_ptr,
                grad_qkv_ptr, grad_freqs_ptr, grad_kw_ptr,
                T, H, W, inv_W, norm_batch, num_nblocks, eps, scale_log2, scale);
        }
    };

    if (use_qk_norm) {
        if (has_knorm_grad) {
            dispatch_dkv(std::true_type{}, std::true_type{});
        } else {
            dispatch_dkv(std::true_type{}, std::false_type{});
        }
    } else {
        if (has_knorm_grad) {
            dispatch_dkv(std::false_type{}, std::true_type{});
        } else {
            dispatch_dkv(std::false_type{}, std::false_type{});
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace katago_ptx
