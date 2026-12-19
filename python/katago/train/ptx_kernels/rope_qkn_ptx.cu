#include "ptx_kernels.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <type_traits>

namespace katago_ptx {
namespace {

#define KATAGO_PTX_CUDA_CHECK(call)                                          \
    do {                                                                     \
        cudaError_t err__ = (call);                                          \
        TORCH_CHECK(err__ == cudaSuccess,                                    \
                    "CUDA error in rope_qkn_ptx.cu: ",                       \
                    cudaGetErrorString(err__));                              \
    } while (0)

// ---------------------------------------------------------------------------
// Inline PTX & math primitives (sm_100a / Blackwell, CUDA 12.9)
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint4 ld_global_cs_v4_u32(const void* ptr) {
    uint4 v;
    asm("ld.global.cs.v4.b32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr));
    return v;
}

__device__ __forceinline__ void st_global_wb_v4_u32(void* ptr, uint4 v) {
    asm volatile("st.global.wb.v4.b32 [%0], {%1, %2, %3, %4};"
                 :
                 : "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
}

// Unpack two little-endian BF16 values from a 32-bit word into (even, odd) FP32.
__device__ __forceinline__ void bf16x2_to_f32x2(uint32_t u, float& f0, float& f1) {
    f0 = __uint_as_float(u << 16);
    f1 = __uint_as_float(u & 0xFFFF0000u);
}

// Pack (even, odd) FP32 values into two little-endian BF16s (round-to-nearest-even).
// PTX cvt.rn.bf16x2.f32 d, a, b places `a` in high 16 bits and `b` in low 16 bits.
__device__ __forceinline__ uint32_t f32x2_to_bf16x2(float f0, float f1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t out;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(f0), "f"(f1));
    return out;
#else
    uint32_t lo = static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(f0)));
    uint32_t hi = static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(f1)));
    return lo | (hi << 16);
#endif
}

__device__ __forceinline__ float bf16_to_f32(__nv_bfloat16 x) {
    uint16_t bits = __bfloat16_as_ushort(x);
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

__device__ __forceinline__ __nv_bfloat16 f32_to_bf16(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint16_t bits;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(bits) : "f"(x));
    return __ushort_as_bfloat16(bits);
#else
    return __float2bfloat16_rn(x);
#endif
}

// 4-thread sub-warp sum reduction (lanes {4k+0, 4k+1, 4k+2, 4k+3}).
// Must be called convergently by all 32 lanes of a warp.
__device__ __forceinline__ float subwarp4_reduce_sum(float v) {
    float tmp;
    asm volatile("shfl.sync.bfly.b32 %0, %1, 1, 0x1f, 0xffffffff;" : "=f"(tmp) : "f"(v));
    v += tmp;
    asm volatile("shfl.sync.bfly.b32 %0, %1, 2, 0x1f, 0xffffffff;" : "=f"(tmp) : "f"(v));
    v += tmp;
    return v;
}

// Reduce across the 8 sub-warps of a warp while preserving lane4 (bits 0..1).
// Must be called convergently by all 32 lanes of a warp.
__device__ __forceinline__ float warp_reduce_stride4_sum(float v) {
    float tmp;
    asm volatile("shfl.sync.bfly.b32 %0, %1, 16, 0x1f, 0xffffffff;" : "=f"(tmp) : "f"(v));
    v += tmp;
    asm volatile("shfl.sync.bfly.b32 %0, %1, 8, 0x1f, 0xffffffff;" : "=f"(tmp) : "f"(v));
    v += tmp;
    asm volatile("shfl.sync.bfly.b32 %0, %1, 4, 0x1f, 0xffffffff;" : "=f"(tmp) : "f"(v));
    v += tmp;
    return v;
}

// Full 32-lane warp sum reduction (used by generic fallback kernels).
__device__ __forceinline__ float warp_reduce_all_sum(float v) {
    float tmp;
    asm volatile("shfl.sync.bfly.b32 %0, %1, 16, 0x1f, 0xffffffff;" : "=f"(tmp) : "f"(v));
    v += tmp;
    asm volatile("shfl.sync.bfly.b32 %0, %1, 8, 0x1f, 0xffffffff;" : "=f"(tmp) : "f"(v));
    v += tmp;
    asm volatile("shfl.sync.bfly.b32 %0, %1, 4, 0x1f, 0xffffffff;" : "=f"(tmp) : "f"(v));
    v += tmp;
    asm volatile("shfl.sync.bfly.b32 %0, %1, 2, 0x1f, 0xffffffff;" : "=f"(tmp) : "f"(v));
    v += tmp;
    asm volatile("shfl.sync.bfly.b32 %0, %1, 1, 0x1f, 0xffffffff;" : "=f"(tmp) : "f"(v));
    v += tmp;
    return v;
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

static inline int get_device_sm_count(int dev_idx) {
    static std::atomic<int> cache[64] = {};
    if (dev_idx >= 0 && dev_idx < 64) {
        int val = cache[dev_idx].load(std::memory_order_relaxed);
        if (val > 0) {
            return val;
        }
        int sms = 0;
        KATAGO_PTX_CUDA_CHECK(
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev_idx));
        cache[dev_idx].store(sms, std::memory_order_relaxed);
        return sms;
    }
    int sms = 0;
    KATAGO_PTX_CUDA_CHECK(
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev_idx));
    return sms;
}

template <int KernelTag, typename KernelFn>
static inline void configure_smem_for_kernel(KernelFn fn, int dev_idx, size_t smem_bytes) {
    // Configure max SMEM carveout once per (kernel instantiation, device) so 4 CTAs/SM (fwd) and
    // 3 CTAs/SM (bwd) fit in Blackwell's 228 KB SMEM, and raise max dynamic SMEM if > 46 KB.
    static std::atomic<size_t> configured_max[64] = {};
    const size_t desired = std::max(smem_bytes, static_cast<size_t>(1));
    if (dev_idx >= 0 && dev_idx < 64) {
        size_t prev = configured_max[dev_idx].load(std::memory_order_relaxed);
        if (prev >= desired) {
            return;
        }
        KATAGO_PTX_CUDA_CHECK(cudaFuncSetAttribute(
            reinterpret_cast<const void*>(fn),
            cudaFuncAttributePreferredSharedMemoryCarveout,
            cudaSharedmemCarveoutMaxShared));
        if (smem_bytes > 46u * 1024u) {
            KATAGO_PTX_CUDA_CHECK(cudaFuncSetAttribute(
                reinterpret_cast<const void*>(fn),
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(smem_bytes)));
        }
        configured_max[dev_idx].store(desired, std::memory_order_relaxed);
    } else {
        KATAGO_PTX_CUDA_CHECK(cudaFuncSetAttribute(
            reinterpret_cast<const void*>(fn),
            cudaFuncAttributePreferredSharedMemoryCarveout,
            cudaSharedmemCarveoutMaxShared));
        if (smem_bytes > 46u * 1024u) {
            KATAGO_PTX_CUDA_CHECK(cudaFuncSetAttribute(
                reinterpret_cast<const void*>(fn),
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(smem_bytes)));
        }
    }
}

// ---------------------------------------------------------------------------
// Fast D=32, DV=32 Forward Kernel (4-thread sub-warp, 128-bit PTX I/O,
// bank-conflict-free swizzled SMEM cos/sin table)
// ---------------------------------------------------------------------------
//
// Grid:  dim3(H, num_sp)  (head fastest so all heads share L2 lines on qkv/pos)
// Block: 256 threads = 8 warps = 64 4-thread sub-warps = 64 tokens/tile.
// Each thread owns 8 BF16 elements (4 interleaved RoPE pairs) of one token-head.

constexpr int kFastBlockThreads = 256;
constexpr int kFastTokensPerTile = kFastBlockThreads / 4;  // 64
constexpr int kMaxSmemPos = 1024;                          // W <= 32 -> <= 128 KB SMEM

template <bool HAS_NORMS, bool USE_SMEM_CS>
__global__ __launch_bounds__(kFastBlockThreads, 4) void rope_qkn_fwd_packed_d32_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const float* __restrict__ freqs,
    const float* __restrict__ qw,
    const float* __restrict__ kw,
    const int32_t* __restrict__ pos,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    float* __restrict__ qn2,
    float* __restrict__ kn2,
    int T,
    int W,
    uint32_t inv_W,
    int H,
    int num_sp,
    int norm_batch,
    float eps,
    int64_t qo_sh,
    int64_t qo_ss,
    int64_t ko_sh,
    int64_t ko_ss,
    int64_t vo_sh,
    int64_t vo_ss) {
    __shared__ float s_fx[16];
    __shared__ float s_fy[16];
    __shared__ float s_qw[32];
    __shared__ float s_kw[32];
    extern __shared__ float4 cs_smem[];

    const int tid = threadIdx.x;
    const int sub_id = tid >> 2;  // 0..63
    const int lane4 = tid & 3;    // 0..3
    const int h = blockIdx.x;
    const int sp = blockIdx.y;
    const int num_pos = W * W;

    if (tid < 16) {
        const int64_t f_off = static_cast<int64_t>(h) * 32 + tid * 2;
        s_fx[tid] = freqs[f_off];
        s_fy[tid] = freqs[f_off + 1];
    }
    if (tid < 32) {
        s_qw[tid] = qw[tid];
        s_kw[tid] = kw[tid];
    }
    __syncthreads();

    if constexpr (USE_SMEM_CS) {
        // Build swizzled (num_pos, 8) float4 table in SMEM (~22.5 sincos/thread for W=19).
        // Swizzle XORs slot index by 4 on odd board_pos so consecutive tokens in a quarter-warp
        // access complementary halves (banks 0..15 vs 16..31) with zero bank conflicts.
        const int total_units = num_pos * 4;
        for (int u = tid; u < total_units; u += kFastBlockThreads) {
            const int bp = u >> 2;
            const int l4 = u & 3;
            int sx, sy;
            decode_board_xy(bp, W, inv_W, sx, sy);
            const float fx_s = static_cast<float>(sx);
            const float fy_s = static_cast<float>(sy);
            const int p0 = l4 * 4;
            float s0, c0, s1, c1, s2, c2, s3, c3;
            __sincosf(fmaf(fx_s, s_fx[p0 + 0], fy_s * s_fy[p0 + 0]), &s0, &c0);
            __sincosf(fmaf(fx_s, s_fx[p0 + 1], fy_s * s_fy[p0 + 1]), &s1, &c1);
            __sincosf(fmaf(fx_s, s_fx[p0 + 2], fy_s * s_fy[p0 + 2]), &s2, &c2);
            __sincosf(fmaf(fx_s, s_fx[p0 + 3], fy_s * s_fy[p0 + 3]), &s3, &c3);
            const int swz = (bp & 1) << 2;
            cs_smem[bp * 8 + (l4 ^ swz)] = make_float4(c0, s0, c1, s1);
            cs_smem[bp * 8 + ((l4 | 4) ^ swz)] = make_float4(c2, s2, c3, s3);
        }
        __syncthreads();
    }

    // Load thread's 8 Q/K RMSNorm weights into registers once.
    const float4 qw_a = reinterpret_cast<const float4*>(s_qw)[lane4 * 2 + 0];
    const float4 qw_b = reinterpret_cast<const float4*>(s_qw)[lane4 * 2 + 1];
    const float4 kw_a = reinterpret_cast<const float4*>(s_kw)[lane4 * 2 + 0];
    const float4 kw_b = reinterpret_cast<const float4*>(s_kw)[lane4 * 2 + 1];

    const int num_tiles = (T + kFastTokensPerTile - 1) / kFastTokensPerTile;
    const int base_tiles = num_tiles / num_sp;
    const int rem = num_tiles % num_sp;
    const int tile_start = sp * base_tiles + (sp < rem ? sp : rem);
    const int tile_end = tile_start + base_tiles + (sp < rem ? 1 : 0);

    const int64_t C = static_cast<int64_t>(H) * 96;
    const int64_t hd_off = static_cast<int64_t>(H) * 32;
    const __nv_bfloat16* qkv_q_base = qkv + static_cast<int64_t>(h) * 32 + lane4 * 8;
    const __nv_bfloat16* qkv_k_base = qkv_q_base + hd_off;
    const __nv_bfloat16* qkv_v_base = qkv_q_base + 2 * hd_off;

    __nv_bfloat16* qo_base = q_out + static_cast<int64_t>(h) * qo_sh + lane4 * 8;
    __nv_bfloat16* ko_base = k_out + static_cast<int64_t>(h) * ko_sh + lane4 * 8;
    __nv_bfloat16* vo_base = v_out + static_cast<int64_t>(h) * vo_sh + lane4 * 8;

    for (int tile = tile_start; tile < tile_end; ++tile) {
        const int s = tile * kFastTokensPerTile + sub_id;
        const bool valid = (s < T);

        const int board_pos = valid ? pos[s] : 0;
        int norm_board = norm_batch;
        if constexpr (HAS_NORMS) {
            norm_board = valid ? pos[static_cast<int64_t>(T) + s] : norm_batch;
        }
        const bool n_ok =
            HAS_NORMS && valid && (static_cast<uint32_t>(norm_board) < static_cast<uint32_t>(norm_batch));

        // Issue Q, K, V 128-bit streaming loads together to maximize MLP/HBM saturation.
        const int64_t s_c = static_cast<int64_t>(s) * C;
        uint4 q_raw = make_uint4(0u, 0u, 0u, 0u);
        uint4 k_raw = make_uint4(0u, 0u, 0u, 0u);
        uint4 v_raw = make_uint4(0u, 0u, 0u, 0u);
        if (valid) {
            q_raw = ld_global_cs_v4_u32(qkv_q_base + s_c);
            k_raw = ld_global_cs_v4_u32(qkv_k_base + s_c);
            v_raw = ld_global_cs_v4_u32(qkv_v_base + s_c);
        }

        // Load/compute cos & sin for this thread's 4 pairs while QKV loads are in flight.
        float c0, sn0, c1, sn1, c2, sn2, c3, sn3;
        if constexpr (USE_SMEM_CS) {
            const int swz = (board_pos & 1) << 2;
            const float4 cs01 = cs_smem[board_pos * 8 + (lane4 ^ swz)];
            const float4 cs23 = cs_smem[board_pos * 8 + ((lane4 | 4) ^ swz)];
            c0 = cs01.x;
            sn0 = cs01.y;
            c1 = cs01.z;
            sn1 = cs01.w;
            c2 = cs23.x;
            sn2 = cs23.y;
            c3 = cs23.z;
            sn3 = cs23.w;
        } else {
            int sx, sy;
            decode_board_xy(board_pos, W, inv_W, sx, sy);
            const float fx_s = static_cast<float>(sx);
            const float fy_s = static_cast<float>(sy);
            const int p0 = lane4 * 4;
            __sincosf(fmaf(fx_s, s_fx[p0 + 0], fy_s * s_fy[p0 + 0]), &sn0, &c0);
            __sincosf(fmaf(fx_s, s_fx[p0 + 1], fy_s * s_fy[p0 + 1]), &sn1, &c1);
            __sincosf(fmaf(fx_s, s_fx[p0 + 2], fy_s * s_fy[p0 + 2]), &sn2, &c2);
            __sincosf(fmaf(fx_s, s_fx[p0 + 3], fy_s * s_fy[p0 + 3]), &sn3, &c3);
        }

        // V pass-through (raw BF16 bits, zero conversion).
        if (valid) {
            st_global_wb_v4_u32(vo_base + static_cast<int64_t>(s) * vo_ss, v_raw);
        }

        // --- Q: RMSNorm + RoPE + optional squared output norm ---
        {
            float x0_0, x1_0, x0_1, x1_1, x0_2, x1_2, x0_3, x1_3;
            bf16x2_to_f32x2(q_raw.x, x0_0, x1_0);
            bf16x2_to_f32x2(q_raw.y, x0_1, x1_1);
            bf16x2_to_f32x2(q_raw.z, x0_2, x1_2);
            bf16x2_to_f32x2(q_raw.w, x0_3, x1_3);

            float sum_x2 = x0_0 * x0_0;
            sum_x2 = fmaf(x1_0, x1_0, sum_x2);
            sum_x2 = fmaf(x0_1, x0_1, sum_x2);
            sum_x2 = fmaf(x1_1, x1_1, sum_x2);
            sum_x2 = fmaf(x0_2, x0_2, sum_x2);
            sum_x2 = fmaf(x1_2, x1_2, sum_x2);
            sum_x2 = fmaf(x0_3, x0_3, sum_x2);
            sum_x2 = fmaf(x1_3, x1_3, sum_x2);
            sum_x2 = subwarp4_reduce_sum(sum_x2);

            const float n = valid ? rsqrtf(fmaf(sum_x2, 0.03125f, eps)) : 0.0f;

            const float y0_0 = (fmaf(x0_0, c0, -x1_0 * sn0) * n) * qw_a.x;
            const float y1_0 = (fmaf(x0_0, sn0, x1_0 * c0) * n) * qw_a.y;
            const float y0_1 = (fmaf(x0_1, c1, -x1_1 * sn1) * n) * qw_a.z;
            const float y1_1 = (fmaf(x0_1, sn1, x1_1 * c1) * n) * qw_a.w;
            const float y0_2 = (fmaf(x0_2, c2, -x1_2 * sn2) * n) * qw_b.x;
            const float y1_2 = (fmaf(x0_2, sn2, x1_2 * c2) * n) * qw_b.y;
            const float y0_3 = (fmaf(x0_3, c3, -x1_3 * sn3) * n) * qw_b.z;
            const float y1_3 = (fmaf(x0_3, sn3, x1_3 * c3) * n) * qw_b.w;

            uint4 out_raw;
            out_raw.x = f32x2_to_bf16x2(y0_0, y1_0);
            out_raw.y = f32x2_to_bf16x2(y0_1, y1_1);
            out_raw.z = f32x2_to_bf16x2(y0_2, y1_2);
            out_raw.w = f32x2_to_bf16x2(y0_3, y1_3);
            if (valid) {
                st_global_wb_v4_u32(qo_base + static_cast<int64_t>(s) * qo_ss, out_raw);
            }

            if constexpr (HAS_NORMS) {
                float y2 = y0_0 * y0_0;
                y2 = fmaf(y1_0, y1_0, y2);
                y2 = fmaf(y0_1, y0_1, y2);
                y2 = fmaf(y1_1, y1_1, y2);
                y2 = fmaf(y0_2, y0_2, y2);
                y2 = fmaf(y1_2, y1_2, y2);
                y2 = fmaf(y0_3, y0_3, y2);
                y2 = fmaf(y1_3, y1_3, y2);
                y2 = subwarp4_reduce_sum(y2);
                if (n_ok && lane4 == 0) {
                    const int64_t n_off =
                        (static_cast<int64_t>(norm_board) * H + h) * num_pos + board_pos;
                    qn2[n_off] = y2;
                }
            }
        }

        // --- K: RMSNorm + RoPE + optional squared output norm ---
        {
            float x0_0, x1_0, x0_1, x1_1, x0_2, x1_2, x0_3, x1_3;
            bf16x2_to_f32x2(k_raw.x, x0_0, x1_0);
            bf16x2_to_f32x2(k_raw.y, x0_1, x1_1);
            bf16x2_to_f32x2(k_raw.z, x0_2, x1_2);
            bf16x2_to_f32x2(k_raw.w, x0_3, x1_3);

            float sum_x2 = x0_0 * x0_0;
            sum_x2 = fmaf(x1_0, x1_0, sum_x2);
            sum_x2 = fmaf(x0_1, x0_1, sum_x2);
            sum_x2 = fmaf(x1_1, x1_1, sum_x2);
            sum_x2 = fmaf(x0_2, x0_2, sum_x2);
            sum_x2 = fmaf(x1_2, x1_2, sum_x2);
            sum_x2 = fmaf(x0_3, x0_3, sum_x2);
            sum_x2 = fmaf(x1_3, x1_3, sum_x2);
            sum_x2 = subwarp4_reduce_sum(sum_x2);

            const float n = valid ? rsqrtf(fmaf(sum_x2, 0.03125f, eps)) : 0.0f;

            const float y0_0 = (fmaf(x0_0, c0, -x1_0 * sn0) * n) * kw_a.x;
            const float y1_0 = (fmaf(x0_0, sn0, x1_0 * c0) * n) * kw_a.y;
            const float y0_1 = (fmaf(x0_1, c1, -x1_1 * sn1) * n) * kw_a.z;
            const float y1_1 = (fmaf(x0_1, sn1, x1_1 * c1) * n) * kw_a.w;
            const float y0_2 = (fmaf(x0_2, c2, -x1_2 * sn2) * n) * kw_b.x;
            const float y1_2 = (fmaf(x0_2, sn2, x1_2 * c2) * n) * kw_b.y;
            const float y0_3 = (fmaf(x0_3, c3, -x1_3 * sn3) * n) * kw_b.z;
            const float y1_3 = (fmaf(x0_3, sn3, x1_3 * c3) * n) * kw_b.w;

            uint4 out_raw;
            out_raw.x = f32x2_to_bf16x2(y0_0, y1_0);
            out_raw.y = f32x2_to_bf16x2(y0_1, y1_1);
            out_raw.z = f32x2_to_bf16x2(y0_2, y1_2);
            out_raw.w = f32x2_to_bf16x2(y0_3, y1_3);
            if (valid) {
                st_global_wb_v4_u32(ko_base + static_cast<int64_t>(s) * ko_ss, out_raw);
            }

            if constexpr (HAS_NORMS) {
                float y2 = y0_0 * y0_0;
                y2 = fmaf(y1_0, y1_0, y2);
                y2 = fmaf(y0_1, y0_1, y2);
                y2 = fmaf(y1_1, y1_1, y2);
                y2 = fmaf(y0_2, y0_2, y2);
                y2 = fmaf(y1_2, y1_2, y2);
                y2 = fmaf(y0_3, y0_3, y2);
                y2 = fmaf(y1_3, y1_3, y2);
                y2 = subwarp4_reduce_sum(y2);
                if (n_ok && lane4 == 0) {
                    const int64_t n_off =
                        (static_cast<int64_t>(norm_board) * H + h) * num_pos + board_pos;
                    kn2[n_off] = y2;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Fast D=32, DV=32 Backward Kernel + Deterministic 2-Stage Reduction
// ---------------------------------------------------------------------------
//
// Exact orthogonal cancellation per (h, s):
//   r = R(theta) x,  n = rsqrt(mean(x^2) + eps)
//   if HAS_NORMS && norm_board < NB: g += (2 * gn * n) * (w * r)
//   dw += g * r * n
//   gw = g * w
//   dtheta = n * (gw1 * r0 - gw0 * r1)
//   u = R(theta)^T gw
//   coef = (n^3 / D) * sum(u * x)
//   gx = n * u - coef * x
//   gfx += dtheta * s_x,  gfy += dtheta * s_y

template <bool HAS_NORMS>
__device__ __forceinline__ void bwd_d32_qk_branch(
    const uint4 g_raw,
    const uint4 x_raw,
    const float (&c)[4],
    const float (&sn)[4],
    const float4 w_a,
    const float4 w_b,
    const float s_x,
    const float s_y,
    const float eps,
    const bool valid,
    const bool apply_norm_grad,
    const float gn_val,
    float (&dw0)[4],
    float (&dw1)[4],
    float (&gfx)[4],
    float (&gfy)[4],
    uint4& gx_raw_out) {
    float x0[4], x1[4];
    bf16x2_to_f32x2(x_raw.x, x0[0], x1[0]);
    bf16x2_to_f32x2(x_raw.y, x0[1], x1[1]);
    bf16x2_to_f32x2(x_raw.z, x0[2], x1[2]);
    bf16x2_to_f32x2(x_raw.w, x0[3], x1[3]);

    float sum_x2 = x0[0] * x0[0];
    sum_x2 = fmaf(x1[0], x1[0], sum_x2);
    sum_x2 = fmaf(x0[1], x0[1], sum_x2);
    sum_x2 = fmaf(x1[1], x1[1], sum_x2);
    sum_x2 = fmaf(x0[2], x0[2], sum_x2);
    sum_x2 = fmaf(x1[2], x1[2], sum_x2);
    sum_x2 = fmaf(x0[3], x0[3], sum_x2);
    sum_x2 = fmaf(x1[3], x1[3], sum_x2);
    sum_x2 = subwarp4_reduce_sum(sum_x2);

    const float n = valid ? rsqrtf(fmaf(sum_x2, 0.03125f, eps)) : 0.0f;
    const float s_gn = (HAS_NORMS && apply_norm_grad) ? (2.0f * gn_val * n) : 0.0f;

    float g0[4], g1[4];
    bf16x2_to_f32x2(g_raw.x, g0[0], g1[0]);
    bf16x2_to_f32x2(g_raw.y, g0[1], g1[1]);
    bf16x2_to_f32x2(g_raw.z, g0[2], g1[2]);
    bf16x2_to_f32x2(g_raw.w, g0[3], g1[3]);

    const float w0[4] = {w_a.x, w_a.z, w_b.x, w_b.z};
    const float w1[4] = {w_a.y, w_a.w, w_b.y, w_b.w};

    float dot_ux = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float r0 = fmaf(x0[k], c[k], -x1[k] * sn[k]);
        const float r1 = fmaf(x0[k], sn[k], x1[k] * c[k]);
        float gk0 = g0[k];
        float gk1 = g1[k];
        if constexpr (HAS_NORMS) {
            if (apply_norm_grad) {
                gk0 = fmaf(s_gn * r0, w0[k], gk0);
                gk1 = fmaf(s_gn * r1, w1[k], gk1);
            }
        }
        dw0[k] = fmaf(gk0 * r0, n, dw0[k]);
        dw1[k] = fmaf(gk1 * r1, n, dw1[k]);

        const float gw0 = gk0 * w0[k];
        const float gw1 = gk1 * w1[k];
        const float dt = n * fmaf(gw1, r0, -gw0 * r1);
        gfx[k] = fmaf(dt, s_x, gfx[k]);
        gfy[k] = fmaf(dt, s_y, gfy[k]);

        // Overwrite g0/g1 arrays in-place with u0/u1 to keep register pressure minimal.
        const float u0 = fmaf(gw0, c[k], gw1 * sn[k]);
        const float u1 = fmaf(gw1, c[k], -gw0 * sn[k]);
        g0[k] = u0;
        g1[k] = u1;
        dot_ux = fmaf(u0, x0[k], fmaf(u1, x1[k], dot_ux));
    }

    dot_ux = subwarp4_reduce_sum(dot_ux);
    const float coef = (n * n * n) * (dot_ux * 0.03125f);

    gx_raw_out.x = f32x2_to_bf16x2(fmaf(n, g0[0], -coef * x0[0]), fmaf(n, g1[0], -coef * x1[0]));
    gx_raw_out.y = f32x2_to_bf16x2(fmaf(n, g0[1], -coef * x0[1]), fmaf(n, g1[1], -coef * x1[1]));
    gx_raw_out.z = f32x2_to_bf16x2(fmaf(n, g0[2], -coef * x0[2]), fmaf(n, g1[2], -coef * x1[2]));
    gx_raw_out.w = f32x2_to_bf16x2(fmaf(n, g0[3], -coef * x0[3]), fmaf(n, g1[3], -coef * x1[3]));
}

template <bool HAS_NORMS, bool USE_SMEM_CS>
__global__ __launch_bounds__(kFastBlockThreads, 3) void rope_qkn_bwd_packed_d32_kernel(
    const __nv_bfloat16* __restrict__ gq,
    const __nv_bfloat16* __restrict__ gk,
    const __nv_bfloat16* __restrict__ gv,
    const float* __restrict__ gqn2,
    const float* __restrict__ gkn2,
    const __nv_bfloat16* __restrict__ qkv,
    const float* __restrict__ freqs,
    const float* __restrict__ qw,
    const float* __restrict__ kw,
    const int32_t* __restrict__ pos,
    __nv_bfloat16* __restrict__ grad_qkv,
    float* __restrict__ partials,
    int T,
    int W,
    uint32_t inv_W,
    int H,
    int num_sp,
    int norm_batch,
    float eps,
    int64_t gq_sh,
    int64_t gq_ss,
    int64_t gk_sh,
    int64_t gk_ss,
    int64_t gv_sh,
    int64_t gv_ss) {
    __shared__ float s_fx[16];
    __shared__ float s_fy[16];
    __shared__ float s_qw[32];
    __shared__ float s_kw[32];
    // Dynamic SMEM holds swizzled cs_smem[num_pos * 8] during the token loop,
    // and is reused (after __syncthreads) as red_smem[8][96] (3072 B) for block reduction.
    extern __shared__ float4 dyn_smem[];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;  // 0..7
    const int lane_id = tid & 31;  // 0..31
    const int sub_id = tid >> 2;   // 0..63
    const int lane4 = tid & 3;     // 0..3
    const int h = blockIdx.x;
    const int sp = blockIdx.y;
    const int num_pos = W * W;

    if (tid < 16) {
        const int64_t f_off = static_cast<int64_t>(h) * 32 + tid * 2;
        s_fx[tid] = freqs[f_off];
        s_fy[tid] = freqs[f_off + 1];
    }
    if (tid < 32) {
        s_qw[tid] = qw[tid];
        s_kw[tid] = kw[tid];
    }
    __syncthreads();

    if constexpr (USE_SMEM_CS) {
        const int total_units = num_pos * 4;
        for (int u = tid; u < total_units; u += kFastBlockThreads) {
            const int bp = u >> 2;
            const int l4 = u & 3;
            int sx, sy;
            decode_board_xy(bp, W, inv_W, sx, sy);
            const float fx_s = static_cast<float>(sx);
            const float fy_s = static_cast<float>(sy);
            const int p0 = l4 * 4;
            float s0, c0, s1, c1, s2, c2, s3, c3;
            __sincosf(fmaf(fx_s, s_fx[p0 + 0], fy_s * s_fy[p0 + 0]), &s0, &c0);
            __sincosf(fmaf(fx_s, s_fx[p0 + 1], fy_s * s_fy[p0 + 1]), &s1, &c1);
            __sincosf(fmaf(fx_s, s_fx[p0 + 2], fy_s * s_fy[p0 + 2]), &s2, &c2);
            __sincosf(fmaf(fx_s, s_fx[p0 + 3], fy_s * s_fy[p0 + 3]), &s3, &c3);
            const int swz = (bp & 1) << 2;
            dyn_smem[bp * 8 + (l4 ^ swz)] = make_float4(c0, s0, c1, s1);
            dyn_smem[bp * 8 + ((l4 | 4) ^ swz)] = make_float4(c2, s2, c3, s3);
        }
        __syncthreads();
    }

    const int num_tiles = (T + kFastTokensPerTile - 1) / kFastTokensPerTile;
    const int base_tiles = num_tiles / num_sp;
    const int rem = num_tiles % num_sp;
    const int tile_start = sp * base_tiles + (sp < rem ? sp : rem);
    const int tile_end = tile_start + base_tiles + (sp < rem ? 1 : 0);

    const int64_t C = static_cast<int64_t>(H) * 96;
    const int64_t hd_off = static_cast<int64_t>(H) * 32;
    const int64_t head_lane_off = static_cast<int64_t>(h) * 32 + lane4 * 8;

    const __nv_bfloat16* qkv_q_base = qkv + head_lane_off;
    __nv_bfloat16* grad_qkv_q_base = grad_qkv + head_lane_off;

    float gfx[4] = {0.f, 0.f, 0.f, 0.f};
    float gfy[4] = {0.f, 0.f, 0.f, 0.f};
    float dqw0[4] = {0.f, 0.f, 0.f, 0.f};
    float dqw1[4] = {0.f, 0.f, 0.f, 0.f};
    float dkw0[4] = {0.f, 0.f, 0.f, 0.f};
    float dkw1[4] = {0.f, 0.f, 0.f, 0.f};

    for (int tile = tile_start; tile < tile_end; ++tile) {
        const int s = tile * kFastTokensPerTile + sub_id;
        const bool valid = (s < T);

        const int board_pos = valid ? pos[s] : 0;
        int sx_i, sy_i;
        decode_board_xy(board_pos, W, inv_W, sx_i, sy_i);
        const float s_x = valid ? static_cast<float>(sx_i) : 0.0f;
        const float s_y = valid ? static_cast<float>(sy_i) : 0.0f;

        bool n_ok = false;
        unsigned int warp_has_norm = 0u;
        int64_t n_off = 0;
        if constexpr (HAS_NORMS) {
            const int norm_board = valid ? pos[static_cast<int64_t>(T) + s] : norm_batch;
            n_ok = valid && (static_cast<uint32_t>(norm_board) < static_cast<uint32_t>(norm_batch));
            warp_has_norm = __ballot_sync(0xffffffffu, n_ok);
            if (warp_has_norm != 0u) {
                n_off = (static_cast<int64_t>(norm_board) * H + h) * num_pos + board_pos;
            }
        }

        // Load/compute cos & sin for this thread's 4 pairs.
        float c[4], sn[4];
        if constexpr (USE_SMEM_CS) {
            const int swz = (board_pos & 1) << 2;
            const float4 cs01 = dyn_smem[board_pos * 8 + (lane4 ^ swz)];
            const float4 cs23 = dyn_smem[board_pos * 8 + ((lane4 | 4) ^ swz)];
            c[0] = cs01.x;
            sn[0] = cs01.y;
            c[1] = cs01.z;
            sn[1] = cs01.w;
            c[2] = cs23.x;
            sn[2] = cs23.y;
            c[3] = cs23.z;
            sn[3] = cs23.w;
        } else {
            const int p0 = lane4 * 4;
            __sincosf(fmaf(s_x, s_fx[p0 + 0], s_y * s_fy[p0 + 0]), &sn[0], &c[0]);
            __sincosf(fmaf(s_x, s_fx[p0 + 1], s_y * s_fy[p0 + 1]), &sn[1], &c[1]);
            __sincosf(fmaf(s_x, s_fx[p0 + 2], s_y * s_fy[p0 + 2]), &sn[2], &c[2]);
            __sincosf(fmaf(s_x, s_fx[p0 + 3], s_y * s_fy[p0 + 3]), &sn[3], &c[3]);
        }

        const int64_t s_c = static_cast<int64_t>(s) * C;

        // --- Q backward ---
        {
            uint4 g_raw = make_uint4(0u, 0u, 0u, 0u);
            uint4 x_raw = make_uint4(0u, 0u, 0u, 0u);
            if (valid) {
                const __nv_bfloat16* gq_ptr =
                    gq + static_cast<int64_t>(h) * gq_sh + static_cast<int64_t>(s) * gq_ss + lane4 * 8;
                g_raw = ld_global_cs_v4_u32(gq_ptr);
                x_raw = ld_global_cs_v4_u32(qkv_q_base + s_c);
            }
            const float4 qw_a = reinterpret_cast<const float4*>(s_qw)[lane4 * 2 + 0];
            const float4 qw_b = reinterpret_cast<const float4*>(s_qw)[lane4 * 2 + 1];

            const bool apply_q_norm = HAS_NORMS && (warp_has_norm != 0u) && (gqn2 != nullptr);
            float gn_q = 0.0f;
            if constexpr (HAS_NORMS) {
                if (apply_q_norm && n_ok) {
                    gn_q = gqn2[n_off];
                }
            }

            uint4 gx_raw;
            bwd_d32_qk_branch<HAS_NORMS>(
                g_raw, x_raw, c, sn, qw_a, qw_b, s_x, s_y, eps, valid, apply_q_norm, gn_q,
                dqw0, dqw1, gfx, gfy, gx_raw);
            if (valid) {
                st_global_wb_v4_u32(grad_qkv_q_base + s_c, gx_raw);
            }
        }

        // --- K backward (overlap V load while K computes) ---
        {
            uint4 g_raw = make_uint4(0u, 0u, 0u, 0u);
            uint4 x_raw = make_uint4(0u, 0u, 0u, 0u);
            uint4 gv_raw = make_uint4(0u, 0u, 0u, 0u);
            if (valid) {
                const __nv_bfloat16* gk_ptr =
                    gk + static_cast<int64_t>(h) * gk_sh + static_cast<int64_t>(s) * gk_ss + lane4 * 8;
                const __nv_bfloat16* gv_ptr =
                    gv + static_cast<int64_t>(h) * gv_sh + static_cast<int64_t>(s) * gv_ss + lane4 * 8;
                g_raw = ld_global_cs_v4_u32(gk_ptr);
                x_raw = ld_global_cs_v4_u32(qkv_q_base + hd_off + s_c);
                gv_raw = ld_global_cs_v4_u32(gv_ptr);
            }
            const float4 kw_a = reinterpret_cast<const float4*>(s_kw)[lane4 * 2 + 0];
            const float4 kw_b = reinterpret_cast<const float4*>(s_kw)[lane4 * 2 + 1];

            const bool apply_k_norm = HAS_NORMS && (warp_has_norm != 0u) && (gkn2 != nullptr);
            float gn_k = 0.0f;
            if constexpr (HAS_NORMS) {
                if (apply_k_norm && n_ok) {
                    gn_k = gkn2[n_off];
                }
            }

            uint4 gx_raw;
            bwd_d32_qk_branch<HAS_NORMS>(
                g_raw, x_raw, c, sn, kw_a, kw_b, s_x, s_y, eps, valid, apply_k_norm, gn_k,
                dkw0, dkw1, gfx, gfy, gx_raw);
            if (valid) {
                st_global_wb_v4_u32(grad_qkv_q_base + hd_off + s_c, gx_raw);
                st_global_wb_v4_u32(grad_qkv_q_base + 2 * hd_off + s_c, gv_raw);
            }
        }
    }

    // Intra-warp reduction across the 8 sub-warps (preserves lane4 = 0..3).
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        gfx[k] = warp_reduce_stride4_sum(gfx[k]);
        gfy[k] = warp_reduce_stride4_sum(gfy[k]);
        dqw0[k] = warp_reduce_stride4_sum(dqw0[k]);
        dqw1[k] = warp_reduce_stride4_sum(dqw1[k]);
        dkw0[k] = warp_reduce_stride4_sum(dkw0[k]);
        dkw1[k] = warp_reduce_stride4_sum(dkw1[k]);
    }

    // Ensure all warps finished reading dyn_smem (cs_smem) before reusing it for reduction.
    __syncthreads();
    float* red_smem = reinterpret_cast<float*>(dyn_smem);

    if (lane_id < 4) {
        float* dst = red_smem + warp_id * 96;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int p = lane4 * 4 + k;
            dst[0 + 2 * p] = gfx[k];
            dst[0 + 2 * p + 1] = gfy[k];
            dst[32 + 2 * p] = dqw0[k];
            dst[32 + 2 * p + 1] = dqw1[k];
            dst[64 + 2 * p] = dkw0[k];
            dst[64 + 2 * p + 1] = dkw1[k];
        }
    }
    __syncthreads();

    // Reduce across 8 warps and store to compact (H, num_sp, 96) L2-resident partials buffer.
    if (tid < 96) {
        float acc = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            acc += red_smem[w * 96 + tid];
        }
        const int64_t slot = static_cast<int64_t>(h) * num_sp + sp;
        partials[slot * 96 + tid] = acc;
    }
}

// Deterministic stage-2 reduction of (H, num_sp, 96) partials -> grad_freqs, grad_qw, grad_kw.
// Grid: H + 2 blocks, Block: 128 threads (4 warps x 32 lanes).
__global__ __launch_bounds__(128) void rope_qkn_bwd_reduce_d32_kernel(
    const float* __restrict__ partials,
    float* __restrict__ grad_freqs,
    float* __restrict__ grad_qw,
    float* __restrict__ grad_kw,
    int H,
    int num_sp) {
    __shared__ float smem[4][32];
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int row = tid >> 5;  // 0..3
    const int col = tid & 31;  // 0..31

    if (bid < H) {
        const int h = bid;
        const float* base = partials + static_cast<int64_t>(h) * num_sp * 96 + col;
        float acc = 0.0f;
        for (int sp = row; sp < num_sp; sp += 4) {
            acc += base[static_cast<int64_t>(sp) * 96];
        }
        smem[row][col] = acc;
        __syncthreads();
        if (row == 0) {
            grad_freqs[static_cast<int64_t>(h) * 32 + col] =
                smem[0][col] + smem[1][col] + smem[2][col] + smem[3][col];
        }
    } else if (bid == H) {
        const int total_slots = H * num_sp;
        const float* base = partials + 32 + col;
        float acc = 0.0f;
        for (int slot = row; slot < total_slots; slot += 4) {
            acc += base[static_cast<int64_t>(slot) * 96];
        }
        smem[row][col] = acc;
        __syncthreads();
        if (row == 0) {
            grad_qw[col] = smem[0][col] + smem[1][col] + smem[2][col] + smem[3][col];
        }
    } else {
        const int total_slots = H * num_sp;
        const float* base = partials + 64 + col;
        float acc = 0.0f;
        for (int slot = row; slot < total_slots; slot += 4) {
            acc += base[static_cast<int64_t>(slot) * 96];
        }
        smem[row][col] = acc;
        __syncthreads();
        if (row == 0) {
            grad_kw[col] = smem[0][col] + smem[1][col] + smem[2][col] + smem[3][col];
        }
    }
}

// ---------------------------------------------------------------------------
// Generic Fallback Kernels (arbitrary even D >= 2, DV >= 1, arbitrary alignment)
// ---------------------------------------------------------------------------

template <bool HAS_NORMS>
__global__ void rope_qkn_fwd_packed_generic_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const float* __restrict__ freqs,
    const float* __restrict__ qw,
    const float* __restrict__ kw,
    const int32_t* __restrict__ pos,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    float* __restrict__ qn2,
    float* __restrict__ kn2,
    int T,
    int W,
    uint32_t inv_W,
    int H,
    int D,
    int DV,
    int norm_batch,
    float eps,
    int64_t qo_sh,
    int64_t qo_ss,
    int64_t ko_sh,
    int64_t ko_ss,
    int64_t vo_sh,
    int64_t vo_ss) {
    // 1 warp per (h, s) token-head; 4 warps (128 threads) per block.
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h = blockIdx.x;
    const int s = blockIdx.y * 4 + warp_in_block;
    if (s >= T) {
        return;
    }

    const int P = D / 2;
    const int64_t C = static_cast<int64_t>(2 * H * D + H * DV);
    const int num_pos = W * W;
    const float inv_d = 1.0f / static_cast<float>(D);

    const int board_pos = pos[s];
    int sx_i, sy_i;
    decode_board_xy(board_pos, W, inv_W, sx_i, sy_i);
    const float s_x = static_cast<float>(sx_i);
    const float s_y = static_cast<float>(sy_i);

    int norm_board = norm_batch;
    if constexpr (HAS_NORMS) {
        norm_board = pos[static_cast<int64_t>(T) + s];
    }
    const bool n_ok =
        HAS_NORMS && (static_cast<uint32_t>(norm_board) < static_cast<uint32_t>(norm_batch));

    const float* freq_h = freqs + static_cast<int64_t>(h) * D;
    const __nv_bfloat16* qkv_s = qkv + static_cast<int64_t>(s) * C;

    // --- Q ---
    {
        const __nv_bfloat16* x_ptr = qkv_s + static_cast<int64_t>(h) * D;
        __nv_bfloat16* o_ptr = q_out + static_cast<int64_t>(h) * qo_sh + static_cast<int64_t>(s) * qo_ss;

        float sum_x2 = 0.0f;
        for (int p = lane; p < P; p += 32) {
            const float x0 = bf16_to_f32(x_ptr[2 * p]);
            const float x1 = bf16_to_f32(x_ptr[2 * p + 1]);
            sum_x2 = fmaf(x0, x0, fmaf(x1, x1, sum_x2));
        }
        sum_x2 = warp_reduce_all_sum(sum_x2);
        const float n = rsqrtf(fmaf(sum_x2, inv_d, eps));

        float sum_y2 = 0.0f;
        for (int p = lane; p < P; p += 32) {
            const float x0 = bf16_to_f32(x_ptr[2 * p]);
            const float x1 = bf16_to_f32(x_ptr[2 * p + 1]);
            float sn, c;
            __sincosf(fmaf(s_x, freq_h[2 * p], s_y * freq_h[2 * p + 1]), &sn, &c);
            const float y0 = (fmaf(x0, c, -x1 * sn) * n) * qw[2 * p];
            const float y1 = (fmaf(x0, sn, x1 * c) * n) * qw[2 * p + 1];
            o_ptr[2 * p] = f32_to_bf16(y0);
            o_ptr[2 * p + 1] = f32_to_bf16(y1);
            if constexpr (HAS_NORMS) {
                sum_y2 = fmaf(y0, y0, fmaf(y1, y1, sum_y2));
            }
        }
        if constexpr (HAS_NORMS) {
            sum_y2 = warp_reduce_all_sum(sum_y2);
            if (n_ok && lane == 0) {
                qn2[(static_cast<int64_t>(norm_board) * H + h) * num_pos + board_pos] = sum_y2;
            }
        }
    }

    // --- K ---
    {
        const __nv_bfloat16* x_ptr = qkv_s + static_cast<int64_t>(H + h) * D;
        __nv_bfloat16* o_ptr = k_out + static_cast<int64_t>(h) * ko_sh + static_cast<int64_t>(s) * ko_ss;

        float sum_x2 = 0.0f;
        for (int p = lane; p < P; p += 32) {
            const float x0 = bf16_to_f32(x_ptr[2 * p]);
            const float x1 = bf16_to_f32(x_ptr[2 * p + 1]);
            sum_x2 = fmaf(x0, x0, fmaf(x1, x1, sum_x2));
        }
        sum_x2 = warp_reduce_all_sum(sum_x2);
        const float n = rsqrtf(fmaf(sum_x2, inv_d, eps));

        float sum_y2 = 0.0f;
        for (int p = lane; p < P; p += 32) {
            const float x0 = bf16_to_f32(x_ptr[2 * p]);
            const float x1 = bf16_to_f32(x_ptr[2 * p + 1]);
            float sn, c;
            __sincosf(fmaf(s_x, freq_h[2 * p], s_y * freq_h[2 * p + 1]), &sn, &c);
            const float y0 = (fmaf(x0, c, -x1 * sn) * n) * kw[2 * p];
            const float y1 = (fmaf(x0, sn, x1 * c) * n) * kw[2 * p + 1];
            o_ptr[2 * p] = f32_to_bf16(y0);
            o_ptr[2 * p + 1] = f32_to_bf16(y1);
            if constexpr (HAS_NORMS) {
                sum_y2 = fmaf(y0, y0, fmaf(y1, y1, sum_y2));
            }
        }
        if constexpr (HAS_NORMS) {
            sum_y2 = warp_reduce_all_sum(sum_y2);
            if (n_ok && lane == 0) {
                kn2[(static_cast<int64_t>(norm_board) * H + h) * num_pos + board_pos] = sum_y2;
            }
        }
    }

    // --- V ---
    {
        const __nv_bfloat16* v_in = qkv_s + static_cast<int64_t>(2 * H * D + h * DV);
        __nv_bfloat16* v_o = v_out + static_cast<int64_t>(h) * vo_sh + static_cast<int64_t>(s) * vo_ss;
        for (int d = lane; d < DV; d += 32) {
            v_o[d] = v_in[d];
        }
    }
}

template <bool HAS_NORMS>
__device__ __forceinline__ void generic_bwd_qk_branch(
    const __nv_bfloat16* __restrict__ g_ptr,
    const __nv_bfloat16* __restrict__ x_ptr,
    __nv_bfloat16* __restrict__ gx_ptr,
    const float* __restrict__ freq_h,
    float* __restrict__ gfreq_h,
    const float* __restrict__ w_ptr,
    float* __restrict__ gw_out,
    const float* __restrict__ gn2_ptr,
    int P,
    int lane,
    float inv_d,
    float eps,
    float s_x,
    float s_y,
    bool n_ok,
    int64_t n_off) {
    float sum_x2 = 0.0f;
    for (int p = lane; p < P; p += 32) {
        const float x0 = bf16_to_f32(x_ptr[2 * p]);
        const float x1 = bf16_to_f32(x_ptr[2 * p + 1]);
        sum_x2 = fmaf(x0, x0, fmaf(x1, x1, sum_x2));
    }
    sum_x2 = warp_reduce_all_sum(sum_x2);
    const float n = rsqrtf(fmaf(sum_x2, inv_d, eps));
    float gn = 0.0f;
    if constexpr (HAS_NORMS) {
        if (n_ok && gn2_ptr != nullptr) {
            gn = gn2_ptr[n_off];
        }
    }
    const float s_gn = 2.0f * gn * n;

    float dot_ux = 0.0f;
    for (int p = lane; p < P; p += 32) {
        const float x0 = bf16_to_f32(x_ptr[2 * p]);
        const float x1 = bf16_to_f32(x_ptr[2 * p + 1]);
        float g0 = bf16_to_f32(g_ptr[2 * p]);
        float g1 = bf16_to_f32(g_ptr[2 * p + 1]);
        const float w0 = w_ptr[2 * p];
        const float w1 = w_ptr[2 * p + 1];
        float sn, c;
        __sincosf(fmaf(s_x, freq_h[2 * p], s_y * freq_h[2 * p + 1]), &sn, &c);

        const float r0 = fmaf(x0, c, -x1 * sn);
        const float r1 = fmaf(x0, sn, x1 * c);
        if constexpr (HAS_NORMS) {
            if (n_ok && gn2_ptr != nullptr) {
                g0 = fmaf(s_gn * r0, w0, g0);
                g1 = fmaf(s_gn * r1, w1, g1);
            }
        }
        atomicAdd(&gw_out[2 * p], g0 * r0 * n);
        atomicAdd(&gw_out[2 * p + 1], g1 * r1 * n);

        const float gw0 = g0 * w0;
        const float gw1 = g1 * w1;
        const float dt = n * fmaf(gw1, r0, -gw0 * r1);
        atomicAdd(&gfreq_h[2 * p], dt * s_x);
        atomicAdd(&gfreq_h[2 * p + 1], dt * s_y);

        const float u0 = fmaf(gw0, c, gw1 * sn);
        const float u1 = fmaf(gw1, c, -gw0 * sn);
        dot_ux = fmaf(u0, x0, fmaf(u1, x1, dot_ux));
    }

    dot_ux = warp_reduce_all_sum(dot_ux);
    const float coef = (n * n * n) * (dot_ux * inv_d);

    for (int p = lane; p < P; p += 32) {
        const float x0 = bf16_to_f32(x_ptr[2 * p]);
        const float x1 = bf16_to_f32(x_ptr[2 * p + 1]);
        float g0 = bf16_to_f32(g_ptr[2 * p]);
        float g1 = bf16_to_f32(g_ptr[2 * p + 1]);
        const float w0 = w_ptr[2 * p];
        const float w1 = w_ptr[2 * p + 1];
        float sn, c;
        __sincosf(fmaf(s_x, freq_h[2 * p], s_y * freq_h[2 * p + 1]), &sn, &c);

        if constexpr (HAS_NORMS) {
            if (n_ok && gn2_ptr != nullptr) {
                const float r0 = fmaf(x0, c, -x1 * sn);
                const float r1 = fmaf(x0, sn, x1 * c);
                g0 = fmaf(s_gn * r0, w0, g0);
                g1 = fmaf(s_gn * r1, w1, g1);
            }
        }
        const float gw0 = g0 * w0;
        const float gw1 = g1 * w1;
        const float u0 = fmaf(gw0, c, gw1 * sn);
        const float u1 = fmaf(gw1, c, -gw0 * sn);
        gx_ptr[2 * p] = f32_to_bf16(fmaf(n, u0, -coef * x0));
        gx_ptr[2 * p + 1] = f32_to_bf16(fmaf(n, u1, -coef * x1));
    }
}

template <bool HAS_NORMS>
__global__ void rope_qkn_bwd_packed_generic_kernel(
    const __nv_bfloat16* __restrict__ gq,
    const __nv_bfloat16* __restrict__ gk,
    const __nv_bfloat16* __restrict__ gv,
    const float* __restrict__ gqn2,
    const float* __restrict__ gkn2,
    const __nv_bfloat16* __restrict__ qkv,
    const float* __restrict__ freqs,
    const float* __restrict__ qw,
    const float* __restrict__ kw,
    const int32_t* __restrict__ pos,
    __nv_bfloat16* __restrict__ grad_qkv,
    float* __restrict__ grad_freqs,
    float* __restrict__ grad_qw,
    float* __restrict__ grad_kw,
    int T,
    int W,
    uint32_t inv_W,
    int H,
    int D,
    int DV,
    int norm_batch,
    float eps,
    int64_t gq_sh,
    int64_t gq_ss,
    int64_t gk_sh,
    int64_t gk_ss,
    int64_t gv_sh,
    int64_t gv_ss) {
    // 1 warp per (h, s) token-head; 4 warps (128 threads) per block.
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h = blockIdx.x;
    const int s = blockIdx.y * 4 + warp_in_block;
    if (s >= T) {
        return;
    }

    const int P = D / 2;
    const int64_t C = static_cast<int64_t>(2 * H * D + H * DV);
    const int num_pos = W * W;
    const float inv_d = 1.0f / static_cast<float>(D);

    const int board_pos = pos[s];
    int sx_i, sy_i;
    decode_board_xy(board_pos, W, inv_W, sx_i, sy_i);
    const float s_x = static_cast<float>(sx_i);
    const float s_y = static_cast<float>(sy_i);

    int norm_board = norm_batch;
    if constexpr (HAS_NORMS) {
        norm_board = pos[static_cast<int64_t>(T) + s];
    }
    const bool n_ok =
        HAS_NORMS && (static_cast<uint32_t>(norm_board) < static_cast<uint32_t>(norm_batch));
    const int64_t n_off =
        HAS_NORMS ? ((static_cast<int64_t>(norm_board) * H + h) * num_pos + board_pos) : 0;

    const float* freq_h = freqs + static_cast<int64_t>(h) * D;
    float* gfreq_h = grad_freqs + static_cast<int64_t>(h) * D;
    const __nv_bfloat16* qkv_s = qkv + static_cast<int64_t>(s) * C;
    __nv_bfloat16* gqkv_s = grad_qkv + static_cast<int64_t>(s) * C;

    generic_bwd_qk_branch<HAS_NORMS>(
        gq + static_cast<int64_t>(h) * gq_sh + static_cast<int64_t>(s) * gq_ss,
        qkv_s + static_cast<int64_t>(h) * D,
        gqkv_s + static_cast<int64_t>(h) * D,
        freq_h,
        gfreq_h,
        qw,
        grad_qw,
        gqn2,
        P,
        lane,
        inv_d,
        eps,
        s_x,
        s_y,
        n_ok,
        n_off);

    generic_bwd_qk_branch<HAS_NORMS>(
        gk + static_cast<int64_t>(h) * gk_sh + static_cast<int64_t>(s) * gk_ss,
        qkv_s + static_cast<int64_t>(H + h) * D,
        gqkv_s + static_cast<int64_t>(H + h) * D,
        freq_h,
        gfreq_h,
        kw,
        grad_kw,
        gkn2,
        P,
        lane,
        inv_d,
        eps,
        s_x,
        s_y,
        n_ok,
        n_off);

    // --- V ---
    {
        const __nv_bfloat16* v_in =
            gv + static_cast<int64_t>(h) * gv_sh + static_cast<int64_t>(s) * gv_ss;
        __nv_bfloat16* v_o = gqkv_s + static_cast<int64_t>(2 * H * D + h * DV);
        for (int d = lane; d < DV; d += 32) {
            v_o[d] = v_in[d];
        }
    }
}

static inline bool is_ptr_16b_aligned(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

static inline bool is_bhtd_16b_aligned(
    const at::Tensor& t, int H, int T) {
    return t.stride(3) == 1 &&
           is_ptr_16b_aligned(t.data_ptr()) &&
           (H <= 1 || (t.stride(1) % 8 == 0)) &&
           (T <= 1 || (t.stride(2) % 8 == 0));
}

}  // namespace

// ---------------------------------------------------------------------------
// Host Launchers
// ---------------------------------------------------------------------------

void launch_rope_qkn_packed_fwd_bf16(
    const at::Tensor& qkv,
    const at::Tensor& freqs,
    const at::Tensor& qw,
    const at::Tensor& kw,
    const at::Tensor& pos,
    float eps,
    int pos_len,
    int num_heads,
    int head_dim,
    int v_head_dim,
    int norm_batch,
    at::Tensor& q_out,
    at::Tensor& k_out,
    at::Tensor& v_out,
    at::Tensor& qn2,
    at::Tensor& kn2,
    cudaStream_t stream) {
    TORCH_CHECK(qkv.is_cuda(), "qkv must be a CUDA tensor");
    c10::cuda::CUDAGuard device_guard(qkv.device());
    const c10::DeviceIndex dev_idx = qkv.device().index();
    c10::cuda::OptionalCUDAStreamGuard stream_guard;
    if (stream != nullptr && stream != at::cuda::getCurrentCUDAStream(dev_idx).stream()) {
        stream_guard.reset_stream(c10::cuda::getStreamFromExternal(stream, dev_idx));
    }

    TORCH_CHECK(qkv.dim() == 3 && qkv.size(0) == 1, "qkv must have shape (1, T, C)");
    TORCH_CHECK(qkv.scalar_type() == at::kBFloat16, "qkv must be bfloat16");
    TORCH_CHECK(freqs.scalar_type() == at::kFloat, "freqs must be float32");
    TORCH_CHECK(qw.scalar_type() == at::kFloat && kw.scalar_type() == at::kFloat,
                "qw and kw must be float32");
    TORCH_CHECK(pos.scalar_type() == at::kInt, "pos must be int32");
    TORCH_CHECK(q_out.scalar_type() == at::kBFloat16 &&
                k_out.scalar_type() == at::kBFloat16 &&
                v_out.scalar_type() == at::kBFloat16,
                "q_out, k_out, v_out must be bfloat16");

    const int64_t T64 = qkv.size(1);
    const int64_t C = qkv.size(2);
    const int H = num_heads;
    const int D = head_dim;
    const int DV = v_head_dim;
    const int W = pos_len;
    TORCH_CHECK(H > 0 && D >= 2 && (D % 2 == 0) && DV > 0 && W > 0, "invalid RoPE dimensions");
    TORCH_CHECK(C == static_cast<int64_t>(2 * H * D + H * DV), "qkv channel count mismatch");
    TORCH_CHECK(freqs.dim() == 3 && freqs.size(0) == H && freqs.size(1) == D / 2 && freqs.size(2) == 2,
                "freqs shape mismatch");
    TORCH_CHECK(qw.dim() == 1 && qw.size(0) == D && kw.dim() == 1 && kw.size(0) == D,
                "qw/kw shape mismatch");
    TORCH_CHECK(pos.dim() == 2 && pos.size(0) == 2 && pos.size(1) == T64, "pos shape mismatch");
    TORCH_CHECK(q_out.dim() == 4 && q_out.size(0) == 1 && q_out.size(1) == H &&
                q_out.size(2) == T64 && q_out.size(3) == D && q_out.stride(3) == 1,
                "q_out shape/stride mismatch");
    TORCH_CHECK(k_out.dim() == 4 && k_out.size(0) == 1 && k_out.size(1) == H &&
                k_out.size(2) == T64 && k_out.size(3) == D && k_out.stride(3) == 1,
                "k_out shape/stride mismatch");
    TORCH_CHECK(v_out.dim() == 4 && v_out.size(0) == 1 && v_out.size(1) == H &&
                v_out.size(2) == T64 && v_out.size(3) == DV && v_out.stride(3) == 1,
                "v_out shape/stride mismatch");

    const int num_pos = W * W;
    float* qn2_ptr = nullptr;
    float* kn2_ptr = nullptr;
    if (norm_batch > 0) {
        TORCH_CHECK(qn2.defined() && kn2.defined(), "qn2/kn2 must be defined when norm_batch > 0");
        TORCH_CHECK(qn2.scalar_type() == at::kFloat && kn2.scalar_type() == at::kFloat,
                    "qn2/kn2 must be float32");
        TORCH_CHECK(qn2.is_contiguous() && kn2.is_contiguous(), "qn2/kn2 must be contiguous");
        const int64_t expected_norm_numel = static_cast<int64_t>(norm_batch) * H * num_pos;
        TORCH_CHECK(qn2.numel() == expected_norm_numel && kn2.numel() == expected_norm_numel,
                    "qn2/kn2 shape mismatch");
        qn2_ptr = qn2.data_ptr<float>();
        kn2_ptr = kn2.data_ptr<float>();
        KATAGO_PTX_CUDA_CHECK(
            cudaMemsetAsync(qn2_ptr, 0, static_cast<size_t>(expected_norm_numel) * sizeof(float), stream));
        KATAGO_PTX_CUDA_CHECK(
            cudaMemsetAsync(kn2_ptr, 0, static_cast<size_t>(expected_norm_numel) * sizeof(float), stream));
    }

    if (T64 == 0) {
        return;
    }
    TORCH_CHECK(T64 <= INT32_MAX, "T exceeds int32 range");
    const int T = static_cast<int>(T64);

    // Ensure contiguous views without copying when inputs are already contiguous.
    const at::Tensor qkv_c = qkv.is_contiguous() ? qkv : qkv.contiguous();
    const at::Tensor freqs_c = freqs.is_contiguous() ? freqs : freqs.contiguous();
    const at::Tensor qw_c = qw.is_contiguous() ? qw : qw.contiguous();
    const at::Tensor kw_c = kw.is_contiguous() ? kw : kw.contiguous();
    const at::Tensor pos_c = pos.is_contiguous() ? pos : pos.contiguous();

    const auto* qkv_ptr = reinterpret_cast<const __nv_bfloat16*>(qkv_c.data_ptr());
    const float* freqs_ptr = freqs_c.data_ptr<float>();
    const float* qw_ptr = qw_c.data_ptr<float>();
    const float* kw_ptr = kw_c.data_ptr<float>();
    const int32_t* pos_ptr = pos_c.data_ptr<int32_t>();
    auto* qo_ptr = reinterpret_cast<__nv_bfloat16*>(q_out.data_ptr());
    auto* ko_ptr = reinterpret_cast<__nv_bfloat16*>(k_out.data_ptr());
    auto* vo_ptr = reinterpret_cast<__nv_bfloat16*>(v_out.data_ptr());

    const uint32_t inv_W = compute_inv_w(W);
    const bool has_norms = (norm_batch > 0);

    const bool use_fast_d32 =
        (D == 32 && DV == 32 && (C % 8 == 0) &&
         is_ptr_16b_aligned(qkv_ptr) &&
         is_bhtd_16b_aligned(q_out, H, T) &&
         is_bhtd_16b_aligned(k_out, H, T) &&
         is_bhtd_16b_aligned(v_out, H, T));

    if (use_fast_d32) {
        const int num_tiles = (T + kFastTokensPerTile - 1) / kFastTokensPerTile;
        const int num_sms = get_device_sm_count(dev_idx);
        const int max_sp = std::max(1, (4 * num_sms) / H);
        const int num_sp = std::min(num_tiles, max_sp);

        // Use swizzled SMEM cos/sin table whenever each CTA processes >= num_pos tokens
        // and the per-head table fits within SMEM (W <= 32 -> <= 128 KB).
        const bool use_smem_cs =
            (num_pos <= kMaxSmemPos) && (static_cast<int64_t>(T) >= static_cast<int64_t>(num_sp) * num_pos);
        const size_t smem_bytes = use_smem_cs ? static_cast<size_t>(num_pos) * 128u : 0u;
        const dim3 grid(H, num_sp);
        const dim3 block(kFastBlockThreads);

        auto dispatch_fwd = [&](auto has_norms_tag, auto use_smem_tag) {
            constexpr bool kHasNorms = decltype(has_norms_tag)::value;
            constexpr bool kUseSmem = decltype(use_smem_tag)::value;
            if constexpr (kUseSmem) {
                configure_smem_for_kernel<kHasNorms ? 1 : 0>(
                    &rope_qkn_fwd_packed_d32_kernel<kHasNorms, kUseSmem>, dev_idx, smem_bytes);
            }
            rope_qkn_fwd_packed_d32_kernel<kHasNorms, kUseSmem><<<grid, block, smem_bytes, stream>>>(
                qkv_ptr, freqs_ptr, qw_ptr, kw_ptr, pos_ptr,
                qo_ptr, ko_ptr, vo_ptr, qn2_ptr, kn2_ptr,
                T, W, inv_W, H, num_sp, norm_batch, eps,
                q_out.stride(1), q_out.stride(2),
                k_out.stride(1), k_out.stride(2),
                v_out.stride(1), v_out.stride(2));
        };

        if (has_norms) {
            if (use_smem_cs) {
                dispatch_fwd(std::true_type{}, std::true_type{});
            } else {
                dispatch_fwd(std::true_type{}, std::false_type{});
            }
        } else {
            if (use_smem_cs) {
                dispatch_fwd(std::false_type{}, std::true_type{});
            } else {
                dispatch_fwd(std::false_type{}, std::false_type{});
            }
        }
    } else {
        const dim3 grid(H, (T + 3) / 4);
        const dim3 block(128);
        if (has_norms) {
            rope_qkn_fwd_packed_generic_kernel<true><<<grid, block, 0, stream>>>(
                qkv_ptr, freqs_ptr, qw_ptr, kw_ptr, pos_ptr,
                qo_ptr, ko_ptr, vo_ptr, qn2_ptr, kn2_ptr,
                T, W, inv_W, H, D, DV, norm_batch, eps,
                q_out.stride(1), q_out.stride(2),
                k_out.stride(1), k_out.stride(2),
                v_out.stride(1), v_out.stride(2));
        } else {
            rope_qkn_fwd_packed_generic_kernel<false><<<grid, block, 0, stream>>>(
                qkv_ptr, freqs_ptr, qw_ptr, kw_ptr, pos_ptr,
                qo_ptr, ko_ptr, vo_ptr, qn2_ptr, kn2_ptr,
                T, W, inv_W, H, D, DV, norm_batch, eps,
                q_out.stride(1), q_out.stride(2),
                k_out.stride(1), k_out.stride(2),
                v_out.stride(1), v_out.stride(2));
        }
    }

    KATAGO_PTX_CUDA_CHECK(cudaGetLastError());
}

void launch_rope_qkn_packed_bwd_bf16(
    const at::Tensor& gq,
    const at::Tensor& gk,
    const at::Tensor& gv,
    const c10::optional<at::Tensor>& gqn2,
    const c10::optional<at::Tensor>& gkn2,
    const at::Tensor& qkv,
    const at::Tensor& freqs,
    const at::Tensor& qw,
    const at::Tensor& kw,
    const at::Tensor& pos,
    float eps,
    int pos_len,
    int num_heads,
    int head_dim,
    int v_head_dim,
    at::Tensor& grad_qkv,
    at::Tensor& grad_freqs,
    at::Tensor& grad_qw,
    at::Tensor& grad_kw,
    cudaStream_t stream) {
    TORCH_CHECK(qkv.is_cuda(), "qkv must be a CUDA tensor");
    c10::cuda::CUDAGuard device_guard(qkv.device());

    // Bind PyTorch's caching allocator to `stream` if caller supplied a non-default stream.
    const c10::DeviceIndex dev_idx = qkv.device().index();
    c10::cuda::OptionalCUDAStreamGuard stream_guard;
    if (stream != nullptr && stream != at::cuda::getCurrentCUDAStream(dev_idx).stream()) {
        stream_guard.reset_stream(c10::cuda::getStreamFromExternal(stream, dev_idx));
    }

    TORCH_CHECK(qkv.dim() == 3 && qkv.size(0) == 1, "qkv must have shape (1, T, C)");
    TORCH_CHECK(qkv.scalar_type() == at::kBFloat16, "qkv must be bfloat16");
    TORCH_CHECK(gq.scalar_type() == at::kBFloat16 &&
                gk.scalar_type() == at::kBFloat16 &&
                gv.scalar_type() == at::kBFloat16,
                "gq, gk, gv must be bfloat16");
    TORCH_CHECK(freqs.scalar_type() == at::kFloat, "freqs must be float32");
    TORCH_CHECK(qw.scalar_type() == at::kFloat && kw.scalar_type() == at::kFloat,
                "qw and kw must be float32");
    TORCH_CHECK(pos.scalar_type() == at::kInt, "pos must be int32");
    TORCH_CHECK(grad_qkv.scalar_type() == at::kBFloat16 && grad_qkv.is_contiguous(),
                "grad_qkv must be contiguous bfloat16");
    TORCH_CHECK(grad_freqs.scalar_type() == at::kFloat && grad_freqs.is_contiguous(),
                "grad_freqs must be contiguous float32");
    TORCH_CHECK(grad_qw.scalar_type() == at::kFloat && grad_qw.is_contiguous(),
                "grad_qw must be contiguous float32");
    TORCH_CHECK(grad_kw.scalar_type() == at::kFloat && grad_kw.is_contiguous(),
                "grad_kw must be contiguous float32");

    const int64_t T64 = qkv.size(1);
    const int64_t C = qkv.size(2);
    const int H = num_heads;
    const int D = head_dim;
    const int DV = v_head_dim;
    const int W = pos_len;
    const int num_pos = W * W;
    TORCH_CHECK(H > 0 && D >= 2 && (D % 2 == 0) && DV > 0 && W > 0, "invalid RoPE dimensions");
    TORCH_CHECK(C == static_cast<int64_t>(2 * H * D + H * DV), "qkv channel count mismatch");
    TORCH_CHECK(grad_qkv.sizes() == qkv.sizes(), "grad_qkv shape mismatch");
    TORCH_CHECK(freqs.dim() == 3 && freqs.size(0) == H && freqs.size(1) == D / 2 && freqs.size(2) == 2,
                "freqs shape mismatch");
    TORCH_CHECK(grad_freqs.sizes() == freqs.sizes(), "grad_freqs shape mismatch");
    TORCH_CHECK(qw.dim() == 1 && qw.size(0) == D && kw.dim() == 1 && kw.size(0) == D,
                "qw/kw shape mismatch");
    TORCH_CHECK(grad_qw.dim() == 1 && grad_qw.size(0) == D &&
                grad_kw.dim() == 1 && grad_kw.size(0) == D,
                "grad_qw/grad_kw shape mismatch");
    TORCH_CHECK(pos.dim() == 2 && pos.size(0) == 2 && pos.size(1) == T64, "pos shape mismatch");
    TORCH_CHECK(gq.dim() == 4 && gq.size(0) == 1 && gq.size(1) == H &&
                gq.size(2) == T64 && gq.size(3) == D,
                "gq shape mismatch");
    TORCH_CHECK(gk.dim() == 4 && gk.size(0) == 1 && gk.size(1) == H &&
                gk.size(2) == T64 && gk.size(3) == D,
                "gk shape mismatch");
    TORCH_CHECK(gv.dim() == 4 && gv.size(0) == 1 && gv.size(1) == H &&
                gv.size(2) == T64 && gv.size(3) == DV,
                "gv shape mismatch");

    if (T64 == 0) {
        KATAGO_PTX_CUDA_CHECK(cudaMemsetAsync(
            grad_freqs.data_ptr<float>(), 0, static_cast<size_t>(grad_freqs.numel()) * sizeof(float), stream));
        KATAGO_PTX_CUDA_CHECK(cudaMemsetAsync(
            grad_qw.data_ptr<float>(), 0, static_cast<size_t>(grad_qw.numel()) * sizeof(float), stream));
        KATAGO_PTX_CUDA_CHECK(cudaMemsetAsync(
            grad_kw.data_ptr<float>(), 0, static_cast<size_t>(grad_kw.numel()) * sizeof(float), stream));
        return;
    }
    TORCH_CHECK(T64 <= INT32_MAX, "T exceeds int32 range");
    const int T = static_cast<int>(T64);

    // Handle arbitrary (stride(1), stride(2)) directly; only copy if last stride != 1.
    const at::Tensor gq_c = (gq.stride(3) == 1) ? gq : gq.contiguous();
    const at::Tensor gk_c = (gk.stride(3) == 1) ? gk : gk.contiguous();
    const at::Tensor gv_c = (gv.stride(3) == 1) ? gv : gv.contiguous();
    const at::Tensor qkv_c = qkv.is_contiguous() ? qkv : qkv.contiguous();
    const at::Tensor freqs_c = freqs.is_contiguous() ? freqs : freqs.contiguous();
    const at::Tensor qw_c = qw.is_contiguous() ? qw : qw.contiguous();
    const at::Tensor kw_c = kw.is_contiguous() ? kw : kw.contiguous();
    const at::Tensor pos_c = pos.is_contiguous() ? pos : pos.contiguous();

    // Handle optional gqn2, gkn2 (either or both may be nullopt / undefined / empty).
    const bool has_gqn2 = gqn2.has_value() && gqn2->defined() && gqn2->numel() > 0;
    const bool has_gkn2 = gkn2.has_value() && gkn2->defined() && gkn2->numel() > 0;
    int norm_batch = 0;
    at::Tensor gqn2_c;
    at::Tensor gkn2_c;
    if (has_gqn2) {
        gqn2_c = (gqn2->scalar_type() == at::kFloat && gqn2->is_contiguous())
                     ? *gqn2
                     : gqn2->to(at::kFloat).contiguous();
        TORCH_CHECK(gqn2_c.dim() == 3 && gqn2_c.size(1) == H && gqn2_c.size(2) == num_pos,
                    "gqn2 shape mismatch");
        norm_batch = static_cast<int>(gqn2_c.size(0));
    }
    if (has_gkn2) {
        gkn2_c = (gkn2->scalar_type() == at::kFloat && gkn2->is_contiguous())
                     ? *gkn2
                     : gkn2->to(at::kFloat).contiguous();
        TORCH_CHECK(gkn2_c.dim() == 3 && gkn2_c.size(1) == H && gkn2_c.size(2) == num_pos,
                    "gkn2 shape mismatch");
        if (has_gqn2) {
            TORCH_CHECK(gkn2_c.size(0) == norm_batch, "gqn2 and gkn2 batch size mismatch");
        } else {
            norm_batch = static_cast<int>(gkn2_c.size(0));
        }
    }
    const float* gqn2_ptr = (has_gqn2 && norm_batch > 0) ? gqn2_c.data_ptr<float>() : nullptr;
    const float* gkn2_ptr = (has_gkn2 && norm_batch > 0) ? gkn2_c.data_ptr<float>() : nullptr;
    const bool has_norms = (norm_batch > 0) && (gqn2_ptr != nullptr || gkn2_ptr != nullptr);

    const auto* gq_ptr = reinterpret_cast<const __nv_bfloat16*>(gq_c.data_ptr());
    const auto* gk_ptr = reinterpret_cast<const __nv_bfloat16*>(gk_c.data_ptr());
    const auto* gv_ptr = reinterpret_cast<const __nv_bfloat16*>(gv_c.data_ptr());
    const auto* qkv_ptr = reinterpret_cast<const __nv_bfloat16*>(qkv_c.data_ptr());
    const float* freqs_ptr = freqs_c.data_ptr<float>();
    const float* qw_ptr = qw_c.data_ptr<float>();
    const float* kw_ptr = kw_c.data_ptr<float>();
    const int32_t* pos_ptr = pos_c.data_ptr<int32_t>();
    auto* grad_qkv_ptr = reinterpret_cast<__nv_bfloat16*>(grad_qkv.data_ptr());
    float* grad_freqs_ptr = grad_freqs.data_ptr<float>();
    float* grad_qw_ptr = grad_qw.data_ptr<float>();
    float* grad_kw_ptr = grad_kw.data_ptr<float>();

    const uint32_t inv_W = compute_inv_w(W);

    const bool use_fast_d32 =
        (D == 32 && DV == 32 && (C % 8 == 0) &&
         is_ptr_16b_aligned(qkv_ptr) &&
         is_ptr_16b_aligned(grad_qkv_ptr) &&
         is_bhtd_16b_aligned(gq_c, H, T) &&
         is_bhtd_16b_aligned(gk_c, H, T) &&
         is_bhtd_16b_aligned(gv_c, H, T));

    if (use_fast_d32) {
        const int num_tiles = (T + kFastTokensPerTile - 1) / kFastTokensPerTile;
        const int num_sms = get_device_sm_count(dev_idx);
        const int max_sp = std::max(1, (3 * num_sms) / H);
        const int num_sp = std::min(num_tiles, max_sp);

        // Single compact L2-resident partials buffer: (H, num_sp, 96) FP32
        //   [0..31]: grad_freqs[h], [32..63]: grad_qw, [64..95]: grad_kw.
        at::Tensor partials = at::empty(
            {static_cast<int64_t>(H) * num_sp * 96},
            qkv.options().dtype(at::kFloat));
        float* partials_ptr = partials.data_ptr<float>();

        const bool use_smem_cs =
            (num_pos <= kMaxSmemPos) && (static_cast<int64_t>(T) >= static_cast<int64_t>(num_sp) * num_pos);
        constexpr size_t kRedSmemBytes = 8u * 96u * sizeof(float);  // 3072 B
        const size_t smem_bytes =
            use_smem_cs ? std::max(static_cast<size_t>(num_pos) * 128u, kRedSmemBytes) : kRedSmemBytes;

        const dim3 grid(H, num_sp);
        const dim3 block(kFastBlockThreads);

        auto dispatch_bwd = [&](auto has_norms_tag, auto use_smem_tag) {
            constexpr bool kHasNorms = decltype(has_norms_tag)::value;
            constexpr bool kUseSmem = decltype(use_smem_tag)::value;
            if constexpr (kUseSmem) {
                configure_smem_for_kernel<kHasNorms ? 3 : 2>(
                    &rope_qkn_bwd_packed_d32_kernel<kHasNorms, kUseSmem>, dev_idx, smem_bytes);
            }
            rope_qkn_bwd_packed_d32_kernel<kHasNorms, kUseSmem><<<grid, block, smem_bytes, stream>>>(
                gq_ptr, gk_ptr, gv_ptr, gqn2_ptr, gkn2_ptr,
                qkv_ptr, freqs_ptr, qw_ptr, kw_ptr, pos_ptr,
                grad_qkv_ptr, partials_ptr,
                T, W, inv_W, H, num_sp, norm_batch, eps,
                gq_c.stride(1), gq_c.stride(2),
                gk_c.stride(1), gk_c.stride(2),
                gv_c.stride(1), gv_c.stride(2));
        };

        if (has_norms) {
            if (use_smem_cs) {
                dispatch_bwd(std::true_type{}, std::true_type{});
            } else {
                dispatch_bwd(std::true_type{}, std::false_type{});
            }
        } else {
            if (use_smem_cs) {
                dispatch_bwd(std::false_type{}, std::true_type{});
            } else {
                dispatch_bwd(std::false_type{}, std::false_type{});
            }
        }
        KATAGO_PTX_CUDA_CHECK(cudaGetLastError());

        // Deterministic stage-2 reduction -> grad_freqs, grad_qw, grad_kw.
        rope_qkn_bwd_reduce_d32_kernel<<<H + 2, 128, 0, stream>>>(
            partials_ptr, grad_freqs_ptr, grad_qw_ptr, grad_kw_ptr, H, num_sp);
    } else {
        KATAGO_PTX_CUDA_CHECK(cudaMemsetAsync(
            grad_freqs_ptr, 0, static_cast<size_t>(grad_freqs.numel()) * sizeof(float), stream));
        KATAGO_PTX_CUDA_CHECK(cudaMemsetAsync(
            grad_qw_ptr, 0, static_cast<size_t>(grad_qw.numel()) * sizeof(float), stream));
        KATAGO_PTX_CUDA_CHECK(cudaMemsetAsync(
            grad_kw_ptr, 0, static_cast<size_t>(grad_kw.numel()) * sizeof(float), stream));

        const dim3 grid(H, (T + 3) / 4);
        const dim3 block(128);
        if (has_norms) {
            rope_qkn_bwd_packed_generic_kernel<true><<<grid, block, 0, stream>>>(
                gq_ptr, gk_ptr, gv_ptr, gqn2_ptr, gkn2_ptr,
                qkv_ptr, freqs_ptr, qw_ptr, kw_ptr, pos_ptr,
                grad_qkv_ptr, grad_freqs_ptr, grad_qw_ptr, grad_kw_ptr,
                T, W, inv_W, H, D, DV, norm_batch, eps,
                gq_c.stride(1), gq_c.stride(2),
                gk_c.stride(1), gk_c.stride(2),
                gv_c.stride(1), gv_c.stride(2));
        } else {
            rope_qkn_bwd_packed_generic_kernel<false><<<grid, block, 0, stream>>>(
                gq_ptr, gk_ptr, gv_ptr, gqn2_ptr, gkn2_ptr,
                qkv_ptr, freqs_ptr, qw_ptr, kw_ptr, pos_ptr,
                grad_qkv_ptr, grad_freqs_ptr, grad_qw_ptr, grad_kw_ptr,
                T, W, inv_W, H, D, DV, norm_batch, eps,
                gq_c.stride(1), gq_c.stride(2),
                gk_c.stride(1), gk_c.stride(2),
                gv_c.stride(1), gv_c.stride(2));
        }
    }

    KATAGO_PTX_CUDA_CHECK(cudaGetLastError());
}

}  // namespace katago_ptx
