// Blackwell (sm_100a, CUDA 12.9) PTX RMSNorm & Fused Add+RMSNorm kernels.
//
// Specialized C=192 (and C=384) fast path:
//   - 1 warp (32 lanes) per row, 8 warps (256 threads) per CTA.
//   - Lanes 0..23 each process 8 BF16s (16 bytes = uint4) per 192-element slice via
//     inline PTX ld.global.cs.v4.b32 / st.global.wb.v4.b32 (384 B = 3 exact 128 B cache lines
//     per warp, 100% coalesced).
//   - Lanes 24..31 contribute 0.0f so a 5-step PTX shfl.sync.bfly.b32 warp reduction reduces
//     the entire row with ZERO shared memory and ZERO __syncthreads() in forward.
//   - Backward Stage 1: persistent split-K grid of min(cdiv(M, 8), 4 * num_sm) CTAs.
//     Each active lane keeps dw_acc[8] (or [16]) in registers, reduces across the 8 warps in
//     bank-conflict-free SMEM once at CTA exit, and writes 1 row to L2-resident partials_dw.
//   - Backward Stage 2: 1-CTA reduction (num_progs, C) -> (C,).
//   - Generic fallback supports any C >= 1 and arbitrary alignment with zero atomics.

#include "ptx_kernels.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace katago_ptx {
namespace {

constexpr int kWarpsPerCta = 8;
constexpr int kThreadsPerCta = kWarpsPerCta * 32;  // 256

int get_num_sm(int device) {
    static std::atomic<int> sm_cache[64];
    if (device >= 0 && device < 64) {
        int cached = sm_cache[device].load(std::memory_order_relaxed);
        if (cached > 0) {
            return cached;
        }
        int num_sm = 0;
        C10_CUDA_CHECK(cudaDeviceGetAttribute(&num_sm, cudaDevAttrMultiProcessorCount, device));
        sm_cache[device].store(num_sm, std::memory_order_relaxed);
        return num_sm;
    }
    int num_sm = 0;
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&num_sm, cudaDevAttrMultiProcessorCount, device));
    return num_sm;
}

__device__ __forceinline__ uint4 ld_global_cs_v4(const void* ptr) {
    uint4 val;
    asm volatile(
        "ld.global.cs.v4.b32 {%0, %1, %2, %3}, [%4];"
        : "=r"(val.x), "=r"(val.y), "=r"(val.z), "=r"(val.w)
        : "l"(ptr));
    return val;
}

__device__ __forceinline__ void st_global_wb_v4(void* ptr, uint4 val) {
    asm volatile(
        "st.global.wb.v4.b32 [%0], {%1, %2, %3, %4};"
        :
        : "l"(ptr), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w)
        : "memory");
}

__device__ __forceinline__ float4 ld_global_nc_f4(const float* ptr) {
    float4 val;
    asm volatile(
        "ld.global.nc.v4.f32 {%0, %1, %2, %3}, [%4];"
        : "=f"(val.x), "=f"(val.y), "=f"(val.z), "=f"(val.w)
        : "l"(ptr));
    return val;
}

__device__ __forceinline__ float2 bf16x2_to_float2(uint32_t bits) {
    __nv_bfloat162 v;
    std::memcpy(&v, &bits, sizeof(v));
    return __bfloat1622float2(v);
}

__device__ __forceinline__ uint32_t float2_to_bf16x2_rn(float lo, float hi) {
    __nv_bfloat162 v = __float22bfloat162_rn(make_float2(lo, hi));
    uint32_t bits;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
}

__device__ __forceinline__ float warp_reduce_sum_f32(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        uint32_t u = __float_as_uint(val);
        uint32_t other;
        asm volatile(
            "shfl.sync.bfly.b32 %0, %1, %2, 0x1f, 0xffffffff;"
            : "=r"(other)
            : "r"(u), "r"(offset));
        val += __uint_as_float(other);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum_f32(float val, float* smem_warps) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    val = warp_reduce_sum_f32(val);
    if (lane == 0) {
        smem_warps[warp_id] = val;
    }
    __syncthreads();
    float block_sum = 0.0f;
    if (warp_id == 0) {
        block_sum = (lane < kWarpsPerCta) ? smem_warps[lane] : 0.0f;
        block_sum = warp_reduce_sum_f32(block_sum);
        if (lane == 0) {
            smem_warps[0] = block_sum;
        }
    }
    __syncthreads();
    return smem_warps[0];
}

// ============================================================================
// Specialized C = 192 * VECS_PER_LANE (192, 384) PTX Forward Kernel
// ============================================================================
template <int VECS_PER_LANE, bool HAS_RES>
__global__ __launch_bounds__(kThreadsPerCta, VECS_PER_LANE == 1 ? 4 : 2)
void rmsnorm_vec24_fwd_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ RES,
    const float* __restrict__ W,
    __nv_bfloat16* __restrict__ Y,
    __nv_bfloat16* __restrict__ X_OUT,
    int64_t M,
    float eps) {
    constexpr int C = 192 * VECS_PER_LANE;
    constexpr int ELEMS = 8 * VECS_PER_LANE;
    constexpr float INV_C = 1.0f / static_cast<float>(C);

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const bool lane_active = (lane < 24);

    float wf[ELEMS];
    if (lane_active) {
        #pragma unroll
        for (int v = 0; v < VECS_PER_LANE; ++v) {
            const int col = v * 192 + lane * 8;
            float4 w0 = ld_global_nc_f4(W + col);
            float4 w1 = ld_global_nc_f4(W + col + 4);
            wf[v * 8 + 0] = w0.x;
            wf[v * 8 + 1] = w0.y;
            wf[v * 8 + 2] = w0.z;
            wf[v * 8 + 3] = w0.w;
            wf[v * 8 + 4] = w1.x;
            wf[v * 8 + 5] = w1.y;
            wf[v * 8 + 6] = w1.z;
            wf[v * 8 + 7] = w1.w;
        }
    }

    const int64_t num_tiles = (M + kWarpsPerCta - 1) / kWarpsPerCta;
    const int64_t base_tiles = num_tiles / gridDim.x;
    const int64_t rem = num_tiles % gridDim.x;
    const int64_t pid = static_cast<int64_t>(blockIdx.x);
    const int64_t tile_start = pid * base_tiles + (pid < rem ? pid : rem);
    const int64_t tile_end = tile_start + base_tiles + (pid < rem ? 1 : 0);

    for (int64_t tile = tile_start; tile < tile_end; ++tile) {
        const int64_t row = tile * kWarpsPerCta + warp_id;
        if (row >= M) {
            continue;  // Warp-uniform exit.
        }
        const int64_t row_off = row * C;
        float xf[ELEMS];
        float sum_sq = 0.0f;

        if (lane_active) {
            #pragma unroll
            for (int v = 0; v < VECS_PER_LANE; ++v) {
                const int64_t idx = row_off + v * 192 + lane * 8;
                uint4 x_vec = ld_global_cs_v4(X + idx);
                uint32_t xu[4] = {x_vec.x, x_vec.y, x_vec.z, x_vec.w};
                if constexpr (HAS_RES) {
                    uint4 r_vec = ld_global_cs_v4(RES + idx);
                    uint32_t ru[4] = {r_vec.x, r_vec.y, r_vec.z, r_vec.w};
                    uint32_t xou[4];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        float2 x2 = bf16x2_to_float2(xu[i]);
                        float2 r2 = bf16x2_to_float2(ru[i]);
                        // Round x + r once to BF16 so backward recomputes bit-exact rstd from X_OUT.
                        uint32_t packed = float2_to_bf16x2_rn(x2.x + r2.x, x2.y + r2.y);
                        xou[i] = packed;
                        float2 xr = bf16x2_to_float2(packed);
                        xf[v * 8 + 2 * i + 0] = xr.x;
                        xf[v * 8 + 2 * i + 1] = xr.y;
                        sum_sq = fmaf(xr.x, xr.x, sum_sq);
                        sum_sq = fmaf(xr.y, xr.y, sum_sq);
                    }
                    st_global_wb_v4(X_OUT + idx, make_uint4(xou[0], xou[1], xou[2], xou[3]));
                } else {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        float2 x2 = bf16x2_to_float2(xu[i]);
                        xf[v * 8 + 2 * i + 0] = x2.x;
                        xf[v * 8 + 2 * i + 1] = x2.y;
                        sum_sq = fmaf(x2.x, x2.x, sum_sq);
                        sum_sq = fmaf(x2.y, x2.y, sum_sq);
                    }
                }
            }
        }

        sum_sq = warp_reduce_sum_f32(sum_sq);
        const float rstd = rsqrtf(sum_sq * INV_C + eps);

        if (lane_active) {
            #pragma unroll
            for (int v = 0; v < VECS_PER_LANE; ++v) {
                const int64_t idx = row_off + v * 192 + lane * 8;
                uint32_t yu[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int k0 = v * 8 + 2 * i;
                    const int k1 = k0 + 1;
                    float y0 = (xf[k0] * rstd) * wf[k0];
                    float y1 = (xf[k1] * rstd) * wf[k1];
                    yu[i] = float2_to_bf16x2_rn(y0, y1);
                }
                st_global_wb_v4(Y + idx, make_uint4(yu[0], yu[1], yu[2], yu[3]));
            }
        }
    }
}

// ============================================================================
// Specialized C = 192 * VECS_PER_LANE (192, 384) PTX Backward Stage 1 Kernel
// ============================================================================
template <int VECS_PER_LANE, bool HAS_DX_RES>
__global__ __launch_bounds__(kThreadsPerCta, VECS_PER_LANE == 1 ? 4 : 2)
void rmsnorm_vec24_bwd_stage1_kernel(
    const __nv_bfloat16* __restrict__ DY,
    const __nv_bfloat16* __restrict__ DX_RES,
    const __nv_bfloat16* __restrict__ X,
    const float* __restrict__ W,
    __nv_bfloat16* __restrict__ DX,
    float* __restrict__ PARTIALS_DW,
    int64_t M,
    float eps) {
    constexpr int C = 192 * VECS_PER_LANE;
    constexpr int ELEMS = 8 * VECS_PER_LANE;
    constexpr float INV_C = 1.0f / static_cast<float>(C);

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const bool lane_active = (lane < 24);

    float wf[ELEMS];
    float dw_acc[ELEMS];
    #pragma unroll
    for (int i = 0; i < ELEMS; ++i) {
        dw_acc[i] = 0.0f;
    }

    if (lane_active) {
        #pragma unroll
        for (int v = 0; v < VECS_PER_LANE; ++v) {
            const int col = v * 192 + lane * 8;
            float4 w0 = ld_global_nc_f4(W + col);
            float4 w1 = ld_global_nc_f4(W + col + 4);
            wf[v * 8 + 0] = w0.x;
            wf[v * 8 + 1] = w0.y;
            wf[v * 8 + 2] = w0.z;
            wf[v * 8 + 3] = w0.w;
            wf[v * 8 + 4] = w1.x;
            wf[v * 8 + 5] = w1.y;
            wf[v * 8 + 6] = w1.z;
            wf[v * 8 + 7] = w1.w;
        }
    }

    const int64_t num_tiles = (M + kWarpsPerCta - 1) / kWarpsPerCta;
    const int64_t base_tiles = num_tiles / gridDim.x;
    const int64_t rem = num_tiles % gridDim.x;
    const int64_t pid = static_cast<int64_t>(blockIdx.x);
    const int64_t tile_start = pid * base_tiles + (pid < rem ? pid : rem);
    const int64_t tile_end = tile_start + base_tiles + (pid < rem ? 1 : 0);

    for (int64_t tile = tile_start; tile < tile_end; ++tile) {
        const int64_t row = tile * kWarpsPerCta + warp_id;
        if (row >= M) {
            continue;  // Warp-uniform exit.
        }
        const int64_t row_off = row * C;

        float xf[ELEMS];
        float dyf[ELEMS];
        uint4 dr_vecs[VECS_PER_LANE];
        float sum_sq = 0.0f;

        if (lane_active) {
            #pragma unroll
            for (int v = 0; v < VECS_PER_LANE; ++v) {
                const int64_t idx = row_off + v * 192 + lane * 8;
                uint4 x_vec = ld_global_cs_v4(X + idx);
                uint4 dy_vec = ld_global_cs_v4(DY + idx);
                if constexpr (HAS_DX_RES) {
                    // Issue DX_RES load early to overlap HBM3e latency with warp reductions.
                    dr_vecs[v] = ld_global_cs_v4(DX_RES + idx);
                }
                uint32_t xu[4] = {x_vec.x, x_vec.y, x_vec.z, x_vec.w};
                uint32_t dyu[4] = {dy_vec.x, dy_vec.y, dy_vec.z, dy_vec.w};
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 x2 = bf16x2_to_float2(xu[i]);
                    float2 d2 = bf16x2_to_float2(dyu[i]);
                    xf[v * 8 + 2 * i + 0] = x2.x;
                    xf[v * 8 + 2 * i + 1] = x2.y;
                    dyf[v * 8 + 2 * i + 0] = d2.x;
                    dyf[v * 8 + 2 * i + 1] = d2.y;
                    sum_sq = fmaf(x2.x, x2.x, sum_sq);
                    sum_sq = fmaf(x2.y, x2.y, sum_sq);
                }
            }
        }

        sum_sq = warp_reduce_sum_f32(sum_sq);
        const float rstd = rsqrtf(sum_sq * INV_C + eps);

        float dot_local = 0.0f;
        if (lane_active) {
            #pragma unroll
            for (int i = 0; i < ELEMS; ++i) {
                float xh = xf[i] * rstd;
                xf[i] = xh;
                dw_acc[i] = fmaf(dyf[i], xh, dw_acc[i]);
                float dyw = dyf[i] * wf[i];
                dyf[i] = dyw;
                dot_local = fmaf(dyw, xh, dot_local);
            }
        }

        const float dot = warp_reduce_sum_f32(dot_local) * INV_C;

        if (lane_active) {
            #pragma unroll
            for (int v = 0; v < VECS_PER_LANE; ++v) {
                const int64_t idx = row_off + v * 192 + lane * 8;
                uint32_t dru[4];
                if constexpr (HAS_DX_RES) {
                    dru[0] = dr_vecs[v].x;
                    dru[1] = dr_vecs[v].y;
                    dru[2] = dr_vecs[v].z;
                    dru[3] = dr_vecs[v].w;
                }
                uint32_t dxu[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int k0 = v * 8 + 2 * i;
                    const int k1 = k0 + 1;
                    float dx0 = fmaf(-dot, xf[k0], dyf[k0]) * rstd;
                    float dx1 = fmaf(-dot, xf[k1], dyf[k1]) * rstd;
                    if constexpr (HAS_DX_RES) {
                        float2 dr2 = bf16x2_to_float2(dru[i]);
                        dx0 += dr2.x;
                        dx1 += dr2.y;
                    }
                    dxu[i] = float2_to_bf16x2_rn(dx0, dx1);
                }
                st_global_wb_v4(DX + idx, make_uint4(dxu[0], dxu[1], dxu[2], dxu[3]));
            }
        }
    }

    // Bank-conflict-free warp reduction in SMEM: inner dim is lane (0..23), stride 1 float.
    __shared__ float smem_dw[kWarpsPerCta - 1][ELEMS][24];
    if (warp_id > 0 && lane_active) {
        #pragma unroll
        for (int i = 0; i < ELEMS; ++i) {
            smem_dw[warp_id - 1][i][lane] = dw_acc[i];
        }
    }
    __syncthreads();

    if (warp_id == 0 && lane_active) {
        float* out_row = PARTIALS_DW + pid * C;
        #pragma unroll
        for (int v = 0; v < VECS_PER_LANE; ++v) {
            float s[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float acc = dw_acc[v * 8 + i];
                #pragma unroll
                for (int w = 0; w < kWarpsPerCta - 1; ++w) {
                    acc += smem_dw[w][v * 8 + i][lane];
                }
                s[i] = acc;
            }
            const int col = v * 192 + lane * 8;
            *reinterpret_cast<float4*>(out_row + col) = make_float4(s[0], s[1], s[2], s[3]);
            *reinterpret_cast<float4*>(out_row + col + 4) = make_float4(s[4], s[5], s[6], s[7]);
        }
    }
}

// ============================================================================
// Stage 2 dW Reduction Kernel: (num_progs, C) -> (C,)
// ============================================================================
template <typename DW_T, int BLOCK_C, int BLOCK_P>
__global__ void rmsnorm_bwd_stage2_kernel(
    const float* __restrict__ PARTIALS_DW,
    DW_T* __restrict__ DW,
    int num_progs,
    int C) {
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int c = blockIdx.x * BLOCK_C + tx;
    float acc = 0.0f;
    if (c < C) {
        for (int p = ty; p < num_progs; p += BLOCK_P) {
            acc += PARTIALS_DW[static_cast<int64_t>(p) * C + c];
        }
    }
    __shared__ float smem[BLOCK_P][BLOCK_C];
    smem[ty][tx] = acc;
    __syncthreads();
    if (ty == 0 && c < C) {
        float total = smem[0][tx];
        #pragma unroll
        for (int p = 1; p < BLOCK_P; ++p) {
            total += smem[p][tx];
        }
        if constexpr (std::is_same<DW_T, float>::value) {
            DW[c] = total;
        } else {
            DW[c] = __float2bfloat16_rn(total);
        }
    }
}

// ============================================================================
// Generic Fallback Forward Kernel (arbitrary C >= 1, arbitrary alignment)
// ============================================================================
template <bool HAS_RES>
__global__ __launch_bounds__(kThreadsPerCta)
void rmsnorm_generic_fwd_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ RES,
    const float* __restrict__ W,
    __nv_bfloat16* __restrict__ Y,
    __nv_bfloat16* __restrict__ X_OUT,
    int64_t M,
    int C,
    float eps) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const float inv_c = 1.0f / static_cast<float>(C);

    const int64_t num_tiles = (M + kWarpsPerCta - 1) / kWarpsPerCta;
    const int64_t base_tiles = num_tiles / gridDim.x;
    const int64_t rem = num_tiles % gridDim.x;
    const int64_t pid = static_cast<int64_t>(blockIdx.x);
    const int64_t tile_start = pid * base_tiles + (pid < rem ? pid : rem);
    const int64_t tile_end = tile_start + base_tiles + (pid < rem ? 1 : 0);

    for (int64_t tile = tile_start; tile < tile_end; ++tile) {
        const int64_t row = tile * kWarpsPerCta + warp_id;
        if (row >= M) {
            continue;
        }
        const int64_t row_off = row * C;
        float sum_sq = 0.0f;
        for (int c = lane; c < C; c += 32) {
            float xv = __bfloat162float(X[row_off + c]);
            if constexpr (HAS_RES) {
                float rv = __bfloat162float(RES[row_off + c]);
                __nv_bfloat16 xo = __float2bfloat16_rn(xv + rv);
                X_OUT[row_off + c] = xo;
                xv = __bfloat162float(xo);
            }
            sum_sq = fmaf(xv, xv, sum_sq);
        }
        sum_sq = warp_reduce_sum_f32(sum_sq);
        const float rstd = rsqrtf(sum_sq * inv_c + eps);

        const __nv_bfloat16* x_src = HAS_RES ? X_OUT : X;
        for (int c = lane; c < C; c += 32) {
            float xv = __bfloat162float(x_src[row_off + c]);
            float wv = __ldg(W + c);
            Y[row_off + c] = __float2bfloat16_rn((xv * rstd) * wv);
        }
    }
}

// ============================================================================
// Generic Fallback Backward Stage 1 Kernel (zero atomics, arbitrary C >= 1)
// ============================================================================
template <bool HAS_DX_RES>
__global__ __launch_bounds__(kThreadsPerCta)
void rmsnorm_generic_bwd_stage1_kernel(
    const __nv_bfloat16* __restrict__ DY,
    const __nv_bfloat16* __restrict__ DX_RES,
    const __nv_bfloat16* __restrict__ X,
    const float* __restrict__ W,
    __nv_bfloat16* __restrict__ DX,
    float* __restrict__ PARTIALS_DW,
    int64_t M,
    int C,
    float eps) {
    const int tid = threadIdx.x;
    const float inv_c = 1.0f / static_cast<float>(C);
    const int64_t pid = static_cast<int64_t>(blockIdx.x);
    float* partial_row = PARTIALS_DW + pid * C;

    for (int c = tid; c < C; c += kThreadsPerCta) {
        partial_row[c] = 0.0f;
    }

    const int64_t base_rows = M / gridDim.x;
    const int64_t rem = M % gridDim.x;
    const int64_t row_start = pid * base_rows + (pid < rem ? pid : rem);
    const int64_t row_end = row_start + base_rows + (pid < rem ? 1 : 0);

    __shared__ float smem_red[kWarpsPerCta];

    for (int64_t row = row_start; row < row_end; ++row) {
        const int64_t row_off = row * C;
        float sum_sq = 0.0f;
        for (int c = tid; c < C; c += kThreadsPerCta) {
            float xv = __bfloat162float(X[row_off + c]);
            sum_sq = fmaf(xv, xv, sum_sq);
        }
        sum_sq = block_reduce_sum_f32(sum_sq, smem_red);
        const float rstd = rsqrtf(sum_sq * inv_c + eps);

        float dot = 0.0f;
        for (int c = tid; c < C; c += kThreadsPerCta) {
            float xv = __bfloat162float(X[row_off + c]);
            float dyv = __bfloat162float(DY[row_off + c]);
            float wv = __ldg(W + c);
            float xh = xv * rstd;
            partial_row[c] = fmaf(dyv, xh, partial_row[c]);
            dot = fmaf(dyv * wv, xh, dot);
        }
        dot = block_reduce_sum_f32(dot, smem_red) * inv_c;

        for (int c = tid; c < C; c += kThreadsPerCta) {
            float xv = __bfloat162float(X[row_off + c]);
            float dyv = __bfloat162float(DY[row_off + c]);
            float wv = __ldg(W + c);
            float xh = xv * rstd;
            float dxv = fmaf(-dot, xh, dyv * wv) * rstd;
            if constexpr (HAS_DX_RES) {
                dxv += __bfloat162float(DX_RES[row_off + c]);
            }
            DX[row_off + c] = __float2bfloat16_rn(dxv);
        }
    }
}

inline bool is_aligned_16(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

template <typename DW_T>
void launch_stage2_typed(
    const float* partials_ptr,
    DW_T* dw_ptr,
    int num_progs,
    int C,
    cudaStream_t stream) {
    if (C == 192) {
        dim3 block(192, 4);
        rmsnorm_bwd_stage2_kernel<DW_T, 192, 4><<<1, block, 0, stream>>>(
            partials_ptr, dw_ptr, num_progs, 192);
    } else if (C == 384) {
        dim3 block(192, 4);
        rmsnorm_bwd_stage2_kernel<DW_T, 192, 4><<<2, block, 0, stream>>>(
            partials_ptr, dw_ptr, num_progs, 384);
    } else {
        dim3 block(128, 4);
        int grid = (C + 127) / 128;
        rmsnorm_bwd_stage2_kernel<DW_T, 128, 4><<<grid, block, 0, stream>>>(
            partials_ptr, dw_ptr, num_progs, C);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

void launch_rmsnorm_fwd_bf16(
    const at::Tensor& x,
    const c10::optional<at::Tensor>& residual,
    const at::Tensor& weight,
    double eps,
    at::Tensor& y,
    c10::optional<at::Tensor>& x_out,
    cudaStream_t stream) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous(), "rmsnorm_fwd: x must be contiguous CUDA tensor");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16, "rmsnorm_fwd: x must be bfloat16");
    TORCH_CHECK(y.is_cuda() && y.is_contiguous() && y.scalar_type() == at::kBFloat16,
                "rmsnorm_fwd: y must be contiguous bfloat16 CUDA tensor");
    TORCH_CHECK(x.dim() >= 1, "rmsnorm_fwd: x must have at least 1 dim");
    TORCH_CHECK(residual.has_value() == x_out.has_value(),
                "rmsnorm_fwd: residual and x_out must both be set or both nullopt");

    const int64_t C = x.size(-1);
    TORCH_CHECK(C > 0 && C <= INT32_MAX, "rmsnorm_fwd: invalid channel size C");
    TORCH_CHECK(weight.numel() == C, "rmsnorm_fwd: weight size mismatch");
    const int64_t M = x.numel() / C;
    if (M == 0) {
        return;
    }

    at::Tensor w_f32 = (weight.scalar_type() == at::kFloat && weight.is_contiguous())
        ? weight
        : weight.to(at::kFloat).contiguous();

    const __nv_bfloat16* x_ptr = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
    __nv_bfloat16* y_ptr = reinterpret_cast<__nv_bfloat16*>(y.data_ptr<at::BFloat16>());
    const float* w_ptr = w_f32.data_ptr<float>();

    const __nv_bfloat16* res_ptr = nullptr;
    __nv_bfloat16* x_out_ptr = nullptr;
    const bool has_res = residual.has_value();
    if (has_res) {
        TORCH_CHECK(residual->is_cuda() && residual->is_contiguous() &&
                        residual->scalar_type() == at::kBFloat16 &&
                        residual->numel() == x.numel(),
                    "rmsnorm_fwd: residual must match x shape/dtype and be contiguous CUDA");
        TORCH_CHECK(x_out->is_cuda() && x_out->is_contiguous() &&
                        x_out->scalar_type() == at::kBFloat16 &&
                        x_out->numel() == x.numel(),
                    "rmsnorm_fwd: x_out must match x shape/dtype and be contiguous CUDA");
        res_ptr = reinterpret_cast<const __nv_bfloat16*>(residual->data_ptr<at::BFloat16>());
        x_out_ptr = reinterpret_cast<__nv_bfloat16*>(x_out->data_ptr<at::BFloat16>());
    }

    const int num_sm = get_num_sm(x.get_device());
    const int64_t num_tiles = (M + kWarpsPerCta - 1) / kWarpsPerCta;
    const int grid = static_cast<int>(std::min<int64_t>(num_tiles, static_cast<int64_t>(8) * num_sm));
    const float eps_f = static_cast<float>(eps);

    const bool aligned = is_aligned_16(x_ptr) && is_aligned_16(y_ptr) && is_aligned_16(w_ptr) &&
                         (!has_res || (is_aligned_16(res_ptr) && is_aligned_16(x_out_ptr)));

    if (aligned && C == 192) {
        if (has_res) {
            rmsnorm_vec24_fwd_kernel<1, true><<<grid, kThreadsPerCta, 0, stream>>>(
                x_ptr, res_ptr, w_ptr, y_ptr, x_out_ptr, M, eps_f);
        } else {
            rmsnorm_vec24_fwd_kernel<1, false><<<grid, kThreadsPerCta, 0, stream>>>(
                x_ptr, nullptr, w_ptr, y_ptr, nullptr, M, eps_f);
        }
    } else if (aligned && C == 384) {
        if (has_res) {
            rmsnorm_vec24_fwd_kernel<2, true><<<grid, kThreadsPerCta, 0, stream>>>(
                x_ptr, res_ptr, w_ptr, y_ptr, x_out_ptr, M, eps_f);
        } else {
            rmsnorm_vec24_fwd_kernel<2, false><<<grid, kThreadsPerCta, 0, stream>>>(
                x_ptr, nullptr, w_ptr, y_ptr, nullptr, M, eps_f);
        }
    } else {
        if (has_res) {
            rmsnorm_generic_fwd_kernel<true><<<grid, kThreadsPerCta, 0, stream>>>(
                x_ptr, res_ptr, w_ptr, y_ptr, x_out_ptr, M, static_cast<int>(C), eps_f);
        } else {
            rmsnorm_generic_fwd_kernel<false><<<grid, kThreadsPerCta, 0, stream>>>(
                x_ptr, nullptr, w_ptr, y_ptr, nullptr, M, static_cast<int>(C), eps_f);
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_rmsnorm_bwd_bf16(
    const at::Tensor& dy,
    const c10::optional<at::Tensor>& dx_res,
    const at::Tensor& x,
    const at::Tensor& weight,
    double eps,
    at::Tensor& dx,
    at::Tensor& dw,
    cudaStream_t stream) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type() == at::kBFloat16,
                "rmsnorm_bwd: x must be contiguous bfloat16 CUDA tensor");
    TORCH_CHECK(dy.is_cuda() && dy.is_contiguous() && dy.scalar_type() == at::kBFloat16 &&
                    dy.numel() == x.numel(),
                "rmsnorm_bwd: dy must match x shape/dtype and be contiguous CUDA");
    TORCH_CHECK(dx.is_cuda() && dx.is_contiguous() && dx.scalar_type() == at::kBFloat16 &&
                    dx.numel() == x.numel(),
                "rmsnorm_bwd: dx must match x shape/dtype and be contiguous CUDA");
    TORCH_CHECK(dw.is_cuda() && dw.is_contiguous(),
                "rmsnorm_bwd: dw must be contiguous CUDA tensor");
    TORCH_CHECK(x.dim() >= 1, "rmsnorm_bwd: x must have at least 1 dim");

    const int64_t C = x.size(-1);
    TORCH_CHECK(C > 0 && C <= INT32_MAX, "rmsnorm_bwd: invalid channel size C");
    TORCH_CHECK(weight.numel() == C && dw.numel() == C, "rmsnorm_bwd: weight/dw size mismatch");
    const int64_t M = x.numel() / C;
    if (M == 0) {
        dw.zero_();
        return;
    }

    at::Tensor w_f32 = (weight.scalar_type() == at::kFloat && weight.is_contiguous())
        ? weight
        : weight.to(at::kFloat).contiguous();

    const __nv_bfloat16* x_ptr = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
    const __nv_bfloat16* dy_ptr = reinterpret_cast<const __nv_bfloat16*>(dy.data_ptr<at::BFloat16>());
    __nv_bfloat16* dx_ptr = reinterpret_cast<__nv_bfloat16*>(dx.data_ptr<at::BFloat16>());
    const float* w_ptr = w_f32.data_ptr<float>();

    const __nv_bfloat16* dx_res_ptr = nullptr;
    const bool has_dx_res = dx_res.has_value();
    if (has_dx_res) {
        TORCH_CHECK(dx_res->is_cuda() && dx_res->is_contiguous() &&
                        dx_res->scalar_type() == at::kBFloat16 &&
                        dx_res->numel() == x.numel(),
                    "rmsnorm_bwd: dx_res must match x shape/dtype and be contiguous CUDA");
        dx_res_ptr = reinterpret_cast<const __nv_bfloat16*>(dx_res->data_ptr<at::BFloat16>());
    }

    const int num_sm = get_num_sm(x.get_device());
    const float eps_f = static_cast<float>(eps);
    const bool aligned = is_aligned_16(x_ptr) && is_aligned_16(dy_ptr) &&
                         is_aligned_16(dx_ptr) && is_aligned_16(w_ptr) &&
                         (!has_dx_res || is_aligned_16(dx_res_ptr));

    int num_progs = 0;
    at::Tensor partials;

    if (aligned && (C == 192 || C == 384)) {
        const int64_t num_tiles = (M + kWarpsPerCta - 1) / kWarpsPerCta;
        num_progs = static_cast<int>(std::min<int64_t>(num_tiles, static_cast<int64_t>(4) * num_sm));
        partials = at::empty({num_progs, C}, x.options().dtype(at::kFloat));
        float* partials_ptr = partials.data_ptr<float>();

        if (C == 192) {
            if (has_dx_res) {
                rmsnorm_vec24_bwd_stage1_kernel<1, true><<<num_progs, kThreadsPerCta, 0, stream>>>(
                    dy_ptr, dx_res_ptr, x_ptr, w_ptr, dx_ptr, partials_ptr, M, eps_f);
            } else {
                rmsnorm_vec24_bwd_stage1_kernel<1, false><<<num_progs, kThreadsPerCta, 0, stream>>>(
                    dy_ptr, nullptr, x_ptr, w_ptr, dx_ptr, partials_ptr, M, eps_f);
            }
        } else {
            if (has_dx_res) {
                rmsnorm_vec24_bwd_stage1_kernel<2, true><<<num_progs, kThreadsPerCta, 0, stream>>>(
                    dy_ptr, dx_res_ptr, x_ptr, w_ptr, dx_ptr, partials_ptr, M, eps_f);
            } else {
                rmsnorm_vec24_bwd_stage1_kernel<2, false><<<num_progs, kThreadsPerCta, 0, stream>>>(
                    dy_ptr, nullptr, x_ptr, w_ptr, dx_ptr, partials_ptr, M, eps_f);
            }
        }
    } else {
        num_progs = static_cast<int>(std::min<int64_t>(M, static_cast<int64_t>(4) * num_sm));
        partials = at::empty({num_progs, C}, x.options().dtype(at::kFloat));
        float* partials_ptr = partials.data_ptr<float>();
        if (has_dx_res) {
            rmsnorm_generic_bwd_stage1_kernel<true><<<num_progs, kThreadsPerCta, 0, stream>>>(
                dy_ptr, dx_res_ptr, x_ptr, w_ptr, dx_ptr, partials_ptr, M, static_cast<int>(C), eps_f);
        } else {
            rmsnorm_generic_bwd_stage1_kernel<false><<<num_progs, kThreadsPerCta, 0, stream>>>(
                dy_ptr, nullptr, x_ptr, w_ptr, dx_ptr, partials_ptr, M, static_cast<int>(C), eps_f);
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    const float* partials_ptr = partials.data_ptr<float>();
    if (dw.scalar_type() == at::kFloat) {
        launch_stage2_typed<float>(partials_ptr, dw.data_ptr<float>(), num_progs, static_cast<int>(C), stream);
    } else if (dw.scalar_type() == at::kBFloat16) {
        launch_stage2_typed<__nv_bfloat16>(
            partials_ptr,
            reinterpret_cast<__nv_bfloat16*>(dw.data_ptr<at::BFloat16>()),
            num_progs,
            static_cast<int>(C),
            stream);
    } else {
        at::Tensor dw_f32 = at::empty({C}, x.options().dtype(at::kFloat));
        launch_stage2_typed<float>(partials_ptr, dw_f32.data_ptr<float>(), num_progs, static_cast<int>(C), stream);
        dw.copy_(dw_f32);
    }
}

}  // namespace katago_ptx
