// Blackwell (sm_100a, CUDA 12.9) Single-Launch Fused Muon Floored-WD + Scale Apply Kernel.
//
// Replaces stacked_params + row_norm + scaled_temp + foreach_addcmul + foreach_add with ONE
// single CUDA kernel launch across all Muon parameters (zero 39 MiB intermediate buffers).
//
// Exact floating-point semantics matching python/muon/muon.py (_apply_muon_updates,
// _decay_stacked_run_, _apply_updates_with_weight_decay):
//   - Row L2 norm in FP32 per output channel dim 0: r = sqrt(sum_j p[row, j]^2).
//   - If weight_decay == 0: wd_coeff = 0.
//   - Else if plain (no floor, dim < 2, or floor <= 0): wd_coeff = weight_decay.
//   - Else: wd_coeff = (max(0, r - floor) / max(r, floor)) * weight_decay.
//   - Folded update (never reassociated into (1 - lr * wd) * p):
//       scaled_u = float(u) * scale
//       u_total  = fma(wd_coeff, p, scaled_u)
//       p_new    = fma(-lr, u_total, p)
//   Uses IEEE-rounded __fsqrt_rn / __fdiv_rn / __fmul_rn / __fmaf_rn so exact folded-decay
//   precision is preserved even when compiled with --use_fast_math.

#include "ptx_kernels.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace katago_ptx {
namespace {

constexpr int kWarpsPerCta = 8;
constexpr int kThreadsPerCta = kWarpsPerCta * 32;  // 256
constexpr int kHostRingSlots = 16;

constexpr uint8_t kFloorPlain = 0;
constexpr uint8_t kFloorHostScalar = 1;
constexpr uint8_t kFloorDevScalar = 2;
constexpr uint8_t kFloorDevPerRow = 3;

constexpr uint8_t kUpdateFp32 = 0;
constexpr uint8_t kUpdateBf16 = 1;
constexpr uint8_t kUpdateFp16 = 2;

struct alignas(16) MuonParamMeta {
    float* p_ptr;
    const void* u_ptr;
    const float* floor_ptr;
    int64_t row_offset;
    int32_t num_rows;
    int32_t row_len;
    float scale;
    float scalar_floor;
    uint8_t floor_mode;
    uint8_t u_dtype;
    uint16_t pad;
};

struct PinnedSlot {
    void* host_ptr = nullptr;
    size_t capacity = 0;
    cudaEvent_t event = nullptr;
    bool in_use = false;
};

struct DevicePinnedRing {
    PinnedSlot slots[kHostRingSlots];
    uint32_t next_idx = 0;
};

// Intentionally leaked on process exit (CUDA driver shuts down before C++ static destructors).
std::mutex& ring_mutex() {
    static auto* mtx = new std::mutex();
    return *mtx;
}

DevicePinnedRing& get_device_ring_locked(int device) {
    static auto* rings = new std::unordered_map<int, DevicePinnedRing*>();
    auto it = rings->find(device);
    if (it != rings->end()) {
        return *it->second;
    }
    auto* ring = new DevicePinnedRing();
    (*rings)[device] = ring;
    return *ring;
}

__device__ __forceinline__ uint4 ld_global_cs_v4(const void* ptr) {
    uint4 val;
    asm volatile(
        "ld.global.cs.v4.b32 {%0, %1, %2, %3}, [%4];"
        : "=r"(val.x), "=r"(val.y), "=r"(val.z), "=r"(val.w)
        : "l"(ptr));
    return val;
}

__device__ __forceinline__ float4 ld_global_ca_f4(const float* ptr) {
    float4 val;
    asm volatile(
        "ld.global.ca.v4.f32 {%0, %1, %2, %3}, [%4];"
        : "=f"(val.x), "=f"(val.y), "=f"(val.z), "=f"(val.w)
        : "l"(ptr));
    return val;
}

__device__ __forceinline__ float4 ld_global_cs_f4(const float* ptr) {
    float4 val;
    asm volatile(
        "ld.global.cs.v4.f32 {%0, %1, %2, %3}, [%4];"
        : "=f"(val.x), "=f"(val.y), "=f"(val.z), "=f"(val.w)
        : "l"(ptr));
    return val;
}

__device__ __forceinline__ void st_global_wb_f4(float* ptr, float4 val) {
    asm volatile(
        "st.global.wb.v4.f32 [%0], {%1, %2, %3, %4};"
        :
        : "l"(ptr), "f"(val.x), "f"(val.y), "f"(val.z), "f"(val.w)
        : "memory");
}

__device__ __forceinline__ float2 bf16x2_to_float2(uint32_t bits) {
    __nv_bfloat162 v;
    std::memcpy(&v, &bits, sizeof(v));
    return __bfloat1622float2(v);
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

__device__ __forceinline__ float apply_one(
    float p_val, float u_val, float scale, float wd_coeff, float neg_lr) {
    // Explicit IEEE-rounded FMA sequence prevents compiler reassociation into (1 - lr*wd)*p.
    float scaled_u = __fmul_rn(u_val, scale);
    float u_total = __fmaf_rn(wd_coeff, p_val, scaled_u);
    return __fmaf_rn(neg_lr, u_total, p_val);
}

__device__ __forceinline__ float load_u_scalar(const void* u_row, int idx, uint8_t u_dtype) {
    if (u_dtype == kUpdateBf16) {
        return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(u_row)[idx]);
    } else if (u_dtype == kUpdateFp32) {
        return reinterpret_cast<const float*>(u_row)[idx];
    } else {
        return __half2float(reinterpret_cast<const __half*>(u_row)[idx]);
    }
}

__global__ __launch_bounds__(kThreadsPerCta, 4)
void muon_apply_floored_wd_kernel(
    const MuonParamMeta* __restrict__ metas,
    int num_params,
    int64_t total_rows,
    float neg_lr,
    float wd_f) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t stride_rows = static_cast<int64_t>(gridDim.x) * kWarpsPerCta;

    for (int64_t global_row = static_cast<int64_t>(blockIdx.x) * kWarpsPerCta + warp_id;
         global_row < total_rows;
         global_row += stride_rows) {
        // Warp-uniform binary search for parameter owning global_row.
        int lo = 0;
        int hi = num_params - 1;
        while (lo < hi) {
            int mid = (lo + hi + 1) >> 1;
            if (metas[mid].row_offset <= global_row) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }

        const MuonParamMeta meta = metas[lo];
        const int64_t local_row = global_row - meta.row_offset;
        const int row_len = meta.row_len;
        const float scale = meta.scale;
        const uint8_t u_dtype = meta.u_dtype;

        float* __restrict__ p_row = meta.p_ptr + local_row * row_len;
        const size_t u_elem_bytes = (u_dtype == kUpdateFp32) ? 4u : 2u;
        const uint8_t* __restrict__ u_row_bytes =
            static_cast<const uint8_t*>(meta.u_ptr) + static_cast<size_t>(local_row * row_len) * u_elem_bytes;

        float floor_val = 0.0f;
        if (wd_f != 0.0f) {
            if (meta.floor_mode == kFloorHostScalar) {
                floor_val = meta.scalar_floor;
            } else if (meta.floor_mode == kFloorDevScalar) {
                floor_val = __ldg(meta.floor_ptr);
            } else if (meta.floor_mode == kFloorDevPerRow) {
                floor_val = __ldg(meta.floor_ptr + local_row);
            }
        }
        const bool use_floor_norm = (wd_f != 0.0f) && (floor_val > 0.0f);
        const bool p_aligned16 = (reinterpret_cast<uintptr_t>(p_row) & 15u) == 0u;
        const bool u_aligned16 = (reinterpret_cast<uintptr_t>(u_row_bytes) & 15u) == 0u;

        // Register-cached single-HBM-read fast path for common KataGo rows (row_len <= 512,
        // divisible by 8, 16B aligned, BF16 update, floored WD): avoids even L1 reload of p_row.
        if (use_floor_norm && u_dtype == kUpdateBf16 && p_aligned16 && u_aligned16 &&
            row_len <= 512 && (row_len & 7) == 0) {
            const int nvec8 = row_len >> 3;
            float4 p0_buf[2];
            float4 p1_buf[2];
            float sum_sq = 0.0f;

            #pragma unroll
            for (int iter = 0; iter < 2; ++iter) {
                const int v = iter * 32 + lane;
                if (v < nvec8) {
                    const int col = v << 3;
                    float4 a = ld_global_cs_f4(p_row + col);
                    float4 b = ld_global_cs_f4(p_row + col + 4);
                    p0_buf[iter] = a;
                    p1_buf[iter] = b;
                    sum_sq = __fmaf_rn(a.x, a.x, sum_sq);
                    sum_sq = __fmaf_rn(a.y, a.y, sum_sq);
                    sum_sq = __fmaf_rn(a.z, a.z, sum_sq);
                    sum_sq = __fmaf_rn(a.w, a.w, sum_sq);
                    sum_sq = __fmaf_rn(b.x, b.x, sum_sq);
                    sum_sq = __fmaf_rn(b.y, b.y, sum_sq);
                    sum_sq = __fmaf_rn(b.z, b.z, sum_sq);
                    sum_sq = __fmaf_rn(b.w, b.w, sum_sq);
                }
            }

            sum_sq = warp_reduce_sum_f32(sum_sq);
            const float r = __fsqrt_rn(sum_sq);
            const float excess = fmaxf(0.0f, r - floor_val);
            const float denom = fmaxf(r, floor_val);
            const float wd_coeff = __fmul_rn(__fdiv_rn(excess, denom), wd_f);

            const __nv_bfloat16* __restrict__ u_bf16 =
                reinterpret_cast<const __nv_bfloat16*>(u_row_bytes);

            #pragma unroll
            for (int iter = 0; iter < 2; ++iter) {
                const int v = iter * 32 + lane;
                if (v < nvec8) {
                    const int col = v << 3;
                    uint4 uv = ld_global_cs_v4(u_bf16 + col);
                    float2 u0 = bf16x2_to_float2(uv.x);
                    float2 u1 = bf16x2_to_float2(uv.y);
                    float2 u2 = bf16x2_to_float2(uv.z);
                    float2 u3 = bf16x2_to_float2(uv.w);
                    float4 a = p0_buf[iter];
                    float4 b = p1_buf[iter];
                    a.x = apply_one(a.x, u0.x, scale, wd_coeff, neg_lr);
                    a.y = apply_one(a.y, u0.y, scale, wd_coeff, neg_lr);
                    a.z = apply_one(a.z, u1.x, scale, wd_coeff, neg_lr);
                    a.w = apply_one(a.w, u1.y, scale, wd_coeff, neg_lr);
                    b.x = apply_one(b.x, u2.x, scale, wd_coeff, neg_lr);
                    b.y = apply_one(b.y, u2.y, scale, wd_coeff, neg_lr);
                    b.z = apply_one(b.z, u3.x, scale, wd_coeff, neg_lr);
                    b.w = apply_one(b.w, u3.y, scale, wd_coeff, neg_lr);
                    st_global_wb_f4(p_row + col, a);
                    st_global_wb_f4(p_row + col + 4, b);
                }
            }
            continue;
        }

        // General path: Pass 1 computes row L2 norm when floored WD is active.
        float wd_coeff = wd_f;
        if (use_floor_norm) {
            float sum_sq = 0.0f;
            if (p_aligned16) {
                const int nvec4 = row_len >> 2;
                for (int v = lane; v < nvec4; v += 32) {
                    float4 a = ld_global_ca_f4(p_row + (v << 2));
                    sum_sq = __fmaf_rn(a.x, a.x, sum_sq);
                    sum_sq = __fmaf_rn(a.y, a.y, sum_sq);
                    sum_sq = __fmaf_rn(a.z, a.z, sum_sq);
                    sum_sq = __fmaf_rn(a.w, a.w, sum_sq);
                }
                for (int j = (nvec4 << 2) + lane; j < row_len; j += 32) {
                    float pv = p_row[j];
                    sum_sq = __fmaf_rn(pv, pv, sum_sq);
                }
            } else {
                for (int j = lane; j < row_len; j += 32) {
                    float pv = p_row[j];
                    sum_sq = __fmaf_rn(pv, pv, sum_sq);
                }
            }
            sum_sq = warp_reduce_sum_f32(sum_sq);
            const float r = __fsqrt_rn(sum_sq);
            const float excess = fmaxf(0.0f, r - floor_val);
            const float denom = fmaxf(r, floor_val);
            wd_coeff = __fmul_rn(__fdiv_rn(excess, denom), wd_f);
        }

        // Pass 2: vectorized update in-place (p_row hits L1 after Pass 1 for rows up to ~16 KB).
        if (u_dtype == kUpdateBf16 && p_aligned16 && u_aligned16) {
            const __nv_bfloat16* __restrict__ u_bf16 =
                reinterpret_cast<const __nv_bfloat16*>(u_row_bytes);
            const int nvec8 = row_len >> 3;
            for (int v = lane; v < nvec8; v += 32) {
                const int col = v << 3;
                float4 a = ld_global_ca_f4(p_row + col);
                float4 b = ld_global_ca_f4(p_row + col + 4);
                uint4 uv = ld_global_cs_v4(u_bf16 + col);
                float2 u0 = bf16x2_to_float2(uv.x);
                float2 u1 = bf16x2_to_float2(uv.y);
                float2 u2 = bf16x2_to_float2(uv.z);
                float2 u3 = bf16x2_to_float2(uv.w);
                a.x = apply_one(a.x, u0.x, scale, wd_coeff, neg_lr);
                a.y = apply_one(a.y, u0.y, scale, wd_coeff, neg_lr);
                a.z = apply_one(a.z, u1.x, scale, wd_coeff, neg_lr);
                a.w = apply_one(a.w, u1.y, scale, wd_coeff, neg_lr);
                b.x = apply_one(b.x, u2.x, scale, wd_coeff, neg_lr);
                b.y = apply_one(b.y, u2.y, scale, wd_coeff, neg_lr);
                b.z = apply_one(b.z, u3.x, scale, wd_coeff, neg_lr);
                b.w = apply_one(b.w, u3.y, scale, wd_coeff, neg_lr);
                st_global_wb_f4(p_row + col, a);
                st_global_wb_f4(p_row + col + 4, b);
            }
            for (int j = (nvec8 << 3) + lane; j < row_len; j += 32) {
                float uv = __bfloat162float(u_bf16[j]);
                p_row[j] = apply_one(p_row[j], uv, scale, wd_coeff, neg_lr);
            }
        } else if (u_dtype == kUpdateFp32 && p_aligned16 && u_aligned16) {
            const float* __restrict__ u_f32 = reinterpret_cast<const float*>(u_row_bytes);
            const int nvec4 = row_len >> 2;
            for (int v = lane; v < nvec4; v += 32) {
                const int col = v << 2;
                float4 a = ld_global_ca_f4(p_row + col);
                float4 uv = ld_global_cs_f4(u_f32 + col);
                a.x = apply_one(a.x, uv.x, scale, wd_coeff, neg_lr);
                a.y = apply_one(a.y, uv.y, scale, wd_coeff, neg_lr);
                a.z = apply_one(a.z, uv.z, scale, wd_coeff, neg_lr);
                a.w = apply_one(a.w, uv.w, scale, wd_coeff, neg_lr);
                st_global_wb_f4(p_row + col, a);
            }
            for (int j = (nvec4 << 2) + lane; j < row_len; j += 32) {
                p_row[j] = apply_one(p_row[j], u_f32[j], scale, wd_coeff, neg_lr);
            }
        } else {
            for (int j = lane; j < row_len; j += 32) {
                float uv = load_u_scalar(u_row_bytes, j, u_dtype);
                p_row[j] = apply_one(p_row[j], uv, scale, wd_coeff, neg_lr);
            }
        }
    }
}

}  // namespace

void launch_muon_apply_floored_wd(
    const std::vector<at::Tensor>& params,
    const std::vector<at::Tensor>& updates,
    const std::vector<double>& scales,
    const std::vector<c10::optional<at::Tensor>>& floors,
    double lr,
    double weight_decay,
    cudaStream_t stream) {
    const size_t n = params.size();
    TORCH_CHECK(updates.size() == n, "muon_apply_floored_wd: updates length mismatch");
    TORCH_CHECK(scales.size() == n, "muon_apply_floored_wd: scales length mismatch");
    TORCH_CHECK(floors.size() == n, "muon_apply_floored_wd: floors length mismatch");
    if (n == 0) {
        return;
    }

    const at::Device device = params[0].device();
    TORCH_CHECK(device.is_cuda(), "muon_apply_floored_wd: params must be CUDA tensors");
    const int dev_idx = device.index();

    std::vector<MuonParamMeta> host_metas;
    host_metas.reserve(n);
    std::vector<at::Tensor> keep_alive;
    int64_t total_rows = 0;

    for (size_t i = 0; i < n; ++i) {
        const at::Tensor& p = params[i];
        const at::Tensor& u_in = updates[i];
        TORCH_CHECK(p.is_cuda() && p.device() == device,
                    "muon_apply_floored_wd: all params must be on the same CUDA device");
        TORCH_CHECK(p.scalar_type() == at::kFloat && p.is_contiguous(),
                    "muon_apply_floored_wd: params must be contiguous float32");
        TORCH_CHECK(u_in.is_cuda() && u_in.device() == device,
                    "muon_apply_floored_wd: updates must be on the same CUDA device as params");
        TORCH_CHECK(u_in.numel() == p.numel(),
                    "muon_apply_floored_wd: update numel mismatch with param");

        const int64_t numel = p.numel();
        if (numel == 0) {
            continue;
        }

        at::Tensor u_contig = u_in.is_contiguous() ? u_in : u_in.contiguous();
        uint8_t u_dtype = kUpdateBf16;
        if (u_contig.scalar_type() == at::kBFloat16) {
            u_dtype = kUpdateBf16;
        } else if (u_contig.scalar_type() == at::kFloat) {
            u_dtype = kUpdateFp32;
        } else if (u_contig.scalar_type() == at::kHalf) {
            u_dtype = kUpdateFp16;
        } else {
            u_contig = u_contig.to(at::kFloat).contiguous();
            u_dtype = kUpdateFp32;
        }
        keep_alive.push_back(u_contig);

        const int64_t num_rows_64 = (p.dim() >= 2) ? p.size(0) : 1;
        const int64_t row_len_64 = numel / num_rows_64;
        TORCH_CHECK(num_rows_64 > 0 && num_rows_64 <= INT32_MAX,
                    "muon_apply_floored_wd: num_rows out of int32 range");
        TORCH_CHECK(row_len_64 > 0 && row_len_64 <= INT32_MAX,
                    "muon_apply_floored_wd: row_len out of int32 range");

        MuonParamMeta meta{};
        meta.p_ptr = p.data_ptr<float>();
        meta.u_ptr = u_contig.data_ptr();
        meta.floor_ptr = nullptr;
        meta.row_offset = total_rows;
        meta.num_rows = static_cast<int32_t>(num_rows_64);
        meta.row_len = static_cast<int32_t>(row_len_64);
        meta.scale = static_cast<float>(scales[i]);
        meta.scalar_floor = 0.0f;
        meta.floor_mode = kFloorPlain;
        meta.u_dtype = u_dtype;
        meta.pad = 0;

        if (p.dim() >= 2 && floors[i].has_value() && floors[i]->defined()) {
            const at::Tensor& f = *floors[i];
            if (f.numel() == 1) {
                if (f.is_cpu()) {
                    float fval = f.item<float>();
                    if (fval > 0.0f) {
                        meta.scalar_floor = fval;
                        meta.floor_mode = kFloorHostScalar;
                    }
                } else {
                    TORCH_CHECK(f.is_cuda() && f.device() == device,
                                "muon_apply_floored_wd: CUDA floor tensor must be on param device");
                    at::Tensor f_use = (f.scalar_type() == at::kFloat && f.is_contiguous())
                        ? f
                        : f.to(at::kFloat).contiguous();
                    keep_alive.push_back(f_use);
                    meta.floor_ptr = f_use.data_ptr<float>();
                    meta.floor_mode = kFloorDevScalar;
                }
            } else {
                TORCH_CHECK(f.numel() == num_rows_64,
                            "muon_apply_floored_wd: floor tensor must have numel 1 or param.size(0)");
                at::Tensor f_use = (f.is_cuda() && f.device() == device &&
                                    f.scalar_type() == at::kFloat && f.is_contiguous())
                    ? f
                    : f.to(at::TensorOptions().dtype(at::kFloat).device(device)).contiguous();
                keep_alive.push_back(f_use);
                meta.floor_ptr = f_use.data_ptr<float>();
                meta.floor_mode = kFloorDevPerRow;
            }
        }

        host_metas.push_back(meta);
        total_rows += num_rows_64;
    }

    if (host_metas.empty() || total_rows == 0) {
        return;
    }

    const int num_params = static_cast<int>(host_metas.size());
    const size_t meta_bytes = host_metas.size() * sizeof(MuonParamMeta);
    at::Tensor meta_dev = at::empty(
        {static_cast<int64_t>(meta_bytes)},
        at::TensorOptions().dtype(at::kByte).device(device));

    cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
    cudaError_t cap_err = cudaStreamIsCapturing(stream, &capture_status);
    if (cap_err == cudaSuccess && capture_status == cudaStreamCaptureStatusNone) {
        std::lock_guard<std::mutex> lock(ring_mutex());
        DevicePinnedRing& ring = get_device_ring_locked(dev_idx);
        PinnedSlot& slot = ring.slots[ring.next_idx % kHostRingSlots];
        ring.next_idx++;

        if (slot.in_use && slot.event != nullptr) {
            C10_CUDA_CHECK(cudaEventSynchronize(slot.event));
        }
        if (slot.capacity < meta_bytes) {
            if (slot.host_ptr != nullptr) {
                C10_CUDA_CHECK(cudaFreeHost(slot.host_ptr));
                slot.host_ptr = nullptr;
                slot.capacity = 0;
            }
            const size_t alloc_bytes = std::max<size_t>(meta_bytes, 16384u);
            C10_CUDA_CHECK(cudaHostAlloc(&slot.host_ptr, alloc_bytes, cudaHostAllocDefault));
            slot.capacity = alloc_bytes;
        }
        if (slot.event == nullptr) {
            C10_CUDA_CHECK(cudaEventCreateWithFlags(&slot.event, cudaEventDisableTiming));
        }

        std::memcpy(slot.host_ptr, host_metas.data(), meta_bytes);
        C10_CUDA_CHECK(cudaMemcpyAsync(
            meta_dev.data_ptr(), slot.host_ptr, meta_bytes, cudaMemcpyHostToDevice, stream));
        C10_CUDA_CHECK(cudaEventRecord(slot.event, stream));
        slot.in_use = true;
    } else {
        at::Tensor meta_cpu = at::empty(
            {static_cast<int64_t>(meta_bytes)},
            at::TensorOptions().dtype(at::kByte).device(at::kCPU));
        std::memcpy(meta_cpu.data_ptr(), host_metas.data(), meta_bytes);
        meta_dev.copy_(meta_cpu, /*non_blocking=*/false);
    }

    const int grid = static_cast<int>(
        std::min<int64_t>((total_rows + kWarpsPerCta - 1) / kWarpsPerCta, 65535));

    muon_apply_floored_wd_kernel<<<grid, kThreadsPerCta, 0, stream>>>(
        reinterpret_cast<const MuonParamMeta*>(meta_dev.data_ptr()),
        num_params,
        total_rows,
        static_cast<float>(-lr),
        static_cast<float>(weight_decay));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace katago_ptx
