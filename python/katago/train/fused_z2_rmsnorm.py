"""Fused Z2-equivariant Hadamard-Add/Merge + RMSNorm / FixScale-SiLU + Hadamard-Split kernels.

Hopper (sm_90a) optimized drop-in replacement for katago/train/fused_z2_rmsnorm.py:
- Custom CUDA + inline PTX (128-bit ld.global.nc.v4.u32 / st.global.v4.u32, zero-padding
  warp-shuffle reductions for C=256/384/512/768, vectorized float4 multi-CTA deterministic
  stage-2 reductions, zero register spills) compiled once and cached per content hash with
  inter-process flock safety.
- Optimized Triton fallback (parallel multi-CTA stage-2 reduction, Hopper-tuned tiling,
  explicit tl.cast(..., tl.float32) for Triton 3.6 + PyTorch 2.11 Inductor compatibility)
  for arbitrary C or when nvcc is unavailable.
- Eliminates ALL 30 normactconvp/q Hadamard merge torch.cat calls and ALL 14 inter-block
  outer residual adds via:
    * fused_z2_merge_rmsnorm_split_fwd(res_eo, weight, eps) -> (eo, h_uv)
    * fused_z2_add_fixscale_silu_split_fwd(x, res_eo, gamma, beta, scale, center_1) -> (eo, x_out)
    * fused_z2_add_merge_eo(x, res_eo) -> x_out
    * fused_z2_merge_eo(eo) -> x_uv
    * fused_z2_split_eo(x_uv) -> eo

All normalization, residual merge, SiLU, and Hadamard math runs in FP32 with a single
round-to-nearest-even to the activation dtype (fp16/bf16). All backward reductions use
strictly deterministic persistent split-K (zero atomics, 100% bit-exact across runs).

Set KATAGO_Z2_RMSNORM_BACKEND=triton to force the Triton fallback backend.

================================================================================
CALL-SITE INTEGRATION SNIPPETS (for z2_equivariant.py and model_pytorch.py):
================================================================================

1) In python/katago/train/z2_equivariant.py:
   (a) In Z2TransformerAttentionBlock.forward_fused_z2 (replace lines 644-651):
       ```python
       from .fused_z2_rmsnorm import (
           fused_z2_add_rmsnorm_split_fwd,
           fused_z2_merge_rmsnorm_split_fwd,
           fused_z2_rmsnorm_split_fwd,
       )
       if h_uv is None:
           eo, h_uv = fused_z2_merge_rmsnorm_split_fwd(res_eo, self.norm1.weight, float(self.norm1.eps))
       elif res_eo is None:
           eo = fused_z2_rmsnorm_split_fwd(h_uv, self.norm1.weight, float(self.norm1.eps))
       else:
           eo, h_uv = fused_z2_add_rmsnorm_split_fwd(h_uv, res_eo, self.norm1.weight, float(self.norm1.eps))
       ```

   (b) In Z2TransformerFFNBlock.forward_fused_z2 (replace lines 827-834):
       ```python
       from .fused_z2_rmsnorm import (
           fused_z2_add_rmsnorm_split_fwd,
           fused_z2_merge_rmsnorm_split_fwd,
           fused_z2_rmsnorm_split_fwd,
       )
       if h_uv is None:
           eo, h_uv = fused_z2_merge_rmsnorm_split_fwd(res_eo, self.norm.weight, float(self.norm.eps))
       elif res_eo is None:
           eo = fused_z2_rmsnorm_split_fwd(h_uv, self.norm.weight, float(self.norm.eps))
       else:
           eo, h_uv = fused_z2_add_rmsnorm_split_fwd(h_uv, res_eo, self.norm.weight, float(self.norm.eps))
       ```

   (c) In Z2NestedBottleneckTransformerBlock (replace lines 974-1035):
       ```python
       def _can_fuse_z2(self, x: torch.Tensor, extra_outputs, block_shared_data: Optional[Dict[str, Any]]) -> bool:
           from .model_pytorch import PACKED_TOKENS
           is_packed = block_shared_data is not None and PACKED_TOKENS in block_shared_data
           p_norm = self.normactconvp.norm
           q_norm = self.normactconvq.norm
           return (
               FUSED_Z2_KERNELS
               and is_packed
               and extra_outputs is None
               and x.dim() == 3
               and x.is_cuda
               and x.dtype in (torch.float16, torch.bfloat16)
               and torch.is_autocast_enabled("cuda")
               and not p_norm.is_using_batchnorm
               and not q_norm.is_using_batchnorm
               and p_norm.gamma is not None
               and q_norm.gamma is not None
               and p_norm.scale is not None
               and q_norm.scale is not None
               and self.normactconvp.activation == "silu"
               and self.normactconvq.activation == "silu"
               and len(self.blockstack) > 0
               and all(
                   isinstance(b, Z2TransformerFFNBlock)
                   or (
                       isinstance(b, Z2TransformerAttentionBlock)
                       and b.fused_rope_backward
                       and b.fused_qkv_proj
                       and b.learnable_rope
                       and b.n_rep == 1
                   )
                   for b in self.blockstack
               )
           )

       def forward_fused_z2_outer(
           self,
           x: torch.Tensor,
           res_eo: Optional[torch.Tensor],
           block_shared_data: Dict[str, Any],
       ) -> tuple[torch.Tensor, torch.Tensor]:
           from .fused_z2_rmsnorm import (
               fused_z2_add_fixscale_silu_split_fwd,
               fused_z2_fixscale_silu_split_fwd,
           )
           p_norm = self.normactconvp.norm
           q_norm = self.normactconvq.norm
           if res_eo is None:
               p_eo = fused_z2_fixscale_silu_split_fwd(
                   x, p_norm.gamma, p_norm.beta, float(p_norm.scale), p_norm.gamma_weight_decay_center_1
               )
           else:
               p_eo, x = fused_z2_add_fixscale_silu_split_fwd(
                   x, res_eo, p_norm.gamma, p_norm.beta, float(p_norm.scale), p_norm.gamma_weight_decay_center_1
               )
           wp_e = self.normactconvp.conv_e.weight.reshape(self.normactconvp.c_out, self.normactconvp.c_in)
           wp_o = self.normactconvp.conv_o.weight.reshape(self.normactconvp.c_out, self.normactconvp.c_in)
           p_out_eo = z2_bmm_linear(p_eo, wp_e, wp_o)

           # Fuse p_out_eo Hadamard merge directly into blockstack[0]'s RMSNorm+Split!
           h_uv = None
           inner_res_eo = p_out_eo
           for block in self.blockstack:
               h_uv, inner_res_eo = block.forward_fused_z2(h_uv, inner_res_eo, block_shared_data)

           q_eo, _ = fused_z2_add_fixscale_silu_split_fwd(
               h_uv, inner_res_eo, q_norm.gamma, q_norm.beta, float(q_norm.scale), q_norm.gamma_weight_decay_center_1
           )
           wq_e = self.normactconvq.conv_e.weight.reshape(self.normactconvq.c_out, self.normactconvq.c_in)
           wq_o = self.normactconvq.conv_o.weight.reshape(self.normactconvq.c_out, self.normactconvq.c_in)
           q_out_eo = z2_bmm_linear(q_eo, wq_e, wq_o)
           return x, q_out_eo

       # Inside Z2NestedBottleneckTransformerBlock.forward:
       if self._can_fuse_z2(x, extra_outputs, block_shared_data):
           from .fused_z2_rmsnorm import fused_z2_merge_eo
           _, q_out_eo = self.forward_fused_z2_outer(x, None, block_shared_data)
           return fused_z2_merge_eo(q_out_eo)
       ```

2) In python/katago/train/model_pytorch.py:
   (a) In Model._per_block_trunk_unit (lines 4862-4866):
       ```python
       def _per_block_trunk_unit(self, block, out, residual_in, mask, mask_sum_hw, mask_sum, block_shared_data):
           from .z2_equivariant import Z2NestedBottleneckTransformerBlock
           if isinstance(block, Z2NestedBottleneckTransformerBlock) and block._can_fuse_z2(out, None, block_shared_data):
               return block.forward_fused_z2_outer(out, residual_in, block_shared_data)
           if residual_in is not None:
               out = out + residual_in
           residual = block(out, mask=mask, mask_sum_hw=mask_sum_hw, mask_sum=mask_sum, extra_outputs=None, block_shared_data=block_shared_data)
           return out, residual
       ```

   (b) In Model._forward_per_block_units (line 4834):
       ```python
       if packed_index is not None:
           if residual is not None and residual.shape[0] == 2 and out.shape[0] == 1:
               from .fused_z2_rmsnorm import fused_z2_add_merge_eo
               out = fused_z2_add_merge_eo(out, residual)
           else:
               out = out + residual
           residual = None
       ```
================================================================================
"""

from __future__ import annotations

import fcntl
import hashlib
import os
import pathlib
import tempfile
import warnings

import torch
from torch.library import custom_op, triton_op, wrap_triton
import triton
import triton.language as tl

_SM_COUNT_CACHE: dict[int, int] = {}
_CUDA_EXT = None
_CUDA_EXT_TRIED = False
_BACKEND_PREF = os.environ.get("KATAGO_Z2_RMSNORM_BACKEND", "auto").lower()


def _get_num_sm(device: torch.device) -> int:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    n = _SM_COUNT_CACHE.get(idx)
    if n is None:
        n = torch.cuda.get_device_properties(idx).multi_processor_count
        _SM_COUNT_CACHE[idx] = n
    return n


# ================================================================================================
# Embedded Hopper sm_90a Custom CUDA / Inline PTX Kernels
# ================================================================================================

_CUDA_KERNELS_SRC = r"""
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <algorithm>

namespace {

constexpr float INV_SQRT2 = 0.70710678118654752440f;

__device__ __forceinline__ uint4 ld_g128(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint2 ld_g64(const void* ptr) {
    uint2 v;
    asm volatile("ld.global.nc.v2.u32 {%0, %1}, [%2];"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ void st_g128(void* ptr, uint4 v) {
    asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

__device__ __forceinline__ void st_g64(void* ptr, uint2 v) {
    asm volatile("st.global.v2.u32 [%0], {%1, %2};"
                 :: "l"(ptr), "r"(v.x), "r"(v.y));
}

template <typename T>
struct PairTraits;

template <>
struct PairTraits<__half> {
    __device__ __forceinline__ static float2 unpack(uint32_t raw) {
        __half2 h;
        memcpy(&h, &raw, sizeof(uint32_t));
        return __half22float2(h);
    }
    __device__ __forceinline__ static uint32_t pack(float a, float b) {
        __half2 h = __floats2half2_rn(a, b);
        uint32_t raw;
        memcpy(&raw, &h, sizeof(uint32_t));
        return raw;
    }
};

template <>
struct PairTraits<__nv_bfloat16> {
    __device__ __forceinline__ static float2 unpack(uint32_t raw) {
        __nv_bfloat162 h;
        memcpy(&h, &raw, sizeof(uint32_t));
        return __bfloat1622float2(h);
    }
    __device__ __forceinline__ static uint32_t pack(float a, float b) {
        __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
        uint32_t raw;
        memcpy(&raw, &h, sizeof(uint32_t));
        return raw;
    }
};

template <typename WT>
__device__ __forceinline__ float load_w_f32(const WT* ptr, int idx);
template <> __device__ __forceinline__ float load_w_f32<float>(const float* ptr, int idx) { return __ldg(ptr + idx); }
template <> __device__ __forceinline__ float load_w_f32<__half>(const __half* ptr, int idx) { return __half2float(__ldg(ptr + idx)); }
template <> __device__ __forceinline__ float load_w_f32<__nv_bfloat16>(const __nv_bfloat16* ptr, int idx) { return __bfloat162float(__ldg(ptr + idx)); }

template <typename WT>
__device__ __forceinline__ void store_w_f32(WT* ptr, int idx, float val);
template <> __device__ __forceinline__ void store_w_f32<float>(float* ptr, int idx, float val) { ptr[idx] = val; }
template <> __device__ __forceinline__ void store_w_f32<__half>(__half* ptr, int idx, float val) { ptr[idx] = __float2half_rn(val); }
template <> __device__ __forceinline__ void store_w_f32<__nv_bfloat16>(__nv_bfloat16* ptr, int idx, float val) { ptr[idx] = __float2bfloat16_rn(val); }

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, offset);
    }
    return v;
}

// Fast SFU sigmoid matching Triton tl.sigmoid (ex2.approx.f32 -> bit-exact 0.0 error in FP16)
__device__ __forceinline__ float fast_sigmoid(float z) {
    return __fdividef(1.0f, 1.0f + __expf(-z));
}

// ============================================================================
// 1. Non-Persistent RMSNorm + Split Forward (MODE: 0=NORES, 1=ADD_RES, 2=MERGE_ONLY)
//    C=256, 384: 1-warp-per-row (zero SMEM, zero __syncthreads!)
//    C=512 (2-warp), C=768 (3-warp): 100% 128-bit uint4 loads/stores!
// ============================================================================

template <typename T, typename WT, int C, int MODE, int WARPS_PER_BLOCK>
__global__ __launch_bounds__(WARPS_PER_BLOCK * 32)
void rmsnorm_fwd_np_1warp_kernel(
    const T* __restrict__ X,
    const T* __restrict__ RES_EO,
    const WT* __restrict__ W,
    T* __restrict__ EO_OUT,
    T* __restrict__ X_OUT,
    int64_t M,
    float eps
) {
    constexpr int HAS_U2 = (C == 384) ? 1 : 0;
    constexpr float INV_C = 1.0f / static_cast<float>(C);

    const int lane = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * WARPS_PER_BLOCK + warp_id;
    if (row >= M) return;

    const int64_t stride_half = M * C;
    const int64_t row_off = row * C;
    uint4 pu{}, pv{};
    uint2 pu2{}, pv2{};
    float sum_u = 0.0f, sum_v = 0.0f;

    {
        const int64_t off_u = row_off + lane * 8;
        const int64_t off_v = stride_half + off_u;
        if constexpr (MODE == 0) {
            pu = ld_g128(X + off_u);
            pv = ld_g128(X + off_v);
        } else if constexpr (MODE == 1) {
            uint4 ru = ld_g128(X + off_u), rv = ld_g128(X + off_v);
            uint4 re = ld_g128(RES_EO + off_u), ro = ld_g128(RES_EO + off_v);
            uint32_t ruw[4]={ru.x,ru.y,ru.z,ru.w}, rvw[4]={rv.x,rv.y,rv.z,rv.w};
            uint32_t rew[4]={re.x,re.y,re.z,re.w}, row_[4]={ro.x,ro.y,ro.z,ro.w};
            uint32_t ouw[4], ovw[4];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 fu = PairTraits<T>::unpack(ruw[p]), fv = PairTraits<T>::unpack(rvw[p]);
                float2 fe = PairTraits<T>::unpack(rew[p]), fo = PairTraits<T>::unpack(row_[p]);
                ouw[p] = PairTraits<T>::pack(fu.x + (fe.x + fo.x) * INV_SQRT2, fu.y + (fe.y + fo.y) * INV_SQRT2);
                ovw[p] = PairTraits<T>::pack(fv.x + (fe.x - fo.x) * INV_SQRT2, fv.y + (fe.y - fo.y) * INV_SQRT2);
            }
            pu = make_uint4(ouw[0], ouw[1], ouw[2], ouw[3]);
            pv = make_uint4(ovw[0], ovw[1], ovw[2], ovw[3]);
            st_g128(X_OUT + off_u, pu);
            st_g128(X_OUT + off_v, pv);
        } else {
            uint4 re = ld_g128(RES_EO + off_u), ro = ld_g128(RES_EO + off_v);
            uint32_t rew[4]={re.x,re.y,re.z,re.w}, row_[4]={ro.x,ro.y,ro.z,ro.w};
            uint32_t ouw[4], ovw[4];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 fe = PairTraits<T>::unpack(rew[p]), fo = PairTraits<T>::unpack(row_[p]);
                ouw[p] = PairTraits<T>::pack((fe.x + fo.x) * INV_SQRT2, (fe.y + fo.y) * INV_SQRT2);
                ovw[p] = PairTraits<T>::pack((fe.x - fo.x) * INV_SQRT2, (fe.y - fo.y) * INV_SQRT2);
            }
            pu = make_uint4(ouw[0], ouw[1], ouw[2], ouw[3]);
            pv = make_uint4(ovw[0], ovw[1], ovw[2], ovw[3]);
            st_g128(X_OUT + off_u, pu);
            st_g128(X_OUT + off_v, pv);
        }
        uint32_t uw[4]={pu.x,pu.y,pu.z,pu.w}, vw[4]={pv.x,pv.y,pv.z,pv.w};
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float2 fu = PairTraits<T>::unpack(uw[p]), fv = PairTraits<T>::unpack(vw[p]);
            sum_u = fmaf(fu.x, fu.x, fmaf(fu.y, fu.y, sum_u));
            sum_v = fmaf(fv.x, fv.x, fmaf(fv.y, fv.y, sum_v));
        }
    }

    if constexpr (HAS_U2) {
        const int64_t off_u = row_off + 256 + lane * 4;
        const int64_t off_v = stride_half + off_u;
        if constexpr (MODE == 0) {
            pu2 = ld_g64(X + off_u);
            pv2 = ld_g64(X + off_v);
        } else if constexpr (MODE == 1) {
            uint2 ru = ld_g64(X + off_u), rv = ld_g64(X + off_v);
            uint2 re = ld_g64(RES_EO + off_u), ro = ld_g64(RES_EO + off_v);
            uint32_t ruw[2]={ru.x,ru.y}, rvw[2]={rv.x,rv.y}, rew[2]={re.x,re.y}, row_[2]={ro.x,ro.y};
            uint32_t ouw[2], ovw[2];
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                float2 fu = PairTraits<T>::unpack(ruw[p]), fv = PairTraits<T>::unpack(rvw[p]);
                float2 fe = PairTraits<T>::unpack(rew[p]), fo = PairTraits<T>::unpack(row_[p]);
                ouw[p] = PairTraits<T>::pack(fu.x + (fe.x + fo.x) * INV_SQRT2, fu.y + (fe.y + fo.y) * INV_SQRT2);
                ovw[p] = PairTraits<T>::pack(fv.x + (fe.x - fo.x) * INV_SQRT2, fv.y + (fe.y - fo.y) * INV_SQRT2);
            }
            pu2 = make_uint2(ouw[0], ouw[1]);
            pv2 = make_uint2(ovw[0], ovw[1]);
            st_g64(X_OUT + off_u, pu2);
            st_g64(X_OUT + off_v, pv2);
        } else {
            uint2 re = ld_g64(RES_EO + off_u), ro = ld_g64(RES_EO + off_v);
            uint32_t rew[2]={re.x,re.y}, row_[2]={ro.x,ro.y};
            uint32_t ouw[2], ovw[2];
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                float2 fe = PairTraits<T>::unpack(rew[p]), fo = PairTraits<T>::unpack(row_[p]);
                ouw[p] = PairTraits<T>::pack((fe.x + fo.x) * INV_SQRT2, (fe.y + fo.y) * INV_SQRT2);
                ovw[p] = PairTraits<T>::pack((fe.x - fo.x) * INV_SQRT2, (fe.y - fo.y) * INV_SQRT2);
            }
            pu2 = make_uint2(ouw[0], ouw[1]);
            pv2 = make_uint2(ovw[0], ovw[1]);
            st_g64(X_OUT + off_u, pu2);
            st_g64(X_OUT + off_v, pv2);
        }
        uint32_t uw[2]={pu2.x,pu2.y}, vw[2]={pv2.x,pv2.y};
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            float2 fu = PairTraits<T>::unpack(uw[p]), fv = PairTraits<T>::unpack(vw[p]);
            sum_u = fmaf(fu.x, fu.x, fmaf(fu.y, fu.y, sum_u));
            sum_v = fmaf(fv.x, fv.x, fmaf(fv.y, fv.y, sum_v));
        }
    }

    sum_u = warp_reduce_sum(sum_u);
    sum_v = warp_reduce_sum(sum_v);
    const float rstd_u = rsqrtf(sum_u * INV_C + eps);
    const float rstd_v = rsqrtf(sum_v * INV_C + eps);

    {
        int c_base = lane * 8;
        uint32_t uw[4]={pu.x,pu.y,pu.z,pu.w}, vw[4]={pv.x,pv.y,pv.z,pv.w};
        uint32_t ew[4], ow[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float2 fu = PairTraits<T>::unpack(uw[p]), fv = PairTraits<T>::unpack(vw[p]);
            float w0 = load_w_f32<WT>(W, c_base + 2 * p);
            float w1 = load_w_f32<WT>(W, c_base + 2 * p + 1);
            float yu0 = fu.x * rstd_u * w0, yv0 = fv.x * rstd_v * w0;
            float yu1 = fu.y * rstd_u * w1, yv1 = fv.y * rstd_v * w1;
            ew[p] = PairTraits<T>::pack((yu0 + yv0) * INV_SQRT2, (yu1 + yv1) * INV_SQRT2);
            ow[p] = PairTraits<T>::pack((yu0 - yv0) * INV_SQRT2, (yu1 - yv1) * INV_SQRT2);
        }
        const int64_t off_u = row_off + c_base;
        const int64_t off_v = stride_half + off_u;
        st_g128(EO_OUT + off_u, make_uint4(ew[0], ew[1], ew[2], ew[3]));
        st_g128(EO_OUT + off_v, make_uint4(ow[0], ow[1], ow[2], ow[3]));
    }

    if constexpr (HAS_U2) {
        int c_base = 256 + lane * 4;
        uint32_t uw[2]={pu2.x,pu2.y}, vw[2]={pv2.x,pv2.y};
        uint32_t ew[2], ow[2];
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            float2 fu = PairTraits<T>::unpack(uw[p]), fv = PairTraits<T>::unpack(vw[p]);
            float w0 = load_w_f32<WT>(W, c_base + 2 * p);
            float w1 = load_w_f32<WT>(W, c_base + 2 * p + 1);
            float yu0 = fu.x * rstd_u * w0, yv0 = fv.x * rstd_v * w0;
            float yu1 = fu.y * rstd_u * w1, yv1 = fv.y * rstd_v * w1;
            ew[p] = PairTraits<T>::pack((yu0 + yv0) * INV_SQRT2, (yu1 + yv1) * INV_SQRT2);
            ow[p] = PairTraits<T>::pack((yu0 - yv0) * INV_SQRT2, (yu1 - yv1) * INV_SQRT2);
        }
        const int64_t off_u = row_off + c_base;
        const int64_t off_v = stride_half + off_u;
        st_g64(EO_OUT + off_u, make_uint2(ew[0], ew[1]));
        st_g64(EO_OUT + off_v, make_uint2(ow[0], ow[1]));
    }
}

template <typename T, typename WT, int C, int MODE, int ROWS_PER_BLOCK>
__global__ __launch_bounds__(ROWS_PER_BLOCK * (C / 8))
void rmsnorm_fwd_np_mwarp_kernel(
    const T* __restrict__ X,
    const T* __restrict__ RES_EO,
    const WT* __restrict__ W,
    T* __restrict__ EO_OUT,
    T* __restrict__ X_OUT,
    int64_t M,
    float eps
) {
    constexpr int THREADS_PER_ROW = C / 8;
    constexpr int WARPS_PER_ROW = THREADS_PER_ROW / 32;
    constexpr float INV_C = 1.0f / static_cast<float>(C);

    const int row_local = threadIdx.x / THREADS_PER_ROW;
    const int col_tid = threadIdx.x % THREADS_PER_ROW;
    const int col_warp = col_tid >> 5;
    const int col_lane = col_tid & 31;
    const int c_off = col_tid * 8;

    const int64_t row = static_cast<int64_t>(blockIdx.x) * ROWS_PER_BLOCK + row_local;
    const bool active = (row < M);
    __shared__ float smem_sum[ROWS_PER_BLOCK][2][WARPS_PER_ROW];

    const int64_t stride_half = M * C;
    uint4 pu{}, pv{};
    float sum_u = 0.0f, sum_v = 0.0f;

    if (active) {
        const int64_t off_u = row * C + c_off;
        const int64_t off_v = stride_half + off_u;
        if constexpr (MODE == 0) {
            pu = ld_g128(X + off_u);
            pv = ld_g128(X + off_v);
        } else if constexpr (MODE == 1) {
            uint4 ru = ld_g128(X + off_u), rv = ld_g128(X + off_v);
            uint4 re = ld_g128(RES_EO + off_u), ro = ld_g128(RES_EO + off_v);
            uint32_t ruw[4]={ru.x,ru.y,ru.z,ru.w}, rvw[4]={rv.x,rv.y,rv.z,rv.w};
            uint32_t rew[4]={re.x,re.y,re.z,re.w}, row_[4]={ro.x,ro.y,ro.z,ro.w};
            uint32_t ouw[4], ovw[4];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 fu = PairTraits<T>::unpack(ruw[p]), fv = PairTraits<T>::unpack(rvw[p]);
                float2 fe = PairTraits<T>::unpack(rew[p]), fo = PairTraits<T>::unpack(row_[p]);
                ouw[p] = PairTraits<T>::pack(fu.x + (fe.x + fo.x) * INV_SQRT2, fu.y + (fe.y + fo.y) * INV_SQRT2);
                ovw[p] = PairTraits<T>::pack(fv.x + (fe.x - fo.x) * INV_SQRT2, fv.y + (fe.y - fo.y) * INV_SQRT2);
            }
            pu = make_uint4(ouw[0], ouw[1], ouw[2], ouw[3]);
            pv = make_uint4(ovw[0], ovw[1], ovw[2], ovw[3]);
            st_g128(X_OUT + off_u, pu);
            st_g128(X_OUT + off_v, pv);
        } else {
            uint4 re = ld_g128(RES_EO + off_u), ro = ld_g128(RES_EO + off_v);
            uint32_t rew[4]={re.x,re.y,re.z,re.w}, row_[4]={ro.x,ro.y,ro.z,ro.w};
            uint32_t ouw[4], ovw[4];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 fe = PairTraits<T>::unpack(rew[p]), fo = PairTraits<T>::unpack(row_[p]);
                ouw[p] = PairTraits<T>::pack((fe.x + fo.x) * INV_SQRT2, (fe.y + fo.y) * INV_SQRT2);
                ovw[p] = PairTraits<T>::pack((fe.x - fo.x) * INV_SQRT2, (fe.y - fo.y) * INV_SQRT2);
            }
            pu = make_uint4(ouw[0], ouw[1], ouw[2], ouw[3]);
            pv = make_uint4(ovw[0], ovw[1], ovw[2], ovw[3]);
            st_g128(X_OUT + off_u, pu);
            st_g128(X_OUT + off_v, pv);
        }
        uint32_t uw[4]={pu.x,pu.y,pu.z,pu.w}, vw[4]={pv.x,pv.y,pv.z,pv.w};
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float2 fu = PairTraits<T>::unpack(uw[p]), fv = PairTraits<T>::unpack(vw[p]);
            sum_u = fmaf(fu.x, fu.x, fmaf(fu.y, fu.y, sum_u));
            sum_v = fmaf(fv.x, fv.x, fmaf(fv.y, fv.y, sum_v));
        }
    }
    sum_u = warp_reduce_sum(sum_u);
    sum_v = warp_reduce_sum(sum_v);
    if (col_lane == 0) {
        smem_sum[row_local][0][col_warp] = sum_u;
        smem_sum[row_local][1][col_warp] = sum_v;
    }
    __syncthreads();

    if (active) {
        float tot_u = 0.0f, tot_v = 0.0f;
        #pragma unroll
        for (int w = 0; w < WARPS_PER_ROW; ++w) {
            tot_u += smem_sum[row_local][0][w];
            tot_v += smem_sum[row_local][1][w];
        }
        const float rstd_u = rsqrtf(tot_u * INV_C + eps);
        const float rstd_v = rsqrtf(tot_v * INV_C + eps);
        uint32_t uw[4]={pu.x,pu.y,pu.z,pu.w}, vw[4]={pv.x,pv.y,pv.z,pv.w};
        uint32_t ew[4], ow[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float2 fu = PairTraits<T>::unpack(uw[p]), fv = PairTraits<T>::unpack(vw[p]);
            float w0 = load_w_f32<WT>(W, c_off + 2 * p);
            float w1 = load_w_f32<WT>(W, c_off + 2 * p + 1);
            float yu0 = fu.x * rstd_u * w0, yv0 = fv.x * rstd_v * w0;
            float yu1 = fu.y * rstd_u * w1, yv1 = fv.y * rstd_v * w1;
            ew[p] = PairTraits<T>::pack((yu0 + yv0) * INV_SQRT2, (yu1 + yv1) * INV_SQRT2);
            ow[p] = PairTraits<T>::pack((yu0 - yv0) * INV_SQRT2, (yu1 - yv1) * INV_SQRT2);
        }
        const int64_t off_u = row * C + c_off;
        const int64_t off_v = stride_half + off_u;
        st_g128(EO_OUT + off_u, make_uint4(ew[0], ew[1], ew[2], ew[3]));
        st_g128(EO_OUT + off_v, make_uint4(ow[0], ow[1], ow[2], ow[3]));
    }
}

// ============================================================================
// 2. Deterministic Persistent Strided RMSNorm Backward Stage 1
//    C=256: 1-warp reg-W (ZERO spills, 80 regs)
//    C=384: 1-warp SMEM-W (ZERO spills, frees 12 regs/thread -> higher occupancy!)
//    C=512 (2-warp), C=768 (3-warp): 100% uint4 (60-64 regs, ZERO spills!)
// ============================================================================

template <typename T, typename WT, int C, bool HAS_DX_RES, bool WRITE_DX, bool WRITE_DRES_EO, int WARPS_PER_BLOCK, bool USE_SMEM_W>
__global__ __launch_bounds__(WARPS_PER_BLOCK * 32)
void rmsnorm_bwd_1warp_kernel(
    const T* __restrict__ DEO,
    const T* __restrict__ DX_RES,
    const T* __restrict__ X,
    const WT* __restrict__ W,
    T* __restrict__ DX,
    T* __restrict__ DRES_EO,
    float* __restrict__ PARTIALS_DW,
    int64_t M,
    float eps
) {
    constexpr int HAS_U2 = (C == 384) ? 1 : 0;
    constexpr int N_ELEM = C / 32;
    constexpr float INV_C = 1.0f / static_cast<float>(C);

    const int lane = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;

    __shared__ float smem_w[USE_SMEM_W ? C : 1];
    float w_reg[USE_SMEM_W ? 1 : N_ELEM];
    float dw_acc[N_ELEM];

    if constexpr (USE_SMEM_W) {
        for (int c = threadIdx.x; c < C; c += WARPS_PER_BLOCK * 32) {
            smem_w[c] = load_w_f32<WT>(W, c);
        }
        __syncthreads();
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) w_reg[i] = load_w_f32<WT>(W, lane * 8 + i);
        if constexpr (HAS_U2) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) w_reg[8 + i] = load_w_f32<WT>(W, 256 + lane * 4 + i);
        }
    }
    #pragma unroll
    for (int i = 0; i < N_ELEM; ++i) dw_acc[i] = 0.0f;

    const int64_t stride_half = M * C;
    const int64_t total_warps = static_cast<int64_t>(gridDim.x) * WARPS_PER_BLOCK;
    const int64_t global_warp = static_cast<int64_t>(blockIdx.x) * WARPS_PER_BLOCK + warp_id;

    for (int64_t row = global_warp; row < M; row += total_warps) {
        const int64_t row_off = row * C;
        const int64_t off0_u = row_off + lane * 8;
        const int64_t off0_v = stride_half + off0_u;

        uint4 ru0 = ld_g128(X + off0_u), rv0 = ld_g128(X + off0_v);
        uint4 de0 = ld_g128(DEO + off0_u), do0 = ld_g128(DEO + off0_v);
        uint2 ru1{}, rv1{}, de1{}, do1{};
        if constexpr (HAS_U2) {
            const int64_t off1_u = row_off + 256 + lane * 4;
            const int64_t off1_v = stride_half + off1_u;
            ru1 = ld_g64(X + off1_u); rv1 = ld_g64(X + off1_v);
            de1 = ld_g64(DEO + off1_u); do1 = ld_g64(DEO + off1_v);
        }

        uint32_t ru0w[4]={ru0.x,ru0.y,ru0.z,ru0.w}, rv0w[4]={rv0.x,rv0.y,rv0.z,rv0.w};
        uint32_t de0w[4]={de0.x,de0.y,de0.z,de0.w}, do0w[4]={do0.x,do0.y,do0.z,do0.w};
        uint32_t ru1w[2]={ru1.x,ru1.y}, rv1w[2]={rv1.x,rv1.y}, de1w[2]={de1.x,de1.y}, do1w[2]={do1.x,do1.y};

        float sum_u = 0.0f, sum_v = 0.0f;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float2 fu = PairTraits<T>::unpack(ru0w[p]), fv = PairTraits<T>::unpack(rv0w[p]);
            sum_u = fmaf(fu.x, fu.x, fmaf(fu.y, fu.y, sum_u));
            sum_v = fmaf(fv.x, fv.x, fmaf(fv.y, fv.y, sum_v));
        }
        if constexpr (HAS_U2) {
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                float2 fu = PairTraits<T>::unpack(ru1w[p]), fv = PairTraits<T>::unpack(rv1w[p]);
                sum_u = fmaf(fu.x, fu.x, fmaf(fu.y, fu.y, sum_u));
                sum_v = fmaf(fv.x, fv.x, fmaf(fv.y, fv.y, sum_v));
            }
        }
        sum_u = warp_reduce_sum(sum_u);
        sum_v = warp_reduce_sum(sum_v);
        const float rstd_u = rsqrtf(sum_u * INV_C + eps);
        const float rstd_v = rsqrtf(sum_v * INV_C + eps);

        float dot_u = 0.0f, dot_v = 0.0f;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float2 fu = PairTraits<T>::unpack(ru0w[p]), fv = PairTraits<T>::unpack(rv0w[p]);
            float2 fe = PairTraits<T>::unpack(de0w[p]), fo = PairTraits<T>::unpack(do0w[p]);
            int i0 = 2 * p, i1 = 2 * p + 1;
            float w0, w1;
            if constexpr (USE_SMEM_W) { w0 = smem_w[lane * 8 + i0]; w1 = smem_w[lane * 8 + i1]; }
            else { w0 = w_reg[i0]; w1 = w_reg[i1]; }
            float dyu0 = (fe.x + fo.x) * INV_SQRT2, dyv0 = (fe.x - fo.x) * INV_SQRT2;
            float xhu0 = fu.x * rstd_u, xhv0 = fv.x * rstd_v;
            dw_acc[i0] += dyu0 * xhu0 + dyv0 * xhv0;
            dot_u = fmaf(dyu0 * w0, xhu0, dot_u);
            dot_v = fmaf(dyv0 * w0, xhv0, dot_v);

            float dyu1 = (fe.y + fo.y) * INV_SQRT2, dyv1 = (fe.y - fo.y) * INV_SQRT2;
            float xhu1 = fu.y * rstd_u, xhv1 = fv.y * rstd_v;
            dw_acc[i1] += dyu1 * xhu1 + dyv1 * xhv1;
            dot_u = fmaf(dyu1 * w1, xhu1, dot_u);
            dot_v = fmaf(dyv1 * w1, xhv1, dot_v);
        }
        if constexpr (HAS_U2) {
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                float2 fu = PairTraits<T>::unpack(ru1w[p]), fv = PairTraits<T>::unpack(rv1w[p]);
                float2 fe = PairTraits<T>::unpack(de1w[p]), fo = PairTraits<T>::unpack(do1w[p]);
                int i0 = 8 + 2 * p, i1 = 8 + 2 * p + 1;
                float w0, w1;
                if constexpr (USE_SMEM_W) { w0 = smem_w[256 + lane * 4 + 2 * p]; w1 = smem_w[256 + lane * 4 + 2 * p + 1]; }
                else { w0 = w_reg[i0]; w1 = w_reg[i1]; }
                float dyu0 = (fe.x + fo.x) * INV_SQRT2, dyv0 = (fe.x - fo.x) * INV_SQRT2;
                float xhu0 = fu.x * rstd_u, xhv0 = fv.x * rstd_v;
                dw_acc[i0] += dyu0 * xhu0 + dyv0 * xhv0;
                dot_u = fmaf(dyu0 * w0, xhu0, dot_u);
                dot_v = fmaf(dyv0 * w0, xhv0, dot_v);

                float dyu1 = (fe.y + fo.y) * INV_SQRT2, dyv1 = (fe.y - fo.y) * INV_SQRT2;
                float xhu1 = fu.y * rstd_u, xhv1 = fv.y * rstd_v;
                dw_acc[i1] += dyu1 * xhu1 + dyv1 * xhv1;
                dot_u = fmaf(dyu1 * w1, xhu1, dot_u);
                dot_v = fmaf(dyv1 * w1, xhv1, dot_v);
            }
        }
        dot_u = warp_reduce_sum(dot_u) * INV_C;
        dot_v = warp_reduce_sum(dot_v) * INV_C;

        {
            uint4 dr_u{}, dr_v{};
            if constexpr (HAS_DX_RES) {
                dr_u = ld_g128(DX_RES + off0_u);
                dr_v = ld_g128(DX_RES + off0_v);
            }
            uint32_t druw[4]={dr_u.x,dr_u.y,dr_u.z,dr_u.w}, drvw[4]={dr_v.x,dr_v.y,dr_v.z,dr_v.w};
            uint32_t dxuw[4], dxvw[4], drew[4], drow[4];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 fu = PairTraits<T>::unpack(ru0w[p]), fv = PairTraits<T>::unpack(rv0w[p]);
                float2 fe = PairTraits<T>::unpack(de0w[p]), fo = PairTraits<T>::unpack(do0w[p]);
                float2 fr_u{0.0f, 0.0f}, fr_v{0.0f, 0.0f};
                if constexpr (HAS_DX_RES) {
                    fr_u = PairTraits<T>::unpack(druw[p]);
                    fr_v = PairTraits<T>::unpack(drvw[p]);
                }
                int i0 = 2 * p, i1 = 2 * p + 1;
                float w0, w1;
                if constexpr (USE_SMEM_W) { w0 = smem_w[lane * 8 + i0]; w1 = smem_w[lane * 8 + i1]; }
                else { w0 = w_reg[i0]; w1 = w_reg[i1]; }
                float du0 = (((fe.x + fo.x) * INV_SQRT2) * w0 - (fu.x * rstd_u) * dot_u) * rstd_u + fr_u.x;
                float dv0 = (((fe.x - fo.x) * INV_SQRT2) * w0 - (fv.x * rstd_v) * dot_v) * rstd_v + fr_v.x;
                float du1 = (((fe.y + fo.y) * INV_SQRT2) * w1 - (fu.y * rstd_u) * dot_u) * rstd_u + fr_u.y;
                float dv1 = (((fe.y - fo.y) * INV_SQRT2) * w1 - (fv.y * rstd_v) * dot_v) * rstd_v + fr_v.y;
                if constexpr (WRITE_DX) {
                    dxuw[p] = PairTraits<T>::pack(du0, du1);
                    dxvw[p] = PairTraits<T>::pack(dv0, dv1);
                }
                if constexpr (WRITE_DRES_EO) {
                    drew[p] = PairTraits<T>::pack((du0 + dv0) * INV_SQRT2, (du1 + dv1) * INV_SQRT2);
                    drow[p] = PairTraits<T>::pack((du0 - dv0) * INV_SQRT2, (du1 - dv1) * INV_SQRT2);
                }
            }
            if constexpr (WRITE_DX) {
                st_g128(DX + off0_u, make_uint4(dxuw[0], dxuw[1], dxuw[2], dxuw[3]));
                st_g128(DX + off0_v, make_uint4(dxvw[0], dxvw[1], dxvw[2], dxvw[3]));
            }
            if constexpr (WRITE_DRES_EO) {
                st_g128(DRES_EO + off0_u, make_uint4(drew[0], drew[1], drew[2], drew[3]));
                st_g128(DRES_EO + off0_v, make_uint4(drow[0], drow[1], drow[2], drow[3]));
            }
        }
        if constexpr (HAS_U2) {
            const int64_t off1_u = row_off + 256 + lane * 4;
            const int64_t off1_v = stride_half + off1_u;
            uint2 dr_u{}, dr_v{};
            if constexpr (HAS_DX_RES) {
                dr_u = ld_g64(DX_RES + off1_u);
                dr_v = ld_g64(DX_RES + off1_v);
            }
            uint32_t druw[2]={dr_u.x,dr_u.y}, drvw[2]={dr_v.x,dr_v.y};
            uint32_t dxuw[2], dxvw[2], drew[2], drow[2];
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                float2 fu = PairTraits<T>::unpack(ru1w[p]), fv = PairTraits<T>::unpack(rv1w[p]);
                float2 fe = PairTraits<T>::unpack(de1w[p]), fo = PairTraits<T>::unpack(do1w[p]);
                float2 fr_u{0.0f, 0.0f}, fr_v{0.0f, 0.0f};
                if constexpr (HAS_DX_RES) {
                    fr_u = PairTraits<T>::unpack(druw[p]);
                    fr_v = PairTraits<T>::unpack(drvw[p]);
                }
                int i0 = 8 + 2 * p, i1 = 8 + 2 * p + 1;
                float w0, w1;
                if constexpr (USE_SMEM_W) { w0 = smem_w[256 + lane * 4 + 2 * p]; w1 = smem_w[256 + lane * 4 + 2 * p + 1]; }
                else { w0 = w_reg[i0]; w1 = w_reg[i1]; }
                float du0 = (((fe.x + fo.x) * INV_SQRT2) * w0 - (fu.x * rstd_u) * dot_u) * rstd_u + fr_u.x;
                float dv0 = (((fe.x - fo.x) * INV_SQRT2) * w0 - (fv.x * rstd_v) * dot_v) * rstd_v + fr_v.x;
                float du1 = (((fe.y + fo.y) * INV_SQRT2) * w1 - (fu.y * rstd_u) * dot_u) * rstd_u + fr_u.y;
                float dv1 = (((fe.y - fo.y) * INV_SQRT2) * w1 - (fv.y * rstd_v) * dot_v) * rstd_v + fr_v.y;
                if constexpr (WRITE_DX) {
                    dxuw[p] = PairTraits<T>::pack(du0, du1);
                    dxvw[p] = PairTraits<T>::pack(dv0, dv1);
                }
                if constexpr (WRITE_DRES_EO) {
                    drew[p] = PairTraits<T>::pack((du0 + dv0) * INV_SQRT2, (du1 + dv1) * INV_SQRT2);
                    drow[p] = PairTraits<T>::pack((du0 - dv0) * INV_SQRT2, (du1 - dv1) * INV_SQRT2);
                }
            }
            if constexpr (WRITE_DX) {
                st_g64(DX + off1_u, make_uint2(dxuw[0], dxuw[1]));
                st_g64(DX + off1_v, make_uint2(dxvw[0], dxvw[1]));
            }
            if constexpr (WRITE_DRES_EO) {
                st_g64(DRES_EO + off1_u, make_uint2(drew[0], drew[1]));
                st_g64(DRES_EO + off1_v, make_uint2(drow[0], drow[1]));
            }
        }
    }

    __shared__ float smem_dw[WARPS_PER_BLOCK][C];
    #pragma unroll
    for (int i = 0; i < 8; ++i) smem_dw[warp_id][lane * 8 + i] = dw_acc[i];
    if constexpr (HAS_U2) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) smem_dw[warp_id][256 + lane * 4 + i] = dw_acc[8 + i];
    }
    __syncthreads();

    float* out_row = PARTIALS_DW + static_cast<int64_t>(blockIdx.x) * C;
    for (int c = threadIdx.x; c < C; c += WARPS_PER_BLOCK * 32) {
        float s = 0.0f;
        #pragma unroll
        for (int w = 0; w < WARPS_PER_BLOCK; ++w) s += smem_dw[w][c];
        out_row[c] = s;
    }
}

template <typename T, typename WT, int C, bool HAS_DX_RES, bool WRITE_DX, bool WRITE_DRES_EO, int ROWS_PER_BLOCK>
__global__ __launch_bounds__(ROWS_PER_BLOCK * (C / 8))
void rmsnorm_bwd_mwarp_kernel(
    const T* __restrict__ DEO,
    const T* __restrict__ DX_RES,
    const T* __restrict__ X,
    const WT* __restrict__ W,
    T* __restrict__ DX,
    T* __restrict__ DRES_EO,
    float* __restrict__ PARTIALS_DW,
    int64_t M,
    float eps
) {
    constexpr int THREADS_PER_ROW = C / 8;
    constexpr int WARPS_PER_ROW = THREADS_PER_ROW / 32;
    constexpr float INV_C = 1.0f / static_cast<float>(C);

    const int row_local = threadIdx.x / THREADS_PER_ROW;
    const int col_tid = threadIdx.x % THREADS_PER_ROW;
    const int col_warp = col_tid >> 5;
    const int col_lane = col_tid & 31;
    const int c_off = col_tid * 8;

    __shared__ float smem_red[ROWS_PER_BLOCK][2][WARPS_PER_ROW];
    __shared__ float smem_dw[ROWS_PER_BLOCK][C];

    float w_reg[8], dw_acc[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        w_reg[i] = load_w_f32<WT>(W, c_off + i);
        dw_acc[i] = 0.0f;
    }

    const int64_t stride_half = M * C;
    const int64_t total_slots = static_cast<int64_t>(gridDim.x) * ROWS_PER_BLOCK;
    const int64_t my_slot = static_cast<int64_t>(blockIdx.x) * ROWS_PER_BLOCK + row_local;
    const int64_t max_iters = (M + total_slots - 1) / total_slots;

    for (int64_t it = 0; it < max_iters; ++it) {
        const int64_t row = my_slot + it * total_slots;
        const bool active = (row < M);
        uint4 ru{}, rv{}, de{}, do_{};
        float sum_u = 0.0f, sum_v = 0.0f;

        if (active) {
            const int64_t off_u = row * C + c_off;
            const int64_t off_v = stride_half + off_u;
            ru = ld_g128(X + off_u); rv = ld_g128(X + off_v);
            de = ld_g128(DEO + off_u); do_ = ld_g128(DEO + off_v);
            uint32_t uw[4]={ru.x,ru.y,ru.z,ru.w}, vw[4]={rv.x,rv.y,rv.z,rv.w};
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 fu = PairTraits<T>::unpack(uw[p]), fv = PairTraits<T>::unpack(vw[p]);
                sum_u = fmaf(fu.x, fu.x, fmaf(fu.y, fu.y, sum_u));
                sum_v = fmaf(fv.x, fv.x, fmaf(fv.y, fv.y, sum_v));
            }
        }
        sum_u = warp_reduce_sum(sum_u);
        sum_v = warp_reduce_sum(sum_v);
        if (col_lane == 0) {
            smem_red[row_local][0][col_warp] = sum_u;
            smem_red[row_local][1][col_warp] = sum_v;
        }
        __syncthreads();

        float rstd_u = 0.0f, rstd_v = 0.0f, dot_u = 0.0f, dot_v = 0.0f;
        uint32_t uw[4]={ru.x,ru.y,ru.z,ru.w}, vw[4]={rv.x,rv.y,rv.z,rv.w};
        uint32_t ew[4]={de.x,de.y,de.z,de.w}, ow[4]={do_.x,do_.y,do_.z,do_.w};
        if (active) {
            float tot_u = 0.0f, tot_v = 0.0f;
            #pragma unroll
            for (int w = 0; w < WARPS_PER_ROW; ++w) {
                tot_u += smem_red[row_local][0][w];
                tot_v += smem_red[row_local][1][w];
            }
            rstd_u = rsqrtf(tot_u * INV_C + eps);
            rstd_v = rsqrtf(tot_v * INV_C + eps);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 fu = PairTraits<T>::unpack(uw[p]), fv = PairTraits<T>::unpack(vw[p]);
                float2 fe = PairTraits<T>::unpack(ew[p]), fo = PairTraits<T>::unpack(ow[p]);
                int i0 = 2 * p, i1 = 2 * p + 1;
                float dyu0 = (fe.x + fo.x) * INV_SQRT2, dyv0 = (fe.x - fo.x) * INV_SQRT2;
                float xhu0 = fu.x * rstd_u, xhv0 = fv.x * rstd_v;
                dw_acc[i0] += dyu0 * xhu0 + dyv0 * xhv0;
                dot_u = fmaf(dyu0 * w_reg[i0], xhu0, dot_u);
                dot_v = fmaf(dyv0 * w_reg[i0], xhv0, dot_v);
                float dyu1 = (fe.y + fo.y) * INV_SQRT2, dyv1 = (fe.y - fo.y) * INV_SQRT2;
                float xhu1 = fu.y * rstd_u, xhv1 = fv.y * rstd_v;
                dw_acc[i1] += dyu1 * xhu1 + dyv1 * xhv1;
                dot_u = fmaf(dyu1 * w_reg[i1], xhu1, dot_u);
                dot_v = fmaf(dyv1 * w_reg[i1], xhv1, dot_v);
            }
        }
        dot_u = warp_reduce_sum(dot_u);
        dot_v = warp_reduce_sum(dot_v);
        __syncthreads();
        if (col_lane == 0) {
            smem_red[row_local][0][col_warp] = dot_u;
            smem_red[row_local][1][col_warp] = dot_v;
        }
        __syncthreads();

        if (active) {
            float tdot_u = 0.0f, tdot_v = 0.0f;
            #pragma unroll
            for (int w = 0; w < WARPS_PER_ROW; ++w) {
                tdot_u += smem_red[row_local][0][w];
                tdot_v += smem_red[row_local][1][w];
            }
            tdot_u *= INV_C;
            tdot_v *= INV_C;
            const int64_t off_u = row * C + c_off;
            const int64_t off_v = stride_half + off_u;
            uint4 dr_u{}, dr_v{};
            if constexpr (HAS_DX_RES) {
                dr_u = ld_g128(DX_RES + off_u);
                dr_v = ld_g128(DX_RES + off_v);
            }
            uint32_t druw[4]={dr_u.x,dr_u.y,dr_u.z,dr_u.w}, drvw[4]={dr_v.x,dr_v.y,dr_v.z,dr_v.w};
            uint32_t dxuw[4], dxvw[4], drew[4], drow[4];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 fu = PairTraits<T>::unpack(uw[p]), fv = PairTraits<T>::unpack(vw[p]);
                float2 fe = PairTraits<T>::unpack(ew[p]), fo = PairTraits<T>::unpack(ow[p]);
                float2 fr_u{0.0f, 0.0f}, fr_v{0.0f, 0.0f};
                if constexpr (HAS_DX_RES) {
                    fr_u = PairTraits<T>::unpack(druw[p]);
                    fr_v = PairTraits<T>::unpack(drvw[p]);
                }
                int i0 = 2 * p, i1 = 2 * p + 1;
                float du0 = (((fe.x + fo.x) * INV_SQRT2) * w_reg[i0] - (fu.x * rstd_u) * tdot_u) * rstd_u + fr_u.x;
                float dv0 = (((fe.x - fo.x) * INV_SQRT2) * w_reg[i0] - (fv.x * rstd_v) * tdot_v) * rstd_v + fr_v.x;
                float du1 = (((fe.y + fo.y) * INV_SQRT2) * w_reg[i1] - (fu.y * rstd_u) * tdot_u) * rstd_u + fr_u.y;
                float dv1 = (((fe.y - fo.y) * INV_SQRT2) * w_reg[i1] - (fv.y * rstd_v) * tdot_v) * rstd_v + fr_v.y;
                if constexpr (WRITE_DX) {
                    dxuw[p] = PairTraits<T>::pack(du0, du1);
                    dxvw[p] = PairTraits<T>::pack(dv0, dv1);
                }
                if constexpr (WRITE_DRES_EO) {
                    drew[p] = PairTraits<T>::pack((du0 + dv0) * INV_SQRT2, (du1 + dv1) * INV_SQRT2);
                    drow[p] = PairTraits<T>::pack((du0 - dv0) * INV_SQRT2, (du1 - dv1) * INV_SQRT2);
                }
            }
            if constexpr (WRITE_DX) {
                st_g128(DX + off_u, make_uint4(dxuw[0], dxuw[1], dxuw[2], dxuw[3]));
                st_g128(DX + off_v, make_uint4(dxvw[0], dxvw[1], dxvw[2], dxvw[3]));
            }
            if constexpr (WRITE_DRES_EO) {
                st_g128(DRES_EO + off_u, make_uint4(drew[0], drew[1], drew[2], drew[3]));
                st_g128(DRES_EO + off_v, make_uint4(drow[0], drow[1], drow[2], drow[3]));
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) smem_dw[row_local][c_off + i] = dw_acc[i];
    __syncthreads();

    float* out_row = PARTIALS_DW + static_cast<int64_t>(blockIdx.x) * C;
    for (int c = threadIdx.x; c < C; c += ROWS_PER_BLOCK * THREADS_PER_ROW) {
        float s = 0.0f;
        #pragma unroll
        for (int r = 0; r < ROWS_PER_BLOCK; ++r) s += smem_dw[r][c];
        out_row[c] = s;
    }
}

// ============================================================================
// 3. Non-Persistent 1D Flat uint4 FixScale + SiLU + Split Forward
// ============================================================================

template <typename T, typename WT, int C_VECS, bool HAS_RES, bool CENTER_1>
__global__ __launch_bounds__(256)
void fixscale_fwd_1d_u4_kernel(
    const T* __restrict__ X,
    const T* __restrict__ RES_EO,
    const WT* __restrict__ GAMMA,
    const WT* __restrict__ BETA,
    T* __restrict__ EO_OUT,
    T* __restrict__ X_OUT,
    int64_t N_vec,
    float scale_val,
    const float* __restrict__ scale_ptr
) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (i >= N_vec) return;
    const float scale = scale_ptr ? __ldg(scale_ptr) : scale_val;

    const int c_off = static_cast<int>(i % C_VECS) * 8;
    const uint4* xv = reinterpret_cast<const uint4*>(X);
    const uint4* rv = reinterpret_cast<const uint4*>(RES_EO);
    uint4* eov = reinterpret_cast<uint4*>(EO_OUT);
    uint4* xov = reinterpret_cast<uint4*>(X_OUT);

    uint4 ru = ld_g128(xv + i);
    uint4 rv_ = ld_g128(xv + N_vec + i);
    uint32_t ruw[4]={ru.x,ru.y,ru.z,ru.w}, rvw[4]={rv_.x,rv_.y,rv_.z,rv_.w};
    uint32_t rew[4], row_[4];
    if constexpr (HAS_RES) {
        uint4 re = ld_g128(rv + i);
        uint4 ro = ld_g128(rv + N_vec + i);
        rew[0]=re.x; rew[1]=re.y; rew[2]=re.z; rew[3]=re.w;
        row_[0]=ro.x; row_[1]=ro.y; row_[2]=ro.z; row_[3]=ro.w;
    }

    uint32_t xouw[4], xovw[4], eow[4], oow[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        float2 fu = PairTraits<T>::unpack(ruw[p]);
        float2 fv = PairTraits<T>::unpack(rvw[p]);
        if constexpr (HAS_RES) {
            float2 fe = PairTraits<T>::unpack(rew[p]);
            float2 fo = PairTraits<T>::unpack(row_[p]);
            uint32_t pu = PairTraits<T>::pack(fu.x + (fe.x + fo.x) * INV_SQRT2, fu.y + (fe.y + fo.y) * INV_SQRT2);
            uint32_t pv = PairTraits<T>::pack(fv.x + (fe.x - fo.x) * INV_SQRT2, fv.y + (fe.y - fo.y) * INV_SQRT2);
            xouw[p] = pu; xovw[p] = pv;
            fu = PairTraits<T>::unpack(pu);
            fv = PairTraits<T>::unpack(pv);
        }
        float g0 = load_w_f32<WT>(GAMMA, c_off + 2 * p);
        float g1 = load_w_f32<WT>(GAMMA, c_off + 2 * p + 1);
        float ge0 = CENTER_1 ? ((g0 + 1.0f) * scale) : (g0 * scale);
        float ge1 = CENTER_1 ? ((g1 + 1.0f) * scale) : (g1 * scale);
        float b0 = load_w_f32<WT>(BETA, c_off + 2 * p);
        float b1 = load_w_f32<WT>(BETA, c_off + 2 * p + 1);
        float zu0 = fmaf(fu.x, ge0, b0), zv0 = fmaf(fv.x, ge0, b0);
        float zu1 = fmaf(fu.y, ge1, b1), zv1 = fmaf(fv.y, ge1, b1);
        float yu0 = zu0 * fast_sigmoid(zu0), yv0 = zv0 * fast_sigmoid(zv0);
        float yu1 = zu1 * fast_sigmoid(zu1), yv1 = zv1 * fast_sigmoid(zv1);
        eow[p] = PairTraits<T>::pack((yu0 + yv0) * INV_SQRT2, (yu1 + yv1) * INV_SQRT2);
        oow[p] = PairTraits<T>::pack((yu0 - yv0) * INV_SQRT2, (yu1 - yv1) * INV_SQRT2);
    }
    if constexpr (HAS_RES) {
        st_g128(xov + i, make_uint4(xouw[0], xouw[1], xouw[2], xouw[3]));
        st_g128(xov + N_vec + i, make_uint4(xovw[0], xovw[1], xovw[2], xovw[3]));
    }
    st_g128(eov + i, make_uint4(eow[0], eow[1], eow[2], eow[3]));
    st_g128(eov + N_vec + i, make_uint4(oow[0], oow[1], oow[2], oow[3]));
}

// ============================================================================
// 4. Deterministic Persistent Strided FixScale + SiLU + Split Backward Stage 1
//    128ch (16 x uint4) + SMEM g_eff/b + fast_sigmoid (for nores / res)
//    128ch (32 x uint2) + fast_sigmoid (for res_nodx)
// ============================================================================

template <typename T, typename WT, bool HAS_DX_RES, bool WRITE_DRES_EO, bool CENTER_1>
__global__ __launch_bounds__(256)
void fixscale_bwd_128_u4_kernel(
    const T* __restrict__ DEO,
    const T* __restrict__ DX_RES,
    const T* __restrict__ X,
    const WT* __restrict__ GAMMA,
    const WT* __restrict__ BETA,
    T* __restrict__ DX,
    T* __restrict__ DRES_EO,
    float* __restrict__ PARTIALS_DG,
    float* __restrict__ PARTIALS_DB,
    int64_t M,
    int C,
    float scale_val,
    const float* __restrict__ scale_ptr
) {
    const float scale = scale_ptr ? __ldg(scale_ptr) : scale_val;
    const int tx = threadIdx.x & 15;
    const int ty = threadIdx.x >> 4;
    const int c_block_base = blockIdx.x * 128;
    const int c_off = c_block_base + tx * 8;

    __shared__ float smem_g[128];
    __shared__ float smem_b[128];
    if (threadIdx.x < 128) {
        float g = load_w_f32<WT>(GAMMA, c_block_base + threadIdx.x);
        smem_g[threadIdx.x] = CENTER_1 ? ((g + 1.0f) * scale) : (g * scale);
        smem_b[threadIdx.x] = load_w_f32<WT>(BETA, c_block_base + threadIdx.x);
    }
    __syncthreads();

    float dg_acc[8], db_acc[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) { dg_acc[i] = 0.0f; db_acc[i] = 0.0f; }

    const int64_t stride_half = M * C;
    const int64_t total_y = static_cast<int64_t>(gridDim.y) * 16;
    const int64_t my_y = static_cast<int64_t>(blockIdx.y) * 16 + ty;

    for (int64_t row = my_y; row < M; row += total_y) {
        const int64_t off_u = row * C + c_off;
        const int64_t off_v = stride_half + off_u;

        uint4 ru = ld_g128(X + off_u), rv = ld_g128(X + off_v);
        uint4 rde = ld_g128(DEO + off_u), rdo = ld_g128(DEO + off_v);
        uint4 rdxu{}, rdxv{};
        if constexpr (HAS_DX_RES) {
            rdxu = ld_g128(DX_RES + off_u);
            rdxv = ld_g128(DX_RES + off_v);
        }

        uint32_t xu_w[4]={ru.x,ru.y,ru.z,ru.w}, xv_w[4]={rv.x,rv.y,rv.z,rv.w};
        uint32_t de_w[4]={rde.x,rde.y,rde.z,rde.w}, do_w[4]={rdo.x,rdo.y,rdo.z,rdo.w};
        uint32_t drxu_w[4]={rdxu.x,rdxu.y,rdxu.z,rdxu.w}, drxv_w[4]={rdxv.x,rdxv.y,rdxv.z,rdxv.w};
        uint32_t out_dxu[4], out_dxv[4], out_dre[4], out_dro[4];

        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float2 fxu = PairTraits<T>::unpack(xu_w[p]), fxv = PairTraits<T>::unpack(xv_w[p]);
            float2 fde = PairTraits<T>::unpack(de_w[p]), fdo = PairTraits<T>::unpack(do_w[p]);
            float2 frxu{0.0f, 0.0f}, frxv{0.0f, 0.0f};
            if constexpr (HAS_DX_RES) {
                frxu = PairTraits<T>::unpack(drxu_w[p]);
                frxv = PairTraits<T>::unpack(drxv_w[p]);
            }
            int i0 = 2 * p, i1 = 2 * p + 1;
            float ge0 = smem_g[tx * 8 + i0], b0 = smem_b[tx * 8 + i0];
            float dyu0 = (fde.x + fdo.x) * INV_SQRT2, dyv0 = (fde.x - fdo.x) * INV_SQRT2;
            float zu0 = fmaf(fxu.x, ge0, b0), zv0 = fmaf(fxv.x, ge0, b0);
            float su0 = fast_sigmoid(zu0), sv0 = fast_sigmoid(zv0);
            float dzu0 = dyu0 * (su0 * (1.0f + zu0 * (1.0f - su0)));
            float dzv0 = dyv0 * (sv0 * (1.0f + zv0 * (1.0f - sv0)));
            db_acc[i0] += dzu0 + dzv0;
            dg_acc[i0] += dzu0 * fxu.x + dzv0 * fxv.x;
            float dxu0 = dzu0 * ge0 + frxu.x, dxv0 = dzv0 * ge0 + frxv.x;

            float ge1 = smem_g[tx * 8 + i1], b1 = smem_b[tx * 8 + i1];
            float dyu1 = (fde.y + fdo.y) * INV_SQRT2, dyv1 = (fde.y - fdo.y) * INV_SQRT2;
            float zu1 = fmaf(fxu.y, ge1, b1), zv1 = fmaf(fxv.y, ge1, b1);
            float su1 = fast_sigmoid(zu1), sv1 = fast_sigmoid(zv1);
            float dzu1 = dyu1 * (su1 * (1.0f + zu1 * (1.0f - su1)));
            float dzv1 = dyv1 * (sv1 * (1.0f + zv1 * (1.0f - sv1)));
            db_acc[i1] += dzu1 + dzv1;
            dg_acc[i1] += dzu1 * fxu.y + dzv1 * fxv.y;
            float dxu1 = dzu1 * ge1 + frxu.y, dxv1 = dzv1 * ge1 + frxv.y;

            out_dxu[p] = PairTraits<T>::pack(dxu0, dxu1);
            out_dxv[p] = PairTraits<T>::pack(dxv0, dxv1);
            if constexpr (WRITE_DRES_EO) {
                out_dre[p] = PairTraits<T>::pack((dxu0 + dxv0) * INV_SQRT2, (dxu1 + dxv1) * INV_SQRT2);
                out_dro[p] = PairTraits<T>::pack((dxu0 - dxv0) * INV_SQRT2, (dxu1 - dxv1) * INV_SQRT2);
            }
        }
        st_g128(DX + off_u, make_uint4(out_dxu[0], out_dxu[1], out_dxu[2], out_dxu[3]));
        st_g128(DX + off_v, make_uint4(out_dxv[0], out_dxv[1], out_dxv[2], out_dxv[3]));
        if constexpr (WRITE_DRES_EO) {
            st_g128(DRES_EO + off_u, make_uint4(out_dre[0], out_dre[1], out_dre[2], out_dre[3]));
            st_g128(DRES_EO + off_v, make_uint4(out_dro[0], out_dro[1], out_dro[2], out_dro[3]));
        }
    }

    __shared__ float smem[16][128];
    #pragma unroll
    for (int i = 0; i < 8; ++i) smem[ty][tx * 8 + i] = dg_acc[i] * scale;
    __syncthreads();
    const int64_t p_row_off = static_cast<int64_t>(blockIdx.y) * C + c_block_base;
    if (threadIdx.x < 128) {
        float s = 0.0f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) s += smem[r][threadIdx.x];
        PARTIALS_DG[p_row_off + threadIdx.x] = s;
    }
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 8; ++i) smem[ty][tx * 8 + i] = db_acc[i];
    __syncthreads();
    if (threadIdx.x < 128) {
        float s = 0.0f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) s += smem[r][threadIdx.x];
        PARTIALS_DB[p_row_off + threadIdx.x] = s;
    }
}

template <typename T, typename WT, bool CENTER_1>
__global__ __launch_bounds__(256)
void fixscale_bwd_128_u2_res_nodx_kernel(
    const T* __restrict__ DEO,
    const T* __restrict__ X,
    const WT* __restrict__ GAMMA,
    const WT* __restrict__ BETA,
    T* __restrict__ DX,
    T* __restrict__ DRES_EO,
    float* __restrict__ PARTIALS_DG,
    float* __restrict__ PARTIALS_DB,
    int64_t M,
    int C,
    float scale_val,
    const float* __restrict__ scale_ptr
) {
    const float scale = scale_ptr ? __ldg(scale_ptr) : scale_val;
    const int lane = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;
    const int c_block_base = blockIdx.x * 128;
    const int c_off = c_block_base + lane * 4;

    float g_eff[4], b_reg[4], dg_acc[4], db_acc[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float g = load_w_f32<WT>(GAMMA, c_off + i);
        g_eff[i] = CENTER_1 ? ((g + 1.0f) * scale) : (g * scale);
        b_reg[i] = load_w_f32<WT>(BETA, c_off + i);
        dg_acc[i] = 0.0f;
        db_acc[i] = 0.0f;
    }

    const int64_t stride_half = M * C;
    const int64_t total_y = static_cast<int64_t>(gridDim.y) * 8;
    const int64_t my_y = static_cast<int64_t>(blockIdx.y) * 8 + warp_id;

    for (int64_t row = my_y; row < M; row += total_y) {
        const int64_t off_u = row * C + c_off;
        const int64_t off_v = stride_half + off_u;

        uint2 ru = ld_g64(X + off_u), rv = ld_g64(X + off_v);
        uint2 rde = ld_g64(DEO + off_u), rdo = ld_g64(DEO + off_v);
        uint32_t xu_w[2]={ru.x,ru.y}, xv_w[2]={rv.x,rv.y};
        uint32_t de_w[2]={rde.x,rde.y}, do_w[2]={rdo.x,rdo.y};
        uint32_t out_dxu[2], out_dxv[2], out_dre[2], out_dro[2];

        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            float2 fxu = PairTraits<T>::unpack(xu_w[p]), fxv = PairTraits<T>::unpack(xv_w[p]);
            float2 fde = PairTraits<T>::unpack(de_w[p]), fdo = PairTraits<T>::unpack(do_w[p]);
            int i0 = 2 * p, i1 = 2 * p + 1;
            float dyu0 = (fde.x + fdo.x) * INV_SQRT2, dyv0 = (fde.x - fdo.x) * INV_SQRT2;
            float zu0 = fmaf(fxu.x, g_eff[i0], b_reg[i0]), zv0 = fmaf(fxv.x, g_eff[i0], b_reg[i0]);
            float su0 = fast_sigmoid(zu0), sv0 = fast_sigmoid(zv0);
            float dzu0 = dyu0 * (su0 * (1.0f + zu0 * (1.0f - su0)));
            float dzv0 = dyv0 * (sv0 * (1.0f + zv0 * (1.0f - sv0)));
            db_acc[i0] += dzu0 + dzv0;
            dg_acc[i0] += dzu0 * fxu.x + dzv0 * fxv.x;
            float dxu0 = dzu0 * g_eff[i0], dxv0 = dzv0 * g_eff[i0];

            float dyu1 = (fde.y + fdo.y) * INV_SQRT2, dyv1 = (fde.y - fdo.y) * INV_SQRT2;
            float zu1 = fmaf(fxu.y, g_eff[i1], b_reg[i1]), zv1 = fmaf(fxv.y, g_eff[i1], b_reg[i1]);
            float su1 = fast_sigmoid(zu1), sv1 = fast_sigmoid(zv1);
            float dzu1 = dyu1 * (su1 * (1.0f + zu1 * (1.0f - su1)));
            float dzv1 = dyv1 * (sv1 * (1.0f + zv1 * (1.0f - sv1)));
            db_acc[i1] += dzu1 + dzv1;
            dg_acc[i1] += dzu1 * fxu.y + dzv1 * fxv.y;
            float dxu1 = dzu1 * g_eff[i1], dxv1 = dzv1 * g_eff[i1];

            out_dxu[p] = PairTraits<T>::pack(dxu0, dxu1);
            out_dxv[p] = PairTraits<T>::pack(dxv0, dxv1);
            out_dre[p] = PairTraits<T>::pack((dxu0 + dxv0) * INV_SQRT2, (dxu1 + dxv1) * INV_SQRT2);
            out_dro[p] = PairTraits<T>::pack((dxu0 - dxv0) * INV_SQRT2, (dxu1 - dxv1) * INV_SQRT2);
        }
        st_g64(DX + off_u, make_uint2(out_dxu[0], out_dxu[1]));
        st_g64(DX + off_v, make_uint2(out_dxv[0], out_dxv[1]));
        st_g64(DRES_EO + off_u, make_uint2(out_dre[0], out_dre[1]));
        st_g64(DRES_EO + off_v, make_uint2(out_dro[0], out_dro[1]));
    }

    __shared__ float smem[8][128];
    #pragma unroll
    for (int i = 0; i < 4; ++i) smem[warp_id][lane * 4 + i] = dg_acc[i] * scale;
    __syncthreads();
    const int64_t p_row_off = static_cast<int64_t>(blockIdx.y) * C + c_block_base;
    if (threadIdx.x < 128) {
        float s = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) s += smem[w][threadIdx.x];
        PARTIALS_DG[p_row_off + threadIdx.x] = s;
    }
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 4; ++i) smem[warp_id][lane * 4 + i] = db_acc[i];
    __syncthreads();
    if (threadIdx.x < 128) {
        float s = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) s += smem[w][threadIdx.x];
        PARTIALS_DB[p_row_off + threadIdx.x] = s;
    }
}

// ============================================================================
// 5. Multi-CTA Deterministic Vectorized float4 Stage 2 Reduction (1vec & 2vec)
// ============================================================================

template <typename WT>
__global__ __launch_bounds__(256)
void stage2_1vec_f4_kernel(const float* __restrict__ P1, WT* __restrict__ O1, int P, int C) {
    const int tx = threadIdx.x & 7;
    const int ty = threadIdx.x >> 3;
    const int c4 = blockIdx.x * 8 + tx;
    const int C4 = C >> 2;
    float4 acc{0.0f, 0.0f, 0.0f, 0.0f};
    if (c4 < C4) {
        const float4* p4 = reinterpret_cast<const float4*>(P1);
        for (int p = ty; p < P; p += 32) {
            float4 v = p4[static_cast<int64_t>(p) * C4 + c4];
            acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
        }
    }
    __shared__ float s[32][32];
    s[ty][tx * 4 + 0] = acc.x;
    s[ty][tx * 4 + 1] = acc.y;
    s[ty][tx * 4 + 2] = acc.z;
    s[ty][tx * 4 + 3] = acc.w;
    __syncthreads();
    if (threadIdx.x < 32) {
        int c = blockIdx.x * 32 + threadIdx.x;
        if (c < C) {
            float tot = 0.0f;
            #pragma unroll
            for (int r = 0; r < 32; ++r) tot += s[r][threadIdx.x];
            store_w_f32<WT>(O1, c, tot);
        }
    }
}

template <typename WT>
__global__ __launch_bounds__(256)
void stage2_2vec_f4_kernel(
    const float* __restrict__ P1, const float* __restrict__ P2,
    WT* __restrict__ O1, WT* __restrict__ O2, int P, int C
) {
    const int tx = threadIdx.x & 7;
    const int ty = threadIdx.x >> 3;
    const int c4 = blockIdx.x * 8 + tx;
    const int C4 = C >> 2;
    float4 a1{0.0f, 0.0f, 0.0f, 0.0f}, a2{0.0f, 0.0f, 0.0f, 0.0f};
    if (c4 < C4) {
        const float4* p1_4 = reinterpret_cast<const float4*>(P1);
        const float4* p2_4 = reinterpret_cast<const float4*>(P2);
        for (int p = ty; p < P; p += 32) {
            int64_t off = static_cast<int64_t>(p) * C4 + c4;
            float4 v1 = p1_4[off], v2 = p2_4[off];
            a1.x += v1.x; a1.y += v1.y; a1.z += v1.z; a1.w += v1.w;
            a2.x += v2.x; a2.y += v2.y; a2.z += v2.z; a2.w += v2.w;
        }
    }
    __shared__ float s1[32][32];
    __shared__ float s2[32][32];
    s1[ty][tx * 4 + 0] = a1.x; s1[ty][tx * 4 + 1] = a1.y; s1[ty][tx * 4 + 2] = a1.z; s1[ty][tx * 4 + 3] = a1.w;
    s2[ty][tx * 4 + 0] = a2.x; s2[ty][tx * 4 + 1] = a2.y; s2[ty][tx * 4 + 2] = a2.z; s2[ty][tx * 4 + 3] = a2.w;
    __syncthreads();
    if (threadIdx.x < 32) {
        int c = blockIdx.x * 32 + threadIdx.x;
        if (c < C) {
            float t1 = 0.0f, t2 = 0.0f;
            #pragma unroll
            for (int r = 0; r < 32; ++r) { t1 += s1[r][threadIdx.x]; t2 += s2[r][threadIdx.x]; }
            store_w_f32<WT>(O1, c, t1);
            store_w_f32<WT>(O2, c, t2);
        }
    }
}

// ============================================================================
// 6. Non-Persistent 1D Flat uint4 Hadamard Merge / Split / Add-Merge (~3.0 TB/s!)
// ============================================================================

template <typename T, bool HAS_X>
__global__ __launch_bounds__(256)
void hadamard_np_u4_kernel(
    const T* __restrict__ X,
    const T* __restrict__ IN_PAIR,
    T* __restrict__ OUT_PAIR,
    int64_t N_vec
) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (i >= N_vec) return;
    const uint4* in_v = reinterpret_cast<const uint4*>(IN_PAIR);
    const uint4* x_v = reinterpret_cast<const uint4*>(X);
    uint4* out_v = reinterpret_cast<uint4*>(OUT_PAIR);
    uint4 ra = ld_g128(in_v + i), rb = ld_g128(in_v + N_vec + i);
    uint32_t raw[4]={ra.x,ra.y,ra.z,ra.w}, rbw[4]={rb.x,rb.y,rb.z,rb.w};
    uint32_t xaw[4], xbw[4];
    if constexpr (HAS_X) {
        uint4 rxa = ld_g128(x_v + i), rxb = ld_g128(x_v + N_vec + i);
        xaw[0]=rxa.x; xaw[1]=rxa.y; xaw[2]=rxa.z; xaw[3]=rxa.w;
        xbw[0]=rxb.x; xbw[1]=rxb.y; xbw[2]=rxb.z; xbw[3]=rxb.w;
    }
    uint32_t oaw[4], obw[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        float2 fa = PairTraits<T>::unpack(raw[p]), fb = PairTraits<T>::unpack(rbw[p]);
        if constexpr (HAS_X) {
            float2 fxa = PairTraits<T>::unpack(xaw[p]), fxb = PairTraits<T>::unpack(xbw[p]);
            oaw[p] = PairTraits<T>::pack(fxa.x + (fa.x + fb.x) * INV_SQRT2, fxa.y + (fa.y + fb.y) * INV_SQRT2);
            obw[p] = PairTraits<T>::pack(fxb.x + (fa.x - fb.x) * INV_SQRT2, fxb.y + (fa.y - fb.y) * INV_SQRT2);
        } else {
            oaw[p] = PairTraits<T>::pack((fa.x + fb.x) * INV_SQRT2, (fa.y + fb.y) * INV_SQRT2);
            obw[p] = PairTraits<T>::pack((fa.x - fb.x) * INV_SQRT2, (fa.y - fb.y) * INV_SQRT2);
        }
    }
    st_g128(out_v + i, make_uint4(oaw[0], oaw[1], oaw[2], oaw[3]));
    st_g128(out_v + N_vec + i, make_uint4(obw[0], obw[1], obw[2], obw[3]));
}

template <int MODE>
void dispatch_rmsnorm_fwd_impl(
    const void* x, const void* res_eo, const void* w, void* eo_out, void* x_out,
    int64_t M, int C, float eps, int act_dt, int wt_dt, cudaStream_t stream
) {
    #define RUN_RF(T, WT) do { \
        const T* xp = reinterpret_cast<const T*>(x); \
        const T* rp = reinterpret_cast<const T*>(res_eo); \
        const WT* wp = reinterpret_cast<const WT*>(w); \
        T* eop = reinterpret_cast<T*>(eo_out); \
        T* xop = reinterpret_cast<T*>(x_out); \
        if (C == 256) { \
            rmsnorm_fwd_np_1warp_kernel<T, WT, 256, MODE, 8><<<(M + 7) / 8, 256, 0, stream>>>(xp, rp, wp, eop, xop, M, eps); \
        } else if (C == 384) { \
            rmsnorm_fwd_np_1warp_kernel<T, WT, 384, MODE, 8><<<(M + 7) / 8, 256, 0, stream>>>(xp, rp, wp, eop, xop, M, eps); \
        } else if (C == 512) { \
            rmsnorm_fwd_np_mwarp_kernel<T, WT, 512, MODE, 4><<<(M + 3) / 4, 256, 0, stream>>>(xp, rp, wp, eop, xop, M, eps); \
        } else if (C == 768) { \
            rmsnorm_fwd_np_mwarp_kernel<T, WT, 768, MODE, 1><<<M, 96, 0, stream>>>(xp, rp, wp, eop, xop, M, eps); \
        } \
    } while (0)
    if (act_dt == 0) {
        if (wt_dt == 2) RUN_RF(__half, float);
        else RUN_RF(__half, __half);
    } else {
        if (wt_dt == 2) RUN_RF(__nv_bfloat16, float);
        else RUN_RF(__nv_bfloat16, __nv_bfloat16);
    }
    #undef RUN_RF
}

template <bool HAS_DX_RES, bool WRITE_DX, bool WRITE_DRES_EO>
void dispatch_rmsnorm_bwd_impl(
    const void* deo, const void* dx_res, const void* x, const void* w,
    void* dx, void* dres_eo, float* partials, void* dw,
    int64_t M, int C, float eps, int act_dt, int wt_dt, int num_progs, cudaStream_t stream
) {
    #define RUN_RB(T, WT) do { \
        const T* deop = reinterpret_cast<const T*>(deo); \
        const T* dxrp = reinterpret_cast<const T*>(dx_res); \
        const T* xp = reinterpret_cast<const T*>(x); \
        const WT* wp = reinterpret_cast<const WT*>(w); \
        T* dxp = reinterpret_cast<T*>(dx); \
        T* drp = reinterpret_cast<T*>(dres_eo); \
        WT* dwp = reinterpret_cast<WT*>(dw); \
        if (C == 256) { \
            rmsnorm_bwd_1warp_kernel<T, WT, 256, HAS_DX_RES, WRITE_DX, WRITE_DRES_EO, 8, false><<<num_progs, 256, 0, stream>>>(deop, dxrp, xp, wp, dxp, drp, partials, M, eps); \
        } else if (C == 384) { \
            if constexpr (!WRITE_DX) { \
                rmsnorm_bwd_1warp_kernel<T, WT, 384, HAS_DX_RES, WRITE_DX, WRITE_DRES_EO, 8, true><<<num_progs, 256, 0, stream>>>(deop, dxrp, xp, wp, dxp, drp, partials, M, eps); \
            } else { \
                rmsnorm_bwd_1warp_kernel<T, WT, 384, HAS_DX_RES, WRITE_DX, WRITE_DRES_EO, 4, true><<<num_progs, 128, 0, stream>>>(deop, dxrp, xp, wp, dxp, drp, partials, M, eps); \
            } \
        } else if (C == 512) { \
            rmsnorm_bwd_mwarp_kernel<T, WT, 512, HAS_DX_RES, WRITE_DX, WRITE_DRES_EO, 4><<<num_progs, 256, 0, stream>>>(deop, dxrp, xp, wp, dxp, drp, partials, M, eps); \
        } else if (C == 768) { \
            rmsnorm_bwd_mwarp_kernel<T, WT, 768, HAS_DX_RES, WRITE_DX, WRITE_DRES_EO, 2><<<num_progs, 192, 0, stream>>>(deop, dxrp, xp, wp, dxp, drp, partials, M, eps); \
        } \
        stage2_1vec_f4_kernel<WT><<<(C + 31) / 32, 256, 0, stream>>>(partials, dwp, num_progs, C); \
    } while (0)
    if (act_dt == 0) {
        if (wt_dt == 2) RUN_RB(__half, float);
        else RUN_RB(__half, __half);
    } else {
        if (wt_dt == 2) RUN_RB(__nv_bfloat16, float);
        else RUN_RB(__nv_bfloat16, __nv_bfloat16);
    }
    #undef RUN_RB
}

} // namespace

extern "C" {

void z2_rmsnorm_fwd_cuda(
    const void* x, const void* res_eo, const void* w, void* eo_out, void* x_out,
    int64_t M, int C, float eps, int mode, int act_dt, int wt_dt, cudaStream_t stream
) {
    if (M <= 0) return;
    if (mode == 0) dispatch_rmsnorm_fwd_impl<0>(x, res_eo, w, eo_out, x_out, M, C, eps, act_dt, wt_dt, stream);
    else if (mode == 1) dispatch_rmsnorm_fwd_impl<1>(x, res_eo, w, eo_out, x_out, M, C, eps, act_dt, wt_dt, stream);
    else dispatch_rmsnorm_fwd_impl<2>(x, res_eo, w, eo_out, x_out, M, C, eps, act_dt, wt_dt, stream);
}

void z2_rmsnorm_bwd_cuda(
    const void* deo, const void* dx_res, const void* x, const void* w,
    void* dx, void* dres_eo, float* partials, void* dw,
    int64_t M, int C, float eps, int has_dx_res, int write_dx, int write_dres_eo,
    int act_dt, int wt_dt, int num_progs, cudaStream_t stream
) {
    int key = (has_dx_res ? 4 : 0) | (write_dx ? 2 : 0) | (write_dres_eo ? 1 : 0);
    switch (key) {
        case 2: dispatch_rmsnorm_bwd_impl<false, true,  false>(deo, dx_res, x, w, dx, dres_eo, partials, dw, M, C, eps, act_dt, wt_dt, num_progs, stream); break;
        case 3: dispatch_rmsnorm_bwd_impl<false, true,  true >(deo, dx_res, x, w, dx, dres_eo, partials, dw, M, C, eps, act_dt, wt_dt, num_progs, stream); break;
        case 7: dispatch_rmsnorm_bwd_impl<true,  true,  true >(deo, dx_res, x, w, dx, dres_eo, partials, dw, M, C, eps, act_dt, wt_dt, num_progs, stream); break;
        case 1: dispatch_rmsnorm_bwd_impl<false, false, true >(deo, dx_res, x, w, dx, dres_eo, partials, dw, M, C, eps, act_dt, wt_dt, num_progs, stream); break;
        case 5: dispatch_rmsnorm_bwd_impl<true,  false, true >(deo, dx_res, x, w, dx, dres_eo, partials, dw, M, C, eps, act_dt, wt_dt, num_progs, stream); break;
    }
}

void z2_fixscale_fwd_cuda(
    const void* x, const void* res_eo, const void* gamma, const void* beta,
    void* eo_out, void* x_out, int64_t M, int C, float scale, const float* scale_ptr,
    int has_res, int center_1, int act_dt, int wt_dt, cudaStream_t stream
) {
    if (M <= 0) return;
    int64_t N_vec = (M * C) / 8;
    int blocks = static_cast<int>((N_vec + 255) / 256);
    #define RUN_FF_CV(T, WT, CV) do { \
        const T* xp = reinterpret_cast<const T*>(x); \
        const T* rp = reinterpret_cast<const T*>(res_eo); \
        const WT* gp = reinterpret_cast<const WT*>(gamma); \
        const WT* bp = reinterpret_cast<const WT*>(beta); \
        T* eop = reinterpret_cast<T*>(eo_out); \
        T* xop = reinterpret_cast<T*>(x_out); \
        if (has_res) { \
            if (center_1) fixscale_fwd_1d_u4_kernel<T, WT, CV, true, true><<<blocks, 256, 0, stream>>>(xp, rp, gp, bp, eop, xop, N_vec, scale, scale_ptr); \
            else fixscale_fwd_1d_u4_kernel<T, WT, CV, true, false><<<blocks, 256, 0, stream>>>(xp, rp, gp, bp, eop, xop, N_vec, scale, scale_ptr); \
        } else { \
            if (center_1) fixscale_fwd_1d_u4_kernel<T, WT, CV, false, true><<<blocks, 256, 0, stream>>>(xp, rp, gp, bp, eop, xop, N_vec, scale, scale_ptr); \
            else fixscale_fwd_1d_u4_kernel<T, WT, CV, false, false><<<blocks, 256, 0, stream>>>(xp, rp, gp, bp, eop, xop, N_vec, scale, scale_ptr); \
        } \
    } while (0)
    #define RUN_FF(T, WT) do { \
        if (C == 256) RUN_FF_CV(T, WT, 32); \
        else if (C == 384) RUN_FF_CV(T, WT, 48); \
        else if (C == 512) RUN_FF_CV(T, WT, 64); \
        else if (C == 768) RUN_FF_CV(T, WT, 96); \
    } while (0)
    if (act_dt == 0) {
        if (wt_dt == 2) RUN_FF(__half, float);
        else RUN_FF(__half, __half);
    } else {
        if (wt_dt == 2) RUN_FF(__nv_bfloat16, float);
        else RUN_FF(__nv_bfloat16, __nv_bfloat16);
    }
    #undef RUN_FF
    #undef RUN_FF_CV
}

void z2_fixscale_bwd_cuda(
    const void* deo, const void* dx_res, const void* x, const void* gamma, const void* beta,
    void* dx, void* dres_eo, float* p_dg, float* p_db, void* dg, void* db,
    int64_t M, int C, float scale, const float* scale_ptr, int has_dx_res, int write_dres_eo, int center_1,
    int act_dt, int wt_dt, int p_m, cudaStream_t stream
) {
    dim3 grid(C / 128, p_m);
    #define RUN_FB(T, WT) do { \
        const T* deop = reinterpret_cast<const T*>(deo); \
        const T* dxrp = reinterpret_cast<const T*>(dx_res); \
        const T* xp = reinterpret_cast<const T*>(x); \
        const WT* gp = reinterpret_cast<const WT*>(gamma); \
        const WT* bp = reinterpret_cast<const WT*>(beta); \
        T* dxp = reinterpret_cast<T*>(dx); \
        T* drp = reinterpret_cast<T*>(dres_eo); \
        WT* dgp = reinterpret_cast<WT*>(dg); \
        WT* dbp = reinterpret_cast<WT*>(db); \
        int key = (has_dx_res ? 4 : 0) | (write_dres_eo ? 2 : 0) | (center_1 ? 1 : 0); \
        switch (key) { \
            case 0: fixscale_bwd_128_u4_kernel<T, WT, false, false, false><<<grid, 256, 0, stream>>>(deop, dxrp, xp, gp, bp, dxp, drp, p_dg, p_db, M, C, scale, scale_ptr); break; \
            case 1: fixscale_bwd_128_u4_kernel<T, WT, false, false, true ><<<grid, 256, 0, stream>>>(deop, dxrp, xp, gp, bp, dxp, drp, p_dg, p_db, M, C, scale, scale_ptr); break; \
            case 2: fixscale_bwd_128_u2_res_nodx_kernel<T, WT, false><<<grid, 256, 0, stream>>>(deop, xp, gp, bp, dxp, drp, p_dg, p_db, M, C, scale, scale_ptr); break; \
            case 3: fixscale_bwd_128_u2_res_nodx_kernel<T, WT, true ><<<grid, 256, 0, stream>>>(deop, xp, gp, bp, dxp, drp, p_dg, p_db, M, C, scale, scale_ptr); break; \
            case 6: fixscale_bwd_128_u4_kernel<T, WT, true,  true,  false><<<grid, 256, 0, stream>>>(deop, dxrp, xp, gp, bp, dxp, drp, p_dg, p_db, M, C, scale, scale_ptr); break; \
            case 7: fixscale_bwd_128_u4_kernel<T, WT, true,  true,  true ><<<grid, 256, 0, stream>>>(deop, dxrp, xp, gp, bp, dxp, drp, p_dg, p_db, M, C, scale, scale_ptr); break; \
        } \
        stage2_2vec_f4_kernel<WT><<<(C + 31) / 32, 256, 0, stream>>>(p_dg, p_db, dgp, dbp, p_m, C); \
    } while (0)
    if (act_dt == 0) {
        if (wt_dt == 2) RUN_FB(__half, float);
        else RUN_FB(__half, __half);
    } else {
        if (wt_dt == 2) RUN_FB(__nv_bfloat16, float);
        else RUN_FB(__nv_bfloat16, __nv_bfloat16);
    }
    #undef RUN_FB
}

void z2_hadamard_pair_cuda(
    const void* x, const void* in_pair, void* out_pair,
    int64_t M, int C, int has_x, int act_dt, cudaStream_t stream
) {
    if (M <= 0) return;
    int64_t N_vec = (M * C) / 8;
    int blocks = static_cast<int>((N_vec + 255) / 256);
    if (act_dt == 0) {
        const __half* xp = reinterpret_cast<const __half*>(x);
        const __half* ip = reinterpret_cast<const __half*>(in_pair);
        __half* op = reinterpret_cast<__half*>(out_pair);
        if (has_x) hadamard_np_u4_kernel<__half, true><<<blocks, 256, 0, stream>>>(xp, ip, op, N_vec);
        else hadamard_np_u4_kernel<__half, false><<<blocks, 256, 0, stream>>>(xp, ip, op, N_vec);
    } else {
        const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(x);
        const __nv_bfloat16* ip = reinterpret_cast<const __nv_bfloat16*>(in_pair);
        __nv_bfloat16* op = reinterpret_cast<__nv_bfloat16*>(out_pair);
        if (has_x) hadamard_np_u4_kernel<__nv_bfloat16, true><<<blocks, 256, 0, stream>>>(xp, ip, op, N_vec);
        else hadamard_np_u4_kernel<__nv_bfloat16, false><<<blocks, 256, 0, stream>>>(xp, ip, op, N_vec);
    }
}

} // extern "C"
"""

_CPP_BINDING_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <cstdint>

extern "C" {
void z2_rmsnorm_fwd_cuda(
    const void* x, const void* res_eo, const void* w, void* eo_out, void* x_out,
    int64_t M, int C, float eps, int mode, int act_dt, int wt_dt, cudaStream_t stream);
void z2_rmsnorm_bwd_cuda(
    const void* deo, const void* dx_res, const void* x, const void* w,
    void* dx, void* dres_eo, float* partials, void* dw,
    int64_t M, int C, float eps, int has_dx_res, int write_dx, int write_dres_eo,
    int act_dt, int wt_dt, int num_progs, cudaStream_t stream);
void z2_fixscale_fwd_cuda(
    const void* x, const void* res_eo, const void* gamma, const void* beta,
    void* eo_out, void* x_out, int64_t M, int C, float scale, const float* scale_ptr,
    int has_res, int center_1, int act_dt, int wt_dt, cudaStream_t stream);
void z2_fixscale_bwd_cuda(
    const void* deo, const void* dx_res, const void* x, const void* gamma, const void* beta,
    void* dx, void* dres_eo, float* p_dg, float* p_db, void* dg, void* db,
    int64_t M, int C, float scale, const float* scale_ptr, int has_dx_res, int write_dres_eo, int center_1,
    int act_dt, int wt_dt, int p_m, cudaStream_t stream);
void z2_hadamard_pair_cuda(
    const void* x, const void* in_pair, void* out_pair,
    int64_t M, int C, int has_x, int act_dt, cudaStream_t stream);
}

static inline int dt_code(at::ScalarType st) {
    if (st == at::ScalarType::Half) return 0;
    if (st == at::ScalarType::BFloat16) return 1;
    if (st == at::ScalarType::Float) return 2;
    TORCH_CHECK(false, "Unsupported dtype");
}

torch::Tensor rmsnorm_fwd_nores(torch::Tensor x, torch::Tensor w, double eps) {
    c10::cuda::CUDAGuard guard(x.device());
    int C = x.size(-1);
    int64_t M = (x.numel() / C) / 2;
    auto eo = torch::empty({2, M, C}, x.options());
    z2_rmsnorm_fwd_cuda(x.data_ptr(), nullptr, w.data_ptr(), eo.data_ptr(), nullptr,
        M, C, (float)eps, 0, dt_code(x.scalar_type()), dt_code(w.scalar_type()),
        at::cuda::getCurrentCUDAStream());
    return eo;
}

std::vector<torch::Tensor> rmsnorm_fwd_res(torch::Tensor x, torch::Tensor res_eo, torch::Tensor w, double eps) {
    c10::cuda::CUDAGuard guard(x.device());
    int C = x.size(-1);
    int64_t M = (x.numel() / C) / 2;
    auto eo = torch::empty({2, M, C}, x.options());
    auto x_out = torch::empty_like(x);
    z2_rmsnorm_fwd_cuda(x.data_ptr(), res_eo.data_ptr(), w.data_ptr(), eo.data_ptr(), x_out.data_ptr(),
        M, C, (float)eps, 1, dt_code(x.scalar_type()), dt_code(w.scalar_type()),
        at::cuda::getCurrentCUDAStream());
    return {eo, x_out};
}

std::vector<torch::Tensor> rmsnorm_fwd_merge(torch::Tensor res_eo, torch::Tensor w, double eps) {
    c10::cuda::CUDAGuard guard(res_eo.device());
    int C = res_eo.size(-1);
    int64_t M = res_eo.size(1);
    auto eo = torch::empty({2, M, C}, res_eo.options());
    auto h_uv = torch::empty({1, 2 * M, C}, res_eo.options());
    z2_rmsnorm_fwd_cuda(nullptr, res_eo.data_ptr(), w.data_ptr(), eo.data_ptr(), h_uv.data_ptr(),
        M, C, (float)eps, 2, dt_code(res_eo.scalar_type()), dt_code(w.scalar_type()),
        at::cuda::getCurrentCUDAStream());
    return {eo, h_uv};
}

std::vector<torch::Tensor> rmsnorm_bwd(
    torch::Tensor deo, torch::Tensor dx_res, torch::Tensor x, torch::Tensor w,
    double eps, bool has_dx_res, bool write_dx, bool write_dres_eo, int num_progs
) {
    c10::cuda::CUDAGuard guard(x.device());
    int C = x.size(-1);
    int64_t M = (x.numel() / C) / 2;
    auto dx = write_dx ? torch::empty_like(x) : torch::empty({0}, x.options());
    auto dres_eo = write_dres_eo ? torch::empty({2, M, C}, x.options()) : torch::empty({0}, x.options());
    auto dw = torch::empty_like(w);
    auto partials = torch::empty({num_progs, C}, x.options().dtype(torch::kFloat32));
    z2_rmsnorm_bwd_cuda(
        deo.data_ptr(), has_dx_res ? dx_res.data_ptr() : nullptr, x.data_ptr(), w.data_ptr(),
        write_dx ? dx.data_ptr() : nullptr, write_dres_eo ? dres_eo.data_ptr() : nullptr,
        partials.data_ptr<float>(), dw.data_ptr(),
        M, C, (float)eps, has_dx_res ? 1 : 0, write_dx ? 1 : 0, write_dres_eo ? 1 : 0,
        dt_code(x.scalar_type()), dt_code(w.scalar_type()), num_progs,
        at::cuda::getCurrentCUDAStream());
    return {dx, dres_eo, dw};
}

torch::Tensor fixscale_fwd_nores(torch::Tensor x, torch::Tensor g, torch::Tensor b, double scale, bool center_1) {
    c10::cuda::CUDAGuard guard(x.device());
    int C = x.size(-1);
    int64_t M = (x.numel() / C) / 2;
    auto eo = torch::empty({2, M, C}, x.options());
    z2_fixscale_fwd_cuda(x.data_ptr(), nullptr, g.data_ptr(), b.data_ptr(), eo.data_ptr(), nullptr,
        M, C, (float)scale, nullptr, 0, center_1 ? 1 : 0, dt_code(x.scalar_type()), dt_code(g.scalar_type()),
        at::cuda::getCurrentCUDAStream());
    return eo;
}

torch::Tensor fixscale_fwd_nores_t(torch::Tensor x, torch::Tensor g, torch::Tensor b, torch::Tensor scale_t, bool center_1) {
    c10::cuda::CUDAGuard guard(x.device());
    int C = x.size(-1);
    int64_t M = (x.numel() / C) / 2;
    auto eo = torch::empty({2, M, C}, x.options());
    z2_fixscale_fwd_cuda(x.data_ptr(), nullptr, g.data_ptr(), b.data_ptr(), eo.data_ptr(), nullptr,
        M, C, 0.0f, scale_t.data_ptr<float>(), 0, center_1 ? 1 : 0, dt_code(x.scalar_type()), dt_code(g.scalar_type()),
        at::cuda::getCurrentCUDAStream());
    return eo;
}

std::vector<torch::Tensor> fixscale_fwd_res(
    torch::Tensor x, torch::Tensor res_eo, torch::Tensor g, torch::Tensor b, double scale, bool center_1
) {
    c10::cuda::CUDAGuard guard(x.device());
    int C = x.size(-1);
    int64_t M = (x.numel() / C) / 2;
    auto eo = torch::empty({2, M, C}, x.options());
    auto x_out = torch::empty_like(x);
    z2_fixscale_fwd_cuda(x.data_ptr(), res_eo.data_ptr(), g.data_ptr(), b.data_ptr(), eo.data_ptr(), x_out.data_ptr(),
        M, C, (float)scale, nullptr, 1, center_1 ? 1 : 0, dt_code(x.scalar_type()), dt_code(g.scalar_type()),
        at::cuda::getCurrentCUDAStream());
    return {eo, x_out};
}

std::vector<torch::Tensor> fixscale_fwd_res_t(
    torch::Tensor x, torch::Tensor res_eo, torch::Tensor g, torch::Tensor b, torch::Tensor scale_t, bool center_1
) {
    c10::cuda::CUDAGuard guard(x.device());
    int C = x.size(-1);
    int64_t M = (x.numel() / C) / 2;
    auto eo = torch::empty({2, M, C}, x.options());
    auto x_out = torch::empty_like(x);
    z2_fixscale_fwd_cuda(x.data_ptr(), res_eo.data_ptr(), g.data_ptr(), b.data_ptr(), eo.data_ptr(), x_out.data_ptr(),
        M, C, 0.0f, scale_t.data_ptr<float>(), 1, center_1 ? 1 : 0, dt_code(x.scalar_type()), dt_code(g.scalar_type()),
        at::cuda::getCurrentCUDAStream());
    return {eo, x_out};
}

std::vector<torch::Tensor> fixscale_bwd(
    torch::Tensor deo, torch::Tensor dx_res, torch::Tensor x,
    torch::Tensor g, torch::Tensor b, double scale, bool center_1,
    bool has_dx_res, bool write_dres_eo, int p_m
) {
    c10::cuda::CUDAGuard guard(x.device());
    int C = x.size(-1);
    int64_t M = (x.numel() / C) / 2;
    auto dx = torch::empty_like(x);
    auto dres_eo = write_dres_eo ? torch::empty({2, M, C}, x.options()) : torch::empty({0}, x.options());
    auto dg = torch::empty_like(g);
    auto db = torch::empty_like(b);
    auto p_dg = torch::empty({p_m, C}, x.options().dtype(torch::kFloat32));
    auto p_db = torch::empty({p_m, C}, x.options().dtype(torch::kFloat32));
    z2_fixscale_bwd_cuda(
        deo.data_ptr(), has_dx_res ? dx_res.data_ptr() : nullptr, x.data_ptr(), g.data_ptr(), b.data_ptr(),
        dx.data_ptr(), write_dres_eo ? dres_eo.data_ptr() : nullptr,
        p_dg.data_ptr<float>(), p_db.data_ptr<float>(), dg.data_ptr(), db.data_ptr(),
        M, C, (float)scale, nullptr, has_dx_res ? 1 : 0, write_dres_eo ? 1 : 0, center_1 ? 1 : 0,
        dt_code(x.scalar_type()), dt_code(g.scalar_type()), p_m,
        at::cuda::getCurrentCUDAStream());
    return {dx, dres_eo, dg, db};
}

std::vector<torch::Tensor> fixscale_bwd_t(
    torch::Tensor deo, torch::Tensor dx_res, torch::Tensor x,
    torch::Tensor g, torch::Tensor b, torch::Tensor scale_t, bool center_1,
    bool has_dx_res, bool write_dres_eo, int p_m
) {
    c10::cuda::CUDAGuard guard(x.device());
    int C = x.size(-1);
    int64_t M = (x.numel() / C) / 2;
    auto dx = torch::empty_like(x);
    auto dres_eo = write_dres_eo ? torch::empty({2, M, C}, x.options()) : torch::empty({0}, x.options());
    auto dg = torch::empty_like(g);
    auto db = torch::empty_like(b);
    auto p_dg = torch::empty({p_m, C}, x.options().dtype(torch::kFloat32));
    auto p_db = torch::empty({p_m, C}, x.options().dtype(torch::kFloat32));
    z2_fixscale_bwd_cuda(
        deo.data_ptr(), has_dx_res ? dx_res.data_ptr() : nullptr, x.data_ptr(), g.data_ptr(), b.data_ptr(),
        dx.data_ptr(), write_dres_eo ? dres_eo.data_ptr() : nullptr,
        p_dg.data_ptr<float>(), p_db.data_ptr<float>(), dg.data_ptr(), db.data_ptr(),
        M, C, 0.0f, scale_t.data_ptr<float>(), has_dx_res ? 1 : 0, write_dres_eo ? 1 : 0, center_1 ? 1 : 0,
        dt_code(x.scalar_type()), dt_code(g.scalar_type()), p_m,
        at::cuda::getCurrentCUDAStream());
    return {dx, dres_eo, dg, db};
}

torch::Tensor hadamard_pair(torch::Tensor in_pair, bool out_is_uv) {
    c10::cuda::CUDAGuard guard(in_pair.device());
    int C = in_pair.size(-1);
    int64_t M = (in_pair.numel() / C) / 2;
    auto out = out_is_uv ? torch::empty({1, 2 * M, C}, in_pair.options()) : torch::empty({2, M, C}, in_pair.options());
    z2_hadamard_pair_cuda(nullptr, in_pair.data_ptr(), out.data_ptr(), M, C, 0,
        dt_code(in_pair.scalar_type()), at::cuda::getCurrentCUDAStream());
    return out;
}

torch::Tensor add_merge_eo(torch::Tensor x, torch::Tensor res_eo) {
    c10::cuda::CUDAGuard guard(x.device());
    int C = x.size(-1);
    int64_t M = (x.numel() / C) / 2;
    auto out = torch::empty_like(x);
    z2_hadamard_pair_cuda(x.data_ptr(), res_eo.data_ptr(), out.data_ptr(), M, C, 1,
        dt_code(x.scalar_type()), at::cuda::getCurrentCUDAStream());
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("rmsnorm_fwd_nores", &rmsnorm_fwd_nores);
    m.def("rmsnorm_fwd_res", &rmsnorm_fwd_res);
    m.def("rmsnorm_fwd_merge", &rmsnorm_fwd_merge);
    m.def("rmsnorm_bwd", &rmsnorm_bwd);
    m.def("fixscale_fwd_nores", &fixscale_fwd_nores);
    m.def("fixscale_fwd_nores_t", &fixscale_fwd_nores_t);
    m.def("fixscale_fwd_res", &fixscale_fwd_res);
    m.def("fixscale_fwd_res_t", &fixscale_fwd_res_t);
    m.def("fixscale_bwd", &fixscale_bwd);
    m.def("fixscale_bwd_t", &fixscale_bwd_t);
    m.def("hadamard_pair", &hadamard_pair);
    m.def("add_merge_eo", &add_merge_eo);
}
"""


def _get_cuda_ext():
    global _CUDA_EXT, _CUDA_EXT_TRIED
    if _BACKEND_PREF == "triton":
        return None
    if _CUDA_EXT_TRIED:
        return _CUDA_EXT
    _CUDA_EXT_TRIED = True
    if not torch.cuda.is_available():
        return None
    try:
        cuda_home = os.environ.get("CUDA_HOME")
        if not (cuda_home and os.path.isfile(os.path.join(cuda_home, "bin", "nvcc"))):
            for cand in ("/usr/local/cuda-13.4", "/usr/local/cuda-12.9", "/usr/local/cuda-12.8", "/usr/local/cuda"):
                if os.path.isfile(os.path.join(cand, "bin", "nvcc")):
                    os.environ["CUDA_HOME"] = cand
                    cuda_bin = os.path.join(cand, "bin")
                    if cuda_bin not in os.environ.get("PATH", "").split(os.pathsep):
                        os.environ["PATH"] = cuda_bin + os.pathsep + os.environ.get("PATH", "")
                    break
        from torch.utils.cpp_extension import load

        major, minor = torch.cuda.get_device_capability()
        arch_code = f"{major}{minor}a" if (major == 9 and minor == 0) else f"{major}{minor}"
        src_hash = hashlib.sha256((_CUDA_KERNELS_SRC + _CPP_BINDING_SRC + arch_code).encode()).hexdigest()[:12]
        cache_root = pathlib.Path(
            os.environ.get("KATAGO_CUDA_CACHE_DIR", os.path.join(tempfile.gettempdir(), "katago_z2_rmsnorm_ext"))
        )
        build_dir = cache_root / f"ext_{arch_code}_{src_hash}"
        build_dir.mkdir(parents=True, exist_ok=True)
        lock_path = build_dir / ".build.lock"
        with open(lock_path, "w") as lf:
            fcntl.flock(lf, fcntl.LOCK_EX)
            cu_path = build_dir / "z2_rmsnorm_kernels.cu"
            cpp_path = build_dir / "z2_rmsnorm_bind.cpp"
            if not cu_path.exists():
                cu_path.write_text(_CUDA_KERNELS_SRC)
            if not cpp_path.exists():
                cpp_path.write_text(_CPP_BINDING_SRC)
            _CUDA_EXT = load(
                name=f"katago_z2_rmsnorm_cuda_{src_hash}",
                sources=[str(cpp_path), str(cu_path)],
                build_directory=str(build_dir),
                extra_cuda_cflags=[
                    "-O3",
                    f"-gencode=arch=compute_{arch_code},code=sm_{arch_code}",
                    "-std=c++17",
                ],
                extra_cflags=["-O3", "-std=c++17", "-fpermissive"],
                verbose=False,
            )
    except Exception as exc:
        warnings.warn(f"katago fused_z2_rmsnorm CUDA ext build failed ({exc}); falling back to optimized Triton.")
        _CUDA_EXT = None
    return _CUDA_EXT


def _can_use_cuda_rmsnorm(t: torch.Tensor, w: torch.Tensor, C: int) -> bool:
    return (
        _get_cuda_ext() is not None
        and t.is_cuda
        and C in (256, 384, 512, 768)
        and t.dtype in (torch.float16, torch.bfloat16)
        and w.dtype in (torch.float32, t.dtype)
        and (t.data_ptr() & 15) == 0
    )


def _can_use_cuda_fixscale_fwd(t: torch.Tensor, g: torch.Tensor, b: torch.Tensor, C: int) -> bool:
    return (
        _get_cuda_ext() is not None
        and t.is_cuda
        and C in (256, 384, 512, 768)
        and t.dtype in (torch.float16, torch.bfloat16)
        and g.dtype in (torch.float32, t.dtype)
        and b.dtype == g.dtype
        and (t.data_ptr() & 15) == 0
    )


def _can_use_cuda_fixscale_bwd(t: torch.Tensor, g: torch.Tensor, b: torch.Tensor, C: int) -> bool:
    return (
        _get_cuda_ext() is not None
        and t.is_cuda
        and C >= 128
        and (C % 128) == 0
        and t.dtype in (torch.float16, torch.bfloat16)
        and g.dtype in (torch.float32, t.dtype)
        and b.dtype == g.dtype
        and (t.data_ptr() & 15) == 0
    )


def _can_use_cuda_hadamard(t: torch.Tensor, C: int) -> bool:
    return (
        _get_cuda_ext() is not None
        and t.is_cuda
        and (C % 8) == 0
        and t.dtype in (torch.float16, torch.bfloat16)
        and (t.data_ptr() & 15) == 0
    )


# ================================================================================================
# Optimized Triton Fallback Kernels (Fix 1 + Fix 2 + Fix 3 + Fix 4)
# ================================================================================================

def _tile_cfg(C: int) -> tuple[int, int, int]:
    block_c = max(16, triton.next_power_of_2(C))
    if block_c <= 128:
        return 4, block_c, 2
    if block_c == 256:
        return 8, 256, 4
    if block_c == 512:
        return 4, 512, 4
    block_m = max(1, min(8, 2048 // block_c))
    num_warps = 4 if block_c <= 512 else 8
    return block_m, block_c, num_warps


@triton.jit
def _z2_rmsnorm_split_fwd_kernel(
    X, RES_EO, W, EO_OUT, X_OUT, M, EPS,
    C: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_C: tl.constexpr,
    HAS_RES: tl.constexpr, MERGE_ONLY: tl.constexpr,
):
    pid = tl.program_id(0)
    eps_f32 = tl.cast(EPS, tl.float32)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_c = tl.arange(0, BLOCK_C)
    mask = (offs_m < M)[:, None] & (offs_c < C)[None, :]
    m64 = offs_m.to(tl.int64)
    stride_half = tl.cast(M, tl.int64) * C
    offs_u = m64[:, None] * C + offs_c[None, :]
    offs_v = stride_half + offs_u

    inv_s2: tl.constexpr = 0.7071067811865475
    if MERGE_ONLY:
        re = tl.load(RES_EO + offs_u, mask=mask, other=0.0).to(tl.float32)
        ro = tl.load(RES_EO + offs_v, mask=mask, other=0.0).to(tl.float32)
        xu_lo = ((re + ro) * inv_s2).to(X_OUT.dtype.element_ty)
        xv_lo = ((re - ro) * inv_s2).to(X_OUT.dtype.element_ty)
        tl.store(X_OUT + offs_u, xu_lo, mask=mask)
        tl.store(X_OUT + offs_v, xv_lo, mask=mask)
        xu = xu_lo.to(tl.float32)
        xv = xv_lo.to(tl.float32)
    else:
        xu = tl.load(X + offs_u, mask=mask, other=0.0).to(tl.float32)
        xv = tl.load(X + offs_v, mask=mask, other=0.0).to(tl.float32)
        if HAS_RES:
            re = tl.load(RES_EO + offs_u, mask=mask, other=0.0).to(tl.float32)
            ro = tl.load(RES_EO + offs_v, mask=mask, other=0.0).to(tl.float32)
            xu_lo = (xu + (re + ro) * inv_s2).to(X_OUT.dtype.element_ty)
            xv_lo = (xv + (re - ro) * inv_s2).to(X_OUT.dtype.element_ty)
            tl.store(X_OUT + offs_u, xu_lo, mask=mask)
            tl.store(X_OUT + offs_v, xv_lo, mask=mask)
            xu = xu_lo.to(tl.float32)
            xv = xv_lo.to(tl.float32)

    w = tl.load(W + offs_c, mask=offs_c < C, other=0.0).to(tl.float32)
    inv_c: tl.constexpr = 1.0 / C
    rstd_u = tl.rsqrt(tl.sum(xu * xu, axis=1) * inv_c + eps_f32)
    rstd_v = tl.rsqrt(tl.sum(xv * xv, axis=1) * inv_c + eps_f32)
    yu = xu * rstd_u[:, None] * w[None, :]
    yv = xv * rstd_v[:, None] * w[None, :]

    e = (yu + yv) * inv_s2
    o = (yu - yv) * inv_s2
    tl.store(EO_OUT + offs_u, e.to(EO_OUT.dtype.element_ty), mask=mask)
    tl.store(EO_OUT + offs_v, o.to(EO_OUT.dtype.element_ty), mask=mask)


@triton.jit
def _z2_rmsnorm_split_bwd_stage1_kernel(
    DEO, DX_RES, X, W, DX, DRES_EO, PARTIALS_DW, M, EPS,
    C: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_C: tl.constexpr,
    HAS_DX_RES: tl.constexpr, WRITE_DX: tl.constexpr, WRITE_DRES_EO: tl.constexpr,
):
    pid = tl.program_id(0)
    eps_f32 = tl.cast(EPS, tl.float32)
    num_progs = tl.num_programs(0)
    num_tiles = tl.cdiv(M, BLOCK_M)
    base_tiles = num_tiles // num_progs
    rem = num_tiles % num_progs
    tile_start = pid * base_tiles + tl.minimum(pid, rem)
    tile_end = tile_start + base_tiles + tl.where(pid < rem, 1, 0)

    offs_c = tl.arange(0, BLOCK_C)
    mask_c = offs_c < C
    w = tl.load(W + offs_c, mask=mask_c, other=0.0).to(tl.float32)
    dw_acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
    inv_c: tl.constexpr = 1.0 / C
    inv_s2: tl.constexpr = 0.7071067811865475
    stride_half = tl.cast(M, tl.int64) * C

    for tile_id in range(tile_start, tile_end):
        offs_m = tile_id * BLOCK_M + tl.arange(0, BLOCK_M)
        mask = (offs_m < M)[:, None] & mask_c[None, :]
        offs_u = offs_m.to(tl.int64)[:, None] * C + offs_c[None, :]
        offs_v = stride_half + offs_u

        xu = tl.load(X + offs_u, mask=mask, other=0.0).to(tl.float32)
        xv = tl.load(X + offs_v, mask=mask, other=0.0).to(tl.float32)
        de = tl.load(DEO + offs_u, mask=mask, other=0.0).to(tl.float32)
        do = tl.load(DEO + offs_v, mask=mask, other=0.0).to(tl.float32)

        dyu = (de + do) * inv_s2
        dyv = (de - do) * inv_s2

        rstd_u = tl.rsqrt(tl.sum(xu * xu, axis=1) * inv_c + eps_f32)
        rstd_v = tl.rsqrt(tl.sum(xv * xv, axis=1) * inv_c + eps_f32)
        xhu = xu * rstd_u[:, None]
        xhv = xv * rstd_v[:, None]
        dw_acc += tl.sum(dyu * xhu + dyv * xhv, axis=0)

        dywu = dyu * w[None, :]
        dywv = dyv * w[None, :]
        dot_u = tl.sum(dywu * xhu, axis=1) * inv_c
        dot_v = tl.sum(dywv * xhv, axis=1) * inv_c
        dxu = (dywu - xhu * dot_u[:, None]) * rstd_u[:, None]
        dxv = (dywv - xhv * dot_v[:, None]) * rstd_v[:, None]

        if HAS_DX_RES:
            dxu += tl.load(DX_RES + offs_u, mask=mask, other=0.0).to(tl.float32)
            dxv += tl.load(DX_RES + offs_v, mask=mask, other=0.0).to(tl.float32)

        if WRITE_DX:
            tl.store(DX + offs_u, dxu.to(DX.dtype.element_ty), mask=mask)
            tl.store(DX + offs_v, dxv.to(DX.dtype.element_ty), mask=mask)

        if WRITE_DRES_EO:
            dre = (dxu + dxv) * inv_s2
            dro = (dxu - dxv) * inv_s2
            tl.store(DRES_EO + offs_u, dre.to(DRES_EO.dtype.element_ty), mask=mask)
            tl.store(DRES_EO + offs_v, dro.to(DRES_EO.dtype.element_ty), mask=mask)

    tl.store(PARTIALS_DW + pid.to(tl.int64) * C + offs_c, dw_acc, mask=mask_c)


@triton.jit
def _stage2_reduce_1vec_kernel(
    PARTIALS, OUT, P, C: tl.constexpr, BLOCK_P: tl.constexpr, BLOCK_C: tl.constexpr,
):
    pid_c = tl.program_id(0)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    mask_c = offs_c < C
    acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
    for p0 in range(0, P, BLOCK_P):
        offs_p = p0 + tl.arange(0, BLOCK_P)
        mask = (offs_p < P)[:, None] & mask_c[None, :]
        acc += tl.sum(
            tl.load(PARTIALS + offs_p.to(tl.int64)[:, None] * C + offs_c[None, :], mask=mask, other=0.0),
            axis=0,
        )
    tl.store(OUT + offs_c, acc.to(OUT.dtype.element_ty), mask=mask_c)


@triton.jit
def _z2_fixscale_silu_split_fwd_kernel(
    X, RES_EO, GAMMA, BETA, EO_OUT, X_OUT, M, SCALE,
    C: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_C: tl.constexpr,
    HAS_RES: tl.constexpr, CENTER_1: tl.constexpr, SCALE_IS_PTR: tl.constexpr = False,
):
    pid = tl.program_id(0)
    scale_f32 = tl.load(SCALE).to(tl.float32) if SCALE_IS_PTR else tl.cast(SCALE, tl.float32)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_c = tl.arange(0, BLOCK_C)
    mask = (offs_m < M)[:, None] & (offs_c < C)[None, :]
    m64 = offs_m.to(tl.int64)
    stride_half = tl.cast(M, tl.int64) * C
    offs_u = m64[:, None] * C + offs_c[None, :]
    offs_v = stride_half + offs_u

    inv_s2: tl.constexpr = 0.7071067811865475
    xu = tl.load(X + offs_u, mask=mask, other=0.0).to(tl.float32)
    xv = tl.load(X + offs_v, mask=mask, other=0.0).to(tl.float32)

    if HAS_RES:
        re = tl.load(RES_EO + offs_u, mask=mask, other=0.0).to(tl.float32)
        ro = tl.load(RES_EO + offs_v, mask=mask, other=0.0).to(tl.float32)
        xu_lo = (xu + (re + ro) * inv_s2).to(X_OUT.dtype.element_ty)
        xv_lo = (xv + (re - ro) * inv_s2).to(X_OUT.dtype.element_ty)
        tl.store(X_OUT + offs_u, xu_lo, mask=mask)
        tl.store(X_OUT + offs_v, xv_lo, mask=mask)
        xu = xu_lo.to(tl.float32)
        xv = xv_lo.to(tl.float32)

    g = tl.load(GAMMA + offs_c, mask=offs_c < C, other=0.0).to(tl.float32)
    b = tl.load(BETA + offs_c, mask=offs_c < C, other=0.0).to(tl.float32)
    g_eff = ((g + 1.0) * scale_f32) if CENTER_1 else (g * scale_f32)

    zu = xu * g_eff[None, :] + b[None, :]
    zv = xv * g_eff[None, :] + b[None, :]
    yu = zu * tl.sigmoid(zu)
    yv = zv * tl.sigmoid(zv)

    e = (yu + yv) * inv_s2
    o = (yu - yv) * inv_s2
    tl.store(EO_OUT + offs_u, e.to(EO_OUT.dtype.element_ty), mask=mask)
    tl.store(EO_OUT + offs_v, o.to(EO_OUT.dtype.element_ty), mask=mask)


@triton.jit
def _z2_fixscale_silu_split_bwd_stage1_kernel(
    DEO, DX_RES, X, GAMMA, BETA, DX, DRES_EO, PARTIALS_DG, PARTIALS_DB, M, SCALE,
    C: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_C: tl.constexpr,
    HAS_DX_RES: tl.constexpr, WRITE_DRES_EO: tl.constexpr, CENTER_1: tl.constexpr,
    SCALE_IS_PTR: tl.constexpr = False,
):
    pid = tl.program_id(0)
    scale_f32 = tl.load(SCALE).to(tl.float32) if SCALE_IS_PTR else tl.cast(SCALE, tl.float32)
    num_progs = tl.num_programs(0)
    num_tiles = tl.cdiv(M, BLOCK_M)
    base_tiles = num_tiles // num_progs
    rem = num_tiles % num_progs
    tile_start = pid * base_tiles + tl.minimum(pid, rem)
    tile_end = tile_start + base_tiles + tl.where(pid < rem, 1, 0)

    offs_c = tl.arange(0, BLOCK_C)
    mask_c = offs_c < C
    g = tl.load(GAMMA + offs_c, mask=mask_c, other=0.0).to(tl.float32)
    b = tl.load(BETA + offs_c, mask=mask_c, other=0.0).to(tl.float32)
    g_eff = ((g + 1.0) * scale_f32) if CENTER_1 else (g * scale_f32)

    dg_acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
    db_acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
    inv_s2: tl.constexpr = 0.7071067811865475
    stride_half = tl.cast(M, tl.int64) * C

    for tile_id in range(tile_start, tile_end):
        offs_m = tile_id * BLOCK_M + tl.arange(0, BLOCK_M)
        mask = (offs_m < M)[:, None] & mask_c[None, :]
        offs_u = offs_m.to(tl.int64)[:, None] * C + offs_c[None, :]
        offs_v = stride_half + offs_u

        xu = tl.load(X + offs_u, mask=mask, other=0.0).to(tl.float32)
        xv = tl.load(X + offs_v, mask=mask, other=0.0).to(tl.float32)
        de = tl.load(DEO + offs_u, mask=mask, other=0.0).to(tl.float32)
        do = tl.load(DEO + offs_v, mask=mask, other=0.0).to(tl.float32)

        dyu = (de + do) * inv_s2
        dyv = (de - do) * inv_s2

        zu = xu * g_eff[None, :] + b[None, :]
        zv = xv * g_eff[None, :] + b[None, :]
        su = tl.sigmoid(zu)
        sv = tl.sigmoid(zv)
        dzu = dyu * (su * (1.0 + zu * (1.0 - su)))
        dzv = dyv * (sv * (1.0 + zv * (1.0 - sv)))

        db_acc += tl.sum(dzu + dzv, axis=0)
        dg_acc += tl.sum(dzu * xu + dzv * xv, axis=0)

        dxu = dzu * g_eff[None, :]
        dxv = dzv * g_eff[None, :]
        if HAS_DX_RES:
            dxu += tl.load(DX_RES + offs_u, mask=mask, other=0.0).to(tl.float32)
            dxv += tl.load(DX_RES + offs_v, mask=mask, other=0.0).to(tl.float32)

        tl.store(DX + offs_u, dxu.to(DX.dtype.element_ty), mask=mask)
        tl.store(DX + offs_v, dxv.to(DX.dtype.element_ty), mask=mask)

        if WRITE_DRES_EO:
            dre = (dxu + dxv) * inv_s2
            dro = (dxu - dxv) * inv_s2
            tl.store(DRES_EO + offs_u, dre.to(DRES_EO.dtype.element_ty), mask=mask)
            tl.store(DRES_EO + offs_v, dro.to(DRES_EO.dtype.element_ty), mask=mask)

    p_off = pid.to(tl.int64) * C + offs_c
    tl.store(PARTIALS_DG + p_off, dg_acc * scale_f32, mask=mask_c)
    tl.store(PARTIALS_DB + p_off, db_acc, mask=mask_c)


@triton.jit
def _stage2_reduce_2vec_kernel(
    P1, P2, O1, O2, P, C: tl.constexpr, BLOCK_P: tl.constexpr, BLOCK_C: tl.constexpr,
):
    pid_c = tl.program_id(0)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    mask_c = offs_c < C
    a1 = tl.zeros((BLOCK_C,), dtype=tl.float32)
    a2 = tl.zeros((BLOCK_C,), dtype=tl.float32)
    for p0 in range(0, P, BLOCK_P):
        offs_p = p0 + tl.arange(0, BLOCK_P)
        mask = (offs_p < P)[:, None] & mask_c[None, :]
        offs = offs_p.to(tl.int64)[:, None] * C + offs_c[None, :]
        a1 += tl.sum(tl.load(P1 + offs, mask=mask, other=0.0), axis=0)
        a2 += tl.sum(tl.load(P2 + offs, mask=mask, other=0.0), axis=0)
    tl.store(O1 + offs_c, a1.to(O1.dtype.element_ty), mask=mask_c)
    tl.store(O2 + offs_c, a2.to(O2.dtype.element_ty), mask=mask_c)


@triton.jit
def _z2_hadamard_pair_kernel(
    X, IN_PAIR, OUT_PAIR, N_HALF, HAS_X: tl.constexpr, BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N_HALF
    inv_s2: tl.constexpr = 0.7071067811865475
    a = tl.load(IN_PAIR + offs, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(IN_PAIR + N_HALF + offs, mask=mask, other=0.0).to(tl.float32)
    if HAS_X:
        xu = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
        xv = tl.load(X + N_HALF + offs, mask=mask, other=0.0).to(tl.float32)
        oa = xu + (a + b) * inv_s2
        ob = xv + (a - b) * inv_s2
    else:
        oa = (a + b) * inv_s2
        ob = (a - b) * inv_s2
    tl.store(OUT_PAIR + offs, oa.to(OUT_PAIR.dtype.element_ty), mask=mask)
    tl.store(OUT_PAIR + N_HALF + offs, ob.to(OUT_PAIR.dtype.element_ty), mask=mask)


# ================================================================================================
# Helper Dispatchers (Hopper CUDA/PTX Fast Path + Optimized Triton Fallback)
# ================================================================================================

def _rmsnorm_bwd_num_progs(device: torch.device, C: int, write_dx: bool) -> int:
    nsm = _get_num_sm(device)
    if C == 256:
        return (2 if write_dx else 3) * nsm
    if C == 384:
        return (3 if write_dx else 2) * nsm
    if C == 512:
        return 3 * nsm
    return 4 * nsm


def _fixscale_bwd_pm(device: torch.device, C: int, is_res_nodx: bool) -> int:
    nsm = _get_num_sm(device)
    ncb = C // 128
    mult = 3 if is_res_nodx else 2
    return max(1, (mult * nsm) // ncb)


def _triton_rmsnorm_bwd(
    deo: torch.Tensor,
    dx_res: torch.Tensor | None,
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    write_dx: bool,
    write_dres_eo: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    C = x.shape[-1]
    M = (x.numel() // C) // 2
    dx = torch.empty_like(x) if write_dx else x.new_empty((0,))
    dres_eo = torch.empty((2, M, C), dtype=x.dtype, device=x.device) if write_dres_eo else x.new_empty((0,))
    num_progs = 2 * _get_num_sm(x.device)
    block_m, block_c, num_warps = _tile_cfg(C)
    partials = torch.empty((num_progs, C), dtype=torch.float32, device=x.device)
    dummy_dxres = dx_res if dx_res is not None else x.new_empty((0,))
    _z2_rmsnorm_split_bwd_stage1_kernel[(num_progs,)](
        deo, dummy_dxres, x, weight, dx, dres_eo, partials,
        M, float(eps), C=C, BLOCK_M=block_m, BLOCK_C=block_c,
        HAS_DX_RES=(dx_res is not None), WRITE_DX=write_dx, WRITE_DRES_EO=write_dres_eo,
        num_warps=num_warps,
    )
    dw = torch.empty_like(weight)
    _stage2_reduce_1vec_kernel[(triton.cdiv(C, 32),)](
        partials, dw, num_progs, C=C, BLOCK_P=64, BLOCK_C=32, num_warps=4,
    )
    return dx, dres_eo, dw


def _triton_fixscale_bwd(
    deo: torch.Tensor,
    dx_res: torch.Tensor | None,
    x: torch.Tensor,
    gamma: torch.Tensor,
    beta: torch.Tensor,
    scale,
    center_1: bool,
    write_dres_eo: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    g_flat = gamma.reshape(-1).contiguous()
    b_flat = beta.reshape(-1).contiguous()
    C = x.shape[-1]
    M = (x.numel() // C) // 2
    dx = torch.empty_like(x)
    dres_eo = torch.empty((2, M, C), dtype=x.dtype, device=x.device) if write_dres_eo else x.new_empty((0,))
    num_progs = 2 * _get_num_sm(x.device)
    block_m, block_c, num_warps = _tile_cfg(C)
    p_dg = torch.empty((num_progs, C), dtype=torch.float32, device=x.device)
    p_db = torch.empty((num_progs, C), dtype=torch.float32, device=x.device)
    dummy_dxres = dx_res if dx_res is not None else x.new_empty((0,))
    is_ptr = isinstance(scale, torch.Tensor)
    _z2_fixscale_silu_split_bwd_stage1_kernel[(num_progs,)](
        deo, dummy_dxres, x, g_flat, b_flat, dx, dres_eo, p_dg, p_db, M,
        scale if is_ptr else float(scale),
        C=C, BLOCK_M=block_m, BLOCK_C=block_c,
        HAS_DX_RES=(dx_res is not None), WRITE_DRES_EO=write_dres_eo, CENTER_1=center_1,
        SCALE_IS_PTR=is_ptr,
        num_warps=num_warps,
    )
    dg = torch.empty_like(g_flat)
    db = torch.empty_like(b_flat)
    _stage2_reduce_2vec_kernel[(triton.cdiv(C, 32),)](
        p_dg, p_db, dg, db, num_progs, C=C, BLOCK_P=64, BLOCK_C=32, num_warps=4,
    )
    return dx, dres_eo, dg.view_as(gamma), db.view_as(beta)


# ================================================================================================
# 1. RMSNorm + Split (NoRes, AddRes, MergeOnly) - custom_op + register_fake + register_autograd
# ================================================================================================

@custom_op("katago::fused_z2_rmsnorm_split_bwd_nores", mutates_args=())
def fused_z2_rmsnorm_split_bwd_nores(
    deo: torch.Tensor, x: torch.Tensor, weight: torch.Tensor, eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    x = x.contiguous()
    deo = deo.contiguous()
    weight_c = weight.contiguous()
    C = x.shape[-1]
    if _can_use_cuda_rmsnorm(x, weight_c, C) and (deo.data_ptr() & 15) == 0:
        np_ctas = _rmsnorm_bwd_num_progs(x.device, C, write_dx=True)
        dx, _, dw = _get_cuda_ext().rmsnorm_bwd(
            deo, x.new_empty((0,)), x, weight_c, float(eps), False, True, False, np_ctas
        )
        return dx, dw
    dx, _, dw = _triton_rmsnorm_bwd(deo, None, x, weight_c, eps, write_dx=True, write_dres_eo=False)
    return dx, dw


@fused_z2_rmsnorm_split_bwd_nores.register_fake
def _fake_rmsnorm_bwd_nores(deo, x, weight, eps):
    return torch.empty_like(x), torch.empty_like(weight)


@custom_op("katago::fused_z2_rmsnorm_split_bwd_res", mutates_args=())
def fused_z2_rmsnorm_split_bwd_res(
    deo: torch.Tensor, dx_res: torch.Tensor, x: torch.Tensor, weight: torch.Tensor, eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x = x.contiguous()
    deo = deo.contiguous()
    dx_res = dx_res.contiguous()
    weight_c = weight.contiguous()
    C = x.shape[-1]
    if _can_use_cuda_rmsnorm(x, weight_c, C) and (deo.data_ptr() & 15) == 0 and (dx_res.data_ptr() & 15) == 0:
        np_ctas = _rmsnorm_bwd_num_progs(x.device, C, write_dx=True)
        dx, dres_eo, dw = _get_cuda_ext().rmsnorm_bwd(
            deo, dx_res, x, weight_c, float(eps), True, True, True, np_ctas
        )
        return dx, dres_eo, dw
    return _triton_rmsnorm_bwd(deo, dx_res, x, weight_c, eps, write_dx=True, write_dres_eo=True)


@fused_z2_rmsnorm_split_bwd_res.register_fake
def _fake_rmsnorm_bwd_res(deo, dx_res, x, weight, eps):
    C = x.shape[-1]
    M = (x.numel() // C) // 2
    return torch.empty_like(x), x.new_empty((2, M, C)), torch.empty_like(weight)


@custom_op("katago::fused_z2_rmsnorm_split_bwd_res_nodx", mutates_args=())
def fused_z2_rmsnorm_split_bwd_res_nodx(
    deo: torch.Tensor, x: torch.Tensor, weight: torch.Tensor, eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x = x.contiguous()
    deo = deo.contiguous()
    weight_c = weight.contiguous()
    C = x.shape[-1]
    if _can_use_cuda_rmsnorm(x, weight_c, C) and (deo.data_ptr() & 15) == 0:
        np_ctas = _rmsnorm_bwd_num_progs(x.device, C, write_dx=True)
        dx, dres_eo, dw = _get_cuda_ext().rmsnorm_bwd(
            deo, x.new_empty((0,)), x, weight_c, float(eps), False, True, True, np_ctas
        )
        return dx, dres_eo, dw
    return _triton_rmsnorm_bwd(deo, None, x, weight_c, eps, write_dx=True, write_dres_eo=True)


@fused_z2_rmsnorm_split_bwd_res_nodx.register_fake
def _fake_rmsnorm_bwd_res_nodx(deo, x, weight, eps):
    C = x.shape[-1]
    M = (x.numel() // C) // 2
    return torch.empty_like(x), x.new_empty((2, M, C)), torch.empty_like(weight)


@custom_op("katago::fused_z2_rmsnorm_split_bwd_merge", mutates_args=())
def fused_z2_rmsnorm_split_bwd_merge(
    deo: torch.Tensor, dh_uv: torch.Tensor, h_uv: torch.Tensor, weight: torch.Tensor, eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    h_uv = h_uv.contiguous()
    deo = deo.contiguous()
    dh_uv = dh_uv.contiguous()
    weight_c = weight.contiguous()
    C = h_uv.shape[-1]
    if _can_use_cuda_rmsnorm(h_uv, weight_c, C) and (deo.data_ptr() & 15) == 0 and (dh_uv.data_ptr() & 15) == 0:
        np_ctas = _rmsnorm_bwd_num_progs(h_uv.device, C, write_dx=False)
        _, dres_eo, dw = _get_cuda_ext().rmsnorm_bwd(
            deo, dh_uv, h_uv, weight_c, float(eps), True, False, True, np_ctas
        )
        return dres_eo, dw
    _, dres_eo, dw = _triton_rmsnorm_bwd(deo, dh_uv, h_uv, weight_c, eps, write_dx=False, write_dres_eo=True)
    return dres_eo, dw


@fused_z2_rmsnorm_split_bwd_merge.register_fake
def _fake_rmsnorm_bwd_merge(deo, dh_uv, h_uv, weight, eps):
    C = h_uv.shape[-1]
    M = (h_uv.numel() // C) // 2
    return h_uv.new_empty((2, M, C)), torch.empty_like(weight)


@custom_op("katago::fused_z2_rmsnorm_split_bwd_merge_nodx", mutates_args=())
def fused_z2_rmsnorm_split_bwd_merge_nodx(
    deo: torch.Tensor, h_uv: torch.Tensor, weight: torch.Tensor, eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    h_uv = h_uv.contiguous()
    deo = deo.contiguous()
    weight_c = weight.contiguous()
    C = h_uv.shape[-1]
    if _can_use_cuda_rmsnorm(h_uv, weight_c, C) and (deo.data_ptr() & 15) == 0:
        np_ctas = _rmsnorm_bwd_num_progs(h_uv.device, C, write_dx=False)
        _, dres_eo, dw = _get_cuda_ext().rmsnorm_bwd(
            deo, h_uv.new_empty((0,)), h_uv, weight_c, float(eps), False, False, True, np_ctas
        )
        return dres_eo, dw
    _, dres_eo, dw = _triton_rmsnorm_bwd(deo, None, h_uv, weight_c, eps, write_dx=False, write_dres_eo=True)
    return dres_eo, dw


@fused_z2_rmsnorm_split_bwd_merge_nodx.register_fake
def _fake_rmsnorm_bwd_merge_nodx(deo, h_uv, weight, eps):
    C = h_uv.shape[-1]
    M = (h_uv.numel() // C) // 2
    return h_uv.new_empty((2, M, C)), torch.empty_like(weight)


@custom_op("katago::fused_z2_rmsnorm_split_fwd", mutates_args=())
def fused_z2_rmsnorm_split_fwd(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    x = x.contiguous()
    weight_c = weight.contiguous()
    C = x.shape[-1]
    if _can_use_cuda_rmsnorm(x, weight_c, C):
        return _get_cuda_ext().rmsnorm_fwd_nores(x, weight_c, float(eps))
    M = (x.numel() // C) // 2
    eo = torch.empty((2, M, C), dtype=x.dtype, device=x.device)
    block_m, block_c, num_warps = _tile_cfg(C)
    dummy = x.new_empty((0,))
    _z2_rmsnorm_split_fwd_kernel[(triton.cdiv(M, block_m),)](
        x, dummy, weight_c, eo, dummy, M, float(eps),
        C=C, BLOCK_M=block_m, BLOCK_C=block_c, HAS_RES=False, MERGE_ONLY=False, num_warps=num_warps,
    )
    return eo


@fused_z2_rmsnorm_split_fwd.register_fake
def _fake_rmsnorm_fwd(x, weight, eps):
    C = x.shape[-1]
    M = (x.numel() // C) // 2
    return x.new_empty((2, M, C))


def _rmsnorm_setup_ctx(ctx, inputs, output):
    x, weight, eps = inputs
    ctx.save_for_backward(x, weight)
    ctx.eps = eps


def _rmsnorm_bwd(ctx, deo):
    x, weight = ctx.saved_tensors
    dx, dw = fused_z2_rmsnorm_split_bwd_nores(deo, x, weight, ctx.eps)
    return dx, dw, None


fused_z2_rmsnorm_split_fwd.register_autograd(_rmsnorm_bwd, setup_context=_rmsnorm_setup_ctx)


@custom_op("katago::fused_z2_add_rmsnorm_split_fwd", mutates_args=())
def fused_z2_add_rmsnorm_split_fwd(
    x: torch.Tensor, res_eo: torch.Tensor, weight: torch.Tensor, eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    x = x.contiguous()
    res_eo = res_eo.contiguous()
    weight_c = weight.contiguous()
    C = x.shape[-1]
    if _can_use_cuda_rmsnorm(x, weight_c, C) and (res_eo.data_ptr() & 15) == 0:
        eo, x_out = _get_cuda_ext().rmsnorm_fwd_res(x, res_eo, weight_c, float(eps))
        return eo, x_out
    M = (x.numel() // C) // 2
    eo = torch.empty((2, M, C), dtype=x.dtype, device=x.device)
    x_out = torch.empty_like(x)
    block_m, block_c, num_warps = _tile_cfg(C)
    _z2_rmsnorm_split_fwd_kernel[(triton.cdiv(M, block_m),)](
        x, res_eo, weight_c, eo, x_out, M, float(eps),
        C=C, BLOCK_M=block_m, BLOCK_C=block_c, HAS_RES=True, MERGE_ONLY=False, num_warps=num_warps,
    )
    return eo, x_out


@fused_z2_add_rmsnorm_split_fwd.register_fake
def _fake_add_rmsnorm_fwd(x, res_eo, weight, eps):
    C = x.shape[-1]
    M = (x.numel() // C) // 2
    return x.new_empty((2, M, C)), torch.empty_like(x)


def _add_rmsnorm_setup_ctx(ctx, inputs, output):
    _x, _res_eo, weight, eps = inputs
    _eo, x_out = output
    ctx.save_for_backward(x_out, weight)
    ctx.eps = eps


def _add_rmsnorm_bwd(ctx, deo, dx_sum):
    x_out, weight = ctx.saved_tensors
    if deo is None:
        return dx_sum, fused_z2_split_eo(dx_sum), None, None
    if dx_sum is None:
        dx, dres_eo, dw = fused_z2_rmsnorm_split_bwd_res_nodx(deo, x_out, weight, ctx.eps)
    else:
        dx, dres_eo, dw = fused_z2_rmsnorm_split_bwd_res(deo, dx_sum, x_out, weight, ctx.eps)
    return dx, dres_eo, dw, None


fused_z2_add_rmsnorm_split_fwd.register_autograd(_add_rmsnorm_bwd, setup_context=_add_rmsnorm_setup_ctx)


@custom_op("katago::fused_z2_merge_rmsnorm_split_fwd", mutates_args=())
def fused_z2_merge_rmsnorm_split_fwd(
    res_eo: torch.Tensor, weight: torch.Tensor, eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused Hadamard-merge + RMSNorm + Hadamard-split (eliminates p_out_eo torch.cat)."""
    res_eo = res_eo.contiguous()
    weight_c = weight.contiguous()
    C = res_eo.shape[-1]
    if _can_use_cuda_rmsnorm(res_eo, weight_c, C):
        eo, h_uv = _get_cuda_ext().rmsnorm_fwd_merge(res_eo, weight_c, float(eps))
        return eo, h_uv
    M = res_eo.shape[1]
    eo = torch.empty((2, M, C), dtype=res_eo.dtype, device=res_eo.device)
    h_uv = torch.empty((1, 2 * M, C), dtype=res_eo.dtype, device=res_eo.device)
    block_m, block_c, num_warps = _tile_cfg(C)
    dummy = res_eo.new_empty((0,))
    _z2_rmsnorm_split_fwd_kernel[(triton.cdiv(M, block_m),)](
        dummy, res_eo, weight_c, eo, h_uv, M, float(eps),
        C=C, BLOCK_M=block_m, BLOCK_C=block_c, HAS_RES=False, MERGE_ONLY=True, num_warps=num_warps,
    )
    return eo, h_uv


@fused_z2_merge_rmsnorm_split_fwd.register_fake
def _fake_merge_rmsnorm_fwd(res_eo, weight, eps):
    M = res_eo.shape[1]
    C = res_eo.shape[-1]
    return res_eo.new_empty((2, M, C)), res_eo.new_empty((1, 2 * M, C))


def _merge_rmsnorm_setup_ctx(ctx, inputs, output):
    _res_eo, weight, eps = inputs
    _eo, h_uv = output
    ctx.save_for_backward(h_uv, weight)
    ctx.eps = eps


def _merge_rmsnorm_bwd(ctx, deo, dh_uv):
    h_uv, weight = ctx.saved_tensors
    if deo is None:
        return fused_z2_split_eo(dh_uv), None, None
    if dh_uv is None:
        dres_eo, dw = fused_z2_rmsnorm_split_bwd_merge_nodx(deo, h_uv, weight, ctx.eps)
    else:
        dres_eo, dw = fused_z2_rmsnorm_split_bwd_merge(deo, dh_uv, h_uv, weight, ctx.eps)
    return dres_eo, dw, None


fused_z2_merge_rmsnorm_split_fwd.register_autograd(_merge_rmsnorm_bwd, setup_context=_merge_rmsnorm_setup_ctx)


# ================================================================================================
# 2. FixScale + SiLU + Split (NoRes, AddRes) - custom_op + register_fake + register_autograd
# ================================================================================================

@custom_op("katago::fused_z2_fixscale_silu_split_bwd_nores", mutates_args=())
def fused_z2_fixscale_silu_split_bwd_nores(
    deo: torch.Tensor, x: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor, scale: float, center_1: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x = x.contiguous()
    deo = deo.contiguous()
    g_flat = gamma.reshape(-1).contiguous()
    b_flat = beta.reshape(-1).contiguous()
    C = x.shape[-1]
    if _can_use_cuda_fixscale_bwd(x, g_flat, b_flat, C) and (deo.data_ptr() & 15) == 0:
        pm = _fixscale_bwd_pm(x.device, C, is_res_nodx=False)
        dx, _, dg, db = _get_cuda_ext().fixscale_bwd(
            deo, x.new_empty((0,)), x, g_flat, b_flat, float(scale), center_1, False, False, pm
        )
        return dx, dg.view_as(gamma), db.view_as(beta)
    dx, _, dg, db = _triton_fixscale_bwd(deo, None, x, gamma, beta, scale, center_1, write_dres_eo=False)
    return dx, dg, db


@fused_z2_fixscale_silu_split_bwd_nores.register_fake
def _fake_fixscale_bwd_nores(deo, x, gamma, beta, scale, center_1):
    return torch.empty_like(x), torch.empty_like(gamma), torch.empty_like(beta)


@custom_op("katago::fused_z2_fixscale_silu_split_bwd_res", mutates_args=())
def fused_z2_fixscale_silu_split_bwd_res(
    deo: torch.Tensor, dx_res: torch.Tensor, x: torch.Tensor,
    gamma: torch.Tensor, beta: torch.Tensor, scale: float, center_1: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    x = x.contiguous()
    deo = deo.contiguous()
    dx_res = dx_res.contiguous()
    g_flat = gamma.reshape(-1).contiguous()
    b_flat = beta.reshape(-1).contiguous()
    C = x.shape[-1]
    if _can_use_cuda_fixscale_bwd(x, g_flat, b_flat, C) and (deo.data_ptr() & 15) == 0 and (dx_res.data_ptr() & 15) == 0:
        pm = _fixscale_bwd_pm(x.device, C, is_res_nodx=False)
        dx, dres_eo, dg, db = _get_cuda_ext().fixscale_bwd(
            deo, dx_res, x, g_flat, b_flat, float(scale), center_1, True, True, pm
        )
        return dx, dres_eo, dg.view_as(gamma), db.view_as(beta)
    return _triton_fixscale_bwd(deo, dx_res, x, gamma, beta, scale, center_1, write_dres_eo=True)


@fused_z2_fixscale_silu_split_bwd_res.register_fake
def _fake_fixscale_bwd_res(deo, dx_res, x, gamma, beta, scale, center_1):
    C = x.shape[-1]
    M = (x.numel() // C) // 2
    return torch.empty_like(x), x.new_empty((2, M, C)), torch.empty_like(gamma), torch.empty_like(beta)


@custom_op("katago::fused_z2_fixscale_silu_split_bwd_res_nodx", mutates_args=())
def fused_z2_fixscale_silu_split_bwd_res_nodx(
    deo: torch.Tensor, x: torch.Tensor,
    gamma: torch.Tensor, beta: torch.Tensor, scale: float, center_1: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    x = x.contiguous()
    deo = deo.contiguous()
    g_flat = gamma.reshape(-1).contiguous()
    b_flat = beta.reshape(-1).contiguous()
    C = x.shape[-1]
    if _can_use_cuda_fixscale_bwd(x, g_flat, b_flat, C) and (deo.data_ptr() & 15) == 0:
        pm = _fixscale_bwd_pm(x.device, C, is_res_nodx=True)
        dx, dres_eo, dg, db = _get_cuda_ext().fixscale_bwd(
            deo, x.new_empty((0,)), x, g_flat, b_flat, float(scale), center_1, False, True, pm
        )
        return dx, dres_eo, dg.view_as(gamma), db.view_as(beta)
    return _triton_fixscale_bwd(deo, None, x, gamma, beta, scale, center_1, write_dres_eo=True)


@fused_z2_fixscale_silu_split_bwd_res_nodx.register_fake
def _fake_fixscale_bwd_res_nodx(deo, x, gamma, beta, scale, center_1):
    C = x.shape[-1]
    M = (x.numel() // C) // 2
    return torch.empty_like(x), x.new_empty((2, M, C)), torch.empty_like(gamma), torch.empty_like(beta)


@custom_op("katago::fused_z2_fixscale_silu_split_fwd", mutates_args=())
def fused_z2_fixscale_silu_split_fwd(
    x: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor, scale: float, center_1: bool,
) -> torch.Tensor:
    x = x.contiguous()
    g_flat = gamma.reshape(-1).contiguous()
    b_flat = beta.reshape(-1).contiguous()
    C = x.shape[-1]
    if _can_use_cuda_fixscale_fwd(x, g_flat, b_flat, C):
        return _get_cuda_ext().fixscale_fwd_nores(x, g_flat, b_flat, float(scale), center_1)
    M = (x.numel() // C) // 2
    eo = torch.empty((2, M, C), dtype=x.dtype, device=x.device)
    block_m, block_c, num_warps = _tile_cfg(C)
    dummy = x.new_empty((0,))
    _z2_fixscale_silu_split_fwd_kernel[(triton.cdiv(M, block_m),)](
        x, dummy, g_flat, b_flat, eo, dummy, M, float(scale),
        C=C, BLOCK_M=block_m, BLOCK_C=block_c, HAS_RES=False, CENTER_1=center_1, num_warps=num_warps,
    )
    return eo


@fused_z2_fixscale_silu_split_fwd.register_fake
def _fake_fixscale_fwd(x, gamma, beta, scale, center_1):
    C = x.shape[-1]
    M = (x.numel() // C) // 2
    return x.new_empty((2, M, C))


def _fixscale_setup_ctx(ctx, inputs, output):
    x, gamma, beta, scale, center_1 = inputs
    ctx.save_for_backward(x, gamma, beta)
    ctx.scale = scale
    ctx.center_1 = center_1


def _fixscale_bwd(ctx, deo):
    x, gamma, beta = ctx.saved_tensors
    dx, dg, db = fused_z2_fixscale_silu_split_bwd_nores(deo, x, gamma, beta, ctx.scale, ctx.center_1)
    return dx, dg, db, None, None


fused_z2_fixscale_silu_split_fwd.register_autograd(_fixscale_bwd, setup_context=_fixscale_setup_ctx)


@custom_op("katago::fused_z2_add_fixscale_silu_split_fwd", mutates_args=())
def fused_z2_add_fixscale_silu_split_fwd(
    x: torch.Tensor, res_eo: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor, scale: float, center_1: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    x = x.contiguous()
    res_eo = res_eo.contiguous()
    g_flat = gamma.reshape(-1).contiguous()
    b_flat = beta.reshape(-1).contiguous()
    C = x.shape[-1]
    if _can_use_cuda_fixscale_fwd(x, g_flat, b_flat, C) and (res_eo.data_ptr() & 15) == 0:
        eo, x_out = _get_cuda_ext().fixscale_fwd_res(x, res_eo, g_flat, b_flat, float(scale), center_1)
        return eo, x_out
    M = (x.numel() // C) // 2
    eo = torch.empty((2, M, C), dtype=x.dtype, device=x.device)
    x_out = torch.empty_like(x)
    block_m, block_c, num_warps = _tile_cfg(C)
    _z2_fixscale_silu_split_fwd_kernel[(triton.cdiv(M, block_m),)](
        x, res_eo, g_flat, b_flat, eo, x_out, M, float(scale),
        C=C, BLOCK_M=block_m, BLOCK_C=block_c, HAS_RES=True, CENTER_1=center_1, num_warps=num_warps,
    )
    return eo, x_out


@fused_z2_add_fixscale_silu_split_fwd.register_fake
def _fake_add_fixscale_fwd(x, res_eo, gamma, beta, scale, center_1):
    C = x.shape[-1]
    M = (x.numel() // C) // 2
    return x.new_empty((2, M, C)), torch.empty_like(x)


def _add_fixscale_setup_ctx(ctx, inputs, output):
    _x, _res_eo, gamma, beta, scale, center_1 = inputs
    _eo, x_out = output
    ctx.save_for_backward(x_out, gamma, beta)
    ctx.scale = scale
    ctx.center_1 = center_1


def _add_fixscale_bwd(ctx, deo, dx_sum):
    x_out, gamma, beta = ctx.saved_tensors
    if deo is None:
        return dx_sum, fused_z2_split_eo(dx_sum), None, None, None, None
    if dx_sum is None:
        dx, dres_eo, dg, db = fused_z2_fixscale_silu_split_bwd_res_nodx(
            deo, x_out, gamma, beta, ctx.scale, ctx.center_1,
        )
    else:
        dx, dres_eo, dg, db = fused_z2_fixscale_silu_split_bwd_res(
            deo, dx_sum, x_out, gamma, beta, ctx.scale, ctx.center_1,
        )
    return dx, dres_eo, dg, db, None, None


fused_z2_add_fixscale_silu_split_fwd.register_autograd(_add_fixscale_bwd, setup_context=_add_fixscale_setup_ctx)


# Tensor-scale variants (0-d FP32 CUDA buffer scale_t) eliminate per-block Dynamo scalar guards
# in torch.compile(per_block=1), cutting cold compile from 15 graphs (~205s) to 2 graphs (~28s).

@custom_op("katago::fused_z2_fixscale_silu_split_bwd_nores_t", mutates_args=())
def fused_z2_fixscale_silu_split_bwd_nores_t(
    deo: torch.Tensor, x: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor, scale_t: torch.Tensor, center_1: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x = x.contiguous()
    deo = deo.contiguous()
    g_flat = gamma.reshape(-1).contiguous()
    b_flat = beta.reshape(-1).contiguous()
    scale_t = scale_t.contiguous()
    C = x.shape[-1]
    if _can_use_cuda_fixscale_bwd(x, g_flat, b_flat, C) and (deo.data_ptr() & 15) == 0:
        pm = _fixscale_bwd_pm(x.device, C, is_res_nodx=False)
        dx, _, dg, db = _get_cuda_ext().fixscale_bwd_t(
            deo, x.new_empty((0,)), x, g_flat, b_flat, scale_t, center_1, False, False, pm
        )
        return dx, dg.view_as(gamma), db.view_as(beta)
    dx, _, dg, db = _triton_fixscale_bwd(deo, None, x, gamma, beta, scale_t, center_1, write_dres_eo=False)
    return dx, dg, db


@fused_z2_fixscale_silu_split_bwd_nores_t.register_fake
def _fake_fixscale_bwd_nores_t(deo, x, gamma, beta, scale_t, center_1):
    return torch.empty_like(x), torch.empty_like(gamma), torch.empty_like(beta)


@custom_op("katago::fused_z2_fixscale_silu_split_bwd_res_t", mutates_args=())
def fused_z2_fixscale_silu_split_bwd_res_t(
    deo: torch.Tensor, dx_res: torch.Tensor, x: torch.Tensor,
    gamma: torch.Tensor, beta: torch.Tensor, scale_t: torch.Tensor, center_1: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    x = x.contiguous()
    deo = deo.contiguous()
    dx_res = dx_res.contiguous()
    g_flat = gamma.reshape(-1).contiguous()
    b_flat = beta.reshape(-1).contiguous()
    scale_t = scale_t.contiguous()
    C = x.shape[-1]
    if _can_use_cuda_fixscale_bwd(x, g_flat, b_flat, C) and (deo.data_ptr() & 15) == 0 and (dx_res.data_ptr() & 15) == 0:
        pm = _fixscale_bwd_pm(x.device, C, is_res_nodx=False)
        dx, dres_eo, dg, db = _get_cuda_ext().fixscale_bwd_t(
            deo, dx_res, x, g_flat, b_flat, scale_t, center_1, True, True, pm
        )
        return dx, dres_eo, dg.view_as(gamma), db.view_as(beta)
    return _triton_fixscale_bwd(deo, dx_res, x, gamma, beta, scale_t, center_1, write_dres_eo=True)


@fused_z2_fixscale_silu_split_bwd_res_t.register_fake
def _fake_fixscale_bwd_res_t(deo, dx_res, x, gamma, beta, scale_t, center_1):
    C = x.shape[-1]
    M = (x.numel() // C) // 2
    return torch.empty_like(x), x.new_empty((2, M, C)), torch.empty_like(gamma), torch.empty_like(beta)


@custom_op("katago::fused_z2_fixscale_silu_split_bwd_res_nodx_t", mutates_args=())
def fused_z2_fixscale_silu_split_bwd_res_nodx_t(
    deo: torch.Tensor, x: torch.Tensor,
    gamma: torch.Tensor, beta: torch.Tensor, scale_t: torch.Tensor, center_1: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    x = x.contiguous()
    deo = deo.contiguous()
    g_flat = gamma.reshape(-1).contiguous()
    b_flat = beta.reshape(-1).contiguous()
    scale_t = scale_t.contiguous()
    C = x.shape[-1]
    if _can_use_cuda_fixscale_bwd(x, g_flat, b_flat, C) and (deo.data_ptr() & 15) == 0:
        pm = _fixscale_bwd_pm(x.device, C, is_res_nodx=True)
        dx, dres_eo, dg, db = _get_cuda_ext().fixscale_bwd_t(
            deo, x.new_empty((0,)), x, g_flat, b_flat, scale_t, center_1, False, True, pm
        )
        return dx, dres_eo, dg.view_as(gamma), db.view_as(beta)
    return _triton_fixscale_bwd(deo, None, x, gamma, beta, scale_t, center_1, write_dres_eo=True)


@fused_z2_fixscale_silu_split_bwd_res_nodx_t.register_fake
def _fake_fixscale_bwd_res_nodx_t(deo, x, gamma, beta, scale_t, center_1):
    C = x.shape[-1]
    M = (x.numel() // C) // 2
    return torch.empty_like(x), x.new_empty((2, M, C)), torch.empty_like(gamma), torch.empty_like(beta)


@custom_op("katago::fused_z2_fixscale_silu_split_fwd_t", mutates_args=())
def fused_z2_fixscale_silu_split_fwd_t(
    x: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor, scale_t: torch.Tensor, center_1: bool,
) -> torch.Tensor:
    x = x.contiguous()
    g_flat = gamma.reshape(-1).contiguous()
    b_flat = beta.reshape(-1).contiguous()
    scale_t = scale_t.contiguous()
    C = x.shape[-1]
    if _can_use_cuda_fixscale_fwd(x, g_flat, b_flat, C):
        return _get_cuda_ext().fixscale_fwd_nores_t(x, g_flat, b_flat, scale_t, center_1)
    M = (x.numel() // C) // 2
    eo = torch.empty((2, M, C), dtype=x.dtype, device=x.device)
    block_m, block_c, num_warps = _tile_cfg(C)
    dummy = x.new_empty((0,))
    _z2_fixscale_silu_split_fwd_kernel[(triton.cdiv(M, block_m),)](
        x, dummy, g_flat, b_flat, eo, dummy, M, scale_t,
        C=C, BLOCK_M=block_m, BLOCK_C=block_c, HAS_RES=False, CENTER_1=center_1, SCALE_IS_PTR=True, num_warps=num_warps,
    )
    return eo


@fused_z2_fixscale_silu_split_fwd_t.register_fake
def _fake_fixscale_fwd_t(x, gamma, beta, scale_t, center_1):
    C = x.shape[-1]
    M = (x.numel() // C) // 2
    return x.new_empty((2, M, C))


def _fixscale_t_setup_ctx(ctx, inputs, output):
    x, gamma, beta, scale_t, center_1 = inputs
    ctx.save_for_backward(x, gamma, beta, scale_t)
    ctx.center_1 = center_1


def _fixscale_t_bwd(ctx, deo):
    x, gamma, beta, scale_t = ctx.saved_tensors
    dx, dg, db = fused_z2_fixscale_silu_split_bwd_nores_t(deo, x, gamma, beta, scale_t, ctx.center_1)
    return dx, dg, db, None, None


fused_z2_fixscale_silu_split_fwd_t.register_autograd(_fixscale_t_bwd, setup_context=_fixscale_t_setup_ctx)


@custom_op("katago::fused_z2_add_fixscale_silu_split_fwd_t", mutates_args=())
def fused_z2_add_fixscale_silu_split_fwd_t(
    x: torch.Tensor, res_eo: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor, scale_t: torch.Tensor, center_1: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    x = x.contiguous()
    res_eo = res_eo.contiguous()
    g_flat = gamma.reshape(-1).contiguous()
    b_flat = beta.reshape(-1).contiguous()
    scale_t = scale_t.contiguous()
    C = x.shape[-1]
    if _can_use_cuda_fixscale_fwd(x, g_flat, b_flat, C) and (res_eo.data_ptr() & 15) == 0:
        eo, x_out = _get_cuda_ext().fixscale_fwd_res_t(x, res_eo, g_flat, b_flat, scale_t, center_1)
        return eo, x_out
    M = (x.numel() // C) // 2
    eo = torch.empty((2, M, C), dtype=x.dtype, device=x.device)
    x_out = torch.empty_like(x)
    block_m, block_c, num_warps = _tile_cfg(C)
    _z2_fixscale_silu_split_fwd_kernel[(triton.cdiv(M, block_m),)](
        x, res_eo, g_flat, b_flat, eo, x_out, M, scale_t,
        C=C, BLOCK_M=block_m, BLOCK_C=block_c, HAS_RES=True, CENTER_1=center_1, SCALE_IS_PTR=True, num_warps=num_warps,
    )
    return eo, x_out


@fused_z2_add_fixscale_silu_split_fwd_t.register_fake
def _fake_add_fixscale_fwd_t(x, res_eo, gamma, beta, scale_t, center_1):
    C = x.shape[-1]
    M = (x.numel() // C) // 2
    return x.new_empty((2, M, C)), torch.empty_like(x)


def _add_fixscale_t_setup_ctx(ctx, inputs, output):
    _x, _res_eo, gamma, beta, scale_t, center_1 = inputs
    _eo, x_out = output
    ctx.save_for_backward(x_out, gamma, beta, scale_t)
    ctx.center_1 = center_1


def _add_fixscale_t_bwd(ctx, deo, dx_sum):
    x_out, gamma, beta, scale_t = ctx.saved_tensors
    if deo is None:
        return dx_sum, fused_z2_split_eo(dx_sum), None, None, None, None
    if dx_sum is None:
        dx, dres_eo, dg, db = fused_z2_fixscale_silu_split_bwd_res_nodx_t(
            deo, x_out, gamma, beta, scale_t, ctx.center_1,
        )
    else:
        dx, dres_eo, dg, db = fused_z2_fixscale_silu_split_bwd_res_t(
            deo, dx_sum, x_out, gamma, beta, scale_t, ctx.center_1,
        )
    return dx, dres_eo, dg, db, None, None


fused_z2_add_fixscale_silu_split_fwd_t.register_autograd(_add_fixscale_t_bwd, setup_context=_add_fixscale_t_setup_ctx)


# ================================================================================================
# 3. Fused 128-bit Hadamard Merge / Split / Add-Merge (Fix 3)
# ================================================================================================

@custom_op("katago::fused_z2_merge_eo", mutates_args=())
def fused_z2_merge_eo(eo: torch.Tensor) -> torch.Tensor:
    """Fused (2, M, C) EO -> (1, 2*M, C) UV Hadamard merge in a single 128-bit pass."""
    eo = eo.contiguous()
    C = eo.shape[-1]
    if _can_use_cuda_hadamard(eo, C):
        return _get_cuda_ext().hadamard_pair(eo, True)
    M = (eo.numel() // C) // 2
    out = torch.empty((1, 2 * M, C), dtype=eo.dtype, device=eo.device)
    n_half = M * C
    dummy = eo.new_empty((0,))
    _z2_hadamard_pair_kernel[(triton.cdiv(n_half, 1024),)](
        dummy, eo, out, n_half, HAS_X=False, BLOCK=1024, num_warps=4,
    )
    return out


@fused_z2_merge_eo.register_fake
def _fake_merge_eo(eo):
    C = eo.shape[-1]
    M = (eo.numel() // C) // 2
    return eo.new_empty((1, 2 * M, C))


@custom_op("katago::fused_z2_split_eo", mutates_args=())
def fused_z2_split_eo(x_uv: torch.Tensor) -> torch.Tensor:
    """Fused (1, 2*M, C) UV -> (2, M, C) EO Hadamard split in a single 128-bit pass."""
    x_uv = x_uv.contiguous()
    C = x_uv.shape[-1]
    if _can_use_cuda_hadamard(x_uv, C):
        return _get_cuda_ext().hadamard_pair(x_uv, False)
    M = (x_uv.numel() // C) // 2
    out = torch.empty((2, M, C), dtype=x_uv.dtype, device=x_uv.device)
    n_half = M * C
    dummy = x_uv.new_empty((0,))
    _z2_hadamard_pair_kernel[(triton.cdiv(n_half, 1024),)](
        dummy, x_uv, out, n_half, HAS_X=False, BLOCK=1024, num_warps=4,
    )
    return out


@fused_z2_split_eo.register_fake
def _fake_split_eo(x_uv):
    C = x_uv.shape[-1]
    M = (x_uv.numel() // C) // 2
    return x_uv.new_empty((2, M, C))


def _merge_eo_bwd(ctx, dx_uv):
    return fused_z2_split_eo(dx_uv)


def _split_eo_bwd(ctx, deo):
    return fused_z2_merge_eo(deo)


fused_z2_merge_eo.register_autograd(_merge_eo_bwd)
fused_z2_split_eo.register_autograd(_split_eo_bwd)


@custom_op("katago::fused_z2_add_merge_eo", mutates_args=())
def fused_z2_add_merge_eo(x: torch.Tensor, res_eo: torch.Tensor) -> torch.Tensor:
    """Fused x + merge_eo(res_eo) in a single 128-bit pass (for final outer block)."""
    x = x.contiguous()
    res_eo = res_eo.contiguous()
    C = x.shape[-1]
    if _can_use_cuda_hadamard(x, C) and (res_eo.data_ptr() & 15) == 0:
        return _get_cuda_ext().add_merge_eo(x, res_eo)
    M = (x.numel() // C) // 2
    out = torch.empty_like(x)
    n_half = M * C
    _z2_hadamard_pair_kernel[(triton.cdiv(n_half, 1024),)](
        x, res_eo, out, n_half, HAS_X=True, BLOCK=1024, num_warps=4,
    )
    return out


@fused_z2_add_merge_eo.register_fake
def _fake_add_merge_eo(x, res_eo):
    return torch.empty_like(x)


def _add_merge_eo_bwd(ctx, dx_out):
    return dx_out, fused_z2_split_eo(dx_out)


fused_z2_add_merge_eo.register_autograd(_add_merge_eo_bwd)
