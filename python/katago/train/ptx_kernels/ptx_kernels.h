#pragma once

#include <cuda_runtime.h>
#include <torch/extension.h>

namespace katago_ptx {

// --- RMSNorm / Fused Add+RMSNorm (BF16 activations, FP32 weights, C=192 specialized + generic) ---
void launch_rmsnorm_fwd_bf16(
    const at::Tensor& x,
    const c10::optional<at::Tensor>& residual,
    const at::Tensor& weight,
    double eps,
    at::Tensor& y,
    c10::optional<at::Tensor>& x_out,
    cudaStream_t stream);

void launch_rmsnorm_bwd_bf16(
    const at::Tensor& dy,
    const c10::optional<at::Tensor>& dx_res,
    const at::Tensor& x,
    const at::Tensor& weight,
    double eps,
    at::Tensor& dx,
    at::Tensor& dw,
    cudaStream_t stream);

// --- Varlen Board Attention (BF16 Q/K/V/O/dO/dQ/dK/dV, FP32 LSE, INT32 cu_seqlens, D=32) ---
void launch_board_attn_varlen_fwd_bf16(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& cu_seqlens,
    int max_seqlen,
    float scale,
    at::Tensor& o,
    at::Tensor& lse,
    cudaStream_t stream);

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
    cudaStream_t stream);

// --- Fused Packed RoPE + QK-Norm (B=1, T tokens, H heads, D=32, DV=32, BF16 QKV, FP32 freqs/qw/kw) ---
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
    cudaStream_t stream);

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
    cudaStream_t stream);

// --- Fused Single-Launch Muon Floored-WD + Scale Apply (FP32 params, BF16 updates, FP32 floors) ---
void launch_muon_apply_floored_wd(
    const std::vector<at::Tensor>& params,
    const std::vector<at::Tensor>& updates,
    const std::vector<double>& scales,
    const std::vector<c10::optional<at::Tensor>>& floors,
    double lr,
    double weight_decay,
    cudaStream_t stream);

// --- Fused Blackwell PTX SwiGLU (BF16 x: (M, K), w13: (2N, K), h/dh: (M, N), d13: (M, 2N)) ---
void launch_swiglu_fwd_bf16(
    const at::Tensor& x,
    const at::Tensor& w13,
    at::Tensor& h,
    cudaStream_t stream);

void launch_swiglu_bwd_intermediates_bf16(
    const at::Tensor& x,
    const at::Tensor& w13,
    const at::Tensor& dh,
    at::Tensor& d13,
    cudaStream_t stream);

// --- Fused Packed 2D RoPE + optional QK-Norm + Varlen Board Attention (D=32, BF16) ---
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
    cudaStream_t stream);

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
    cudaStream_t stream);

}  // namespace katago_ptx
