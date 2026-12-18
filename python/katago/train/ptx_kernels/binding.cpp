// PyTorch TORCH_LIBRARY / TORCH_LIBRARY_IMPL bindings for KataGo Blackwell PTX kernels.
// All ops register under namespace `katago_ptx` for full PyTorch 2.9 torch.compile compatibility.

#include "ptx_kernels.h"

#include <ATen/core/List.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>
#include <torch/library.h>

#include <cstdint>
#include <tuple>
#include <vector>

namespace katago_ptx {
namespace {

at::Tensor to_contig_f32(const at::Tensor& t) {
    if (t.scalar_type() == at::kFloat && t.is_contiguous()) {
        return t;
    }
    return t.to(at::kFloat).contiguous();
}

at::Tensor unit_last_stride(const at::Tensor& t) {
    return (t.dim() > 0 && t.stride(-1) == 1) ? t : t.contiguous();
}

at::Tensor rmsnorm_fwd_cuda(
    const at::Tensor& x,
    const at::Tensor& weight,
    double eps) {
    TORCH_CHECK(x.is_cuda(), "katago_ptx::rmsnorm_fwd: x must be a CUDA tensor");
    TORCH_CHECK(weight.is_cuda(), "katago_ptx::rmsnorm_fwd: weight must be a CUDA tensor");
    const c10::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(x.device().index()).stream();

    at::Tensor x_c = x.contiguous();
    at::Tensor w_c = weight.contiguous();
    at::Tensor y = at::empty_like(x_c, at::MemoryFormat::Contiguous);
    c10::optional<at::Tensor> no_res = c10::nullopt;
    c10::optional<at::Tensor> no_x_out = c10::nullopt;

    launch_rmsnorm_fwd_bf16(x_c, no_res, w_c, eps, y, no_x_out, stream);
    return y;
}

std::tuple<at::Tensor, at::Tensor> add_rmsnorm_fwd_cuda(
    const at::Tensor& x,
    const at::Tensor& residual,
    const at::Tensor& weight,
    double eps) {
    TORCH_CHECK(x.is_cuda() && residual.is_cuda() && weight.is_cuda(),
                "katago_ptx::add_rmsnorm_fwd: inputs must be CUDA tensors");
    const c10::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(x.device().index()).stream();

    at::Tensor x_c = x.contiguous();
    at::Tensor res_c = residual.contiguous();
    at::Tensor w_c = weight.contiguous();
    at::Tensor y = at::empty_like(x_c, at::MemoryFormat::Contiguous);
    at::Tensor x_out = at::empty_like(x_c, at::MemoryFormat::Contiguous);
    c10::optional<at::Tensor> res_opt(res_c);
    c10::optional<at::Tensor> x_out_opt(x_out);

    launch_rmsnorm_fwd_bf16(x_c, res_opt, w_c, eps, y, x_out_opt, stream);
    return std::make_tuple(y, x_out);
}

std::tuple<at::Tensor, at::Tensor> rmsnorm_bwd_cuda(
    const at::Tensor& dy,
    const c10::optional<at::Tensor>& dx_res,
    const at::Tensor& x,
    const at::Tensor& weight,
    double eps) {
    TORCH_CHECK(dy.is_cuda() && x.is_cuda() && weight.is_cuda(),
                "katago_ptx::rmsnorm_bwd: inputs must be CUDA tensors");
    const c10::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(x.device().index()).stream();

    at::Tensor dy_c = dy.contiguous();
    at::Tensor x_c = x.contiguous();
    at::Tensor w_c = weight.contiguous();
    c10::optional<at::Tensor> dx_res_opt = c10::nullopt;
    if (dx_res.has_value() && dx_res->defined()) {
        TORCH_CHECK(dx_res->is_cuda(), "katago_ptx::rmsnorm_bwd: dx_res must be a CUDA tensor");
        dx_res_opt = dx_res->contiguous();
    }

    at::Tensor dx = at::empty_like(x_c, at::MemoryFormat::Contiguous);
    at::Tensor dw = at::empty_like(w_c, at::MemoryFormat::Contiguous);

    launch_rmsnorm_bwd_bf16(dy_c, dx_res_opt, x_c, w_c, eps, dx, dw, stream);
    return std::make_tuple(dx, dw);
}

std::tuple<at::Tensor, at::Tensor> board_attn_varlen_fwd_cuda(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& cu_seqlens,
    int64_t max_seqlen,
    double scale) {
    TORCH_CHECK(q.is_cuda() && k.is_cuda() && v.is_cuda() && cu_seqlens.is_cuda(),
                "katago_ptx::board_attn_varlen_fwd: inputs must be CUDA tensors");
    TORCH_CHECK(q.dim() == 4 && q.size(0) == 1,
                "katago_ptx::board_attn_varlen_fwd: q must have shape (1, H, T, D)");
    TORCH_CHECK(k.sizes() == q.sizes() && v.sizes() == q.sizes(),
                "katago_ptx::board_attn_varlen_fwd: q, k, v shapes must match");
    TORCH_CHECK(cu_seqlens.dim() == 1 && cu_seqlens.scalar_type() == at::kInt,
                "katago_ptx::board_attn_varlen_fwd: cu_seqlens must be 1D int32");

    const c10::cuda::OptionalCUDAGuard device_guard(q.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(q.device().index()).stream();

    at::Tensor q_c = q.contiguous();
    at::Tensor k_c = k.contiguous();
    at::Tensor v_c = v.contiguous();
    at::Tensor cu_c = cu_seqlens.contiguous();

    const int64_t H = q_c.size(1);
    const int64_t T = q_c.size(2);
    at::Tensor o = at::empty_like(q_c, at::MemoryFormat::Contiguous);
    at::Tensor lse = at::empty({1, H, T}, q_c.options().dtype(at::kFloat));

    if (T > 0) {
        launch_board_attn_varlen_fwd_bf16(
            q_c, k_c, v_c, cu_c,
            static_cast<int>(max_seqlen),
            static_cast<float>(scale),
            o, lse, stream);
    }
    return std::make_tuple(o, lse);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> board_attn_varlen_bwd_cuda(
    const at::Tensor& do_,
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& o,
    const at::Tensor& lse,
    const at::Tensor& cu_seqlens,
    int64_t max_seqlen,
    double scale) {
    TORCH_CHECK(do_.is_cuda() && q.is_cuda() && k.is_cuda() && v.is_cuda() &&
                    o.is_cuda() && lse.is_cuda() && cu_seqlens.is_cuda(),
                "katago_ptx::board_attn_varlen_bwd: inputs must be CUDA tensors");
    TORCH_CHECK(q.dim() == 4 && q.size(0) == 1,
                "katago_ptx::board_attn_varlen_bwd: q must have shape (1, H, T, D)");
    TORCH_CHECK(k.sizes() == q.sizes() && v.sizes() == q.sizes() &&
                    o.sizes() == q.sizes() && do_.sizes() == q.sizes(),
                "katago_ptx::board_attn_varlen_bwd: do_, q, k, v, o shapes must match");
    TORCH_CHECK(cu_seqlens.dim() == 1 && cu_seqlens.scalar_type() == at::kInt,
                "katago_ptx::board_attn_varlen_bwd: cu_seqlens must be 1D int32");

    const c10::cuda::OptionalCUDAGuard device_guard(q.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(q.device().index()).stream();

    at::Tensor do_c = do_.contiguous();
    at::Tensor q_c = q.contiguous();
    at::Tensor k_c = k.contiguous();
    at::Tensor v_c = v.contiguous();
    at::Tensor o_c = o.contiguous();
    at::Tensor lse_c = to_contig_f32(lse);
    at::Tensor cu_c = cu_seqlens.contiguous();

    at::Tensor dq = at::empty_like(q_c, at::MemoryFormat::Contiguous);
    at::Tensor dk = at::empty_like(k_c, at::MemoryFormat::Contiguous);
    at::Tensor dv = at::empty_like(v_c, at::MemoryFormat::Contiguous);

    const int64_t T = q_c.size(2);
    if (T > 0) {
        launch_board_attn_varlen_bwd_bf16(
            do_c, q_c, k_c, v_c, o_c, lse_c, cu_c,
            static_cast<int>(max_seqlen),
            static_cast<float>(scale),
            dq, dk, dv, stream);
    }
    return std::make_tuple(dq, dk, dv);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> rope_qkn_packed_fwd_cuda(
    const at::Tensor& qkv,
    const at::Tensor& freqs,
    const at::Tensor& qw,
    const at::Tensor& kw,
    const at::Tensor& pos,
    double eps,
    int64_t pos_len,
    int64_t num_heads,
    int64_t head_dim,
    int64_t v_head_dim,
    int64_t norm_batch) {
    TORCH_CHECK(qkv.is_cuda() && freqs.is_cuda() && qw.is_cuda() && kw.is_cuda() && pos.is_cuda(),
                "katago_ptx::rope_qkn_packed_fwd: inputs must be CUDA tensors");
    TORCH_CHECK(qkv.dim() == 3 && qkv.size(0) == 1,
                "katago_ptx::rope_qkn_packed_fwd: qkv must have shape (1, T, C)");
    TORCH_CHECK(qkv.size(2) == 2 * num_heads * head_dim + num_heads * v_head_dim,
                "katago_ptx::rope_qkn_packed_fwd: qkv last dim mismatch");
    TORCH_CHECK(pos.dim() == 2 && pos.size(0) == 2 && pos.size(1) == qkv.size(1) &&
                    pos.scalar_type() == at::kInt,
                "katago_ptx::rope_qkn_packed_fwd: pos must be int32 of shape (2, T)");

    const c10::cuda::OptionalCUDAGuard device_guard(qkv.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(qkv.device().index()).stream();

    at::Tensor qkv_c = qkv.contiguous();
    at::Tensor freqs_f = to_contig_f32(freqs);
    at::Tensor qw_f = to_contig_f32(qw);
    at::Tensor kw_f = to_contig_f32(kw);
    at::Tensor pos_c = pos.contiguous();

    const int64_t T = qkv_c.size(1);
    const int64_t num_pos = pos_len * pos_len;
    at::Tensor q_out = at::empty({1, num_heads, T, head_dim}, qkv_c.options());
    at::Tensor k_out = at::empty({1, num_heads, T, head_dim}, qkv_c.options());
    at::Tensor v_out = at::empty({1, num_heads, T, v_head_dim}, qkv_c.options());
    // launch_rope_qkn_packed_fwd_bf16 memsets qn2/kn2 to zero when norm_batch > 0;
    // when T == 0 we skip the launch so allocate zeros directly.
    at::Tensor qn2 = (T > 0)
        ? at::empty({norm_batch, num_heads, num_pos}, qkv_c.options().dtype(at::kFloat))
        : at::zeros({norm_batch, num_heads, num_pos}, qkv_c.options().dtype(at::kFloat));
    at::Tensor kn2 = (T > 0)
        ? at::empty({norm_batch, num_heads, num_pos}, qkv_c.options().dtype(at::kFloat))
        : at::zeros({norm_batch, num_heads, num_pos}, qkv_c.options().dtype(at::kFloat));

    if (T > 0) {
        launch_rope_qkn_packed_fwd_bf16(
            qkv_c, freqs_f, qw_f, kw_f, pos_c,
            static_cast<float>(eps),
            static_cast<int>(pos_len),
            static_cast<int>(num_heads),
            static_cast<int>(head_dim),
            static_cast<int>(v_head_dim),
            static_cast<int>(norm_batch),
            q_out, k_out, v_out, qn2, kn2, stream);
    }
    return std::make_tuple(q_out, k_out, v_out, qn2, kn2);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> rope_qkn_packed_bwd_cuda(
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
    double eps,
    int64_t pos_len,
    int64_t num_heads,
    int64_t head_dim,
    int64_t v_head_dim) {
    TORCH_CHECK(gq.is_cuda() && gk.is_cuda() && gv.is_cuda() && qkv.is_cuda() &&
                    freqs.is_cuda() && qw.is_cuda() && kw.is_cuda() && pos.is_cuda(),
                "katago_ptx::rope_qkn_packed_bwd: inputs must be CUDA tensors");
    TORCH_CHECK(qkv.dim() == 3 && qkv.size(0) == 1,
                "katago_ptx::rope_qkn_packed_bwd: qkv must have shape (1, T, C)");

    const c10::cuda::OptionalCUDAGuard device_guard(qkv.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(qkv.device().index()).stream();

    at::Tensor qkv_c = qkv.contiguous();
    const int64_t T = qkv_c.size(1);
    at::Tensor grad_qkv = at::empty_like(qkv_c, at::MemoryFormat::Contiguous);
    if (T == 0) {
        return std::make_tuple(
            grad_qkv,
            at::zeros_like(freqs, at::MemoryFormat::Contiguous),
            at::zeros_like(qw, at::MemoryFormat::Contiguous),
            at::zeros_like(kw, at::MemoryFormat::Contiguous));
    }

    at::Tensor gq_c = unit_last_stride(gq);
    at::Tensor gk_c = unit_last_stride(gk);
    at::Tensor gv_c = unit_last_stride(gv);
    at::Tensor freqs_f = to_contig_f32(freqs);
    at::Tensor qw_f = to_contig_f32(qw);
    at::Tensor kw_f = to_contig_f32(kw);
    at::Tensor pos_c = pos.contiguous();

    c10::optional<at::Tensor> gqn2_opt = c10::nullopt;
    c10::optional<at::Tensor> gkn2_opt = c10::nullopt;
    if (gqn2.has_value() && gqn2->defined() && gqn2->numel() > 0 && gqn2->size(0) > 0) {
        TORCH_CHECK(gqn2->is_cuda(), "katago_ptx::rope_qkn_packed_bwd: gqn2 must be CUDA");
        gqn2_opt = to_contig_f32(*gqn2);
    }
    if (gkn2.has_value() && gkn2->defined() && gkn2->numel() > 0 && gkn2->size(0) > 0) {
        TORCH_CHECK(gkn2->is_cuda(), "katago_ptx::rope_qkn_packed_bwd: gkn2 must be CUDA");
        gkn2_opt = to_contig_f32(*gkn2);
    }

    at::Tensor grad_freqs_f = at::empty(freqs_f.sizes(), freqs_f.options());
    at::Tensor grad_qw_f = at::empty(qw_f.sizes(), qw_f.options());
    at::Tensor grad_kw_f = at::empty(kw_f.sizes(), kw_f.options());

    launch_rope_qkn_packed_bwd_bf16(
        gq_c, gk_c, gv_c, gqn2_opt, gkn2_opt,
        qkv_c, freqs_f, qw_f, kw_f, pos_c,
        static_cast<float>(eps),
        static_cast<int>(pos_len),
        static_cast<int>(num_heads),
        static_cast<int>(head_dim),
        static_cast<int>(v_head_dim),
        grad_qkv, grad_freqs_f, grad_qw_f, grad_kw_f, stream);

    at::Tensor grad_freqs = (freqs.scalar_type() == at::kFloat) ? grad_freqs_f : grad_freqs_f.to(freqs.scalar_type());
    at::Tensor grad_qw = (qw.scalar_type() == at::kFloat) ? grad_qw_f : grad_qw_f.to(qw.scalar_type());
    at::Tensor grad_kw = (kw.scalar_type() == at::kFloat) ? grad_kw_f : grad_kw_f.to(kw.scalar_type());
    return std::make_tuple(grad_qkv, grad_freqs, grad_qw, grad_kw);
}

void muon_apply_floored_wd_cuda(
    const c10::List<at::Tensor>& params,
    const c10::List<at::Tensor>& updates,
    const c10::List<double>& scales,
    const c10::List<c10::optional<at::Tensor>>& floors,
    double lr,
    double weight_decay) {
    const size_t n = params.size();
    if (n == 0) {
        return;
    }
    TORCH_CHECK(updates.size() == n && scales.size() == n && floors.size() == n,
                "katago_ptx::muon_apply_floored_wd: list length mismatch");

    std::vector<at::Tensor> params_vec;
    std::vector<at::Tensor> updates_vec;
    std::vector<double> scales_vec;
    std::vector<c10::optional<at::Tensor>> floors_vec;
    params_vec.reserve(n);
    updates_vec.reserve(n);
    scales_vec.reserve(n);
    floors_vec.reserve(n);

    for (size_t i = 0; i < n; ++i) {
        params_vec.push_back(params.get(i));
        updates_vec.push_back(updates.get(i));
        scales_vec.push_back(scales.get(i));
        floors_vec.push_back(floors.get(i));
    }

    const c10::cuda::OptionalCUDAGuard device_guard(params_vec[0].device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(params_vec[0].device().index()).stream();

    launch_muon_apply_floored_wd(
        params_vec, updates_vec, scales_vec, floors_vec, lr, weight_decay, stream);
}

at::Tensor swiglu_fwd_cuda(
    const at::Tensor& x,
    const at::Tensor& w13) {
    TORCH_CHECK(x.is_cuda() && w13.is_cuda(),
                "katago_ptx::swiglu_fwd: x and w13 must be CUDA tensors");
    const c10::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(x.device().index()).stream();

    at::Tensor x_c = x.contiguous();
    at::Tensor w13_c = w13.contiguous();
    TORCH_CHECK(w13_c.dim() == 2 && (w13_c.size(0) & 1) == 0,
                "katago_ptx::swiglu_fwd: w13 must have shape (2*N, K)");
    const int64_t M = x_c.size(0);
    const int64_t N = w13_c.size(0) >> 1;
    at::Tensor h = at::empty({M, N}, x_c.options());
    if (M > 0 && N > 0) {
        launch_swiglu_fwd_bf16(x_c, w13_c, h, stream);
    }
    return h;
}

at::Tensor swiglu_bwd_intermediates_cuda(
    const at::Tensor& x,
    const at::Tensor& w13,
    const at::Tensor& dh) {
    TORCH_CHECK(x.is_cuda() && w13.is_cuda() && dh.is_cuda(),
                "katago_ptx::swiglu_bwd_intermediates: inputs must be CUDA tensors");
    const c10::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(x.device().index()).stream();

    at::Tensor x_c = x.contiguous();
    at::Tensor w13_c = w13.contiguous();
    at::Tensor dh_c = dh.contiguous();
    const int64_t M = x_c.size(0);
    const int64_t N2 = w13_c.size(0);
    at::Tensor d13 = at::empty({M, N2}, x_c.options());
    if (M > 0 && N2 > 0) {
        launch_swiglu_bwd_intermediates_bf16(x_c, w13_c, dh_c, d13, stream);
    }
    return d13;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> fused_rope_attn_packed_fwd_cuda(
    const at::Tensor& qkv,
    const at::Tensor& freqs,
    const c10::optional<at::Tensor>& qw,
    const c10::optional<at::Tensor>& kw,
    const at::Tensor& pos,
    const at::Tensor& cu_seqlens,
    double eps,
    int64_t pos_len,
    int64_t num_heads,
    int64_t max_seqlen,
    double scale,
    int64_t norm_batch) {
    TORCH_CHECK(qkv.is_cuda() && freqs.is_cuda() && pos.is_cuda() && cu_seqlens.is_cuda(),
                "katago_ptx::fused_rope_attn_packed_fwd: inputs must be CUDA tensors");
    const c10::cuda::OptionalCUDAGuard device_guard(qkv.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(qkv.device().index()).stream();

    at::Tensor qkv_c = qkv.contiguous();
    at::Tensor freqs_f = to_contig_f32(freqs);
    at::Tensor pos_c = pos.contiguous();
    at::Tensor cu_c = cu_seqlens.contiguous();

    c10::optional<at::Tensor> qw_opt = c10::nullopt;
    c10::optional<at::Tensor> kw_opt = c10::nullopt;
    if (qw.has_value() && qw->defined()) {
        TORCH_CHECK(kw.has_value() && kw->defined(),
                    "katago_ptx::fused_rope_attn_packed_fwd: qw and kw must both be set");
        qw_opt = to_contig_f32(*qw);
        kw_opt = to_contig_f32(*kw);
    }

    const int64_t T = qkv_c.size(1);
    const int64_t num_pos = pos_len * pos_len;
    at::Tensor o_thd = at::empty({1, T, num_heads, 32}, qkv_c.options());
    at::Tensor lse = at::empty({1, num_heads, T}, qkv_c.options().dtype(at::kFloat));
    at::Tensor qn2 = (T > 0)
        ? at::empty({norm_batch, num_heads, num_pos}, qkv_c.options().dtype(at::kFloat))
        : at::zeros({norm_batch, num_heads, num_pos}, qkv_c.options().dtype(at::kFloat));
    at::Tensor kn2 = (T > 0)
        ? at::empty({norm_batch, num_heads, num_pos}, qkv_c.options().dtype(at::kFloat))
        : at::zeros({norm_batch, num_heads, num_pos}, qkv_c.options().dtype(at::kFloat));

    if (T > 0) {
        launch_fused_rope_attn_packed_fwd_bf16(
            qkv_c, freqs_f, qw_opt, kw_opt, pos_c, cu_c,
            static_cast<float>(eps),
            static_cast<int>(pos_len),
            static_cast<int>(num_heads),
            static_cast<int>(max_seqlen),
            static_cast<float>(scale),
            static_cast<int>(norm_batch),
            o_thd, lse, qn2, kn2, stream);
    }
    return std::make_tuple(o_thd, lse, qn2, kn2);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> fused_rope_attn_packed_bwd_cuda(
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
    double eps,
    int64_t pos_len,
    int64_t num_heads,
    int64_t max_seqlen,
    double scale) {
    TORCH_CHECK(do_thd.is_cuda() && qkv.is_cuda() && freqs.is_cuda() && pos.is_cuda() &&
                    cu_seqlens.is_cuda() && o_thd.is_cuda() && lse.is_cuda(),
                "katago_ptx::fused_rope_attn_packed_bwd: inputs must be CUDA tensors");
    const c10::cuda::OptionalCUDAGuard device_guard(qkv.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(qkv.device().index()).stream();

    const bool has_qkn = qw.has_value() && qw->defined();
    at::Tensor qkv_c = qkv.contiguous();
    const int64_t T = qkv_c.size(1);
    at::Tensor grad_qkv = at::empty_like(qkv_c, at::MemoryFormat::Contiguous);
    if (T == 0) {
        return std::make_tuple(
            grad_qkv,
            at::zeros_like(freqs, at::MemoryFormat::Contiguous),
            has_qkn ? at::zeros_like(*qw, at::MemoryFormat::Contiguous) : at::empty({0}, freqs.options()),
            has_qkn ? at::zeros_like(*kw, at::MemoryFormat::Contiguous) : at::empty({0}, freqs.options()));
    }

    at::Tensor do_c = do_thd.contiguous();
    at::Tensor o_c = o_thd.contiguous();
    at::Tensor lse_f = to_contig_f32(lse);
    at::Tensor freqs_f = to_contig_f32(freqs);
    at::Tensor pos_c = pos.contiguous();
    at::Tensor cu_c = cu_seqlens.contiguous();

    c10::optional<at::Tensor> qw_opt = c10::nullopt;
    c10::optional<at::Tensor> kw_opt = c10::nullopt;
    c10::optional<at::Tensor> grad_qw_opt = c10::nullopt;
    c10::optional<at::Tensor> grad_kw_opt = c10::nullopt;
    if (has_qkn) {
        TORCH_CHECK(kw.has_value() && kw->defined(),
                    "katago_ptx::fused_rope_attn_packed_bwd: qw and kw must both be set");
        qw_opt = to_contig_f32(*qw);
        kw_opt = to_contig_f32(*kw);
        grad_qw_opt = at::empty(qw_opt->sizes(), qw_opt->options());
        grad_kw_opt = at::empty(kw_opt->sizes(), kw_opt->options());
    }

    c10::optional<at::Tensor> gqn2_opt = c10::nullopt;
    c10::optional<at::Tensor> gkn2_opt = c10::nullopt;
    if (gqn2.has_value() && gqn2->defined() && gqn2->numel() > 0 && gqn2->size(0) > 0) {
        gqn2_opt = to_contig_f32(*gqn2);
    }
    if (gkn2.has_value() && gkn2->defined() && gkn2->numel() > 0 && gkn2->size(0) > 0) {
        gkn2_opt = to_contig_f32(*gkn2);
    }

    at::Tensor grad_freqs_f = at::empty(freqs_f.sizes(), freqs_f.options());

    launch_fused_rope_attn_packed_bwd_bf16(
        do_c, qkv_c, freqs_f, qw_opt, kw_opt, pos_c, cu_c, o_c, lse_f,
        gqn2_opt, gkn2_opt,
        static_cast<float>(eps),
        static_cast<int>(pos_len),
        static_cast<int>(num_heads),
        static_cast<int>(max_seqlen),
        static_cast<float>(scale),
        grad_qkv, grad_freqs_f, grad_qw_opt, grad_kw_opt, stream);

    at::Tensor grad_freqs = (freqs.scalar_type() == at::kFloat) ? grad_freqs_f : grad_freqs_f.to(freqs.scalar_type());
    at::Tensor grad_qw = has_qkn
        ? ((qw->scalar_type() == at::kFloat) ? *grad_qw_opt : grad_qw_opt->to(qw->scalar_type()))
        : at::empty({0}, freqs.options());
    at::Tensor grad_kw = has_qkn
        ? ((kw->scalar_type() == at::kFloat) ? *grad_kw_opt : grad_kw_opt->to(kw->scalar_type()))
        : at::empty({0}, freqs.options());
    return std::make_tuple(grad_qkv, grad_freqs, grad_qw, grad_kw);
}

}  // namespace
}  // namespace katago_ptx

TORCH_LIBRARY(katago_ptx, m) {
    m.def("rmsnorm_fwd(Tensor x, Tensor weight, float eps) -> Tensor");
    m.def("add_rmsnorm_fwd(Tensor x, Tensor residual, Tensor weight, float eps) -> (Tensor, Tensor)");
    m.def("rmsnorm_bwd(Tensor dy, Tensor? dx_res, Tensor x, Tensor weight, float eps) -> (Tensor, Tensor)");
    m.def("board_attn_varlen_fwd(Tensor q, Tensor k, Tensor v, Tensor cu_seqlens, int max_seqlen, float scale) -> (Tensor, Tensor)");
    m.def("board_attn_varlen_bwd(Tensor do_, Tensor q, Tensor k, Tensor v, Tensor o, Tensor lse, Tensor cu_seqlens, int max_seqlen, float scale) -> (Tensor, Tensor, Tensor)");
    m.def("rope_qkn_packed_fwd(Tensor qkv, Tensor freqs, Tensor qw, Tensor kw, Tensor pos, float eps, int pos_len, int num_heads, int head_dim, int v_head_dim, int norm_batch) -> (Tensor, Tensor, Tensor, Tensor, Tensor)");
    m.def("rope_qkn_packed_bwd(Tensor gq, Tensor gk, Tensor gv, Tensor? gqn2, Tensor? gkn2, Tensor qkv, Tensor freqs, Tensor qw, Tensor kw, Tensor pos, float eps, int pos_len, int num_heads, int head_dim, int v_head_dim) -> (Tensor, Tensor, Tensor, Tensor)");
    m.def("muon_apply_floored_wd(Tensor(a!)[] params, Tensor[] updates, float[] scales, Tensor?[] floors, float lr, float weight_decay) -> ()");
    m.def("swiglu_fwd(Tensor x, Tensor w13) -> Tensor");
    m.def("swiglu_bwd_intermediates(Tensor x, Tensor w13, Tensor dh) -> Tensor");
    m.def("fused_rope_attn_packed_fwd(Tensor qkv, Tensor freqs, Tensor? qw, Tensor? kw, Tensor pos, Tensor cu_seqlens, float eps, int pos_len, int num_heads, int max_seqlen, float scale, int norm_batch) -> (Tensor, Tensor, Tensor, Tensor)");
    m.def("fused_rope_attn_packed_bwd(Tensor do_thd, Tensor qkv, Tensor freqs, Tensor? qw, Tensor? kw, Tensor pos, Tensor cu_seqlens, Tensor o_thd, Tensor lse, Tensor? gqn2, Tensor? gkn2, float eps, int pos_len, int num_heads, int max_seqlen, float scale) -> (Tensor, Tensor, Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(katago_ptx, CUDA, m) {
    m.impl("rmsnorm_fwd", &katago_ptx::rmsnorm_fwd_cuda);
    m.impl("add_rmsnorm_fwd", &katago_ptx::add_rmsnorm_fwd_cuda);
    m.impl("rmsnorm_bwd", &katago_ptx::rmsnorm_bwd_cuda);
    m.impl("board_attn_varlen_fwd", &katago_ptx::board_attn_varlen_fwd_cuda);
    m.impl("board_attn_varlen_bwd", &katago_ptx::board_attn_varlen_bwd_cuda);
    m.impl("rope_qkn_packed_fwd", &katago_ptx::rope_qkn_packed_fwd_cuda);
    m.impl("rope_qkn_packed_bwd", &katago_ptx::rope_qkn_packed_bwd_cuda);
    m.impl("muon_apply_floored_wd", &katago_ptx::muon_apply_floored_wd_cuda);
    m.impl("swiglu_fwd", &katago_ptx::swiglu_fwd_cuda);
    m.impl("swiglu_bwd_intermediates", &katago_ptx::swiglu_bwd_intermediates_cuda);
    m.impl("fused_rope_attn_packed_fwd", &katago_ptx::fused_rope_attn_packed_fwd_cuda);
    m.impl("fused_rope_attn_packed_bwd", &katago_ptx::fused_rope_attn_packed_bwd_cuda);
}

#ifdef TORCH_EXTENSION_NAME
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "KataGo Blackwell PTX custom CUDA ops (registered under TORCH_LIBRARY katago_ptx)";
}
#endif
