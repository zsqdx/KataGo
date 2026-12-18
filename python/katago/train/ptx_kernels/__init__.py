"""Blackwell (sm_100a, CUDA 12.9) PTX custom CUDA ops for KataGo training.

Exposes torch.compile-compatible custom ops under `torch.ops.katago_ptx`:
  - rmsnorm_fwd / add_rmsnorm_fwd / rmsnorm_bwd
  - board_attn_varlen_fwd / board_attn_varlen_bwd
  - rope_qkn_packed_fwd / rope_qkn_packed_bwd
  - muon_apply_floored_wd
"""

from __future__ import annotations

import logging
import os
from typing import Optional, Sequence

from . import build_ptx_ext

_LOGGER = logging.getLogger(__name__)

_AVAILABLE: Optional[bool] = None
_REGISTERED: bool = False
_LOAD_ERROR: Optional[str] = None


def _register_torch_library_hooks() -> None:
    """Register FakeTensor (Meta) and Autograd rules for all katago_ptx ops once."""
    global _REGISTERED
    if _REGISTERED:
        return

    import torch

    # ---- FakeTensor (Meta) registrations for torch.compile / Dynamo / AOTAutograd ----

    @torch.library.register_fake("katago_ptx::rmsnorm_fwd")
    def _fake_rmsnorm_fwd(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        return torch.empty_like(x, memory_format=torch.contiguous_format)

    @torch.library.register_fake("katago_ptx::add_rmsnorm_fwd")
    def _fake_add_rmsnorm_fwd(
        x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.empty_like(x, memory_format=torch.contiguous_format),
            torch.empty_like(x, memory_format=torch.contiguous_format),
        )

    @torch.library.register_fake("katago_ptx::rmsnorm_bwd")
    def _fake_rmsnorm_bwd(
        dy: torch.Tensor,
        dx_res: Optional[torch.Tensor],
        x: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.empty_like(x, memory_format=torch.contiguous_format),
            torch.empty_like(weight, memory_format=torch.contiguous_format),
        )

    @torch.library.register_fake("katago_ptx::board_attn_varlen_fwd")
    def _fake_board_attn_varlen_fwd(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _, h, t, _ = q.shape
        return (
            torch.empty_like(q, memory_format=torch.contiguous_format),
            q.new_empty((1, h, t), dtype=torch.float32),
        )

    @torch.library.register_fake("katago_ptx::board_attn_varlen_bwd")
    def _fake_board_attn_varlen_bwd(
        do_: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        o: torch.Tensor,
        lse: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            torch.empty_like(q, memory_format=torch.contiguous_format),
            torch.empty_like(k, memory_format=torch.contiguous_format),
            torch.empty_like(v, memory_format=torch.contiguous_format),
        )

    @torch.library.register_fake("katago_ptx::rope_qkn_packed_fwd")
    def _fake_rope_qkn_packed_fwd(
        qkv: torch.Tensor,
        freqs: torch.Tensor,
        qw: torch.Tensor,
        kw: torch.Tensor,
        pos: torch.Tensor,
        eps: float,
        pos_len: int,
        num_heads: int,
        head_dim: int,
        v_head_dim: int,
        norm_batch: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b, t, _ = qkv.shape
        q = qkv.new_empty((b, num_heads, t, head_dim))
        k = qkv.new_empty((b, num_heads, t, head_dim))
        v = qkv.new_empty((b, num_heads, t, v_head_dim))
        n2_shape = (norm_batch, num_heads, pos_len * pos_len)
        qn2 = qkv.new_empty(n2_shape, dtype=torch.float32)
        kn2 = qkv.new_empty(n2_shape, dtype=torch.float32)
        return q, k, v, qn2, kn2

    @torch.library.register_fake("katago_ptx::rope_qkn_packed_bwd")
    def _fake_rope_qkn_packed_bwd(
        gq: torch.Tensor,
        gk: torch.Tensor,
        gv: torch.Tensor,
        gqn2: Optional[torch.Tensor],
        gkn2: Optional[torch.Tensor],
        qkv: torch.Tensor,
        freqs: torch.Tensor,
        qw: torch.Tensor,
        kw: torch.Tensor,
        pos: torch.Tensor,
        eps: float,
        pos_len: int,
        num_heads: int,
        head_dim: int,
        v_head_dim: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            torch.empty_like(qkv, memory_format=torch.contiguous_format),
            torch.empty_like(freqs, memory_format=torch.contiguous_format),
            torch.empty_like(qw, memory_format=torch.contiguous_format),
            torch.empty_like(kw, memory_format=torch.contiguous_format),
        )

    @torch.library.register_fake("katago_ptx::muon_apply_floored_wd")
    def _fake_muon_apply_floored_wd(
        params: list[torch.Tensor],
        updates: list[torch.Tensor],
        scales: list[float],
        floors: list[Optional[torch.Tensor]],
        lr: float,
        weight_decay: float,
    ) -> None:
        return None

    @torch.library.register_fake("katago_ptx::swiglu_fwd")
    def _fake_swiglu_fwd(x: torch.Tensor, w13: torch.Tensor) -> torch.Tensor:
        return x.new_empty((x.shape[0], w13.shape[0] // 2))

    @torch.library.register_fake("katago_ptx::swiglu_bwd_intermediates")
    def _fake_swiglu_bwd_intermediates(
        x: torch.Tensor, w13: torch.Tensor, dh: torch.Tensor
    ) -> torch.Tensor:
        return x.new_empty((x.shape[0], w13.shape[0]))

    @torch.library.register_fake("katago_ptx::fused_rope_attn_packed_fwd")
    def _fake_fused_rope_attn_packed_fwd(
        qkv: torch.Tensor,
        freqs: torch.Tensor,
        qw: Optional[torch.Tensor],
        kw: Optional[torch.Tensor],
        pos: torch.Tensor,
        cu_seqlens: torch.Tensor,
        eps: float,
        pos_len: int,
        num_heads: int,
        max_seqlen: int,
        scale: float,
        norm_batch: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b, t, _ = qkv.shape
        o_thd = qkv.new_empty((b, t, num_heads, 32))
        lse = qkv.new_empty((b, num_heads, t), dtype=torch.float32)
        n2_shape = (norm_batch, num_heads, pos_len * pos_len)
        qn2 = qkv.new_empty(n2_shape, dtype=torch.float32)
        kn2 = qkv.new_empty(n2_shape, dtype=torch.float32)
        return o_thd, lse, qn2, kn2

    @torch.library.register_fake("katago_ptx::fused_rope_attn_packed_bwd")
    def _fake_fused_rope_attn_packed_bwd(
        do_thd: torch.Tensor,
        qkv: torch.Tensor,
        freqs: torch.Tensor,
        qw: Optional[torch.Tensor],
        kw: Optional[torch.Tensor],
        pos: torch.Tensor,
        cu_seqlens: torch.Tensor,
        o_thd: torch.Tensor,
        lse: torch.Tensor,
        gqn2: Optional[torch.Tensor],
        gkn2: Optional[torch.Tensor],
        eps: float,
        pos_len: int,
        num_heads: int,
        max_seqlen: int,
        scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        grad_qkv = torch.empty_like(qkv, memory_format=torch.contiguous_format)
        grad_freqs = torch.empty_like(freqs, memory_format=torch.contiguous_format)
        grad_qw = (
            torch.empty_like(qw, memory_format=torch.contiguous_format)
            if qw is not None
            else freqs.new_empty((0,))
        )
        grad_kw = (
            torch.empty_like(kw, memory_format=torch.contiguous_format)
            if kw is not None
            else freqs.new_empty((0,))
        )
        return grad_qkv, grad_freqs, grad_qw, grad_kw

    # ---- Autograd registrations ----

    def _rmsnorm_setup_ctx(ctx, inputs, output):
        x, weight, eps = inputs
        ctx.save_for_backward(x, weight)
        ctx.eps = eps

    def _rmsnorm_bwd(ctx, dy):
        x, weight = ctx.saved_tensors
        dx, dw = torch.ops.katago_ptx.rmsnorm_bwd(dy, None, x, weight, ctx.eps)
        return dx, dw, None

    torch.library.register_autograd(
        "katago_ptx::rmsnorm_fwd", _rmsnorm_bwd, setup_context=_rmsnorm_setup_ctx
    )

    def _add_rmsnorm_setup_ctx(ctx, inputs, output):
        _x, _residual, weight, eps = inputs
        _y, x_sum = output
        ctx.save_for_backward(x_sum, weight)
        ctx.eps = eps

    def _add_rmsnorm_bwd(ctx, dy, dx_sum):
        x_sum, weight = ctx.saved_tensors
        if dy is None:
            return dx_sum, dx_sum, None, None
        dx, dw = torch.ops.katago_ptx.rmsnorm_bwd(dy, dx_sum, x_sum, weight, ctx.eps)
        return dx, dx, dw, None

    torch.library.register_autograd(
        "katago_ptx::add_rmsnorm_fwd", _add_rmsnorm_bwd, setup_context=_add_rmsnorm_setup_ctx
    )

    def _board_attn_setup_ctx(ctx, inputs, output):
        q, k, v, cu_seqlens, max_seqlen, scale = inputs
        o, lse = output
        ctx.mark_non_differentiable(lse)
        ctx.save_for_backward(q, k, v, o, lse, cu_seqlens)
        ctx.max_seqlen = max_seqlen
        ctx.scale = scale

    def _board_attn_bwd(ctx, do, dlse):
        q, k, v, o, lse, cu_seqlens = ctx.saved_tensors
        dq, dk, dv = torch.ops.katago_ptx.board_attn_varlen_bwd(
            do, q, k, v, o, lse, cu_seqlens, ctx.max_seqlen, ctx.scale
        )
        return dq, dk, dv, None, None, None

    torch.library.register_autograd(
        "katago_ptx::board_attn_varlen_fwd",
        _board_attn_bwd,
        setup_context=_board_attn_setup_ctx,
    )

    def _rope_qkn_setup_ctx(ctx, inputs, output):
        (
            qkv, freqs, qw, kw, pos,
            eps, pos_len, num_heads, head_dim, v_head_dim, norm_batch,
        ) = inputs
        _q, _k, _v, qn2, kn2 = output
        if norm_batch == 0:
            ctx.mark_non_differentiable(qn2, kn2)
        ctx.save_for_backward(qkv, freqs, qw, kw, pos)
        ctx.eps = eps
        ctx.pos_len = pos_len
        ctx.num_heads = num_heads
        ctx.head_dim = head_dim
        ctx.v_head_dim = v_head_dim

    def _rope_qkn_bwd(ctx, gq, gk, gv, gqn2, gkn2):
        qkv, freqs, qw, kw, pos = ctx.saved_tensors
        grad_qkv, grad_freqs, grad_qw, grad_kw = torch.ops.katago_ptx.rope_qkn_packed_bwd(
            gq, gk, gv, gqn2, gkn2, qkv, freqs, qw, kw, pos,
            ctx.eps, ctx.pos_len, ctx.num_heads, ctx.head_dim, ctx.v_head_dim,
        )
        return grad_qkv, grad_freqs, grad_qw, grad_kw, None, None, None, None, None, None, None

    torch.library.register_autograd(
        "katago_ptx::rope_qkn_packed_fwd",
        _rope_qkn_bwd,
        setup_context=_rope_qkn_setup_ctx,
    )

    def _swiglu_setup_ctx(ctx, inputs, output):
        x, w13 = inputs
        ctx.save_for_backward(x, w13)

    def _swiglu_bwd(ctx, dh):
        x, w13 = ctx.saved_tensors
        d13 = torch.ops.katago_ptx.swiglu_bwd_intermediates(x, w13, dh)
        dx = d13 @ w13
        dw13 = d13.t() @ x
        return dx, dw13

    torch.library.register_autograd(
        "katago_ptx::swiglu_fwd",
        _swiglu_bwd,
        setup_context=_swiglu_setup_ctx,
    )

    def _fused_rope_attn_setup_ctx(ctx, inputs, output):
        (
            qkv, freqs, qw, kw, pos, cu_seqlens,
            eps, pos_len, num_heads, max_seqlen, scale, norm_batch,
        ) = inputs
        o_thd, lse, qn2, kn2 = output
        ctx.mark_non_differentiable(lse)
        if norm_batch == 0:
            ctx.mark_non_differentiable(qn2, kn2)
        ctx.save_for_backward(qkv, freqs, qw, kw, pos, cu_seqlens, o_thd, lse)
        ctx.has_qkn = qw is not None
        ctx.eps = eps
        ctx.pos_len = pos_len
        ctx.num_heads = num_heads
        ctx.max_seqlen = max_seqlen
        ctx.scale = scale

    def _fused_rope_attn_bwd(ctx, do_thd, dlse, gqn2, gkn2):
        qkv, freqs, qw, kw, pos, cu_seqlens, o_thd, lse = ctx.saved_tensors
        grad_qkv, grad_freqs, grad_qw, grad_kw = torch.ops.katago_ptx.fused_rope_attn_packed_bwd(
            do_thd, qkv, freqs, qw, kw, pos, cu_seqlens, o_thd, lse,
            gqn2, gkn2,
            ctx.eps, ctx.pos_len, ctx.num_heads, ctx.max_seqlen, ctx.scale,
        )
        return (
            grad_qkv,
            grad_freqs,
            grad_qw if ctx.has_qkn else None,
            grad_kw if ctx.has_qkn else None,
            None, None, None, None, None, None, None, None,
        )

    torch.library.register_autograd(
        "katago_ptx::fused_rope_attn_packed_fwd",
        _fused_rope_attn_bwd,
        setup_context=_fused_rope_attn_setup_ctx,
    )

    _REGISTERED = True


def load_extension(
    verbose: bool = False,
    force_rebuild: bool = False,
    arch: Optional[str] = None,
) -> str:
    """Build (if needed), load the PTX custom-op library, and register fake/autograd rules."""
    global _AVAILABLE, _LOAD_ERROR
    so_path = build_ptx_ext.build_and_load(
        verbose=verbose, force_rebuild=force_rebuild, arch=arch
    )
    _register_torch_library_hooks()
    _AVAILABLE = True
    _LOAD_ERROR = None
    return so_path


def is_available() -> bool:
    """Return True if the compiled PTX extension loaded cleanly on a CUDA device."""
    global _AVAILABLE, _LOAD_ERROR
    if _AVAILABLE is not None:
        return _AVAILABLE
    if os.environ.get("KATAGO_PTX_DISABLE") == "1":
        _AVAILABLE = False
        _LOAD_ERROR = "Disabled via KATAGO_PTX_DISABLE=1"
        return False
    try:
        import torch

        if not torch.cuda.is_available():
            _AVAILABLE = False
            _LOAD_ERROR = "CUDA is not available"
            return False
        load_extension()
        return True
    except Exception as exc:  # noqa: BLE001
        _AVAILABLE = False
        _LOAD_ERROR = f"{type(exc).__name__}: {exc}"
        _LOGGER.warning("katago_ptx CUDA extension unavailable: %s", _LOAD_ERROR)
        return False


def get_load_error() -> Optional[str]:
    """Return the last extension load error message, if any."""
    return _LOAD_ERROR


def _ensure_loaded() -> None:
    if not _REGISTERED:
        load_extension()


# ---- Ergonomic Python entrypoints ----


def rmsnorm(x, weight, eps: float):
    """Fused PTX RMSNorm (BF16 activations, FP32 weight)."""
    import torch

    _ensure_loaded()
    return torch.ops.katago_ptx.rmsnorm_fwd(x, weight, float(eps))


def add_rmsnorm(x, residual, weight, eps: float):
    """Fused PTX Add + RMSNorm returning (y, x_sum) with single BF16 rounding of x + residual."""
    import torch

    _ensure_loaded()
    return torch.ops.katago_ptx.add_rmsnorm_fwd(x, residual, weight, float(eps))


def rmsnorm_bwd(dy, dx_res, x, weight, eps: float):
    """Direct call to 2-stage split-K PTX RMSNorm backward."""
    import torch

    _ensure_loaded()
    return torch.ops.katago_ptx.rmsnorm_bwd(dy, dx_res, x, weight, float(eps))


def board_attn_varlen_fwd(q, k, v, cu_seqlens, max_seqlen: int, scale: float):
    """Varlen packed board attention returning (o, lse)."""
    import torch

    _ensure_loaded()
    return torch.ops.katago_ptx.board_attn_varlen_fwd(
        q, k, v, cu_seqlens, int(max_seqlen), float(scale)
    )


def board_attn_varlen(q, k, v, cu_seqlens, max_seqlen: int, scale: float):
    """Varlen packed board attention returning output tensor o of shape (1, H, T, D)."""
    return board_attn_varlen_fwd(q, k, v, cu_seqlens, max_seqlen, scale)[0]


def rope_qkn_packed_fwd(
    qkv, freqs, qw, kw, pos, eps: float, pos_len: int,
    num_heads: int, head_dim: int, v_head_dim: int, norm_batch: int = 0,
):
    """Fused packed 2D RoPE + QK-RMSNorm returning (q, k, v, qn2, kn2)."""
    import torch

    _ensure_loaded()
    return torch.ops.katago_ptx.rope_qkn_packed_fwd(
        qkv, freqs, qw, kw, pos,
        float(eps), int(pos_len), int(num_heads), int(head_dim), int(v_head_dim), int(norm_batch),
    )


def rope_qkn_packed(
    qkv, freqs, qw, kw, pos, eps: float, pos_len: int,
    num_heads: int, head_dim: int, v_head_dim: int, norm_batch: int = 0,
):
    """Fused packed 2D RoPE + QK-RMSNorm matching fused_rope.learnable_rope_qkn return shape."""
    q, k, v, qn2, kn2 = rope_qkn_packed_fwd(
        qkv, freqs, qw, kw, pos, eps, pos_len, num_heads, head_dim, v_head_dim, norm_batch
    )
    if norm_batch > 0:
        return q, k, v, qn2, kn2
    return q, k, v


def muon_apply_floored_wd(
    params: Sequence,
    updates: Sequence,
    scales: Sequence[float],
    floors: Sequence[Optional[object]],
    lr: float,
    weight_decay: float,
) -> None:
    """Single-launch fused Muon floored-WD + scaled update apply (in-place on params)."""
    if len(params) == 0:
        return
    import torch

    _ensure_loaded()
    torch.ops.katago_ptx.muon_apply_floored_wd(
        list(params),
        list(updates),
        [float(s) for s in scales],
        list(floors),
        float(lr),
        float(weight_decay),
    )


def swiglu(x, w1, w2):
    """Fused Blackwell PTX SwiGLU: silu(x @ w1^T) * (x @ w2^T) for BF16 inputs."""
    import torch

    _ensure_loaded()
    lead_shape = x.shape[:-1]
    x2 = x.reshape(-1, x.shape[-1])
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    w13 = torch.cat([w1, w2], dim=0)
    h = torch.ops.katago_ptx.swiglu_fwd(x2, w13)
    return h.reshape(*lead_shape, h.shape[-1])


def fused_rope_attn_packed(
    qkv, freqs, qw, kw, pos, cu_seqlens, eps: float, pos_len: int,
    num_heads: int, max_seqlen: int, scale: float, norm_batch: int = 0,
):
    """Single-kernel fused 2D RoPE + optional QK-Norm + Varlen Board Attention returning (o_thd, lse, qn2, kn2)."""
    import torch

    _ensure_loaded()
    return torch.ops.katago_ptx.fused_rope_attn_packed_fwd(
        qkv, freqs, qw, kw, pos, cu_seqlens,
        float(eps), int(pos_len), int(num_heads), int(max_seqlen), float(scale), int(norm_batch),
    )


__all__ = [
    "add_rmsnorm",
    "board_attn_varlen",
    "board_attn_varlen_fwd",
    "build_ptx_ext",
    "fused_rope_attn_packed",
    "get_load_error",
    "is_available",
    "load_extension",
    "muon_apply_floored_wd",
    "rmsnorm",
    "rmsnorm_bwd",
    "rope_qkn_packed",
    "rope_qkn_packed_fwd",
    "swiglu",
]
