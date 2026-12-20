"""Exact Z2 (Black <-> White) color-equivariant twin-stream transformer components.

Every trunk tensor carries a paired twin stream (u, v) stacked along the batch axis (unpacked:
shape (2B, ...)) or concatenated along the token axis (packed: shape (1, 2T, C)), where:
  - u is the current player's perspective (to_move = +1)
  - v is the opponent's perspective (color-swapped board, negated komi/PDA/parity, to_move = -1)

Any Z2-equivariant linear operator [[A, B], [B, A]] on (u, v) is diagonalized by the orthogonal
2x2 Hadamard transform H2 = (1/sqrt(2)) [[1, 1], [1, -1]]:
    e = (u + v) / sqrt(2),  o = (u - v) / sqrt(2)
    e' = W_e e,             o' = W_o o
    u' = (e' + o') / sqrt(2), v' = (e' - o') / sqrt(2)
Pointwise nonlinearities (SiLU, SwiGLU, RMSNorm, BatchNorm) and self-attention (RoPE + QK-Norm +
SDPA) operate in the (u, v) basis with weights shared identically across both streams.

Because H2 is orthogonal, variance, gradient scale, and Aurora/Muon singular values are preserved
exactly, while each Z2 linear map uses half the GEMM FLOPs and parameters of an unconstrained
2C -> 2C dense matrix. At the output, PolicyHead reads [h_u, h_v] (100% policy throughput, zero
compute tax), and ValueHead runs on both [h_u, h_v] and [h_v, h_u] with exact antisymmetric/even
combination across all value, score, ownership, TD, seki, and score-belief subheads.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import torch
import torch.nn
import torch.nn.functional as F

from . import modelconfigs
from .fused_z2_swiglu import z2_bmm_linear, z2_bmm_linear_qkv
from .trainloop_helpers import env_flag

FUSED_Z2_KERNELS = env_flag("KATAGO_FUSED_Z2_KERNELS", default=True)

_INV_SQRT2 = 0.7071067811865475  # 1 / sqrt(2)

# Exact KataGo V7 binary feature permutation under color swap (pla <-> opp):
# Swap 1<->2 (stones), 18<->19 (pass-alive area), 20<->21 (second encore); keep plane 8 untouched.
Z2_BIN_PERM = (
    0, 2, 1, 3, 4, 5, 6, 7, 8,
    9, 10, 11, 12, 13, 14, 15, 16, 17,
    19, 18, 21, 20,
)
# Exact KataGo V7 global feature sign flips under color swap:
# 5 (selfKomi), 16 (0.5*PDA), 18 (komi parity wave).
Z2_GLOB_NEG_IDX = (5, 16, 18)


# Global feature magnitude for the side-to-move indicator (+scale for u, -scale for v).
# Kept small (0.1) so sente is fully expressible without letting a board-wide constant
# side-to-move feature dominate Layer-0 gradients and re-introduce cross-turn negative cosine.
Z2_TO_MOVE_SCALE = 0.1


def make_z2_input_buffers() -> tuple[torch.Tensor, torch.Tensor]:
    bin_perm = torch.tensor(Z2_BIN_PERM, dtype=torch.long)
    glob_mult = torch.ones(19, dtype=torch.float32)
    for idx in Z2_GLOB_NEG_IDX:
        glob_mult[idx] = -1.0
    return bin_perm, glob_mult


def build_z2_twin_inputs(
    input_spatial: torch.Tensor,
    input_global: torch.Tensor,
    bin_perm: torch.Tensor,
    glob_mult: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Construct twin-stream inputs (x_2b, g_2b_20, g_2b_19) from standard V7 inputs.

    Returns:
      x_2b:    (2B, 22, H, W) = cat([x_u, x_v], dim=0)
      g_2b_20: (2B, 20)       = cat([[g_u, +s], [g_v, -s]], dim=0)
      g_2b_19: (2B, 19)       = cat([g_u, g_v], dim=0)
    """
    x_v = input_spatial.index_select(1, bin_perm)
    g_v_19 = input_global * glob_mult.to(dtype=input_global.dtype)
    to_move = input_global.new_full((input_global.shape[0], 1), Z2_TO_MOVE_SCALE)
    g_u_20 = torch.cat((input_global, to_move), dim=1)
    g_v_20 = torch.cat((g_v_19, -to_move), dim=1)
    x_2b = torch.cat((input_spatial, x_v), dim=0)
    g_2b_20 = torch.cat((g_u_20, g_v_20), dim=0)
    g_2b_19 = torch.cat((input_global, g_v_19), dim=0)
    return x_2b, g_2b_20, g_2b_19


def z2_split_eo(x: torch.Tensor, split_dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    u, v = x.chunk(2, dim=split_dim)
    return (u + v) * _INV_SQRT2, (u - v) * _INV_SQRT2


def z2_merge_eo(e: torch.Tensor, o: torch.Tensor, split_dim: int) -> torch.Tensor:
    return torch.cat(((e + o) * _INV_SQRT2, (e - o) * _INV_SQRT2), dim=split_dim)


def z2_linear(
    x: torch.Tensor,
    w_e: torch.Tensor,
    w_o: torch.Tensor,
    split_dim: int,
) -> torch.Tensor:
    e, o = z2_split_eo(x, split_dim)
    out_e = F.linear(e, w_e)
    out_o = F.linear(o, w_o)
    return z2_merge_eo(out_e, out_o, split_dim)


# z2_bmm_linear & z2_bmm_linear_qkv are imported from .fused_z2_swiglu
# (Hopper sm_90a fused pack-cast/unpack-cast + adaptive dW dispatch, with clean fallback).


def combine_z2_value_outputs(
    val_outputs_2b: tuple[torch.Tensor, ...],
) -> tuple[torch.Tensor, ...]:
    """Combine ValueHead outputs run on cat([[h_u, h_v], [h_v, h_u]], dim=0) with exact Z2 parity."""
    (
        out_value_2b,
        out_miscvalue_2b,
        out_moremiscvalue_2b,
        out_ownership_2b,
        out_scoring_2b,
        out_futurepos_2b,
        out_seki_2b,
        out_scorebelief_2b,
    ) = val_outputs_2b

    val_u, val_v = out_value_2b.chunk(2, dim=0)
    out_value = 0.5 * torch.stack(
        (val_u[:, 0] + val_v[:, 1], val_u[:, 1] + val_v[:, 0], val_u[:, 2] + val_v[:, 2]),
        dim=1,
    )

    mu, mv = out_miscvalue_2b.chunk(2, dim=0)
    out_miscvalue = 0.5 * torch.stack(
        (
            mu[:, 0] - mv[:, 0],  # scoremean (odd)
            mu[:, 1] + mv[:, 1],  # scorestdev (even)
            mu[:, 2] - mv[:, 2],  # lead (odd)
            mu[:, 3] + mv[:, 3],  # variance_time (even)
            mu[:, 4] + mv[:, 5],  # td_value_long win
            mu[:, 5] + mv[:, 4],  # td_value_long loss
            mu[:, 6] + mv[:, 6],  # td_value_long draw
            mu[:, 7] + mv[:, 8],  # td_value_mid win
            mu[:, 8] + mv[:, 7],  # td_value_mid loss
            mu[:, 9] + mv[:, 9],  # td_value_mid draw
        ),
        dim=1,
    )

    mmu, mmv = out_moremiscvalue_2b.chunk(2, dim=0)
    out_moremiscvalue = 0.5 * torch.stack(
        (
            mmu[:, 0] + mmv[:, 0],  # shortterm_value_error (even)
            mmu[:, 1] + mmv[:, 1],  # shortterm_score_error (even)
            mmu[:, 2] + mmv[:, 3],  # td_value_short win
            mmu[:, 3] + mmv[:, 2],  # td_value_short loss
            mmu[:, 4] + mmv[:, 4],  # td_value_short draw
            mmu[:, 5] - mmv[:, 5],  # td_score long (odd)
            mmu[:, 6] - mmv[:, 6],  # td_score mid (odd)
            mmu[:, 7] - mmv[:, 7],  # td_score short (odd)
        ),
        dim=1,
    )

    own_u, own_v = out_ownership_2b.chunk(2, dim=0)
    out_ownership = 0.5 * (own_u - own_v)

    sc_u, sc_v = out_scoring_2b.chunk(2, dim=0)
    out_scoring = 0.5 * (sc_u - sc_v)

    fp_u, fp_v = out_futurepos_2b.chunk(2, dim=0)
    out_futurepos = 0.5 * (fp_u - fp_v)

    sk_u, sk_v = out_seki_2b.chunk(2, dim=0)
    out_seki = 0.5 * torch.cat(
        (
            sk_u[:, 0:1] + sk_v[:, 0:1],  # non-seki (even)
            sk_u[:, 1:2] + sk_v[:, 2:3],  # seki +1 (swaps 1<->2)
            sk_u[:, 2:3] + sk_v[:, 1:2],  # seki -1 (swaps 1<->2)
            sk_u[:, 3:4] + sk_v[:, 3:4],  # neutral/unowned (even)
        ),
        dim=1,
    )

    sb_u, sb_v = out_scorebelief_2b.chunk(2, dim=0)
    out_scorebelief = torch.logaddexp(sb_u, torch.flip(sb_v, dims=[1])) - math.log(2.0)

    return (
        out_value,
        out_miscvalue,
        out_moremiscvalue,
        out_ownership,
        out_scoring,
        out_futurepos,
        out_seki,
        out_scorebelief,
    )


class Z2NormActConv(torch.nn.Module):
    """Z2-equivariant 1x1 NormActConv using orthogonal Hadamard (even, odd) projection."""

    def __init__(
        self,
        name: str,
        c_in: int,
        c_out: int,
        config: modelconfigs.ModelConfig,
        activation: str,
        fixup_use_gamma: bool,
    ):
        super().__init__()
        from .model_pytorch import NormMask, act

        self.name = name
        self.c_in = c_in
        self.c_out = c_out
        self.activation = activation
        self.norm = NormMask(c_in, config=config, fixup_use_gamma=fixup_use_gamma)
        self.act = act(activation, inplace=False)
        self.conv_e = torch.nn.Conv2d(c_in, c_out, kernel_size=1, padding="same", bias=False)
        self.conv_o = torch.nn.Conv2d(c_in, c_out, kernel_size=1, padding="same", bias=False)

    def initialize(self, scale: float, norm_scale: Optional[float] = None):
        from .model_pytorch import init_weights

        self.norm.set_scale(norm_scale)
        init_weights(self.conv_e.weight, self.activation, scale=scale)
        init_weights(self.conv_o.weight, self.activation, scale=scale)

    def add_reg_dict(self, reg_dict: Dict[str, List]):
        self.norm.add_reg_dict(reg_dict)
        reg_dict["normal"].append(self.conv_e.weight)
        reg_dict["normal"].append(self.conv_o.weight)

    def set_brenorm_params(self, renorm_avg_momentum: float, rmax: float, dmax: float):
        self.norm.set_brenorm_params(renorm_avg_momentum, rmax, dmax)

    def add_brenorm_clippage(self, upper_rclippage, lower_rclippage, dclippage):
        self.norm.add_brenorm_clippage(upper_rclippage, lower_rclippage, dclippage)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        mask_sum_hw: torch.Tensor,
        mask_sum: float,
        extra_outputs=None,
        block_shared_data: Optional[Dict[str, Any]] = None,
    ) -> torch.Tensor:
        from .model_pytorch import PACKED_TOKENS

        out = self.norm(x, mask=mask, mask_sum_hw=mask_sum_hw, mask_sum=mask_sum)
        out = self.act(out)
        is_packed = block_shared_data is not None and PACKED_TOKENS in block_shared_data
        if out.dim() == 3:
            split_dim = 1 if is_packed else 0
            w_e = self.conv_e.weight.reshape(self.c_out, self.c_in)
            w_o = self.conv_o.weight.reshape(self.c_out, self.c_in)
            out = z2_linear(out, w_e, w_o, split_dim=split_dim)
        else:
            e, o = z2_split_eo(out, split_dim=0)
            out = z2_merge_eo(self.conv_e(e), self.conv_o(o), split_dim=0)
        if extra_outputs is not None:
            extra_outputs.report(self.name + ".out", out)
        return out


class Z2TransformerAttentionBlock(torch.nn.Module):
    """Z2-equivariant self-attention block with learnable 2D RoPE and QK-Norm.

    Q/K/V and output projections use Hadamard (e, o) factorization so that stream u and stream v
    exchange full cross-stream information while preserving exact Z2 equivariance. RMSNorm, QK-Norm,
    RoPE, and SDPA operate in the (u, v) basis with weights shared across both streams.
    """

    def __init__(
        self,
        name: str,
        c_main: int,
        config: modelconfigs.ModelConfig,
        activation: str,
        pos_len: int,
        use_rope: bool = True,
    ):
        super().__init__()
        from .model_pytorch import FUSED_QKV_PROJ, FUSED_ROPE_BACKWARD, precompute_freqs_cos_sin_2d

        self.name = name
        self.c_main = c_main
        self.norm_kind = config.get("norm_kind", "layer")
        self.use_rope = use_rope
        self.num_heads = config["transformer_heads"]
        self.num_kv_heads = config.get("transformer_kv_heads", self.num_heads)
        self.n_rep = self.num_heads // self.num_kv_heads
        self.q_head_dim = config.get("attention_query_head_dim", c_main // self.num_heads)
        self.v_head_dim = config.get("attention_value_head_dim", c_main // self.num_heads)
        assert self.num_heads % self.num_kv_heads == 0
        if self.use_rope:
            assert self.q_head_dim % 4 == 0

        q_dim = self.num_heads * self.q_head_dim
        k_dim = self.num_kv_heads * self.q_head_dim
        v_dim = self.num_kv_heads * self.v_head_dim
        out_in_dim = self.num_heads * self.v_head_dim

        # Separate even/odd matrices so Aurora orthogonalizes each (Q/K/V/O, e/o) individually.
        self.q_proj_e = torch.nn.Linear(c_main, q_dim, bias=False)
        self.q_proj_o = torch.nn.Linear(c_main, q_dim, bias=False)
        self.k_proj_e = torch.nn.Linear(c_main, k_dim, bias=False)
        self.k_proj_o = torch.nn.Linear(c_main, k_dim, bias=False)
        self.v_proj_e = torch.nn.Linear(c_main, v_dim, bias=False)
        self.v_proj_o = torch.nn.Linear(c_main, v_dim, bias=False)
        self.out_proj_e = torch.nn.Linear(out_in_dim, c_main, bias=False)
        self.out_proj_o = torch.nn.Linear(out_in_dim, c_main, bias=False)

        self.fused_qkv_proj = FUSED_QKV_PROJ
        self.use_qk_norm = config.get("attention_qk_norm", False)
        if self.use_qk_norm:
            self.q_norm = torch.nn.RMSNorm(self.q_head_dim, eps=1e-6)
            self.k_norm = torch.nn.RMSNorm(self.q_head_dim, eps=1e-6)

        self.learnable_rope = config.get("learnable_rope", False) if self.use_rope else False
        self.fused_rope_backward = (
            FUSED_ROPE_BACKWARD
            and self.fused_qkv_proj
            and self.learnable_rope
            and self.num_kv_heads == self.num_heads
            and self.q_head_dim % 2 == 0 and (self.q_head_dim & (self.q_head_dim - 1)) == 0
            and (self.v_head_dim & (self.v_head_dim - 1)) == 0
        )
        if self.use_rope:
            if self.learnable_rope:
                num_pairs = self.q_head_dim // 2
                log_lo = math.log(1.0 / 50.0)
                log_hi = math.log(1.0)
                init_freqs = (
                    torch.exp(torch.empty(self.num_kv_heads, num_pairs, 2).uniform_(log_lo, log_hi))
                    * (torch.randint(0, 2, (self.num_kv_heads, num_pairs, 2)) * 2 - 1).float()
                )
                self.rope_freqs = torch.nn.Parameter(init_freqs)
                self.pos_len = pos_len
                self.cos_cached = None
                self.sin_cached = None
            else:
                self.rope_theta = config.get("rope_theta", 100.0)
                cos_cached, sin_cached = precompute_freqs_cos_sin_2d(self.q_head_dim, pos_len, self.rope_theta)
                self.register_buffer("cos_cached", cos_cached, persistent=False)
                self.register_buffer("sin_cached", sin_cached, persistent=False)
        else:
            self.cos_cached = None
            self.sin_cached = None

        self.norm1 = torch.nn.RMSNorm(c_main, eps=1e-6)

    def add_reg_dict(self, reg_dict: Dict[str, List]):
        for name, param in self.named_parameters():
            if "norm" in name or "cached" in name:
                reg_dict["noreg"].append(param)
            elif "weight" in name:
                reg_dict["normal_attn"].append(param)
            else:
                reg_dict["noreg"].append(param)

    def initialize(self, fixup_scale: float):
        pass

    def set_brenorm_params(self, renorm_avg_momentum: float, rmax: float, dmax: float):
        pass

    def add_brenorm_clippage(self, upper_rclippage, lower_rclippage, dclippage):
        pass

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        mask_sum_hw: torch.Tensor,
        mask_sum: float,
        extra_outputs=None,
        block_shared_data: Optional[Dict[str, Any]] = None,
    ) -> torch.Tensor:
        from .model_pytorch import (
            ATTENTION_KERNEL,
            ATTN_LOGIT_UB,
            BOARD_KEYMASK,
            FLEX_BLOCK_MASK,
            FUSED_QK_NORM,
            FUSED_ROPE_PENALTY_NORMS,
            PACKED_TOKENS,
            VARLEN_FA2,
            _rms_norm_amp,
            apply_learnable_rotary_emb,
            apply_rotary_emb,
            compute_learnable_rope_cos_sin,
            get_flex_attention_fn,
            get_flex_kernel_options,
        )

        input_was_seq = x.dim() == 3
        if input_was_seq:
            batch_size, seq_len, channels = x.shape
            x_in = x
        else:
            batch_size, channels, height, width = x.shape
            seq_len = height * width
            x_in = x.view(batch_size, channels, -1).permute(0, 2, 1)

        x_norm = _rms_norm_amp(self.norm1, x_in)

        packed = block_shared_data.get(PACKED_TOKENS) if block_shared_data is not None else None
        split_dim = 1 if packed is not None else 0

        use_fused_rope = (
            self.fused_rope_backward
            and self.fused_qkv_proj
            and self.learnable_rope
            and x_norm.is_cuda
        )
        penalty_norm_batch = 0
        if (
            use_fused_rope
            and (FUSED_ROPE_PENALTY_NORMS or packed is not None)
            and (FUSED_QK_NORM or not self.use_qk_norm)
            and block_shared_data is not None
            and ATTN_LOGIT_UB in block_shared_data
        ):
            penalty_norm_batch = block_shared_data[ATTN_LOGIT_UB]["num_batch_items"]
        packed_pos = packed.pos if packed is not None else None
        use_varlen_fa2 = (
            VARLEN_FA2
            and packed is not None
            and use_fused_rope
            and self.use_qk_norm
            and FUSED_QK_NORM
            and self.q_head_dim == self.v_head_dim
            and x_norm.is_cuda
        )

        # Z2 Hadamard-factored QKV projection
        w_qkv_e = torch.cat((self.q_proj_e.weight, self.k_proj_e.weight, self.v_proj_e.weight), dim=0)
        w_qkv_o = torch.cat((self.q_proj_o.weight, self.k_proj_o.weight, self.v_proj_o.weight), dim=0)
        qkv = z2_linear(x_norm, w_qkv_e, w_qkv_o, split_dim=split_dim)

        qkv_is_bhsd = False
        qk_norm_done = False
        penalty_norms = None

        if use_fused_rope and self.use_qk_norm and FUSED_QK_NORM:
            from .fused_rope import learnable_rope_qkn

            out = learnable_rope_qkn(
                qkv,
                self.rope_freqs,
                self.q_norm.weight,
                self.k_norm.weight,
                self.q_norm.eps,
                self.pos_len,
                self.num_heads,
                self.q_head_dim,
                self.v_head_dim,
                norm_batch=penalty_norm_batch,
                pos=packed_pos,
                output_thd=use_varlen_fa2,
            )
            q, k, v = out[:3]
            if penalty_norm_batch > 0:
                penalty_norms = out[3:]
            qkv_is_bhsd = True
            qk_norm_done = True
        elif use_fused_rope:
            from .fused_rope import learnable_rope_qkv

            out = learnable_rope_qkv(
                qkv,
                self.rope_freqs,
                self.pos_len,
                self.num_heads,
                self.q_head_dim,
                self.v_head_dim,
                norm_batch=penalty_norm_batch,
                pos=packed_pos,
            )
            q, k, v = out[:3]
            if penalty_norm_batch > 0:
                penalty_norms = out[3:]
            qkv_is_bhsd = True
        else:
            q, k, v = torch.split(
                qkv,
                [self.q_proj_e.weight.shape[0], self.k_proj_e.weight.shape[0], self.v_proj_e.weight.shape[0]],
                dim=-1,
            )

        if not use_fused_rope:
            q = q.view(batch_size, seq_len, self.num_heads, self.q_head_dim)
            k = k.view(batch_size, seq_len, self.num_kv_heads, self.q_head_dim)
            v = v.view(batch_size, seq_len, self.num_kv_heads, self.v_head_dim)
            if self.use_rope:
                if self.learnable_rope:
                    if packed is not None:
                        s_idx = packed.pos[0]
                    else:
                        s_idx = torch.arange(seq_len, device=q.device)
                    s_y = (s_idx // self.pos_len).float()
                    s_x = (s_idx % self.pos_len).float()
                    cos_k, sin_k = compute_learnable_rope_cos_sin(s_x, s_y, self.rope_freqs)
                    if self.n_rep > 1:
                        cos_q = cos_k.unsqueeze(-2).expand(*cos_k.shape[:-1], self.n_rep, cos_k.shape[-1]).reshape(*cos_k.shape[:-2], self.num_heads, -1)
                        sin_q = sin_k.unsqueeze(-2).expand(*sin_k.shape[:-1], self.n_rep, sin_k.shape[-1]).reshape(*sin_k.shape[:-2], self.num_heads, -1)
                    else:
                        cos_q, sin_q = cos_k, sin_k
                    q, k = apply_learnable_rotary_emb(q, k, cos_q, sin_q, cos_k, sin_k)
                else:
                    q, k = apply_rotary_emb(q, k, self.cos_cached, self.sin_cached)

        if not qkv_is_bhsd:
            q = q.permute(0, 2, 1, 3)
            k = k.permute(0, 2, 1, 3)
            v = v.permute(0, 2, 1, 3)

        if self.n_rep > 1:
            k = k.unsqueeze(2).expand(batch_size, self.num_kv_heads, self.n_rep, seq_len, self.q_head_dim).reshape(batch_size, self.num_heads, seq_len, self.q_head_dim)
            v = v.unsqueeze(2).expand(batch_size, self.num_kv_heads, self.n_rep, seq_len, self.v_head_dim).reshape(batch_size, self.num_heads, seq_len, self.v_head_dim)

        if self.use_qk_norm and not qk_norm_done:
            q = _rms_norm_amp(self.q_norm, q)
            k = _rms_norm_amp(self.k_norm, k)

        flex_block_mask = None
        if block_shared_data is not None and FLEX_BLOCK_MASK in block_shared_data:
            flex_block_mask = block_shared_data[FLEX_BLOCK_MASK]

        if mask is not None and flex_block_mask is None and packed is None:
            mask_flat = mask.reshape(batch_size, 1, 1, seq_len)
            attn_mask = torch.zeros_like(mask_flat, dtype=q.dtype)
            attn_mask.masked_fill_(mask_flat == 0, float("-inf"))
        else:
            attn_mask = None

        scale = 1.0 / math.sqrt(self.q_head_dim)

        if block_shared_data is not None and ATTN_LOGIT_UB in block_shared_data:
            ub_state = block_shared_data[ATTN_LOGIT_UB]
            nb = ub_state["num_batch_items"]
            if penalty_norms is not None:
                ub_qnorm2, ub_knorm2 = penalty_norms
            else:
                qs = q[:nb].float()
                ks = k[:nb].float()
                ub_qnorm2 = (qs * qs).sum(dim=-1)
                ub_knorm2 = (ks * ks).sum(dim=-1)
            ub_state["ubs"].append(
                scale * torch.sqrt((ub_qnorm2.amax(dim=-1) * ub_knorm2.amax(dim=-1)).clamp(min=1.0))
            )

        attn_is_thd = False
        if packed is not None and use_varlen_fa2 and q.dtype in (torch.float16, torch.bfloat16):
            from torch.nn.attention.varlen import varlen_attn

            attn_output = varlen_attn(
                q.transpose(1, 2).squeeze(0),
                k.transpose(1, 2).squeeze(0),
                v.transpose(1, 2).squeeze(0),
                packed.cu_seqlens,
                packed.cu_seqlens,
                packed.max_seqlen,
                packed.max_seqlen,
                scale=scale,
            )
            attn_is_thd = True
        elif packed is not None:
            from .board_attention import board_attention_varlen

            attn_output = board_attention_varlen(q, k, v, packed.cu_seqlens, packed.max_seqlen, scale)
        elif (
            flex_block_mask is not None
            and ATTENTION_KERNEL == "board"
            and q.dtype in (torch.float16, torch.bfloat16)
            and self.q_head_dim == self.v_head_dim
            and self.q_head_dim in (16, 32, 64)
        ):
            from .board_attention import board_attention

            attn_output = board_attention(q, k, v, block_shared_data[BOARD_KEYMASK], scale)
        elif flex_block_mask is not None:
            attn_output = get_flex_attention_fn()(
                q,
                k,
                v,
                block_mask=flex_block_mask,
                scale=scale,
                kernel_options=get_flex_kernel_options(self.q_head_dim, self.v_head_dim),
            )
        else:
            attn_output = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, dropout_p=0.0, scale=scale
            )

        if attn_is_thd:
            attn_output = attn_output.reshape(batch_size, seq_len, self.num_heads * self.v_head_dim)
        else:
            attn_output = attn_output.permute(0, 2, 1, 3).contiguous().view(batch_size, seq_len, self.num_heads * self.v_head_dim)

        # Z2 Hadamard-factored output projection
        attn_output = z2_linear(attn_output, self.out_proj_e.weight, self.out_proj_o.weight, split_dim=split_dim)

        if input_was_seq:
            result = attn_output
        else:
            result = attn_output.permute(0, 2, 1).view(batch_size, channels, height, width)
        if extra_outputs is not None:
            extra_outputs.report(self.name + ".out", result)
        return result

    def forward_fused_z2(
        self,
        h_uv: Optional[torch.Tensor],
        res_eo: Optional[torch.Tensor],
        block_shared_data: Dict[str, Any],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fused Z2 packed-token forward: optional Hadamard-add/merge + RMSNorm + split -> QKV -> RoPE+QKN -> Attn -> out_proj (returns res_eo)."""
        from .board_attention import board_attention_varlen
        from .fused_z2_rmsnorm import (
            fused_z2_add_rmsnorm_split_fwd,
            fused_z2_merge_rmsnorm_split_fwd,
            fused_z2_rmsnorm_split_fwd,
        )
        from .hopper_z2_attention import hopper_varlen_attention, is_hopper_attn_available
        from .model_pytorch import ATTN_LOGIT_UB, FUSED_QK_NORM, PACKED_TOKENS

        if h_uv is None:
            eo, h_uv = fused_z2_merge_rmsnorm_split_fwd(res_eo, self.norm1.weight, float(self.norm1.eps))
        elif res_eo is None:
            eo = fused_z2_rmsnorm_split_fwd(h_uv, self.norm1.weight, float(self.norm1.eps))
        else:
            eo, h_uv = fused_z2_add_rmsnorm_split_fwd(h_uv, res_eo, self.norm1.weight, float(self.norm1.eps))

        packed = block_shared_data[PACKED_TOKENS]
        penalty_norm_batch = 0
        if ATTN_LOGIT_UB in block_shared_data:
            penalty_norm_batch = block_shared_data[ATTN_LOGIT_UB]["num_batch_items"]

        qkv_eo = z2_bmm_linear_qkv(
            eo,
            self.q_proj_e.weight, self.k_proj_e.weight, self.v_proj_e.weight,
            self.q_proj_o.weight, self.k_proj_o.weight, self.v_proj_o.weight,
        )

        use_hopper_thd = (
            self.use_qk_norm
            and FUSED_QK_NORM
            and is_hopper_attn_available(
                eo.device, eo.dtype, self.q_head_dim, self.v_head_dim, packed.max_seqlen
            )
        )

        penalty_norms = None
        if self.use_qk_norm and FUSED_QK_NORM:
            from .fused_z2_rope import learnable_z2_rope_qkn

            out = learnable_z2_rope_qkn(
                qkv_eo,
                self.rope_freqs,
                self.q_norm.weight,
                self.k_norm.weight,
                self.q_norm.eps,
                self.pos_len,
                self.num_heads,
                self.q_head_dim,
                self.v_head_dim,
                norm_batch=penalty_norm_batch,
                pos=packed.pos,
                layout="thd" if use_hopper_thd else "bhsd",
            )
            q, k, v = out[:3]
            if penalty_norm_batch > 0:
                penalty_norms = out[3:]
        else:
            from .fused_rope import learnable_rope_qkv

            qkv_e, qkv_o = qkv_eo[0], qkv_eo[1]
            qkv = torch.cat(((qkv_e + qkv_o) * _INV_SQRT2, (qkv_e - qkv_o) * _INV_SQRT2), dim=0).unsqueeze(0)
            out = learnable_rope_qkv(
                qkv,
                self.rope_freqs,
                self.pos_len,
                self.num_heads,
                self.q_head_dim,
                self.v_head_dim,
                norm_batch=penalty_norm_batch,
                pos=packed.pos,
            )
            q, k, v = out[:3]
            if penalty_norm_batch > 0:
                penalty_norms = out[3:]
            if self.use_qk_norm:
                from .model_pytorch import _rms_norm_amp

                q = _rms_norm_amp(self.q_norm, q)
                k = _rms_norm_amp(self.k_norm, k)

        scale = 1.0 / math.sqrt(self.q_head_dim)
        if ATTN_LOGIT_UB in block_shared_data:
            ub_state = block_shared_data[ATTN_LOGIT_UB]
            if penalty_norms is not None:
                ub_qnorm2, ub_knorm2 = penalty_norms
            else:
                nb = ub_state["num_batch_items"]
                qs = q[:nb].float()
                ks = k[:nb].float()
                ub_qnorm2 = (qs * qs).sum(dim=-1)
                ub_knorm2 = (ks * ks).sum(dim=-1)
            ub_state["ubs"].append(
                scale * torch.sqrt((ub_qnorm2.amax(dim=-1) * ub_knorm2.amax(dim=-1)).clamp(min=1.0))
            )

        if use_hopper_thd:
            from .fused_z2_rope import z2_thd_to_eo

            attn_output = hopper_varlen_attention(q, k, v, packed.cu_seqlens, packed.max_seqlen, scale)
            a_eo = z2_thd_to_eo(attn_output)
        else:
            from .fused_z2_rope import z2_bhsd_to_eo

            attn_output = board_attention_varlen(q, k, v, packed.cu_seqlens, packed.max_seqlen, scale)
            a_eo = z2_bhsd_to_eo(attn_output)
        return h_uv, z2_bmm_linear(a_eo, self.out_proj_e.weight, self.out_proj_o.weight)


class Z2TransformerFFNBlock(torch.nn.Module):
    """Z2-equivariant SwiGLU FFN block with Hadamard-factored linear layers."""

    def __init__(
        self,
        name: str,
        c_main: int,
        config: modelconfigs.ModelConfig,
        activation: str,
        use_swiglu: bool = True,
    ):
        super().__init__()
        from .model_pytorch import act

        self.name = name
        self.c_main = c_main
        self.ffn_dim = config["transformer_ffn_channels"]
        self.use_swiglu = use_swiglu

        self.ffn_linear1_e = torch.nn.Linear(c_main, self.ffn_dim, bias=False)
        self.ffn_linear1_o = torch.nn.Linear(c_main, self.ffn_dim, bias=False)
        if self.use_swiglu:
            self.ffn_linear_gate_e = torch.nn.Linear(c_main, self.ffn_dim, bias=False)
            self.ffn_linear_gate_o = torch.nn.Linear(c_main, self.ffn_dim, bias=False)
            self.ffn_act = torch.nn.SiLU(inplace=False)
        else:
            self.ffn_act = act(activation, inplace=False)
        self.ffn_linear2_e = torch.nn.Linear(self.ffn_dim, c_main, bias=False)
        self.ffn_linear2_o = torch.nn.Linear(self.ffn_dim, c_main, bias=False)
        self.norm = torch.nn.RMSNorm(c_main, eps=1e-6)

    def add_reg_dict(self, reg_dict: Dict[str, List]):
        for name, param in self.named_parameters():
            if "norm" in name:
                reg_dict["noreg"].append(param)
            elif "weight" in name:
                reg_dict["normal"].append(param)
            else:
                reg_dict["noreg"].append(param)

    def initialize(self, fixup_scale: float):
        pass

    def set_brenorm_params(self, renorm_avg_momentum: float, rmax: float, dmax: float):
        pass

    def add_brenorm_clippage(self, upper_rclippage, lower_rclippage, dclippage):
        pass

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        mask_sum_hw: torch.Tensor,
        mask_sum: float,
        extra_outputs=None,
        block_shared_data: Optional[Dict[str, Any]] = None,
    ) -> torch.Tensor:
        from .model_pytorch import PACKED_TOKENS, _rms_norm_amp

        input_was_seq = x.dim() == 3
        if input_was_seq:
            batch_size, seq_len, channels = x.shape
            x_in = x
        else:
            batch_size, channels, height, width = x.shape
            seq_len = height * width
            x_in = x.view(batch_size, channels, -1).permute(0, 2, 1)

        xn = _rms_norm_amp(self.norm, x_in)
        is_packed = block_shared_data is not None and PACKED_TOKENS in block_shared_data
        split_dim = 1 if is_packed else 0

        if self.use_swiglu:
            w13_e = torch.cat((self.ffn_linear1_e.weight, self.ffn_linear_gate_e.weight), dim=0)
            w13_o = torch.cat((self.ffn_linear1_o.weight, self.ffn_linear_gate_o.weight), dim=0)
            x13 = z2_linear(xn, w13_e, w13_o, split_dim=split_dim)
            x1, x_gate = torch.split(x13, self.ffn_dim, dim=-1)
            h = self.ffn_act(x1) * x_gate
        else:
            x1 = z2_linear(xn, self.ffn_linear1_e.weight, self.ffn_linear1_o.weight, split_dim=split_dim)
            h = self.ffn_act(x1)

        out = z2_linear(h, self.ffn_linear2_e.weight, self.ffn_linear2_o.weight, split_dim=split_dim)

        if input_was_seq:
            result = out
        else:
            result = out.permute(0, 2, 1).view(batch_size, channels, height, width)
        if extra_outputs is not None:
            extra_outputs.report(self.name + ".out", result)
        return result

    def forward_fused_z2(
        self,
        h_uv: Optional[torch.Tensor],
        res_eo: Optional[torch.Tensor],
        block_shared_data: Dict[str, Any],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fused Z2 packed-token forward: Hadamard-add/merge + RMSNorm + split -> fused_z2_swiglu -> down_proj (returns res_eo)."""
        from .fused_z2_rmsnorm import (
            fused_z2_add_rmsnorm_split_fwd,
            fused_z2_merge_rmsnorm_split_fwd,
            fused_z2_rmsnorm_split_fwd,
        )
        from .fused_z2_swiglu import fused_z2_swiglu, is_supported_shape

        if h_uv is None:
            eo, h_uv = fused_z2_merge_rmsnorm_split_fwd(res_eo, self.norm.weight, float(self.norm.eps))
        elif res_eo is None:
            eo = fused_z2_rmsnorm_split_fwd(h_uv, self.norm.weight, float(self.norm.eps))
        else:
            eo, h_uv = fused_z2_add_rmsnorm_split_fwd(h_uv, res_eo, self.norm.weight, float(self.norm.eps))

        if self.use_swiglu and is_supported_shape(self.c_main, self.ffn_dim):
            h_eo = fused_z2_swiglu(
                eo,
                self.ffn_linear1_e.weight,
                self.ffn_linear_gate_e.weight,
                self.ffn_linear1_o.weight,
                self.ffn_linear_gate_o.weight,
            )
        elif self.use_swiglu:
            w13_e = torch.cat((self.ffn_linear1_e.weight, self.ffn_linear_gate_e.weight), dim=0)
            w13_o = torch.cat((self.ffn_linear1_o.weight, self.ffn_linear_gate_o.weight), dim=0)
            x13_e = F.linear(eo[0], w13_e)
            x13_o = F.linear(eo[1], w13_o)
            x13_u = (x13_e + x13_o) * _INV_SQRT2
            x13_v = (x13_e - x13_o) * _INV_SQRT2
            x1_u, xg_u = torch.split(x13_u, self.ffn_dim, dim=-1)
            x1_v, xg_v = torch.split(x13_v, self.ffn_dim, dim=-1)
            h_u = self.ffn_act(x1_u) * xg_u
            h_v = self.ffn_act(x1_v) * xg_v
            h_eo = torch.stack(((h_u + h_v) * _INV_SQRT2, (h_u - h_v) * _INV_SQRT2), dim=0)
        else:
            x1_e = F.linear(eo[0], self.ffn_linear1_e.weight)
            x1_o = F.linear(eo[1], self.ffn_linear1_o.weight)
            h_u = self.ffn_act((x1_e + x1_o) * _INV_SQRT2)
            h_v = self.ffn_act((x1_e - x1_o) * _INV_SQRT2)
            h_eo = torch.stack(((h_u + h_v) * _INV_SQRT2, (h_u - h_v) * _INV_SQRT2), dim=0)

        return h_uv, z2_bmm_linear(h_eo, self.ffn_linear2_e.weight, self.ffn_linear2_o.weight)


class Z2NestedBottleneckTransformerBlock(torch.nn.Module):
    """Z2-equivariant NestedBottleneckTransformerBlock matching KataGo's bottleneck structure."""

    def __init__(
        self,
        name: str,
        internal_length: int,
        c_main: int,
        c_mid: int,
        config: modelconfigs.ModelConfig,
        activation: str,
        pos_len: int,
        use_swiglu: bool,
        use_rope: bool = True,
    ):
        super().__init__()
        self.name = name
        self.norm_kind = config["norm_kind"]
        self.internal_length = internal_length
        assert internal_length >= 1

        self.normactconvp = Z2NormActConv(
            name=name + ".normactconvp",
            c_in=c_main,
            c_out=c_mid,
            config=config,
            activation=activation,
            fixup_use_gamma=False,
        )
        self.blockstack = torch.nn.ModuleList()
        for i in range(self.internal_length):
            self.blockstack.append(
                Z2TransformerAttentionBlock(
                    name=name + ".blockstack.attn" + str(i + 1),
                    c_main=c_mid,
                    config=config,
                    activation=activation,
                    pos_len=pos_len,
                    use_rope=use_rope,
                )
            )
            self.blockstack.append(
                Z2TransformerFFNBlock(
                    name=name + ".blockstack.ffn" + str(i + 1),
                    c_main=c_mid,
                    config=config,
                    activation=activation,
                    use_swiglu=use_swiglu,
                )
            )
        self.normactconvq = Z2NormActConv(
            name=name + ".normactconvq",
            c_in=c_mid,
            c_out=c_main,
            config=config,
            activation=activation,
            fixup_use_gamma=True,
        )

    def initialize(self, fixup_scale: float):
        num_internal_blocks = 2 * self.internal_length
        if self.norm_kind == "fixup":
            sub = math.pow(fixup_scale, 1.0 / (1.0 + self.internal_length))
            self.normactconvp.initialize(scale=sub)
            for i in range(num_internal_blocks):
                self.blockstack[i].initialize(fixup_scale=sub)
            self.normactconvq.initialize(scale=0.0)
        elif self.norm_kind in ("fixscale", "fixbrenorm", "fixscaleonenorm"):
            self.normactconvp.initialize(scale=1.0, norm_scale=fixup_scale)
            for i in range(num_internal_blocks):
                self.blockstack[i].initialize(fixup_scale=1.0 / math.sqrt(i // 2 + 1.0))
            self.normactconvq.initialize(scale=1.0, norm_scale=1.0 / math.sqrt(self.internal_length + 1.0))
        else:
            self.normactconvp.initialize(scale=1.0)
            for i in range(num_internal_blocks):
                self.blockstack[i].initialize(fixup_scale=1.0)
            self.normactconvq.initialize(scale=1.0)

    def add_reg_dict(self, reg_dict: Dict[str, List]):
        self.normactconvp.add_reg_dict(reg_dict)
        for block in self.blockstack:
            block.add_reg_dict(reg_dict)
        self.normactconvq.add_reg_dict(reg_dict)

    def set_brenorm_params(self, renorm_avg_momentum: float, rmax: float, dmax: float):
        self.normactconvp.set_brenorm_params(renorm_avg_momentum, rmax, dmax)
        for block in self.blockstack:
            block.set_brenorm_params(renorm_avg_momentum, rmax, dmax)
        self.normactconvq.set_brenorm_params(renorm_avg_momentum, rmax, dmax)

    def add_brenorm_clippage(self, upper_rclippage, lower_rclippage, dclippage):
        self.normactconvp.add_brenorm_clippage(upper_rclippage, lower_rclippage, dclippage)
        for block in self.blockstack:
            block.add_brenorm_clippage(upper_rclippage, lower_rclippage, dclippage)
        self.normactconvq.add_brenorm_clippage(upper_rclippage, lower_rclippage, dclippage)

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
            fused_z2_add_fixscale_silu_split_fwd_t,
            fused_z2_fixscale_silu_split_fwd_t,
        )

        p_norm = self.normactconvp.norm
        q_norm = self.normactconvq.norm
        if res_eo is None:
            p_eo = fused_z2_fixscale_silu_split_fwd_t(
                x, p_norm.gamma, p_norm.beta, p_norm._scale_tensor, p_norm.gamma_weight_decay_center_1
            )
        else:
            p_eo, x = fused_z2_add_fixscale_silu_split_fwd_t(
                x, res_eo, p_norm.gamma, p_norm.beta, p_norm._scale_tensor, p_norm.gamma_weight_decay_center_1
            )
        wp_e = self.normactconvp.conv_e.weight.reshape(self.normactconvp.c_out, self.normactconvp.c_in)
        wp_o = self.normactconvp.conv_o.weight.reshape(self.normactconvp.c_out, self.normactconvp.c_in)
        p_out_eo = z2_bmm_linear(p_eo, wp_e, wp_o)

        # Fuse p_out_eo Hadamard merge directly into blockstack[0]'s RMSNorm+Split (zero torch.cat).
        h_uv = None
        inner_res_eo = p_out_eo
        for block in self.blockstack:
            h_uv, inner_res_eo = block.forward_fused_z2(h_uv, inner_res_eo, block_shared_data)

        q_eo, _ = fused_z2_add_fixscale_silu_split_fwd_t(
            h_uv, inner_res_eo, q_norm.gamma, q_norm.beta, q_norm._scale_tensor, q_norm.gamma_weight_decay_center_1
        )
        wq_e = self.normactconvq.conv_e.weight.reshape(self.normactconvq.c_out, self.normactconvq.c_in)
        wq_o = self.normactconvq.conv_o.weight.reshape(self.normactconvq.c_out, self.normactconvq.c_in)
        q_out_eo = z2_bmm_linear(q_eo, wq_e, wq_o)
        return x, q_out_eo

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        mask_sum_hw: torch.Tensor,
        mask_sum: float,
        extra_outputs=None,
        block_shared_data: Optional[Dict[str, Any]] = None,
        residual_out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self._can_fuse_z2(x, extra_outputs, block_shared_data):
            from .fused_z2_rmsnorm import fused_z2_merge_eo

            _, q_out_eo = self.forward_fused_z2_outer(x, None, block_shared_data)
            return fused_z2_merge_eo(q_out_eo)

        out = self.normactconvp(
            x, mask=mask, mask_sum_hw=mask_sum_hw, mask_sum=mask_sum,
            extra_outputs=extra_outputs, block_shared_data=block_shared_data,
        )
        for block in self.blockstack:
            out = out + block(
                out, mask=mask, mask_sum_hw=mask_sum_hw, mask_sum=mask_sum,
                extra_outputs=extra_outputs, block_shared_data=block_shared_data,
            )
        out = self.normactconvq(
            out, mask=mask, mask_sum_hw=mask_sum_hw, mask_sum=mask_sum,
            extra_outputs=extra_outputs, block_shared_data=block_shared_data,
        )
        if extra_outputs is not None:
            extra_outputs.report(self.name + ".out", out)
        return out
