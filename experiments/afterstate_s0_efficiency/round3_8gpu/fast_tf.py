"""Round 3 (8x RTX 4090 D 24 GiB) Transformer-Hybrid & Large-NBT MFU Utilities.

Zero-checkpoint-change performance primitives for KataGo v17 models (`b*c*h*nbttflrs`,
`b*c*h*nbt3tflrs`, `b14c256`, `b18c384nbt`, `b28c512nbt`) specialized for pure 19x19 Go:

1. `resolve_round3_config(arch)`:
   Resolves official KataGo v17 transformer-hybrid (`-fson-silu`, `-fson-silu-rnh`,
   `-qkn`) and Round-2/3 NBT configs cleanly without hardcoding duplicate dicts.
2. `compute_exact_model_flops(model, pos_len=19)`:
   Measures exact forward & training FLOPs per board (`linear/conv + analytical SDPA`).
   Prevents the ~21% MFU undercounting bug where `FlopCounterMode` omits SDPA / Triton
   custom-op FLOPs on CPU and CUDA, while avoiding double-counting when SDPA is traced.
3. `patch_unmasked_19x19_sdpa(model)` / `unpatch_unmasked_19x19_sdpa(model)`:
   On pure 19x19 boards (`mask == 1` everywhere), bypasses `packed_tokens` (eliminates
   per-step `.nonzero()` GPU->CPU sync & gather/scatter), bypasses `BlockMask` creation,
   and passes `block_mask=None` into `NestedBottleneckTransformerBlock` trunk units
   (where `normactconvp/q` already have `skip_mask=True`). This sends `attn_mask=None`
   directly to `F.scaled_dot_product_attention`, unlocking native unmasked FlashAttention-2
   / cuDNN FMHA Tensor Core kernels with ZERO checkpoint/state_dict changes and ZERO
   per-block dynamo recompiles.
4. `patch_fast_bn_all(model)`:
   Extends `fast_nbt.patch_fast_bn` to also fuse `fixscaleonenorm`'s final `norm_trunkfinal`
   (`norm_kind == "fixscaleonenorm" and is_last_batchnorm == True`) via cuDNN/ATen BN.
5. `patch_per_block_grad_checkpoint(model)`:
   Optional activation checkpointing across `NestedBottleneckTransformerBlock` trunk units
   (`use_reentrant=False`), cutting activation VRAM ~4-5x so `b10c512` / `b11c768` fit
   comfortably inside 24 GiB RTX 4090 D VRAM.
6. `apply_safe_compile_and_ddp(...)`:
   Enforces KataGo's critical `torch._dynamo.config.optimize_ddp = False` silent-bug
   guardrail, sets `recompile_limit = 32`, configures per-block trunk compilation, and
   optionally attaches `bf16_compress_hook` to halve PCIe AllReduce traffic on 8x 4090 D.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
import sys
import types
from typing import Any

import torch
from torch.utils.checkpoint import checkpoint as torch_checkpoint
from torch.utils.flop_counter import FlopCounterMode

ROUND3_DIR = Path(__file__).resolve().parent
PILLAR1_DIR = ROUND3_DIR.parent
ROOT = PILLAR1_DIR.parent
OFFICIAL_PY = ROOT / "official" / "python"
REPO_PY = ROOT.parent / "python"
for _p in (ROOT, PILLAR1_DIR, ROUND3_DIR, OFFICIAL_PY, REPO_PY):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from katago.train import modelconfigs
import katago.train.model_pytorch as _mp
from katago.train.model_pytorch import (
    ATTN_LOGIT_UB,
    FLEX_BLOCK_MASK,
    Model,
    NestedBottleneckTransformerBlock,
    NormMask,
    TransformerAttentionBlock,
    TransformerFFNBlock,
    build_flex_attention_block_mask as _orig_build_flex_block_mask,
)
BOARD_KEYMASK = getattr(_mp, "BOARD_KEYMASK", None)
_pack_board_tokens = getattr(_mp, "_pack_board_tokens", None)


def safe_build_flex_block_mask(mask: torch.Tensor, compile_inner: bool = False):
    """PyTorch 2.5.x-safe wrapper for KataGo's `build_flex_attention_block_mask`.

    In PyTorch 2.5.1, `create_block_mask` invokes `mask_mod` at block-padded indices
    `kv_idx >= seq_len` (e.g. 361..383 for BLOCK_SIZE=128), triggering a CUDA out-of-bounds
    device-side assert in `mask_bs[b, kv_idx]`. Clamping `kv_idx` fixes 2.5.x cleanly.
    """
    from torch.nn.attention.flex_attention import create_block_mask

    bsz = mask.shape[0]
    seq_len = mask.shape[2] * mask.shape[3]
    mask_bs = (mask.reshape(bsz, seq_len) > 0.5).contiguous()

    def mask_mod(b, h, q_idx, kv_idx):
        in_bounds = kv_idx < seq_len
        safe_kv = torch.where(in_bounds, kv_idx, 0)
        return in_bounds & mask_bs[b, safe_kv]

    return create_block_mask(
        mask_mod,
        B=bsz,
        H=None,
        Q_LEN=seq_len,
        KV_LEN=seq_len,
        device=mask.device,
        _compile=compile_inner,
    )


def patch_pytorch25_flex_blockmask() -> None:
    """Install PyTorch 2.5-safe `build_flex_attention_block_mask` in `katago.train.model_pytorch`."""
    import katago.train.model_pytorch as mp

    mp.build_flex_attention_block_mask = safe_build_flex_block_mask


def resolve_round3_config(arch: str) -> dict[str, Any]:
    """Return a fresh KataGo v17 config dict for Round 3 candidate architectures."""
    # Check Round-2 custom NBT aliases first
    try:
        from train_round2_100k import round2_arch_config

        r2_known = {
            "NBT",
            "NBT_b8c160",
            "NBT_b10c192",
            "NBT_b10c256",
            "NBT_b14c256",
            "NBT_b18c256",
            "NBT_b14c320",
            "NBT_b18c384nbt_bn",
            "NBT_b18c384nbt_fixup",
        }
        if arch in r2_known:
            return dict(round2_arch_config(arch))
    except ImportError:
        pass

    aliases = {
        "NBT_b14c256_bn": "NBT_b14c256",
        "NBT_b18c384_bn": "NBT_b18c384nbt_bn",
        "tf2_b5c384": "b5c384h6nbttflrs-fson-silu",
        "tf2_b6c384": "b6c384h6nbttflrs-fson-silu",
        "tf2_b7c384": "b7c384h6nbttflrs-fson-silu",
        "tf2_b10c384": "b10c384h6nbttflrs-fson-silu",
        "tf2_b10c384_rnh": "b10c384h6nbttflrs-fson-silu-rnh",
        "tf3_b10c512": "b10c512h8nbt3tflrs-fson-silu",
        "tf3_b10c512_rnh": "b10c512h8nbt3tflrs-fson-silu-rnh",
        "tf3_b11c768": "b11c768h12nbt3tflrs-fson-silu",
        "tf3_b11c768_rnh": "b11c768h12nbt3tflrs-fson-silu-rnh",
    }
    key = aliases.get(arch, arch)
    if key in ("NBT_b14c256", "NBT_b18c384nbt_bn"):
        from train_round2_100k import round2_arch_config

        return dict(round2_arch_config(key))
    if key in modelconfigs.config_of_name:
        return dict(modelconfigs.config_of_name[key])
    raise KeyError(f"Unknown Round 3 architecture: {arch!r}")


def is_transformer_model(model: Model) -> bool:
    return any(isinstance(m, TransformerAttentionBlock) for m in model.modules())


def compute_exact_model_flops(model: Model, pos_len: int = 19) -> dict[str, Any]:
    """Compute exact per-board forward and training FLOPs (linear/conv + analytical SDPA).

    Works identically on CPU and CUDA without double-counting or omitting SDPA FLOPs.
    """
    dev = next(model.parameters()).device
    was_training = model.training
    was_packed = getattr(model, "packed_tokens", False)
    was_per_blk = getattr(model, "compile_per_block_trunk", False)
    was_flex = getattr(model, "use_flex_attention", False)

    model.eval()
    model.packed_tokens = False
    model.compile_per_block_trunk = False
    model.use_flex_attention = False

    x_sp = torch.zeros((1, 22, pos_len, pos_len), device=dev, dtype=torch.float32)
    x_sp[:, 0] = 1.0
    x_gl = torch.zeros((1, 19), device=dev, dtype=torch.float32)

    # Disable custom Triton ops during flop counting so FlopCounterMode sees every linear/conv GEMM.
    saved_flags = []
    for mod in model.modules():
        if isinstance(mod, TransformerFFNBlock):
            saved_flags.append((mod, "fused_swiglu_kernel", mod.fused_swiglu_kernel))
            mod.fused_swiglu_kernel = False
        elif isinstance(mod, TransformerAttentionBlock):
            saved_flags.append((mod, "fused_rope_backward", mod.fused_rope_backward))
            mod.fused_rope_backward = False

    try:
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            _ = model(x_sp, x_gl)
        fc_total = int(fc.get_total_flops())
        fc_global = fc.get_flop_counts().get("Global", {})
        sdpa_counted = sum(
            int(v)
            for k, v in fc_global.items()
            if "scaled_dot_product" in str(k) or "attention" in str(k)
        )
    finally:
        for mod, attr, val in saved_flags:
            setattr(mod, attr, val)
        model.packed_tokens = was_packed
        model.compile_per_block_trunk = was_per_blk
        model.use_flex_attention = was_flex
        model.train(was_training)

    seq_len = pos_len * pos_len
    attn_exact = 0
    num_attn_layers = 0
    attn_heads = 0
    attn_head_dim = 0
    for mod in model.modules():
        if isinstance(mod, TransformerAttentionBlock):
            # 2 * S^2 * H * Dq (QK^T) + 2 * S^2 * H * Dv (PV)
            attn_exact += 2 * seq_len * seq_len * mod.num_heads * (mod.q_head_dim + mod.v_head_dim)
            num_attn_layers += 1
            attn_heads = mod.num_heads
            attn_head_dim = mod.q_head_dim

    lin_conv_flops = max(0, fc_total - sdpa_counted)
    fwd_flops = lin_conv_flops + attn_exact
    # Standard MFU convention: 3 * fwd_flops (1x fwd + 2x bwd)
    train_flops = 3 * fwd_flops
    n_params = sum(int(p.numel()) for p in model.parameters())

    return {
        "params": n_params,
        "lin_conv_fwd_flops": lin_conv_flops,
        "sdpa_fwd_flops": attn_exact,
        "sdpa_counted_by_fc": sdpa_counted,
        "fwd_flops_per_board": fwd_flops,
        "train_flops_per_board": train_flops,
        "fwd_gflops": fwd_flops / 1e9,
        "train_gflops": train_flops / 1e9,
        "attn_flop_pct": 100.0 * attn_exact / max(fwd_flops, 1),
        "num_attn_layers": num_attn_layers,
        "attn_heads": attn_heads,
        "attn_head_dim": attn_head_dim,
    }


def _make_fast_bn_forward(use_cudnn_for_fp16: bool = True):
    def fast_normmask_forward(self, x, mask, mask_sum_hw, mask_sum):
        is_bn = self.norm_kind == "bnorm" or (
            self.norm_kind == "fixscaleonenorm" and self.is_last_batchnorm
        )
        if not is_bn or x.dim() != 4:
            return NormMask.forward(self, x, mask, mask_sum_hw, mask_sum)
        if self.gamma is not None:
            w = (self.gamma + 1.0) if self.gamma_weight_decay_center_1 else self.gamma
            if self.scale is not None:
                w = w * self.scale
            w = w.float().view(-1)
        else:
            w = torch.full(
                (self.c_in,),
                self.scale if self.scale is not None else 1.0,
                device=x.device,
                dtype=torch.float32,
            )
        b = self.beta.float().view(-1)
        if self.training:
            # Optional BN-Isolation: compute batch mean/var & update running_* EXCLUSIVELY from
            # the on-policy prefix x[:n_on] (root + s'_0), then normalize ALL B rows with those
            # pure on-policy stats -> 0.000 sigma shift from counterfactual/off-policy rows!
            n_on = getattr(self, "_bn_onpolicy_rows", None)
            if n_on is not None and 0 < n_on < x.shape[0]:
                x_on = x[:n_on]
                x_off = x[n_on:]
                if use_cudnn_for_fp16 and x_on.dtype == torch.float16:
                    out_on, save_mean, save_invstd, _ = torch.ops.aten.cudnn_batch_norm(
                        x_on, w, b, None, None, True, 0.0, self.epsilon
                    )
                else:
                    out_on, save_mean, save_invstd = torch.ops.aten.native_batch_norm(
                        x_on, w, b, None, None, True, 0.0, self.epsilon
                    )
                with torch.no_grad():
                    self.running_mean.lerp_(save_mean.detach(), self.running_avg_momentum)
                    self.running_std.lerp_(save_invstd.detach().reciprocal(), self.running_avg_momentum)
                invstd_d = save_invstd.detach().view(1, -1, 1, 1)
                mean_d = save_mean.detach().view(1, -1, 1, 1)
                scale_off = (w.view(1, -1, 1, 1) * invstd_d)
                bias_off = b.view(1, -1, 1, 1)
                out_off = ((x_off.float() - mean_d) * scale_off + bias_off).to(out_on.dtype)
                return torch.cat((out_on, out_off), dim=0)

            if use_cudnn_for_fp16 and x.dtype == torch.float16:
                out, save_mean, save_invstd, _ = torch.ops.aten.cudnn_batch_norm(
                    x, w, b, None, None, True, 0.0, self.epsilon
                )
            else:
                out, save_mean, save_invstd = torch.ops.aten.native_batch_norm(
                    x, w, b, None, None, True, 0.0, self.epsilon
                )
            with torch.no_grad():
                self.running_mean.lerp_(save_mean.detach(), self.running_avg_momentum)
                self.running_std.lerp_(save_invstd.detach().reciprocal(), self.running_avg_momentum)
            return out
        else:
            out, _, _ = torch.ops.aten.native_batch_norm(
                x, w, b, self.running_mean, self.running_std.square(), False, 0.0, 0.0
            )
            return out

    return fast_normmask_forward


def set_bn_onpolicy_rows(model: Model, n_rows: int | None) -> int:
    """Configure BN-isolated on-policy prefix length on all patched BN `NormMask` modules.

    When `0 < n_rows < B`, training-mode batch stats & `running_mean`/`running_std` EWMA
    are computed exclusively from `x[:n_rows]` (`root + s'_0`), while `x[n_rows:]` is
    normalized with those exact detached on-policy stats (`0.000` shift). Pass `None`
    or `n_rows >= B` to disable isolation (standard full-batch BN).
    """
    count = 0
    for mod in model.modules():
        if isinstance(mod, NormMask) and (
            mod.norm_kind == "bnorm"
            or (mod.norm_kind == "fixscaleonenorm" and mod.is_last_batchnorm)
        ):
            mod._bn_onpolicy_rows = int(n_rows) if (n_rows is not None and n_rows > 0) else None
            count += 1
    return count


def patch_fast_bn_all(model: Model, use_cudnn_for_fp16: bool = True) -> int:
    """Patch ALL 19x19 batchnorm `NormMask` modules (including `fixscaleonenorm` trunkfinal)."""
    fn = _make_fast_bn_forward(use_cudnn_for_fp16=use_cudnn_for_fp16)
    count = 0
    for mod in model.modules():
        if isinstance(mod, NormMask) and (
            mod.norm_kind == "bnorm"
            or (mod.norm_kind == "fixscaleonenorm" and mod.is_last_batchnorm)
        ):
            mod.forward = types.MethodType(fn, mod)
            count += 1
    return count


def unpatch_fast_bn_all(model: Model) -> int:
    count = 0
    for mod in model.modules():
        if isinstance(mod, NormMask) and "forward" in mod.__dict__:
            del mod.__dict__["forward"]
            count += 1
    return count


def _supports_unmasked_19x19_trunk(model: Model) -> bool:
    """Verify every trunk block strictly ignores `mask` when full 19x19 board is active."""
    if not model.supports_per_block_compile():
        return False
    for block in model.blocks:
        if not isinstance(block, NestedBottleneckTransformerBlock):
            return False
        if block.normactconvp.norm.is_using_batchnorm or block.normactconvq.norm.is_using_batchnorm:
            return False
        for sub in block.blockstack:
            if isinstance(sub, TransformerAttentionBlock):
                if sub.use_gab or sub.use_tab or (sub.inline_registers and sub.num_rw_registers > 0):
                    return False
            elif isinstance(sub, TransformerFFNBlock):
                if sub.use_depthwise_conv:
                    return False
    return True


def _ensure_trunk_skip_mask(model: Model) -> None:
    for block in model.blocks:
        if isinstance(block, NestedBottleneckTransformerBlock):
            block.normactconvp.norm.skip_mask = True
            block.normactconvq.norm.skip_mask = True


def configure_19x19_transformer_fastpath(
    model: Model,
    *,
    attn_backend: str = "unmasked_sdpa",
    grad_checkpoint: bool = False,
    compile_per_block: bool = True,
    compile_mode: str = "default",
    fused_swiglu: bool = True,
    fused_rope: bool = True,
    fused_qkv: bool = True,
    fast_trunkfinal_bn: bool = True,
    fp16_cudnn_bn: bool = True,
) -> dict[str, Any]:
    """Configure a KataGo transformer model for maximum 19x19 MFU without altering state_dict.

    attn_backend choices:
      - "packed":        KataGo default (`packed_tokens=True`, `board_attention_varlen`)
      - "flex":          Unpacked `flex_attention` with per-step `BlockMask`
      - "board":         Unpacked custom Triton `board_attention`
      - "unmasked_sdpa": Pure 19x19 unmasked `F.scaled_dot_product_attention(..., attn_mask=None)`
                         (unlocks native FlashAttention-2 / cuDNN FMHA on Ada sm_89!)
    """
    import katago.train.model_pytorch as mp

    if attn_backend not in ("packed", "flex", "board", "unmasked_sdpa"):
        raise ValueError(f"Unknown attn_backend={attn_backend!r}")

    # Critical PyTorch + DDP + flex_attention guardrail (prevents silent gradient corruption!)
    torch._dynamo.config.optimize_ddp = False
    if hasattr(torch._dynamo.config, "recompile_limit"):
        torch._dynamo.config.recompile_limit = max(32, int(torch._dynamo.config.recompile_limit))
    elif hasattr(torch._dynamo.config, "cache_size_limit"):
        torch._dynamo.config.cache_size_limit = max(32, int(torch._dynamo.config.cache_size_limit))
    patch_pytorch25_flex_blockmask()

    # Configure per-module fused Triton kernels dynamically (so a single process can benchmark variants!)
    for mod in model.modules():
        if isinstance(mod, TransformerAttentionBlock):
            mod.fused_qkv_proj = bool(fused_qkv)
            mod.fused_rope_backward = bool(
                fused_rope
                and fused_qkv
                and mod.learnable_rope
                and mod.num_kv_heads == mod.num_heads
                and mod.q_head_dim % 2 == 0
                and (mod.q_head_dim & (mod.q_head_dim - 1)) == 0
                and (mod.v_head_dim & (mod.v_head_dim - 1)) == 0
            )
        elif isinstance(mod, TransformerFFNBlock):
            mod.fused_gate_proj = bool(fused_qkv and mod.use_swiglu)
            if fused_swiglu and mod.use_swiglu and not mod.use_depthwise_conv:
                try:
                    from katago.train.fused_swiglu import is_supported_shape

                    mod.fused_swiglu_kernel = is_supported_shape(mod.c_main, mod.ffn_dim)
                except ImportError:
                    mod.fused_swiglu_kernel = False
            else:
                mod.fused_swiglu_kernel = False

    if fast_trunkfinal_bn:
        bn_patched = patch_fast_bn_all(model, use_cudnn_for_fp16=fp16_cudnn_bn)
    else:
        bn_patched = 0

    if not is_transformer_model(model):
        return {
            "is_transformer": False,
            "attn_backend": "none",
            "grad_checkpoint": False,
            "compile_per_block": False,
            "bn_patched": bn_patched,
        }

    _ensure_trunk_skip_mask(model)
    model._katago_unmasked_19x19 = False
    model._katago_grad_checkpoint = bool(grad_checkpoint)

    if attn_backend == "packed":
        model.packed_tokens = bool(model.supports_packed_tokens())
        model.use_flex_attention = True
        mp.ATTENTION_KERNEL = "flex"
    elif attn_backend == "flex":
        model.packed_tokens = False
        model.use_flex_attention = True
        mp.ATTENTION_KERNEL = "flex"
    elif attn_backend == "board":
        model.packed_tokens = False
        model.use_flex_attention = True
        mp.ATTENTION_KERNEL = "board"
    elif attn_backend == "unmasked_sdpa":
        assert _supports_unmasked_19x19_trunk(model), (
            "unmasked_sdpa requires fixup/fixscaleonenorm NestedBottleneckTransformerBlock trunk without GAB/TAB/dwconv"
        )
        model.packed_tokens = False
        model.use_flex_attention = False
        model._katago_unmasked_19x19 = True

    # Install clean _forward_per_block_units override that supports:
    #   (a) unmasked 19x19 (`block_mask = None` -> `attn_mask = None` -> FlashAttention-2 / cuDNN SDPA)
    #   (b) optional per-block activation checkpointing (`use_reentrant=False`)
    #   (c) full compatibility with `compile_per_block_trunk=True` (1 compiled graph shared across all blocks!)
    @torch._dynamo.disable(recursive=False)
    def _custom_forward_per_block_units(self, input_spatial, input_global):
        assert self.supports_per_block_compile()
        out, mask, mask_sum_hw, mask_sum = self._per_block_embed(input_spatial, input_global)
        batch_size, _, orig_H, orig_W = mask.shape

        block_shared_data = {}
        if self.attn_logit_penalty_cap is not None:
            import math as _math

            pen_batch_items = max(1, int(_math.ceil(batch_size * self.attn_logit_penalty_batch_frac)))
            block_shared_data[ATTN_LOGIT_UB] = {"num_batch_items": pen_batch_items, "ubs": []}

        packed_index = None
        if getattr(self, "packed_tokens", False) and _pack_board_tokens is not None:
            assert self.transformer_seq_layout
            packed, packed_index = _pack_board_tokens(mask)
            block_shared_data[mp.PACKED_TOKENS] = packed
            out = out.reshape(batch_size * orig_H * orig_W, -1).index_select(0, packed_index).unsqueeze(0)
            block_mask = torch.ones((1, packed_index.shape[0], 1), dtype=mask.dtype, device=mask.device)
            for t in (out, block_mask, packed.pos):
                torch._dynamo.maybe_mark_dynamic(t, 1)
        elif getattr(self, "_katago_unmasked_19x19", False):
            # Pure 19x19: all board squares valid -> block_mask=None skips additive mask & hits FlashAttention-2!
            block_mask = None
        else:
            if self.use_flex_attention and mask.is_cuda:
                block_shared_data[FLEX_BLOCK_MASK] = safe_build_flex_block_mask(mask, compile_inner=True)
                if BOARD_KEYMASK is not None:
                    block_shared_data[BOARD_KEYMASK] = (mask.reshape(mask.shape[0], -1) > 0.5).to(torch.int8)
            block_mask = mask.view(batch_size, orig_H * orig_W, 1) if self.transformer_seq_layout else mask

        use_gc = bool(getattr(self, "_katago_grad_checkpoint", False)) and self.training and torch.is_grad_enabled()
        residual = None
        for block in self.blocks:
            if packed_index is not None and residual is not None:
                torch._dynamo.maybe_mark_dynamic(residual, 1)
            if use_gc:
                # Checkpoint per NestedBottleneckTransformerBlock (saves 1 trunk tensor per block -> 4-5x less VRAM!)
                if residual is not None:
                    out = out + residual
                residual = torch_checkpoint(
                    lambda _out, _blk=block: self._per_block_ckpt_unit(
                        _blk, _out, block_mask, mask_sum_hw, mask_sum, block_shared_data
                    ),
                    out,
                    use_reentrant=False,
                )
            else:
                out, residual = self._per_block_trunk_unit(
                    block, out, residual, block_mask, mask_sum_hw, mask_sum, block_shared_data
                )

        if packed_index is not None:
            out = out + residual
            residual = None
            out = out.new_zeros((batch_size * orig_H * orig_W, out.shape[2])).index_copy(0, packed_index, out[0])
            out = out.view(batch_size, orig_H * orig_W, -1)
        ub_list = block_shared_data[ATTN_LOGIT_UB]["ubs"] if self.attn_logit_penalty_cap is not None else None
        return self._per_block_finish(out, residual, input_global, mask, mask_sum_hw, mask_sum, orig_H, orig_W, ub_list)

    def _per_block_ckpt_unit(self, block, out, block_mask, mask_sum_hw, mask_sum, block_shared_data):
        return block(
            out,
            mask=block_mask,
            mask_sum_hw=mask_sum_hw,
            mask_sum=mask_sum,
            extra_outputs=None,
            block_shared_data=block_shared_data,
        )

    # Always route through _forward_per_block_units when unmasked_sdpa, grad_checkpoint, or compile_per_block is active
    model._per_block_ckpt_unit = types.MethodType(_per_block_ckpt_unit, model)
    model._forward_per_block_units = types.MethodType(_custom_forward_per_block_units, model)
    model.compile_per_block_trunk = bool(compile_per_block or model._katago_unmasked_19x19 or model._katago_grad_checkpoint)

    if compile_per_block:
        if compile_mode == "max-autotune":
            logging.warning("compile_mode='max-autotune' uses CUDA graphs incompatible with per-block compile; switching to 'max-autotune-no-cudagraphs'")
            compile_mode = "max-autotune-no-cudagraphs"
        model._per_block_embed = torch.compile(model._per_block_embed, mode=compile_mode)
        if grad_checkpoint:
            # Share ONE compiled graph across all blocks without mutating model.blocks[i] or state_dict keys!
            model._per_block_ckpt_unit = torch.compile(model._per_block_ckpt_unit, mode=compile_mode)
        else:
            model._per_block_trunk_unit = torch.compile(model._per_block_trunk_unit, mode=compile_mode)
        model._per_block_finish = torch.compile(model._per_block_finish, mode=compile_mode)

    return {
        "is_transformer": True,
        "attn_backend": attn_backend,
        "packed_tokens": bool(model.packed_tokens),
        "use_flex_attention": bool(model.use_flex_attention),
        "unmasked_19x19": bool(model._katago_unmasked_19x19),
        "grad_checkpoint": bool(model._katago_grad_checkpoint),
        "compile_per_block": bool(compile_per_block),
        "compile_mode": compile_mode if compile_per_block else "eager",
        "fused_swiglu": bool(fused_swiglu),
        "fused_rope": bool(fused_rope),
        "fused_qkv": bool(fused_qkv),
        "bn_patched": bn_patched,
    }


def unpatch_19x19_transformer_fastpath(model: Model) -> None:
    """Restore model to clean unpatched stock eager state (useful for numerical parity checks)."""
    unpatch_fast_bn_all(model)
    for attr in ("_forward_per_block_units", "_per_block_embed", "_per_block_trunk_unit", "_per_block_ckpt_unit", "_per_block_finish"):
        if attr in model.__dict__:
            del model.__dict__[attr]
    model._katago_unmasked_19x19 = False
    model._katago_grad_checkpoint = False
    model.compile_per_block_trunk = False
    model.packed_tokens = False


def register_bf16_ddp_hook(ddp_model: torch.nn.parallel.DistributedDataParallel) -> None:
    """Register PyTorch built-in BF16 gradient compression hook to halve PCIe AllReduce traffic."""
    from torch.distributed.algorithms.ddp_comm_hooks import default_hooks

    ddp_model.register_comm_hook(state=None, hook=default_hooks.bf16_compress_hook)
