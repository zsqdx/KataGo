#!/usr/bin/env python3
"""Shared fake-quantization primitives, layer classification, calibration, and diagnostics
for KataGo transformer/bottleneck architectures (e.g. b10c384h6nbttflrsqkn-fson-silu).

Math matches the reference quantization study in `quant_sim.py` / `quant_qat.py` exactly:
- E4M3FN rounding (max 448, 3 mantissa bits, subnormal step 2^-9), using fast native
  `torch.float8_e4m3fn` casts on CUDA/CPU when supported and an exact software fallback
  on backends without FP8 dtype support.
- NVFP4 16-element block quantization (E2M1 grid [0, 0.5, 1, 1.5, 2, 3, 4, 6] with E4M3
  block scales rounded up relative to the tensor's largest block scale), using cached
  per-device lookup tables for zero per-forward allocations.
- Per-output-row weight quantization ("fp8", "fp4", int bits, "t" ternary).
- Static FP8 ("fp8"), dynamic per-token FP8 ("fp8_dyn"), dynamic NVFP4 ("fp4"), and
  MSE-optimal histogram-calibrated symmetric integer activation quantization.
- Clean Straight-Through Estimator (STE) autograd pass-through (`torch.compile`-friendly,
  zero extra saved activations, bit-exact BF16/FP32 forward outputs).
"""

from __future__ import annotations

import logging
import math
import os
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# All model_pytorch.py / data_processing_pytorch.py fusion toggles that can bypass
# `nn.Linear.forward` or 1x1 `nn.Conv2d.forward` inside `blocks.*`.
# Must be set to "0" BEFORE importing `katago.train.model_pytorch`.
FUSED_LINEAR_DISABLE_ENV: Dict[str, str] = {
    # Attention Q/K/V concat GEMM and FFN SwiGLU gate+up concat GEMM
    "KATAGO_FUSED_QKV_PROJ": "0",
    "KATAGO_FUSED_GATE_PROJ": "0",
    # Fused Triton / PTX dual-GEMM SwiGLU kernels
    "KATAGO_FUSED_SWIGLU_KERNEL": "0",
    "KATAGO_PTX_SWIGLU": "0",
    # Custom Blackwell/Hopper PTX kernels (including fused RoPE+Attn reading qkv directly)
    "KATAGO_PTX_KERNELS": "0",
    "KATAGO_PTX_FUSED_ROPE_ATTN": "0",
    # Fused QKV+RoPE Triton kernels
    "KATAGO_FUSED_ROPE_BACKWARD": "0",
    # Residual addmm fusion bypassing out_proj.forward / ffn_linear2.forward
    "KATAGO_ADDMM_RESIDUAL": "0",
    # Packed-token & 3D NSC sequence trunk layouts: in 3D layout NormActConv.forward
    # calls F.linear(out, self.conv.weight.reshape(...)), bypassing 1x1 conv.forward!
    "KATAGO_PACKED_TOKENS": "0",
    "KATAGO_TRANSFORMER_NHWC": "0",
    # Varlen FA2 (depends on packed tokens, disable defensively)
    "KATAGO_VARLEN_FA2": "0",
}

KINDS: Tuple[str, ...] = ("qk", "v", "out", "ffn_up", "ffn_down", "bneck")
NBINS: int = 4096

FP4_GRID_VALS: Tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
FP4_MIDS_VALS: Tuple[float, ...] = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)

SUPPORTED_MODES: Tuple[str, ...] = (
    "control",
    "fp8",
    "fp8_dyn",
    "fp4ffn",
    "fp4ffn_static",
    "fp4mix",
    "fp4",
    "int8",
    "int8_keep_sens",
)

_HAS_NATIVE_FP8: bool = hasattr(torch, "float8_e4m3fn")
_FP4_TABLES_CACHE: Dict[torch.device, Tuple[torch.Tensor, torch.Tensor]] = {}

_LINEAR_KIND_MAP: Dict[str, str] = {
    "q_proj": "qk",
    "k_proj": "qk",
    "v_proj": "v",
    "out_proj": "out",
    "ffn_linear1": "ffn_up",
    "ffn_linear_gate": "ffn_up",
    "ffn_linear2": "ffn_down",
}


def disable_fused_linear_paths(disable_flex_attention: bool = True) -> None:
    """Force all KataGo fused linear / 1x1-conv bypass flags to '0'.

    Must be called BEFORE importing `katago.train.model_pytorch` (and before any
    `KATAGO_PERF_CONFIG` lookup reads them), so that every `blocks.*` linear and
    1x1 bottleneck convolution runs through its `nn.Module.forward` wrapper while
    still permitting `torch.compile` and BF16 autocast.
    """
    if "katago.train.model_pytorch" in sys.modules:
        logging.warning(
            "katago.train.model_pytorch was already imported before disable_fused_linear_paths(); "
            "module-level fusion flags may already be latched!"
        )
    for key, val in FUSED_LINEAR_DISABLE_ENV.items():
        os.environ[key] = val
    if disable_flex_attention:
        # Default to SDPA (overrides KATAGO_PERF_CONFIG unless explicitly set in env)
        os.environ.setdefault("KATAGO_FLEX_ATTENTION", "0")


def get_fp4_tables(device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return cached per-device (FP4_GRID, FP4_MIDS) float32 tensors with zero per-step allocs."""
    tables = _FP4_TABLES_CACHE.get(device)
    if tables is None:
        grid = torch.tensor(FP4_GRID_VALS, dtype=torch.float32, device=device)
        mids = torch.tensor(FP4_MIDS_VALS, dtype=torch.float32, device=device)
        tables = (grid, mids)
        _FP4_TABLES_CACHE[device] = tables
    return tables


def kind_of(name: str, mod: nn.Module) -> Optional[str]:
    """Classify a `blocks.*` linear or 1x1 bottleneck conv layer for quantization.

    Attention dot products, norms, QK-Norm, RoPE, trunk-final BN, stem, and heads
    return None and remain in full precision.
    """
    if not name.startswith("blocks."):
        return None
    if isinstance(mod, nn.Linear):
        last = name.rsplit(".", 1)[-1]
        return _LINEAR_KIND_MAP.get(last)
    if isinstance(mod, nn.Conv2d) and tuple(mod.kernel_size) == (1, 1):
        return "bneck"
    return None


def qmax_of(bits: Any) -> int:
    return 1 if bits == "t" else (1 << (int(bits) - 1)) - 1


def e4m3_round_software(y: torch.Tensor) -> torch.Tensor:
    """Exact software OCP E4M3FN rounding (max 448, 3 mantissa bits, subnormal step 2^-9)."""
    yf = y.float()
    a = yf.abs().clamp(max=448.0)
    e = torch.floor(torch.log2(a.clamp(min=2.0 ** -9))).clamp(min=-6.0, max=8.0)
    step = torch.pow(2.0, e - 3.0)
    out = torch.sign(yf) * (torch.round(a / step) * step).clamp(max=448.0)
    return out.to(y.dtype)


def e4m3_round(y: torch.Tensor) -> torch.Tensor:
    """Round `y` to the OCP FP8 E4M3FN grid (max 448, 3 mantissa bits, subnormal step 2^-9).

    Uses fast native `torch.float8_e4m3fn` conversion on CUDA/CPU when supported,
    falling back to `e4m3_round_software` on devices where float8_e4m3fn is unsupported
    (e.g. Apple MPS). Numerically bit-exact with `e4m3_round_software` (`max_diff == 0.0`).
    """
    if _HAS_NATIVE_FP8 and y.device.type in ("cuda", "cpu"):
        return y.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).to(y.dtype)
    return e4m3_round_software(y)


def nvfp4_blocks(x: torch.Tensor, dim: int, block: int = 16) -> torch.Tensor:
    """Exact NVFP4 16-element block quantization along `dim`.

    Matches `quant_sim.py:fp4_blocks` identically:
    - Partition `dim` into contiguous blocks of `block` (=16) elements.
    - Per-block scale = amax / 6.0, stored in E4M3 relative to tensor top scale and rounded up
      by 1 E4M3 ULP whenever `e4m3_round(rel) < rel`.
    - Values rounded to the E2M1 magnitude grid [0, 0.5, 1, 1.5, 2, 3, 4, 6] * sign(x) * scale.
    """
    xf = x.float().movedim(dim, -1).contiguous()
    shp = xf.shape
    if shp[-1] % block != 0:
        raise ValueError(
            f"nvfp4_blocks: size along dim={dim} ({shp[-1]}) is not divisible by block={block} "
            f"(tensor shape={tuple(x.shape)})"
        )
    xb = xf.reshape(*shp[:-1], shp[-1] // block, block)
    amax = xb.abs().amax(dim=-1, keepdim=True)
    scale = amax / 6.0
    # Per-block scale stored as E4M3 relative to the tensor's largest scale; round up.
    top = scale.amax().clamp(min=1e-30)
    rel = scale / top * 448.0
    rel_q = e4m3_round(rel)
    ulp = torch.pow(
        2.0,
        torch.floor(torch.log2(rel.clamp(min=2.0 ** -9))).clamp(min=-6.0, max=8.0) - 3.0,
    )
    rel_q = torch.where(rel_q < rel, rel_q + ulp, rel_q).clamp(max=448.0)
    scale = (rel_q / 448.0 * top).clamp(min=1e-30)
    y = (xb.abs() / scale).clamp(max=6.0)
    grid, mids = get_fp4_tables(x.device)
    q = grid[torch.bucketize(y, mids)] * torch.sign(xb) * scale
    return q.reshape(shp).movedim(-1, dim).to(x.dtype)


def quant_weight(w: torch.Tensor, bits: Any) -> torch.Tensor:
    """Quantize and dequantize weight tensor per output row (`dim=0`)."""
    w2 = w.reshape(w.shape[0], -1).float()
    if bits == "fp4":
        return nvfp4_blocks(w2, dim=1).reshape(w.shape).to(w.dtype)
    if bits == "fp8":
        s = w2.abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / 448.0
        return (e4m3_round(w2 / s) * s).reshape(w.shape).to(w.dtype)
    if bits == "t":
        # Ternary Weight Networks: threshold 0.7 * mean |w|, one scale alpha per output row.
        thr = 0.7 * w2.abs().mean(dim=1, keepdim=True)
        mask = (w2.abs() > thr).float()
        alpha = (w2.abs() * mask).sum(dim=1, keepdim=True) / mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        return (torch.sign(w2) * mask * alpha).reshape(w.shape).to(w.dtype)
    nbits = int(bits)
    qm = qmax_of(nbits)
    amax = w2.abs().amax(dim=1, keepdim=True).clamp(min=1e-12)
    if nbits >= 8:
        s = amax / qm
        return (torch.clamp(torch.round(w2 / s), -qm, qm) * s).reshape(w.shape).to(w.dtype)
    best: Optional[torch.Tensor] = None
    best_err: Optional[torch.Tensor] = None
    for frac in (1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5, 0.45, 0.4, 0.35, 0.3):
        s = amax * frac / qm
        q = torch.clamp(torch.round(w2 / s), -qm, qm) * s
        err = ((q - w2) ** 2).sum(dim=1, keepdim=True)
        if best is None:
            best, best_err = q, err
        else:
            better = err < best_err
            best = torch.where(better, q, best)
            best_err = torch.where(better, err, best_err)
    assert best is not None
    return best.reshape(w.shape).to(w.dtype)


def quant_activation(
    x: torch.Tensor,
    ab: Any,
    dim: int,
    amax: Optional[float] = None,
    clip: Optional[float] = None,
) -> torch.Tensor:
    """Quantize and dequantize activation tensor.

    Supported `ab` specs:
    - None: passthrough
    - "fp4": dynamic 16-element NVFP4 block quantization along `dim`
    - "fp8": static calibrated per-tensor E4M3 (`scale = amax / 448.0`)
    - "fp8_dyn": dynamic per-token / per-row E4M3 along reduction `dim`
    - int (e.g. 8): calibrated MSE-optimal symmetric INT clip
    """
    if ab is None:
        return x
    if ab == "fp4":
        return nvfp4_blocks(x, dim=dim)
    if ab == "fp8":
        if amax is None:
            raise ValueError("Static 'fp8' activation quantization requires calibrated `amax`")
        sc = max(float(amax), 1e-12) / 448.0
        return (e4m3_round(x.float() / sc) * sc).to(x.dtype)
    if ab == "fp8_dyn":
        xf = x.float()
        sc = xf.abs().amax(dim=dim, keepdim=True).clamp(min=1e-12) / 448.0
        return (e4m3_round(xf / sc) * sc).to(x.dtype)
    if clip is None:
        raise ValueError(f"Static integer activation quantization (bits={ab!r}) requires calibrated `clip`")
    qm = qmax_of(ab)
    s = max(float(clip), 1e-12) / qm
    return (torch.clamp(torch.round(x.float() / s), -qm, qm) * s).to(x.dtype)


def q_grad(g: torch.Tensor, mode: str, dim: int) -> torch.Tensor:
    """Round a backward gradient tensor to E4M3FN.

    - "tensor": single per-tensor scale (`amax / 448.0`)
    - "row": power-of-two per-token scale along `dim` (MXFP8-style)
    """
    gf = g.float()
    if mode == "tensor":
        s = gf.abs().amax().clamp(min=1e-30) / 448.0
    elif mode == "row":
        a = gf.abs().amax(dim=dim, keepdim=True).clamp(min=1e-30)
        s = torch.pow(2.0, torch.ceil(torch.log2(a / 448.0)))
    else:
        raise ValueError(f"Unknown gradient quantization mode: {mode!r}")
    return (e4m3_round(gf / s) * s).to(g.dtype)


def best_clip(hist: torch.Tensor, amax: float, bits: Any) -> float:
    """Choose clip `c` in (0, amax] minimising expected squared quantization error from a |x| histogram."""
    amax_f = float(amax)
    if amax_f <= 0.0:
        return 1e-12
    qm = qmax_of(bits)
    # Run tiny 200-step search on CPU float64 to avoid per-step GPU syncs while matching quant_sim.py exactly.
    h = hist.detach().to(device="cpu", dtype=torch.float64)
    centers = (torch.arange(NBINS, dtype=torch.float64) + 0.5) * (amax_f / NBINS)
    best_c = amax_f
    best_e: Optional[float] = None
    for i in range(1, 201):
        c = amax_f * i / 200.0
        step = c / qm
        inside = centers <= c
        e = float((h[inside].sum() * (step * step / 12.0) + (h[~inside] * (centers[~inside] - c) ** 2).sum()).item())
        if best_e is None or e < best_e:
            best_c, best_e = c, e
    return max(best_c, 1e-12)


def all_kinds(wb: Any, ab: Any, kinds: Iterable[str] = KINDS) -> Dict[str, Tuple[Any, Any]]:
    return {k: (wb, ab) for k in kinds}


def mode_cfg(mode: str) -> Dict[str, Tuple[Any, Any]]:
    """Map a named quantization mode to `{kind: (weight_bits, act_bits)}`."""
    if mode == "control":
        return {}
    if mode == "fp8":
        return all_kinds("fp8", "fp8")
    if mode == "fp8_dyn":
        return all_kinds("fp8", "fp8_dyn")
    if mode == "fp4ffn":
        cfg = all_kinds("fp8", "fp8_dyn")
        cfg["ffn_up"] = ("fp4", "fp4")
        cfg["ffn_down"] = ("fp4", "fp4")
        return cfg
    if mode == "fp4ffn_static":
        cfg = all_kinds("fp8", "fp8")
        cfg["ffn_up"] = ("fp4", "fp4")
        cfg["ffn_down"] = ("fp4", "fp4")
        return cfg
    if mode == "fp4mix":
        cfg = all_kinds("fp4", "fp4")
        cfg["bneck"] = ("fp8", "fp8_dyn")
        return cfg
    if mode == "fp4":
        return all_kinds("fp4", "fp4")
    if mode == "int8":
        return all_kinds(8, 8)
    if mode == "int8_keep_sens":
        cfg = all_kinds(8, 8)
        cfg["ffn_down"] = (8, None)
        cfg["bneck"] = (8, None)
        return cfg
    raise ValueError(f"Unknown quantization mode {mode!r}; expected one of {SUPPORTED_MODES}")


def cfg_calibration_requirements(cfg: Dict[str, Tuple[Any, Any]]) -> Tuple[bool, bool]:
    """Return `(needs_max, needs_hist)` for a quantization config dict."""
    needs_max = False
    needs_hist = False
    for _, ab in cfg.values():
        if ab == "fp8":
            needs_max = True
        elif isinstance(ab, int):
            needs_max = True
            needs_hist = True
    return needs_max, needs_hist


class _STEReplace(torch.autograd.Function):
    """Bit-exact straight-through estimator: returns `quant` in forward, passes grad directly to `orig`."""

    @staticmethod
    def forward(ctx, orig: torch.Tensor, quant: torch.Tensor) -> torch.Tensor:
        return quant

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor) -> Tuple[torch.Tensor, None]:
        return grad_out, None


class _GradQuantSTE(torch.autograd.Function):
    """Identity forward; rounds incoming backward gradient to E4M3FN."""

    @staticmethod
    def forward(ctx, y: torch.Tensor, mode: str, dim: int) -> torch.Tensor:
        ctx.mode = mode
        ctx.dim = dim
        return y

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor) -> Tuple[torch.Tensor, None, None]:
        return q_grad(grad_out, ctx.mode, ctx.dim), None, None


class QuantState:
    """Mutable runtime state shared by all quantization-wrapped layers of a model."""

    def __init__(self) -> None:
        self.cfg: Dict[str, Tuple[Any, Any]] = {}
        self.mode: str = "run"  # "max" | "hist" | "run"
        self.amax: Dict[str, float] = {}
        self.hist: Dict[str, torch.Tensor] = {}
        self.clip: Dict[Tuple[str, Any], float] = {}
        self.wcache: Dict[Tuple[str, Any], torch.Tensor] = {}
        self.kind: Dict[str, str] = {}
        self.ste: bool = False
        self.gq: Optional[str] = None  # None | "tensor" | "row"
        self.count_calls: bool = False
        self.call_counts: Dict[str, int] = {}

    def clear_wcache(self) -> None:
        self.wcache.clear()

    def reset_calibration(self) -> None:
        self.amax.clear()
        self.hist.clear()
        self.clip.clear()
        self.wcache.clear()

    def reset_call_counts(self) -> None:
        self.call_counts.clear()

    def precompute_clips(self, cfgs: Sequence[Dict[str, Tuple[Any, Any]]]) -> None:
        """Eagerly compute `best_clip` for every static integer activation bitwidth in `cfgs`.

        Calling this before `torch.compile` avoids lazy dict mutations inside compiled forwards.
        """
        needed_bits_by_kind: Dict[str, set] = {}
        for cfg in cfgs:
            for k, (_, ab) in cfg.items():
                if isinstance(ab, int):
                    needed_bits_by_kind.setdefault(k, set()).add(ab)
        for name, k in self.kind.items():
            bits_set = needed_bits_by_kind.get(k)
            if not bits_set:
                continue
            amax = self.amax.get(name)
            hist = self.hist.get(name)
            if amax is None or hist is None:
                continue
            for ab in sorted(bits_set):
                key = (name, ab)
                if key not in self.clip:
                    self.clip[key] = best_clip(hist, amax, ab)

    def export_calibration(self) -> Dict[str, Any]:
        """Serialize scalar calibration stats (amax & precomputed clips) for DDP broadcast."""
        return {
            "amax": dict(self.amax),
            "clip": {f"{n}::{b}": float(c) for (n, b), c in self.clip.items()},
        }

    def import_calibration(self, payload: Dict[str, Any]) -> None:
        """Load scalar calibration stats broadcast from rank 0."""
        self.amax = {str(k): float(v) for k, v in payload.get("amax", {}).items()}
        self.clip = {}
        for kb, val in payload.get("clip", {}).items():
            name, b_str = kb.rsplit("::", 1)
            ab: Any = int(b_str) if b_str.lstrip("-").isdigit() else b_str
            self.clip[(name, ab)] = float(val)


def _wrap_single_module(mod: nn.Module, name: str, kind: str, st: QuantState) -> None:
    orig = getattr(mod, "_quant_orig_forward", mod.forward)
    mod._quant_orig_forward = orig
    is_linear = isinstance(mod, nn.Linear)
    reduce_dim = -1 if is_linear else 1

    def fwd(x: torch.Tensor) -> torch.Tensor:
        if st.count_calls:
            st.call_counts[name] = st.call_counts.get(name, 0) + 1
        if st.mode == "max":
            cur = float(x.detach().abs().max().item())
            prev = st.amax.get(name, 0.0)
            if cur > prev or name not in st.amax:
                st.amax[name] = cur
            return orig(x)
        if st.mode == "hist":
            hi = max(st.amax.get(name, 0.0), 1e-12)
            x_abs = x.detach().abs().float().reshape(-1)
            if x_abs.device.type not in ("cuda", "cpu"):
                x_abs = x_abs.cpu()
            hh = torch.histc(x_abs, bins=NBINS, min=0.0, max=hi).double()
            prev_h = st.hist.get(name)
            st.hist[name] = hh if prev_h is None else (prev_h + hh)
            return orig(x)

        cfg = st.cfg.get(kind)
        if cfg is None:
            return orig(x)
        wb, ab = cfg

        if ab is not None:
            amax_val = st.amax.get(name) if ab == "fp8" else None
            clip_val: Optional[float] = None
            if isinstance(ab, int):
                ckey = (name, ab)
                clip_val = st.clip.get(ckey)
                if clip_val is None:
                    clip_val = best_clip(st.hist[name], st.amax[name], ab)
                    st.clip[ckey] = clip_val
            # Compute quantized value without building a wasted autograd graph through rounding.
            x_q = quant_activation(x.detach(), ab, dim=reduce_dim, amax=amax_val, clip=clip_val)
            if st.ste and x.requires_grad:
                x = _STEReplace.apply(x, x_q)
            else:
                x = x_q

        w = mod.weight
        if wb is not None:
            if st.ste:
                w_q = quant_weight(w.detach(), wb)
                if w.requires_grad:
                    w = _STEReplace.apply(w, w_q)
                else:
                    w = w_q
            else:
                wkey = (name, wb)
                w_cached = st.wcache.get(wkey)
                if w_cached is None or w_cached.device != w.device or w_cached.dtype != w.dtype:
                    w_cached = quant_weight(w.detach(), wb)
                    st.wcache[wkey] = w_cached
                w = w_cached

        if is_linear:
            y = F.linear(x, w, mod.bias)
        else:
            y = F.conv2d(x, w, mod.bias, stride=mod.stride, padding=0, dilation=mod.dilation, groups=mod.groups)

        if st.ste and st.gq is not None and y.requires_grad:
            y = _GradQuantSTE.apply(y, st.gq, reduce_dim)
        return y

    mod.forward = fwd  # type: ignore[assignment]


def wrap_model_for_quant(model: nn.Module, state: QuantState) -> Dict[str, int]:
    """Wrap every eligible `blocks.*` linear and 1x1 conv module in `model`.

    Does NOT add any parameters or buffers to `model`, keeping `model.state_dict()`
    bit-for-bit compatible with standard KataGo checkpoints and exporters.
    Returns `{kind: count}` of wrapped layers.
    """
    state.kind.clear()
    found: Dict[str, int] = {}
    first_param = next(model.parameters(), None)
    if first_param is not None:
        get_fp4_tables(first_param.device)

    for name, mod in model.named_modules():
        k = kind_of(name, mod)
        if k is not None:
            _wrap_single_module(mod, name, k, state)
            state.kind[name] = k
            found[k] = found.get(k, 0) + 1
    return found


def unwrap_model_for_quant(model: nn.Module) -> int:
    """Restore original `mod.forward` on all wrapped modules in `model`. Returns restored count."""
    restored = 0
    for _, mod in model.named_modules():
        orig = getattr(mod, "_quant_orig_forward", None)
        if orig is not None:
            mod.forward = orig  # type: ignore[assignment]
            delattr(mod, "_quant_orig_forward")
            restored += 1
    return restored


def verify_all_wrapped_layers_called(state: QuantState) -> Tuple[int, int, List[str]]:
    """Check that every wrapped layer in `state.kind` executed at least once.

    Returns `(fired_count, total_count, missing_layer_names)`.
    """
    missing = [name for name in state.kind if state.call_counts.get(name, 0) < 1]
    total = len(state.kind)
    return total - len(missing), total, missing


def count_dead_ffn_channels(
    model: nn.Module,
    abs_tol: float = 1e-15,
    near_dead_tol: float = 1e-6,
) -> Dict[str, Any]:
    """Count dead and near-dead FFN hidden channels across all transformer FFN blocks.

    `abs_tol=1e-15` matches `export_model_pytorch.py:DEAD_FFN_CHANNEL_MAX_ABS` exactly:
    a channel is dead when its `ffn_linear1` row, `ffn_linear2` column, and (for SwiGLU)
    `ffn_linear_gate` row all have max absolute value `< abs_tol`.
    """
    total_channels = 0
    total_dead = 0
    total_near_dead = 0
    per_block: List[Dict[str, Any]] = []

    with torch.no_grad():
        for name, mod in model.named_modules():
            if not (hasattr(mod, "ffn_linear1") and hasattr(mod, "ffn_linear2")):
                continue
            w1 = mod.ffn_linear1.weight.detach()
            w2 = mod.ffn_linear2.weight.detach()
            max_abs = torch.maximum(w1.abs().amax(dim=1), w2.abs().amax(dim=0))
            if getattr(mod, "use_swiglu", False) and hasattr(mod, "ffn_linear_gate"):
                wg = mod.ffn_linear_gate.weight.detach()
                max_abs = torch.maximum(max_abs, wg.abs().amax(dim=1))
            n_ch = int(max_abs.numel())
            n_dead = int((max_abs < abs_tol).sum().item())
            n_near = int((max_abs < near_dead_tol).sum().item())
            total_channels += n_ch
            total_dead += n_dead
            total_near_dead += n_near
            per_block.append(
                {
                    "name": name,
                    "channels": n_ch,
                    "dead": n_dead,
                    "near_dead": n_near,
                    "min_ch_max_abs": float(max_abs.min().item()) if n_ch > 0 else 0.0,
                    "max_ch_max_abs": float(max_abs.max().item()) if n_ch > 0 else 0.0,
                }
            )

    return {
        "num_ffn_blocks": len(per_block),
        "total_channels": total_channels,
        "dead_channels": total_dead,
        "dead_frac": (total_dead / total_channels) if total_channels > 0 else 0.0,
        "near_dead_channels": total_near_dead,
        "near_dead_frac": (total_near_dead / total_channels) if total_channels > 0 else 0.0,
        "abs_tol": abs_tol,
        "near_dead_tol": near_dead_tol,
        "per_block": per_block,
    }


def summarize_activation_stats(state: QuantState) -> Dict[str, Dict[str, Any]]:
    """Summarize calibrated max activation magnitudes and INT8 outlier ratios per layer kind."""
    by_kind: Dict[str, List[Tuple[str, float]]] = {}
    for name, k in state.kind.items():
        if name in state.amax:
            by_kind.setdefault(k, []).append((name, float(state.amax[name])))

    summary: Dict[str, Dict[str, Any]] = {}
    for k in KINDS:
        items = by_kind.get(k)
        if not items:
            continue
        vals = sorted(v for _, v in items)
        max_name, max_val = max(items, key=lambda kv: kv[1])
        entry: Dict[str, Any] = {
            "count": len(vals),
            "min_amax": vals[0],
            "median_amax": vals[len(vals) // 2],
            "max_amax": max_val,
            "max_layer": max_name,
        }
        ratios = [
            state.amax[name] / max(state.clip[(name, 8)], 1e-12)
            for name, _ in items
            if (name, 8) in state.clip
        ]
        if ratios:
            ratios.sort()
            entry["int8_amax_over_clip_median"] = ratios[len(ratios) // 2]
            entry["int8_amax_over_clip_max"] = ratios[-1]
        summary[k] = entry
    return summary


def resolve_npz_files(spec: str, default_subdir: Optional[str] = None) -> List[str]:
    """Resolve a path spec (directory, subdir, single .npz file, or glob) to sorted .npz paths."""
    import glob as _glob

    if os.path.isfile(spec):
        return [spec]
    if os.path.isdir(spec):
        if default_subdir:
            sub = os.path.join(spec, default_subdir)
            if os.path.isdir(sub):
                files = sorted(_glob.glob(os.path.join(sub, "*.npz")))
                if files:
                    return files
        files = sorted(_glob.glob(os.path.join(spec, "*.npz")))
        if files:
            return files
    files = sorted(_glob.glob(spec))
    return [f for f in files if os.path.isfile(f)]


def resolve_calib_and_val_files(
    data_spec: str,
    calib_specs: Optional[Sequence[str]] = None,
) -> Tuple[List[str], List[str]]:
    """Resolve `(calib_files, val_files)` from `-data` and optional `-calib-npz`."""
    val_all = resolve_npz_files(data_spec, default_subdir="val")
    if not val_all:
        raise FileNotFoundError(f"No .npz validation files found under {data_spec!r}")

    if calib_specs:
        calib_files: List[str] = []
        for item in calib_specs:
            for part in item.split(","):
                part = part.strip()
                if part:
                    calib_files.extend(resolve_npz_files(part))
        calib_files = sorted(dict.fromkeys(calib_files))
        if not calib_files:
            raise FileNotFoundError(f"No .npz calibration files found for {calib_specs!r}")
        return calib_files, val_all

    if len(val_all) >= 2:
        return val_all[:1], val_all[1:]
    # Single-file fallback (e.g. small smoke test or single validation shard)
    return val_all, val_all


def default_metric_kwargs(is_training: bool, has_intermediate: bool = False) -> Dict[str, Any]:
    """Standard KataGo loss scaling arguments matching `train.py` and `refresh_batchnorm_stats.py`."""
    return dict(
        is_training=is_training,
        soft_policy_weight_scale=8.0,
        disable_optimistic_policy=False,
        meta_kata_only_soft_policy=False,
        value_loss_scale=0.6,
        td_value_loss_scales=[0.6, 0.6, 0.6],
        seki_loss_scale=1.0,
        variance_time_loss_scale=1.0,
        main_loss_scale=1.0,
        intermediate_loss_scale=(1.0 if has_intermediate else None),
    )


def format_elo_at_p0(delta_p0: float) -> float:
    """Rule-of-thumb KataGo Elo delta from policy cross-entropy change (~-5000 Elo per nat)."""
    return -5000.0 * delta_p0


def check_finite_value(val: float, name: str) -> None:
    if not math.isfinite(val):
        raise RuntimeError(f"Non-finite value detected for {name}: {val}")
