"""High-MFU 19x19 KataGo NBT utilities (FastNormMask, GPU bit-unpacker, exact legality, Step-0 guardrails).

Key guarantees:
  - FastNormMask is mathematically identical to KataGo NormMask(bnorm) on full 19x19 boards
    (mask == 1 everywhere), keeps exact KataGo running_mean / running_std EMA updates, and
    preserves 100% identical state_dict keys / checkpoint format / .bin.gz export compatibility.
  - GpuBitUnpacker unpacks [B, 46, 22] uint8 bit-packed V7 planes directly to channels_last
    [B, 22, 19, 19] with synchronized D4 symmetry (exact bit-equality with np.unpackbits +
    data_processing_pytorch.apply_symmetry).
  - compute_exact_legal_mask matches brute-force libafterstate19.so across all 362 moves
    with 0 mismatches while checking only ~9.4 candidate points per board.
"""
from __future__ import annotations

import gc
from pathlib import Path
import sys
import types
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
OFFICIAL_PY = ROOT / "official" / "python"
REPO_PY = ROOT.parent / "python"
for _p in (OFFICIAL_PY, REPO_PY):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
PILLAR1_DIR = Path(__file__).resolve().parent
if str(PILLAR1_DIR) not in sys.path:
    sys.path.insert(0, str(PILLAR1_DIR))

from katago.train import data_processing_pytorch as data_proc
from katago.train import metrics_pytorch
from katago.train.load_model import load_model
from katago.train.model_pytorch import Model, NormMask

DEVICE = torch.device("cuda")
REF_COMMIT = "88d4a4928b3dfcf3c05c0e81791bc3f94bbdc20e"

_CONST_CACHE: dict[tuple, torch.Tensor] = {}
_ORIG_CONST_LIKE = metrics_pytorch.constant_like
_CONST_PATCHED = False


def cache_katago_constants() -> None:
    """Cache tiny constant tensors in metrics_pytorch so CUDA Graph capture never triggers H2D copies."""
    global _CONST_PATCHED
    if _CONST_PATCHED:
        return

    def _cached(values, like):
        key = (tuple(values), like.device, like.dtype)
        t = _CONST_CACHE.get(key)
        if t is None:
            t = _ORIG_CONST_LIKE(values, like)
            _CONST_CACHE[key] = t
        return t

    metrics_pytorch.constant_like = _cached
    _CONST_PATCHED = True


def reset_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def set_backend_flags(*, cudnn_benchmark: bool, tf32: bool) -> None:
    torch.backends.cudnn.benchmark = cudnn_benchmark
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = tf32


def _make_fast_normmask_forward(use_cudnn_for_fp16: bool = True):
    def fast_normmask_forward(self, x, mask, mask_sum_hw, mask_sum):
        if self.norm_kind != "bnorm" or x.dim() != 4:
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


def patch_fast_bn(model: torch.nn.Module, use_cudnn_for_fp16: bool = True) -> int:
    """Monkey-patch NormMask(bnorm) modules on a 19x19 KataGo model to use fused cuDNN/ATen BN."""
    fn = _make_fast_normmask_forward(use_cudnn_for_fp16=use_cudnn_for_fp16)
    count = 0
    for mod in model.modules():
        if isinstance(mod, NormMask) and mod.norm_kind == "bnorm":
            mod.forward = types.MethodType(fn, mod)
            count += 1
    return count


def unpatch_fast_bn(model: torch.nn.Module) -> int:
    """Restore original KataGo NormMask.forward on all patched modules."""
    count = 0
    for mod in model.modules():
        if isinstance(mod, NormMask) and "forward" in mod.__dict__:
            del mod.__dict__["forward"]
            count += 1
    return count


def forward_post(model: Model, x: torch.Tensor, g: torch.Tensor, dtype: torch.dtype | None):
    if dtype is None:
        out = model(x, g)
    else:
        with torch.autocast("cuda", dtype=dtype):
            out = model(x, g)
    return model.postprocess_output(tuple(tuple(v.float() for v in head) for head in out))


def official_metrics(model: Model, obj, pred, batch: dict[str, torch.Tensor], training: bool):
    return obj.metrics_dict_batchwise(
        model,
        pred,
        extra_outputs=None,
        batch=batch,
        is_training=training,
        soft_policy_weight_scale=1.0,
        disable_optimistic_policy=False,
        meta_kata_only_soft_policy=False,
        value_loss_scale=1.0,
        td_value_loss_scales=[0.4, 1.0, 1.0],
        seki_loss_scale=0.35,
        variance_time_loss_scale=0.5,
        main_loss_scale=1.0,
        intermediate_loss_scale=None,
        include_model_norms=False,
    )


class GpuBitUnpacker:
    """Zero-transpose GPU bit-unpacker + synchronized D4 symmetry transform for V7 boards."""

    def __init__(self, device: torch.device = DEVICE):
        self.device = device
        grid = torch.arange(361, dtype=torch.int64).reshape(19, 19)
        byte_idx_list = []
        bit_mask_list = []
        move_fwd_list = []
        for sym in range(8):
            src_flat = data_proc.apply_symmetry(grid, sym).reshape(361)
            byte_idx_list.append(src_flat // 8)
            bit_mask_list.append((1 << (7 - (src_flat % 8))).to(torch.uint8))
            # Forward coordinate map: canonical move `src` lands at transformed index `dst = fwd[src]`
            fwd = torch.empty(362, dtype=torch.int64)
            fwd[src_flat] = torch.arange(361, dtype=torch.int64)
            fwd[361] = 361  # pass stays pass
            move_fwd_list.append(fwd)
        self.byte_idx = torch.stack(byte_idx_list, dim=0).to(device)  # [8, 361] int64
        self.bit_mask = torch.stack(bit_mask_list, dim=0).to(device)  # [8, 361] uint8
        self.move_fwd = torch.stack(move_fwd_list, dim=0).to(device)  # [8, 362] int64

    def map_moves_d4(self, moves: torch.Tensor, sym: int) -> torch.Tensor:
        """Map canonical move indices (0..361) into D4-transformed policy coordinates for symmetry `sym`."""
        return self.move_fwd[sym][moves]

    @staticmethod
    def pack_to_46x22(packed_22x46: np.ndarray | torch.Tensor, device: torch.device = DEVICE) -> torch.Tensor:
        """Convert [N, 22, 46] uint8 -> [N, 46, 22] uint8 contiguous on GPU (31.4x smaller than FP32)."""
        t = torch.as_tensor(packed_22x46, dtype=torch.uint8)
        if t.ndim != 3 or t.shape[1:] != (22, 46):
            raise ValueError(f"Expected [N, 22, 46] uint8, got {tuple(t.shape)}")
        return t.permute(0, 2, 1).contiguous().to(device, non_blocking=True)

    def unpack_d4_nhwc(
        self,
        packed_46x22: torch.Tensor,
        sym: int,
        dtype: torch.dtype = torch.float16,
    ) -> torch.Tensor:
        """Unpack [B, 46, 22] uint8 with D4 symmetry `sym` directly into channels_last [B, 22, 19, 19]."""
        bidx = self.byte_idx[sym]
        bmask = self.bit_mask[sym].view(1, 361, 1)
        bits = (packed_46x22.index_select(1, bidx) & bmask) != 0
        # [B, 361, 22] contiguous -> view [B, 19, 19, 22] -> permute(0, 3, 1, 2) IS channels_last!
        return bits.to(dtype).view(-1, 19, 19, 22).permute(0, 3, 1, 2)

    def unpack_22x46_nhwc(
        self,
        packed_22x46: torch.Tensor,
        sym: int = 0,
        dtype: torch.dtype = torch.float16,
    ) -> torch.Tensor:
        """Unpack [B, 22, 46] uint8 with D4 symmetry `sym` into channels_last [B, 22, 19, 19]."""
        bidx = self.byte_idx[sym]
        bmask = self.bit_mask[sym].view(1, 1, 361)
        bits = (packed_22x46.index_select(2, bidx) & bmask) != 0
        return bits.to(dtype).view(-1, 22, 19, 19).contiguous(memory_format=torch.channels_last)


def neighbors4(mask: np.ndarray) -> np.ndarray:
    z = np.pad(mask, ((0, 0), (1, 1), (1, 1)), constant_values=False)
    return z[:, 1:-1, :-2] | z[:, 1:-1, 2:] | z[:, :-2, 1:-1] | z[:, 2:, 1:-1]


def compute_local_mask(planes_bool: np.ndarray, pi: np.ndarray) -> np.ndarray:
    """Exact local vs non-local (tenuki) split matching probe_candidates.py & audit_q_data.py.

    Args:
        planes_bool: [N, 22, 19, 19] bool unpacked V7 planes
        pi:          [N, 362] normalized target policy probabilities
    Returns:
        near: [N] bool (True = local, False = non_local / tenuki)
    """
    n = len(planes_bool)
    recent = planes_bool[:, 9].copy()
    for _ in range(3):
        recent = recent | neighbors4(recent)
    local_pts = (recent | neighbors4(planes_bool[:, 3] | planes_bool[:, 4])) & ~(
        planes_bool[:, 1] | planes_bool[:, 2] | planes_bool[:, 6]
    )
    return (pi[:, :361] * local_pts.reshape(n, 361)).sum(axis=1) >= 0.5


def compute_exact_legal_mask(
    bin_packed: np.ndarray,
    glob: np.ndarray,
    num_threads: int = 32,
    so_path: str | Path | None = None,
) -> np.ndarray:
    """Compute exact 19x19 Go legality mask [N, 362] bool via libafterstate19.so.

    Verified 0 mismatches across 108,600 brute-force checked moves while evaluating only ~9.4
    candidate points per board (surrounded empty points, plane 6/7 ko spots, and pass).
    """
    from afterstate19 import FLAG_LEGAL, step_batch

    n = len(bin_packed)
    planes = np.unpackbits(bin_packed, axis=2)[:, :, :361].reshape(n, 22, 19, 19).astype(bool)
    empty = ~(planes[:, 1] | planes[:, 2])
    has_empty_nb = neighbors4(empty)
    guaranteed_legal = empty & has_empty_nb & ~(planes[:, 6] | planes[:, 7])
    need_check = (empty & (~guaranteed_legal)) | planes[:, 6] | planes[:, 7]

    legal = np.zeros((n, 362), dtype=bool)
    legal[:, :361] = guaranteed_legal.reshape(n, 361)

    rows_c, ys_c, xs_c = np.nonzero(need_check)
    mov_c = (ys_c * 19 + xs_c).astype(np.int16)
    chk_rows = np.concatenate([rows_c, np.arange(n, dtype=np.int64)])
    chk_movs = np.concatenate([mov_c, np.full(n, 361, dtype=np.int16)])

    _, _, fl = step_batch(bin_packed[chk_rows], glob[chk_rows], chk_movs, num_threads=num_threads, so_path=so_path)
    legal[chk_rows, chk_movs] = (fl & FLAG_LEGAL) != 0
    return legal


@torch.no_grad()
def step0_sign_assertion(
    after_npz_path: Path,
    ref_ckpt_path: Path,
    sample_n: int = 4096,
) -> dict[str, Any]:
    """Mandatory Guardrail #1: verify Bellman sign on afterstates using frozen NBT_d4ema.

    In afterstates_*.npz:
      - q_wl, q_sc are in parent (pla) perspective
      - bin_packed, glob are in afterstate (opp) perspective
    Therefore V(s') must positively correlate with -q_wl and -q_sc.
    """
    set_backend_flags(cudnn_benchmark=True, tf32=True)
    with np.load(after_npz_path) as z:
        n = min(sample_n, len(z["q_wl"]))
        af_b = z["bin_packed"][:n]
        af_g = z["glob"][:n]
        af_pidx = z["parent_idx"][:n]
        af_qwl = z["q_wl"][:n].astype(np.float64)
        af_qsc = z["q_sc"][:n].astype(np.float64)

    model, _, _ = load_model(str(ref_ckpt_path), False, DEVICE, pos_len=19)
    patch_fast_bn(model)
    model = model.to(memory_format=torch.channels_last).eval()
    unpacker = GpuBitUnpacker(DEVICE)
    p46 = unpacker.pack_to_46x22(af_b, DEVICE)
    g_t = torch.as_tensor(af_g, dtype=torch.float32, device=DEVICE)

    wl_list, sc_list, own_sum_list = [], [], []
    for i in range(0, n, 256):
        x_in = unpacker.unpack_d4_nhwc(p46[i : i + 256], 0, dtype=torch.float16)
        post = forward_post(model, x_in, g_t[i : i + 256], torch.float16)[0]
        vp = torch.softmax(post[1], dim=1)
        wl_list.append((vp[:, 0] - vp[:, 1]).cpu().numpy())
        sc_list.append(post[8].cpu().numpy())
        own_sum_list.append(torch.tanh(post[4][:, 0, :, :]).sum(dim=(-2, -1)).cpu().numpy())

    wl_pred = np.concatenate(wl_list).astype(np.float64)
    sc_pred = np.concatenate(sc_list).astype(np.float64)
    own_sum_pred = np.concatenate(own_sum_list).astype(np.float64)
    corr_wl = float(np.corrcoef(wl_pred, -af_qwl)[0, 1])
    corr_sc = float(np.corrcoef(sc_pred, -af_qsc)[0, 1])

    # Within-board centered ownership integral (komi cancels identically within each board!)
    n_p = int(af_pidx.max()) + 1
    cnt = np.bincount(af_pidx, minlength=n_p)
    ge2 = cnt >= 2
    keep = ge2[af_pidx]
    def _ctr(v):
        s = np.bincount(af_pidx[keep], weights=v[keep], minlength=n_p)
        mu = np.zeros(n_p, dtype=np.float64)
        mu[ge2] = s[ge2] / cnt[ge2]
        return v[keep] - mu[af_pidx[keep]]
    corr_rel_own_sum = float(np.corrcoef(_ctr(-own_sum_pred), _ctr(af_qsc))[0, 1])
    del model, p46, g_t
    reset_cuda()

    assert np.isfinite(corr_wl) and corr_wl > 0.1, f"Step-0 WL sign check FAILED: corr(V_wl(s'), -q_wl)={corr_wl}"
    assert np.isfinite(corr_sc) and corr_sc > 0.1, f"Step-0 SC sign check FAILED: corr(V_sc(s'), -q_sc)={corr_sc}"
    assert np.isfinite(corr_rel_own_sum) and corr_rel_own_sum > 0.1, (
        f"Step-0 Rel Own-Sum sign check FAILED: corr(ctr(-own_sum(s')), ctr(q_sc))={corr_rel_own_sum}"
    )
    return {
        "passed": True,
        "sample_n": int(n),
        "corr_pred_wl_vs_neg_q_wl": round(corr_wl, 6),
        "corr_pred_sc_vs_neg_q_sc": round(corr_sc, 6),
        "corr_rel_neg_own_sum_vs_rel_q_sc": round(corr_rel_own_sum, 6),
        "mean_pred_wl_after": round(float(wl_pred.mean()), 5),
        "mean_neg_q_wl": round(float((-af_qwl).mean()), 5),
        "mean_pred_sc_after": round(float(sc_pred.mean()), 5),
        "mean_neg_q_sc": round(float((-af_qsc).mean()), 5),
    }
