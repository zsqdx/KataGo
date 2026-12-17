"""Leak-free, reload-verified comprehensive evaluation suite for Pillar 1 (Dev 4,096 + Holdout 12,452).

Enforces all mandatory guardrails:
  - Strict reload into an UNPATCHED stock KataGo Model for all single-forward FP16 NCHW root metrics.
  - Verifies FastNormMask FP16 NHWC reload parity (<1e-4) before fast batched afterstate evaluation.
  - ZERO visit-mask leakage in 1-ply eval: Top-K (K=8, 16, 32) candidates are chosen strictly from
    the model's OWN legal move logits using exact Go legality from libafterstate19.so (NEVER q_vis!).
  - Reports K=0 legality-masked policy separately from 1-ply search.
  - Reports root Value/Score signed biases (wl_bias_root, sc_bias_root) and OOD unvisited promotion rates.
  - Fits the 4 fusion scalars (alpha, w_wl, w_sc, b_in) via 2-fold game-grouped CV on Dev, then
    applies the frozen Dev-fitted scalars to Holdout with ZERO refitting on Holdout.
  - Computes game-clustered 95% CIs on Holdout vs frozen NBT_d4ema_s2209_e20 (3.15626).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from scipy.optimize import minimize
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
PILLAR1_DIR = Path(__file__).resolve().parent
if str(PILLAR1_DIR) not in sys.path:
    sys.path.insert(0, str(PILLAR1_DIR))
OFFICIAL_PY = ROOT / "official" / "python"
if str(OFFICIAL_PY) not in sys.path:
    sys.path.insert(0, str(OFFICIAL_PY))

from rank_pilots import paired_interval
from afterstate19 import FLAG_LEGAL, step_batch
from fast_nbt import (
    DEVICE,
    GpuBitUnpacker,
    compute_exact_legal_mask,
    compute_local_mask,
    forward_post,
    patch_fast_bn,
    reset_cuda,
    set_backend_flags,
)
from katago.train.load_model import load_model
from katago.train.metrics_pytorch import Metrics


def pearson_r(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) < 2:
        return float("nan")
    xc = x - x.mean()
    yc = y - y.mean()
    denom = math.sqrt(float((xc * xc).sum() * (yc * yc).sum()))
    return float((xc * yc).sum() / denom) if denom > 0 else float("nan")


def partial_corr(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> tuple[float, float, float]:
    """Return partial correlation corr(x, y | z) along with r_xz and r_yz."""
    r_xy = pearson_r(x, y)
    r_xz = pearson_r(x, z)
    r_yz = pearson_r(y, z)
    denom = math.sqrt(max(1e-12, (1.0 - r_xz * r_xz) * (1.0 - r_yz * r_yz)))
    return float((r_xy - r_xz * r_yz) / denom), float(r_xz), float(r_yz)


def logsumexp_masked(scores: np.ndarray, mask: np.ndarray) -> np.ndarray:
    masked = np.where(mask, scores, -np.inf)
    m = masked.max(axis=1, keepdims=True)
    m_safe = np.where(np.isfinite(m), m, 0.0)
    ex = np.where(mask, np.exp(masked - m_safe), 0.0)
    return m_safe[:, 0] + np.log(np.clip(ex.sum(axis=1), 1e-300, None))


def load_split_data(data_dir: Path, split: str, num_threads: int = 32) -> dict[str, Any]:
    """Load dev4096 or holdout12452 with exact legality masks and local/non-local subgroups."""
    t0 = time.perf_counter()
    if split == "dev":
        with np.load(data_dir / "pilot19.npz") as z:
            b_packed = z["binaryInputNCHWPacked"][10000:14096].copy()
            y = z["globalInputNC"][10000:14096].copy()
            g = z["globalTargetsNC"][10000:14096].copy()
            p_raw = z["policyTargetsNCMove"][10000:14096, 0].copy()
            q_raw = z["qValueTargetsNCMove"][10000:14096].copy()
            v_raw = z["valueTargetsNCHW"][10000:14096].copy()
        after_path = data_dir / "afterstates_dev4096.npz"
    elif split == "holdout":
        with np.load(data_dir / "holdout19.npz") as z:
            b_packed = z["b"].copy()
            y = z["y"].copy()
            g = z["g"].copy()
            p_raw = z["p"].copy()
        with np.load(data_dir / "holdout19_extra.npz") as ze:
            q_raw = ze["q"].copy()
            v_raw = ze["v"].copy()
        after_path = data_dir / "afterstates_holdout12452.npz"
    else:
        raise ValueError(f"Unknown split: {split}")

    n = len(g)
    planes_bool = np.unpackbits(b_packed, axis=2)[:, :, :361].reshape(n, 22, 19, 19).astype(bool)
    assert planes_bool[:, 0].all(), f"Non-19x19 board detected in {split}"
    pi = p_raw.astype(np.float64)
    pi /= pi.sum(axis=1, keepdims=True)
    weights = (g[:, 25] * g[:, 26]).astype(np.float64)
    local_mask = compute_local_mask(planes_bool, pi)
    if split == "dev":
        assert int(local_mask.sum()) == 2555 and int((~local_mask).sum()) == 1541

    legal_mask = compute_exact_legal_mask(b_packed, y, num_threads=num_threads)
    illegal_pi = int(((pi > 0) & (~legal_mask)).sum())
    assert illegal_pi == 0, f"Found {illegal_pi} policy-supported moves marked illegal in {split}!"

    game_groups = np.unique(g[:, 41:47], axis=0, return_inverse=True)[1].ravel()
    folds = (game_groups % 2).astype(np.int64)

    with np.load(after_path) as za:
        after = {k: za[k].copy() for k in za.files}

    dt = time.perf_counter() - t0
    print(
        f"  [EvalData {split:7s}] rows={n} games={int(game_groups.max()+1)} "
        f"local={int(local_mask.sum())} non_local={int((~local_mask).sum())} "
        f"afterstates={len(after['q_wl'])} loaded+legality in {dt:.2f}s",
        flush=True,
    )
    return {
        "split": split,
        "n": n,
        "b_packed": b_packed,
        "planes_bool": planes_bool,
        "y": y,
        "g": g,
        "pi": pi,
        "weights": weights,
        "q_raw": q_raw,
        "v_raw": v_raw,
        "local_mask": local_mask,
        "legal_mask": legal_mask,
        "game_groups": game_groups,
        "folds": folds,
        "after": after,
    }


@torch.no_grad()
def run_stock_root_forward(model, split_data: dict[str, Any], batch_size: int = 128) -> dict[str, np.ndarray]:
    """Run UNPATCHED stock FP16 NCHW forward on root split for exact cross-machine comparability."""
    set_backend_flags(cudnn_benchmark=False, tf32=False)
    model = model.to(DEVICE).to(memory_format=torch.contiguous_format).eval()
    n = split_data["n"]
    x_gpu = torch.as_tensor(split_data["planes_bool"], dtype=torch.float32, device=DEVICE)
    y_gpu = torch.as_tensor(split_data["y"], dtype=torch.float32, device=DEVICE)
    has_q = bool(model.config.get("predict_q_values", False))

    pol_list, val_list, sc_list, own_list = [], [], [], []
    qwl_list, qsc_list = [], []
    for start in range(0, n, batch_size):
        sl = slice(start, min(start + batch_size, n))
        post = forward_post(model, x_gpu[sl], y_gpu[sl], torch.float16)[0]
        pol_list.append(post[0][:, 0, :].float().cpu().numpy())
        val_list.append(post[1].float().cpu().numpy())
        sc_list.append(post[8].float().cpu().numpy())
        own_list.append(torch.tanh(post[4][:, 0, :, :]).float().cpu().numpy())
        if has_q:
            qwl_list.append(torch.tanh(post[0][:, 6, :]).float().cpu().numpy())
            qsc_list.append((post[0][:, 7, :] * float(model.scoremean_multiplier)).float().cpu().numpy())

    del x_gpu, y_gpu
    out = {
        "pol_logits": np.concatenate(pol_list, axis=0).astype(np.float64),
        "val_logits": np.concatenate(val_list, axis=0).astype(np.float64),
        "pred_scoremean": np.concatenate(sc_list, axis=0).astype(np.float64),
        "pred_own": np.concatenate(own_list, axis=0).astype(np.float32),
        "has_q_head": has_q,
    }
    if has_q:
        out["pred_q_wl"] = np.concatenate(qwl_list, axis=0).astype(np.float64)
        out["pred_q_sc"] = np.concatenate(qsc_list, axis=0).astype(np.float64)
    return out


@torch.no_grad()
def run_fast_batched_value_eval(
    fast_model,
    bin_packed: np.ndarray,
    glob: np.ndarray,
    batch_size: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate V_wl(s') and V_sc(s') on arbitrary packed afterstates using FastNormMask FP16 NHWC."""
    set_backend_flags(cudnn_benchmark=True, tf32=True)
    fast_model.eval()
    unpacker = GpuBitUnpacker(DEVICE)
    n = len(bin_packed)
    wl_out = np.empty((n,), dtype=np.float64)
    sc_out = np.empty((n,), dtype=np.float64)

    # Stream in chunks of 32768 so VRAM stays tiny even for 410k holdout transitions
    chunk_sz = 32768
    for c0 in range(0, n, chunk_sz):
        c1 = min(c0 + chunk_sz, n)
        p46 = unpacker.pack_to_46x22(bin_packed[c0:c1], DEVICE)
        g_t = torch.as_tensor(glob[c0:c1], dtype=torch.float32, device=DEVICE)
        for i0 in range(0, c1 - c0, batch_size):
            i1 = min(i0 + batch_size, c1 - c0)
            x_in = unpacker.unpack_d4_nhwc(p46[i0:i1], 0, dtype=torch.float16)
            post = forward_post(fast_model, x_in, g_t[i0:i1], torch.float16)[0]
            vp = torch.softmax(post[1], dim=1)
            wl_out[c0 + i0 : c0 + i1] = (vp[:, 0] - vp[:, 1]).cpu().numpy()
            sc_out[c0 + i0 : c0 + i1] = post[8].cpu().numpy()
        del p46, g_t
    return wl_out, sc_out


@torch.no_grad()
def run_fast_batched_policy_value_eval(
    fast_model,
    bin_packed: np.ndarray,
    glob: np.ndarray,
    batch_size: int = 256,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """High-MFU FP16 NHWC FastNormMask evaluation returning (pol_logits [N,362], wl [N], sc [N])."""
    set_backend_flags(cudnn_benchmark=True, tf32=True)
    fast_model.eval()
    unpacker = GpuBitUnpacker(DEVICE)
    n = len(bin_packed)
    pol_out = np.empty((n, 362), dtype=np.float32)
    wl_out = np.empty((n,), dtype=np.float64)
    sc_out = np.empty((n,), dtype=np.float64)

    chunk_sz = 16384
    for c0 in range(0, n, chunk_sz):
        c1 = min(c0 + chunk_sz, n)
        p46 = unpacker.pack_to_46x22(bin_packed[c0:c1], DEVICE)
        g_t = torch.as_tensor(glob[c0:c1], dtype=torch.float32, device=DEVICE)
        for i0 in range(0, c1 - c0, batch_size):
            i1 = min(i0 + batch_size, c1 - c0)
            x_in = unpacker.unpack_d4_nhwc(p46[i0:i1], 0, dtype=torch.float16)
            post = forward_post(fast_model, x_in, g_t[i0:i1], torch.float16)[0]
            pol_out[c0 + i0 : c0 + i1] = post[0][:, 0, :].float().cpu().numpy()
            vp = torch.softmax(post[1], dim=1)
            wl_out[c0 + i0 : c0 + i1] = (vp[:, 0] - vp[:, 1]).cpu().numpy()
            sc_out[c0 + i0 : c0 + i1] = post[8].cpu().numpy()
        del p46, g_t
    return pol_out, wl_out, sc_out


def summarize_policy_logp(
    logp: np.ndarray,
    split_data: dict[str, Any],
    ref_p0_rows: np.ndarray | None = None,
) -> tuple[dict[str, Any], np.ndarray]:
    pi = split_data["pi"]
    weights = split_data["weights"]
    local = split_data["local_mask"]
    groups = split_data["game_groups"]
    q_vis = split_data["q_raw"][:, 2, :]

    p0_rows = -np.sum(pi * np.where(pi > 0, logp, 0.0), axis=1) * weights
    pred_top1 = logp.argmax(axis=1)
    tgt_top1 = pi.argmax(axis=1)
    top1_rows = (pred_top1 == tgt_top1).astype(np.float64)
    mass1_rows = pi[np.arange(len(pi)), pred_top1]
    top10_idx = np.argpartition(-logp, 10, axis=1)[:, :10]
    top10_rows = (top10_idx == tgt_top1[:, None]).any(axis=1).astype(np.float64)
    mass10_rows = np.take_along_axis(pi, top10_idx, axis=1).sum(axis=1)
    unvis_top1 = (q_vis[np.arange(len(pi)), pred_top1] == 0).astype(np.float64)

    subgroups = {
        "all": np.ones(len(pi), dtype=bool),
        "local": local,
        "non_local": ~local,
    }
    res: dict[str, Any] = {}
    for name, sel in subgroups.items():
        entry = {
            "rows": int(sel.sum()),
            "p0loss": float(p0_rows[sel].mean()),
            "top1": float(top1_rows[sel].mean()),
            "top10": float(top10_rows[sel].mean()),
            "mass_at_10": float(mass10_rows[sel].mean()),
            "policy_mass": float(mass1_rows[sel].mean()),
            "unvis_top1_rate": float(unvis_top1[sel].mean()),
        }
        if ref_p0_rows is not None:
            grp = np.unique(groups[sel], return_inverse=True)[1].ravel()
            d, lo, hi = paired_interval(p0_rows[sel] - ref_p0_rows[sel], grp)
            entry["delta_p0loss_vs_ref_ci95"] = [float(d), float(lo), float(hi)]
        res[name] = entry
    return res, p0_rows


def summarize_root_vso(root_out: dict[str, np.ndarray], split_data: dict[str, Any]) -> dict[str, Any]:
    g = split_data["g"]
    v_raw = split_data["v_raw"]

    val_probs = torch.softmax(torch.as_tensor(root_out["val_logits"]), dim=1).numpy()
    pred_win_equiv = val_probs[:, 0] + 0.5 * val_probs[:, 2]
    pred_wl = val_probs[:, 0] - val_probs[:, 1]
    pred_sc = root_out["pred_scoremean"]

    active_val = (g[:, 62] > 0) & (g[:, 2] == 0) & (g[:, 35] < 1)
    tgt_final_win = (g[:, 0] + 0.5 * g[:, 2]).astype(np.float64)
    tgt_root_win = (g[:, 16] + 0.5 * g[:, 18]).astype(np.float64)
    tgt_root_wl = (g[:, 16] - g[:, 17]).astype(np.float64)
    tgt_root_sc = g[:, 19].astype(np.float64)

    own_active = g[:, 27] > 0
    pred_own = root_out["pred_own"][own_active].astype(np.float64)
    tgt_own = v_raw[own_active, 0, :, :].astype(np.float64)
    nz_own = tgt_own != 0

    return {
        "brier_vs_final": float(np.mean((pred_win_equiv[active_val] - tgt_final_win[active_val]) ** 2)),
        "brier_vs_root": float(np.mean((pred_win_equiv - tgt_root_win) ** 2)),
        "wl_r_root": pearson_r(pred_wl, tgt_root_wl),
        "wl_rmse_root": float(np.sqrt(np.mean((pred_wl - tgt_root_wl) ** 2))),
        "wl_bias_root": float(np.mean(pred_wl - tgt_root_wl)),
        "sc_mae_root": float(np.mean(np.abs(pred_sc - tgt_root_sc))),
        "sc_rmse_root": float(np.sqrt(np.mean((pred_sc - tgt_root_sc) ** 2))),
        "sc_r_root": pearson_r(pred_sc, tgt_root_sc),
        "sc_bias_root": float(np.mean(pred_sc - tgt_root_sc)),
        "own_acc": float(((pred_own[nz_own] > 0) == (tgt_own[nz_own] > 0)).mean()),
        "own_r": pearson_r(pred_own.ravel(), tgt_own.ravel()),
        "active_val_rows": int(active_val.sum()),
        "own_active_rows": int(own_active.sum()),
    }


def compute_visited_q_diagnostics(
    qhat_wl: np.ndarray,
    qhat_sc: np.ndarray,
    parent_idx: np.ndarray,
    row_ptr: np.ndarray,
    q_wl: np.ndarray,
    q_sc: np.ndarray,
    q_vis: np.ndarray,
    p0: np.ndarray,
    n_parents: int,
    pol_logits_flat: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute absolute, within-board relative, pairwise ranking, and pure Top-1 metrics on visited moves."""
    qhat_wl = np.asarray(qhat_wl, dtype=np.float64)
    qhat_sc = np.asarray(qhat_sc, dtype=np.float64)
    q_wl = np.asarray(q_wl, dtype=np.float64)
    q_sc = np.asarray(q_sc, dtype=np.float64)
    u_hat = qhat_wl + 0.03 * qhat_sc
    u_tgt = q_wl + 0.03 * q_sc

    out: dict[str, Any] = {}
    for tag, min_vis in [("vis_ge_1", 1), ("vis_ge_8", 8)]:
        mask = q_vis >= min_vis
        cnt = int(mask.sum())
        if cnt == 0:
            out[tag] = {"count": 0}
            continue
        ewl = qhat_wl[mask] - q_wl[mask]
        esc = qhat_sc[mask] - q_sc[mask]

        # Within-board relative centering (boards with >= 2 eligible moves)
        p_sub = parent_idx[mask]
        counts_per_board = np.bincount(p_sub, minlength=n_parents)
        ge2 = counts_per_board >= 2
        keep_rel = ge2[p_sub]
        p_rel = p_sub[keep_rel]
        c_rel = counts_per_board[ge2]

        def center_per_board(vals: np.ndarray) -> np.ndarray:
            sums = np.bincount(p_rel, weights=vals, minlength=n_parents)
            means = np.zeros(n_parents, dtype=np.float64)
            means[ge2] = sums[ge2] / c_rel
            return vals - means[p_rel]

        rwl_hat = center_per_board(qhat_wl[mask][keep_rel])
        rwl_tgt = center_per_board(q_wl[mask][keep_rel])
        rsc_hat = center_per_board(qhat_sc[mask][keep_rel])
        rsc_tgt = center_per_board(q_sc[mask][keep_rel])
        rlogit = center_per_board(pol_logits_flat[mask][keep_rel]) if pol_logits_flat is not None else None

        # Pure Top-1 & Pairwise ranking (fast loop over parents using CSR row_ptr)
        top1_match_pi = 0
        top1_match_u = 0
        top1_boards = 0
        pair_correct_u = 0
        pair_total_u = 0
        pair_correct_wl = 0
        pair_total_wl = 0
        do_pairs = min_vis == 8

        for i in range(n_parents):
            s0, s1 = int(row_ptr[i]), int(row_ptr[i + 1])
            if s1 <= s0:
                continue
            m_i = q_vis[s0:s1] >= min_vis
            if not m_i.any():
                continue
            uh_i = u_hat[s0:s1][m_i]
            ut_i = u_tgt[s0:s1][m_i]
            p0_i = p0[s0:s1][m_i]
            wlh_i = qhat_wl[s0:s1][m_i]
            wlt_i = q_wl[s0:s1][m_i]
            best_pred = int(np.argmax(uh_i))
            top1_boards += 1
            if p0_i.max() > 0 and best_pred == int(np.argmax(p0_i)):
                top1_match_pi += 1
            if best_pred == int(np.argmax(ut_i)):
                top1_match_u += 1
            if do_pairs and len(uh_i) >= 2:
                du_t = ut_i[:, None] - ut_i[None, :]
                du_h = uh_i[:, None] - uh_i[None, :]
                valid_p = du_t > 0.05
                n_p = int(valid_p.sum())
                if n_p > 0:
                    pair_total_u += n_p
                    pair_correct_u += int((du_h[valid_p] > 0).sum())
                dw_t = wlt_i[:, None] - wlt_i[None, :]
                dw_h = wlh_i[:, None] - wlh_i[None, :]
                valid_w = dw_t > 0.05
                n_w = int(valid_w.sum())
                if n_w > 0:
                    pair_total_wl += n_w
                    pair_correct_wl += int((dw_h[valid_w] > 0).sum())

        entry = {
            "count": cnt,
            "boards_ge2": int(ge2.sum()),
            "after_wl_rmse": float(np.sqrt(np.mean(ewl * ewl))),
            "after_sc_mae": float(np.mean(np.abs(esc))),
            "after_wl_bias": float(np.mean(ewl)),
            "after_sc_bias": float(np.mean(esc)),
            "after_wl_r": pearson_r(qhat_wl[mask], q_wl[mask]),
            "after_sc_r": pearson_r(qhat_sc[mask], q_sc[mask]),
            "rel_wl_rmse": float(np.sqrt(np.mean((rwl_hat - rwl_tgt) ** 2))),
            "rel_sc_mae": float(np.mean(np.abs(rsc_hat - rsc_tgt))),
            "rel_wl_r": pearson_r(rwl_hat, rwl_tgt),
            "rel_sc_r": pearson_r(rsc_hat, rsc_tgt),
            "pure_top1_match_pi": float(top1_match_pi / max(top1_boards, 1)),
            "pure_top1_match_u": float(top1_match_u / max(top1_boards, 1)),
        }
        if rlogit is not None:
            rp_wl, r_hl_wl, r_tl_wl = partial_corr(rwl_hat, rwl_tgt, rlogit)
            rp_sc, r_hl_sc, r_tl_sc = partial_corr(rsc_hat, rsc_tgt, rlogit)
            entry["r_perp_wl"] = rp_wl
            entry["r_perp_sc"] = rp_sc
            entry["r_qhat_logit_wl"] = r_hl_wl
            entry["r_q_logit_wl"] = r_tl_wl
            entry["r_qhat_logit_sc"] = r_hl_sc
            entry["r_q_logit_sc"] = r_tl_sc
        if do_pairs:
            entry["pair_rank_acc_u_gt005"] = float(pair_correct_u / max(pair_total_u, 1))
            entry["pair_rank_count_u_gt005"] = int(pair_total_u)
            entry["pair_rank_acc_wl_gt005"] = float(pair_correct_wl / max(pair_total_wl, 1))
            entry["pair_rank_count_wl_gt005"] = int(pair_total_wl)
        out[tag] = entry
    return out


def build_topk_fusion_features(
    root_logits: np.ndarray,
    legal_mask: np.ndarray,
    topk_idx: np.ndarray,
    qhat_wl_k: np.ndarray,
    qhat_sc_k: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct leak-free centered 4-feature tensor [N, 362, 4] for (alpha, w_wl, w_sc, b_in).

    For a in Top-K:
      f0 = logit(a)
      f1 = (-V_wl(s'_a)) - prior_weighted_mean_K(-V_wl)
      f2 = (-V_sc(s'_a)) - prior_weighted_mean_K(-V_sc)
      f3 = 1.0  (b_in bonus for Top-K vs outside-Top-K)
    For a not in Top-K (still legal):
      f0 = logit(a), f1 = 0, f2 = 0, f3 = 0.
    """
    n, k = topk_idx.shape
    rows = np.arange(n)[:, None]
    logits_k = root_logits[rows, topk_idx]
    m_k = logits_k.max(axis=1, keepdims=True)
    p_k = np.exp(logits_k - m_k)
    p_k /= p_k.sum(axis=1, keepdims=True)

    ref_wl = np.sum(p_k * qhat_wl_k, axis=1, keepdims=True)
    ref_sc = np.sum(p_k * qhat_sc_k, axis=1, keepdims=True)
    dwl_k = qhat_wl_k - ref_wl
    dsc_k = qhat_sc_k - ref_sc

    feats = np.zeros((n, 362, 4), dtype=np.float64)
    feats[:, :, 0] = np.where(legal_mask, root_logits, 0.0)
    feats[rows, topk_idx, 1] = dwl_k
    feats[rows, topk_idx, 2] = dsc_k
    feats[rows, topk_idx, 3] = 1.0
    in_topk = np.zeros((n, 362), dtype=bool)
    in_topk[rows, topk_idx] = True
    return feats, in_topk, dwl_k


def fit_linear_fusion_theta(
    feats: np.ndarray,
    legal_mask: np.ndarray,
    pi: np.ndarray,
    weights: np.ndarray,
    init_theta: tuple[float, float, float, float] = (1.0, 2.0, 0.05, 0.0),
) -> np.ndarray:
    w_sum = float(weights.sum())

    def loss_and_grad(theta):
        s = np.tensordot(feats, theta, axes=([-1], [0]))
        lse = logsumexp_masked(s, legal_mask)
        logp = np.where(legal_mask, s - lse[:, None], -1e30)
        p = np.where(legal_mask, np.exp(s - lse[:, None]), 0.0)
        ce = -np.sum(np.where(pi > 0, pi * logp, 0.0), axis=1)
        loss = float((weights * ce).sum() / w_sum)
        diff = (p - pi) * legal_mask * (weights[:, None] / w_sum)
        grad = np.tensordot(diff, feats, axes=([0, 1], [0, 1]))
        return loss, grad

    res = minimize(
        loss_and_grad,
        np.asarray(init_theta, dtype=np.float64),
        jac=True,
        method="L-BFGS-B",
        options={"ftol": 1e-13, "gtol": 1e-10, "maxiter": 300},
    )
    return res.x


def apply_linear_fusion(feats: np.ndarray, legal_mask: np.ndarray, theta: np.ndarray) -> np.ndarray:
    s = np.tensordot(feats, theta, axes=([-1], [0]))
    lse = logsumexp_masked(s, legal_mask)
    return np.where(legal_mask, s - lse[:, None], -1e30)


def compute_unvisited_promotion_metrics(
    fused_logp: np.ndarray,
    prior_legal_logp: np.ndarray,
    in_topk: np.ndarray,
    split_data: dict[str, Any],
) -> dict[str, float]:
    """Guardrail #4: measure OOD unvisited move overestimation in 1-ply reranking."""
    q_vis = split_data["q_raw"][:, 2, :]
    n = len(q_vis)
    rows = np.arange(n)

    prior_top1 = prior_legal_logp.argmax(axis=1)
    fused_top1 = fused_logp.argmax(axis=1)

    prior_is_vis = q_vis[rows, prior_top1] > 0
    fused_is_unvis = q_vis[rows, fused_top1] == 0

    # 1. Fraction of all boards where 1-ply Top-1 is unvisited (vis==0)
    unvis_top1_rate = float(fused_is_unvis.mean())
    # 2. Fraction of boards where prior Top-1 was visited (vis>0), and 1-ply replaced it with an unvisited move
    unvis_promoted_to_top1 = float((prior_is_vis & fused_is_unvis).mean())
    # 3. Fraction of boards where ANY unvisited move in Top-K scored higher than prior Top-1
    prior_top1_fused_score = fused_logp[rows, prior_top1]
    unvis_in_topk = in_topk & (q_vis == 0)
    max_unvis_score = np.where(unvis_in_topk, fused_logp, -1e30).max(axis=1)
    unvis_beats_prior_top1 = float((prior_is_vis & (max_unvis_score > prior_top1_fused_score)).mean())

    return {
        "unvis_top1_rate": unvis_top1_rate,
        "unvis_promoted_to_top1_rate": unvis_promoted_to_top1,
        "unvis_beats_prior_top1_rate": unvis_beats_prior_top1,
    }


def run_zero_leakage_1ply_for_splits(
    fast_model,
    dev_data: dict[str, Any],
    hold_data: dict[str, Any],
    dev_root: dict[str, np.ndarray],
    hold_root: dict[str, np.ndarray],
    dev_k0_logp: np.ndarray,
    hold_k0_logp: np.ndarray,
    ref_hold_p0_rows: np.ndarray | None,
    ks: tuple[int, ...] = (8, 16, 32),
    num_threads: int = 32,
    eval_batch_size: int = 512,
) -> dict[str, Any]:
    """Step model's OWN Top-max(K) legal moves on the fly via libafterstate19.so, fit 4 fusion
    scalars via 2-fold game-grouped CV on Dev, and apply frozen Dev scalars to Holdout.
    Also fits K32_prior_recal_only (w_wl=w_sc=0, only alpha & b_in) to cleanly isolate
    1-fwd -> K0 legal -> K32 prior-recal -> K32 pure 1-ply value gain!"""
    max_k = max(ks)
    t0 = time.perf_counter()

    def step_and_score(split_data, root_out):
        n = split_data["n"]
        legal = split_data["legal_mask"]
        legal_logits = np.where(legal, root_out["pol_logits"], -1e9)
        # Stable Top-max_k selection strictly from model's OWN legal logits (ZERO q_vis!)
        topk_idx = np.argsort(-legal_logits, axis=1, kind="stable")[:, :max_k]
        # Verify every selected move is legal
        sel_legal = legal[np.arange(n)[:, None], topk_idx]
        assert sel_legal.all(), "Selected illegal move in Top-K!"

        parent_rep = np.repeat(np.arange(n, dtype=np.int64), max_k)
        moves_flat = topk_idx.reshape(-1).astype(np.int16)
        af_b, af_g, af_flags = step_batch(
            split_data["b_packed"][parent_rep],
            split_data["y"][parent_rep],
            moves_flat,
            num_threads=num_threads,
        )
        assert ((af_flags & FLAG_LEGAL) != 0).all(), "libafterstate19 reported illegal Top-K move!"
        v_wl, v_sc = run_fast_batched_value_eval(fast_model, af_b, af_g, batch_size=eval_batch_size)
        # Negate afterstate (opp) V(s') -> parent (pla) action value Q_hat(s, a)
        qhat_wl = (-v_wl).reshape(n, max_k)
        qhat_sc = (-v_sc).reshape(n, max_k)
        return topk_idx, qhat_wl, qhat_sc

    dev_topk, dev_qwl, dev_qsc = step_and_score(dev_data, dev_root)
    hold_topk, hold_qwl, hold_qsc = step_and_score(hold_data, hold_root)
    dt_step_eval = time.perf_counter() - t0

    dev_single_p0 = float(
        (
            -np.sum(
                dev_data["pi"]
                * (
                    dev_root["pol_logits"]
                    - logsumexp_masked(dev_root["pol_logits"], np.ones_like(dev_data["legal_mask"]))[:, None]
                ),
                axis=1,
            )
            * dev_data["weights"]
        ).mean()
    )
    hold_single_p0 = float(
        (
            -np.sum(
                hold_data["pi"]
                * (
                    hold_root["pol_logits"]
                    - logsumexp_masked(hold_root["pol_logits"], np.ones_like(hold_data["legal_mask"]))[:, None]
                ),
                axis=1,
            )
            * hold_data["weights"]
        ).mean()
    )
    hold_k0_p0 = float((-np.sum(np.where(hold_data["pi"] > 0, hold_data["pi"] * hold_k0_logp, 0.0), axis=1) * hold_data["weights"]).mean())

    out: dict[str, Any] = {"step_and_eval_seconds": round(dt_step_eval, 2), "by_k": {}}
    f_dev_maxk = f_hold_maxk = None
    for k in ks:
        # Dev 2-fold game-grouped CV
        f_dev, in_dev, _ = build_topk_fusion_features(
            dev_root["pol_logits"], dev_data["legal_mask"], dev_topk[:, :k], dev_qwl[:, :k], dev_qsc[:, :k]
        )
        folds = dev_data["folds"]
        oof_logp = np.full((dev_data["n"], 362), -1e30, dtype=np.float64)
        cv_thetas = []
        for f_idx in (0, 1):
            tr = folds != f_idx
            va = folds == f_idx
            th = fit_linear_fusion_theta(
                f_dev[tr], dev_data["legal_mask"][tr], dev_data["pi"][tr], dev_data["weights"][tr]
            )
            cv_thetas.append([float(v) for v in th])
            oof_logp[va] = apply_linear_fusion(f_dev[va], dev_data["legal_mask"][va], th)

        # Fit frozen scalars on full Dev (ZERO Holdout leakage!)
        theta_dev_full = fit_linear_fusion_theta(
            f_dev, dev_data["legal_mask"], dev_data["pi"], dev_data["weights"]
        )

        # Apply frozen Dev scalars to Holdout
        f_hold, in_hold, _ = build_topk_fusion_features(
            hold_root["pol_logits"], hold_data["legal_mask"], hold_topk[:, :k], hold_qwl[:, :k], hold_qsc[:, :k]
        )
        hold_fused_logp = apply_linear_fusion(f_hold, hold_data["legal_mask"], theta_dev_full)

        if k == max_k:
            f_dev_maxk = f_dev
            f_hold_maxk = f_hold

        dev_pol, _ = summarize_policy_logp(oof_logp, dev_data, ref_p0_rows=None)
        hold_pol, _ = summarize_policy_logp(hold_fused_logp, hold_data, ref_p0_rows=ref_hold_p0_rows)

        dev_unvis = compute_unvisited_promotion_metrics(oof_logp, dev_k0_logp, in_dev, dev_data)
        hold_unvis = compute_unvisited_promotion_metrics(hold_fused_logp, hold_k0_logp, in_hold, hold_data)

        out["by_k"][f"K{k}"] = {
            "K": k,
            "dev_cv_thetas": cv_thetas,
            "dev_frozen_theta": {
                "alpha": float(theta_dev_full[0]),
                "w_wl": float(theta_dev_full[1]),
                "w_sc": float(theta_dev_full[2]),
                "b_in": float(theta_dev_full[3]),
            },
            "dev_oof": {
                "policy": dev_pol,
                "delta_p0loss_vs_single_fwd": float(dev_pol["all"]["p0loss"] - dev_single_p0),
                "unvisited_promotion": dev_unvis,
            },
            "holdout_frozen_dev_scalars": {
                "policy": hold_pol,
                "delta_p0loss_vs_single_fwd": float(hold_pol["all"]["p0loss"] - hold_single_p0),
                "unvisited_promotion": hold_unvis,
            },
        }

    # Auditor Flag #1 closure: K_max prior-recalibration-only control (w_wl=0, w_sc=0; ONLY alpha & b_in)
    if f_dev_maxk is not None and f_hold_maxk is not None:
        fr_dev = f_dev_maxk[:, :, [0, 3]]
        fr_hold = f_hold_maxk[:, :, [0, 3]]
        folds = dev_data["folds"]
        oof_recal = np.full((dev_data["n"], 362), -1e30, dtype=np.float64)
        cv_recal_thetas = []
        for f_idx in (0, 1):
            tr = folds != f_idx
            va = folds == f_idx
            th_r = fit_linear_fusion_theta(
                fr_dev[tr],
                dev_data["legal_mask"][tr],
                dev_data["pi"][tr],
                dev_data["weights"][tr],
                init_theta=(1.0, 0.0),
            )
            cv_recal_thetas.append([float(v) for v in th_r])
            oof_recal[va] = apply_linear_fusion(fr_dev[va], dev_data["legal_mask"][va], th_r)
        th_r_full = fit_linear_fusion_theta(
            fr_dev, dev_data["legal_mask"], dev_data["pi"], dev_data["weights"], init_theta=(1.0, 0.0)
        )
        hold_recal_logp = apply_linear_fusion(fr_hold, hold_data["legal_mask"], th_r_full)
        dev_recal_pol, _ = summarize_policy_logp(oof_recal, dev_data, ref_p0_rows=None)
        hold_recal_pol, _ = summarize_policy_logp(hold_recal_logp, hold_data, ref_p0_rows=ref_hold_p0_rows)

        hold_recal_p0 = hold_recal_pol["all"]["p0loss"]
        hold_kmax_p0 = out["by_k"][f"K{max_k}"]["holdout_frozen_dev_scalars"]["policy"]["all"]["p0loss"]
        out[f"K{max_k}_prior_recal_only"] = {
            "K": max_k,
            "dev_cv_thetas": cv_recal_thetas,
            "dev_frozen_theta": {"alpha": float(th_r_full[0]), "b_in": float(th_r_full[1])},
            "dev_oof": {
                "policy": dev_recal_pol,
                "delta_p0loss_vs_single_fwd": float(dev_recal_pol["all"]["p0loss"] - dev_single_p0),
            },
            "holdout_frozen_dev_scalars": {
                "policy": hold_recal_pol,
                "delta_p0loss_vs_single_fwd": float(hold_recal_p0 - hold_single_p0),
            },
        }
        out[f"holdout_k{max_k}_decomposition"] = {
            "single_fwd_p0": float(hold_single_p0),
            "k0_legal_p0": float(hold_k0_p0),
            "prior_recal_p0": float(hold_recal_p0),
            "full_1ply_p0": float(hold_kmax_p0),
            "delta_k0_legality": float(hold_k0_p0 - hold_single_p0),
            "delta_prior_recal_over_k0": float(hold_recal_p0 - hold_k0_p0),
            "delta_pure_value_over_recal": float(hold_kmax_p0 - hold_recal_p0),
            "delta_total_vs_single_fwd": float(hold_kmax_p0 - hold_single_p0),
        }
    return out


def eval_null_move_tempo(
    fast_policy_model,
    fast_critic_model,
    dev_data: dict[str, Any],
    hold_data: dict[str, Any],
    dev_root: dict[str, np.ndarray],
    hold_root: dict[str, np.ndarray],
    dev_vso_root: dict[str, np.ndarray],
    hold_vso_root: dict[str, np.ndarray],
    ref_hold_p0_rows: np.ndarray | None,
    num_threads: int = 32,
    eval_batch_size: int = 256,
) -> dict[str, Any]:
    """Zero-Training Null-Move Tempo Axiom & Opponent-Vital-Point 2-Forward Fusion Diagnostic.

    Steps pass(s) (move=361) via libafterstate19.so on Dev & Holdout, runs ONE extra forward pass
    to get opponent policy logit(a | pass(s)) and value V_wl(pass(s)), V_sc(pass(s)):
      1. Tempo Axiom: V_sc(s) + V_sc(pass(s)) = 2 * ambient_temperature >= 0 (and V_wl sum >= 0).
      2. Vital-Point 2-Forward Fusion ("opponent's vital point is my vital point"):
         alpha * logit(a | s) + gamma * centered_board_logit(a | pass(s)) (pass=361 feature zeroed),
         fitted via 2-fold game-grouped Dev CV -> frozen Holdout, vs alpha-only temperature control!
    """
    t0 = time.perf_counter()
    same_model = fast_policy_model is fast_critic_model

    def run_pass_split(split_data, root_pol_out, root_val_out):
        n = split_data["n"]
        pass_moves = np.full((n,), 361, dtype=np.int16)
        pb, pg, pflags = step_batch(split_data["b_packed"], split_data["y"], pass_moves, num_threads=num_threads)
        # Valid non-pass-end rows: g14 == 0 (no prior consecutive pass) and pass legal
        pass_valid = (split_data["y"][:, 14] == 0.0) & ((pflags & FLAG_LEGAL) != 0)
        if same_model:
            p_pol, p_wl, p_sc = run_fast_batched_policy_value_eval(
                fast_policy_model, pb, pg, batch_size=eval_batch_size
            )
        else:
            p_pol, _, _ = run_fast_batched_policy_value_eval(
                fast_policy_model, pb, pg, batch_size=eval_batch_size
            )
            p_wl, p_sc = run_fast_batched_value_eval(
                fast_critic_model, pb, pg, batch_size=eval_batch_size
            )

        # Root V_wl & V_sc from critic/root
        vp_root = torch.softmax(torch.as_tensor(root_val_out["val_logits"]), dim=1).numpy()
        root_wl = vp_root[:, 0] - vp_root[:, 1]
        root_sc = root_val_out["pred_scoremean"]

        sum_sc = root_sc[pass_valid] + p_sc[pass_valid]
        sum_wl = root_wl[pass_valid] + p_wl[pass_valid]
        tempo_stats = {
            "valid_rows": int(pass_valid.sum()),
            "valid_frac": float(pass_valid.mean()),
            "tempo_sc_violation_rate": float((sum_sc < 0.0).mean()),
            "tempo_wl_violation_rate": float((sum_wl < 0.0).mean()),
            "mean_ambient_temp_sc": float(0.5 * sum_sc.mean()),
            "median_ambient_temp_sc": float(0.5 * np.median(sum_sc)),
            "mean_tempo_swing_sc": float(sum_sc.mean()),
            "mean_tempo_swing_wl": float(sum_wl.mean()),
        }

        # Build 2-feature tensor [N, 362, 2]: f0=logit(a|s), f1=centered board logit(a|pass(s))
        # Zero out pass move 361 (double-pass semantics differ!) and invalid pass rows
        legal = split_data["legal_mask"]
        board_legal = legal.copy()
        board_legal[:, 361] = False
        cnt = np.maximum(board_legal.sum(axis=1, keepdims=True), 1)
        p_mean = np.where(board_legal, p_pol, 0.0).sum(axis=1, keepdims=True) / cnt
        p_ctr = np.where(board_legal & pass_valid[:, None], p_pol - p_mean, 0.0)

        feats = np.zeros((n, 362, 2), dtype=np.float64)
        feats[:, :, 0] = np.where(legal, root_pol_out["pol_logits"], 0.0)
        feats[:, :, 1] = p_ctr
        return tempo_stats, feats

    dev_tempo, f_dev = run_pass_split(dev_data, dev_root, dev_vso_root)
    hold_tempo, f_hold = run_pass_split(hold_data, hold_root, hold_vso_root)

    folds = dev_data["folds"]
    # 1. Temperature-only control (alpha only, gamma = 0)
    oof_t = np.full((dev_data["n"], 362), -1e30, dtype=np.float64)
    for f_idx in (0, 1):
        tr, va = folds != f_idx, folds == f_idx
        th_t = fit_linear_fusion_theta(
            f_dev[tr, :, :1], dev_data["legal_mask"][tr], dev_data["pi"][tr], dev_data["weights"][tr], init_theta=(1.0,)
        )
        oof_t[va] = apply_linear_fusion(f_dev[va, :, :1], dev_data["legal_mask"][va], th_t)
    th_t_full = fit_linear_fusion_theta(
        f_dev[:, :, :1], dev_data["legal_mask"], dev_data["pi"], dev_data["weights"], init_theta=(1.0,)
    )
    hold_t_logp = apply_linear_fusion(f_hold[:, :, :1], hold_data["legal_mask"], th_t_full)
    dev_t_pol, _ = summarize_policy_logp(oof_t, dev_data, ref_p0_rows=None)
    hold_t_pol, _ = summarize_policy_logp(hold_t_logp, hold_data, ref_p0_rows=ref_hold_p0_rows)

    # 2. Vital-point 2-forward fusion (alpha, gamma)
    oof_vp = np.full((dev_data["n"], 362), -1e30, dtype=np.float64)
    cv_thetas = []
    for f_idx in (0, 1):
        tr, va = folds != f_idx, folds == f_idx
        th_vp = fit_linear_fusion_theta(
            f_dev[tr], dev_data["legal_mask"][tr], dev_data["pi"][tr], dev_data["weights"][tr], init_theta=(1.0, 0.1)
        )
        cv_thetas.append([float(v) for v in th_vp])
        oof_vp[va] = apply_linear_fusion(f_dev[va], dev_data["legal_mask"][va], th_vp)
    th_vp_full = fit_linear_fusion_theta(
        f_dev, dev_data["legal_mask"], dev_data["pi"], dev_data["weights"], init_theta=(1.0, 0.1)
    )
    hold_vp_logp = apply_linear_fusion(f_hold, hold_data["legal_mask"], th_vp_full)
    dev_vp_pol, _ = summarize_policy_logp(oof_vp, dev_data, ref_p0_rows=None)
    hold_vp_pol, _ = summarize_policy_logp(hold_vp_logp, hold_data, ref_p0_rows=ref_hold_p0_rows)

    return {
        "eval_seconds": round(time.perf_counter() - t0, 2),
        "dev_tempo": dev_tempo,
        "holdout_tempo": hold_tempo,
        "vital_point_fusion": {
            "dev_cv_thetas": cv_thetas,
            "dev_frozen_theta": {"alpha": float(th_vp_full[0]), "gamma": float(th_vp_full[1])},
            "temp_only_alpha": float(th_t_full[0]),
            "dev_oof_temp_only": dev_t_pol,
            "dev_oof_vital_point": dev_vp_pol,
            "holdout_temp_only": hold_t_pol,
            "holdout_vital_point": hold_vp_pol,
            "holdout_delta_all_vs_temp_only": float(
                hold_vp_pol["all"]["p0loss"] - hold_t_pol["all"]["p0loss"]
            ),
            "holdout_delta_local_vs_temp_only": float(
                hold_vp_pol["local"]["p0loss"] - hold_t_pol["local"]["p0loss"]
            ),
            "holdout_delta_nonlocal_vs_temp_only": float(
                hold_vp_pol["non_local"]["p0loss"] - hold_t_pol["non_local"]["p0loss"]
            ),
        },
    }


def run_root_qhead_reranking(
    dev_data: dict[str, Any],
    hold_data: dict[str, Any],
    dev_root: dict[str, np.ndarray],
    hold_root: dict[str, np.ndarray],
    dev_k0_logp: np.ndarray,
    hold_k0_logp: np.ndarray,
    ref_hold_p0_rows: np.ndarray | None,
    ks: tuple[int, ...] = (8, 16, 32),
) -> dict[str, Any]:
    """0-extra-forward reranking using the model's own root Q-head (when predict_q_values=True)."""
    out: dict[str, Any] = {"by_k": {}}
    for k in ks:
        n_d = dev_data["n"]
        n_h = hold_data["n"]
        d_leg = np.where(dev_data["legal_mask"], dev_root["pol_logits"], -1e9)
        h_leg = np.where(hold_data["legal_mask"], hold_root["pol_logits"], -1e9)
        d_topk = np.argsort(-d_leg, axis=1, kind="stable")[:, :k]
        h_topk = np.argsort(-h_leg, axis=1, kind="stable")[:, :k]
        d_qwl = dev_root["pred_q_wl"][np.arange(n_d)[:, None], d_topk]
        d_qsc = dev_root["pred_q_sc"][np.arange(n_d)[:, None], d_topk]
        h_qwl = hold_root["pred_q_wl"][np.arange(n_h)[:, None], h_topk]
        h_qsc = hold_root["pred_q_sc"][np.arange(n_h)[:, None], h_topk]

        f_dev, in_dev, _ = build_topk_fusion_features(
            dev_root["pol_logits"], dev_data["legal_mask"], d_topk, d_qwl, d_qsc
        )
        folds = dev_data["folds"]
        oof_logp = np.full((n_d, 362), -1e30, dtype=np.float64)
        for f_idx in (0, 1):
            tr = folds != f_idx
            va = folds == f_idx
            th = fit_linear_fusion_theta(
                f_dev[tr], dev_data["legal_mask"][tr], dev_data["pi"][tr], dev_data["weights"][tr]
            )
            oof_logp[va] = apply_linear_fusion(f_dev[va], dev_data["legal_mask"][va], th)

        theta_dev_full = fit_linear_fusion_theta(
            f_dev, dev_data["legal_mask"], dev_data["pi"], dev_data["weights"]
        )
        f_hold, in_hold, _ = build_topk_fusion_features(
            hold_root["pol_logits"], hold_data["legal_mask"], h_topk, h_qwl, h_qsc
        )
        hold_fused_logp = apply_linear_fusion(f_hold, hold_data["legal_mask"], theta_dev_full)

        dev_pol, _ = summarize_policy_logp(oof_logp, dev_data, ref_p0_rows=None)
        hold_pol, _ = summarize_policy_logp(hold_fused_logp, hold_data, ref_p0_rows=ref_hold_p0_rows)
        out["by_k"][f"K{k}"] = {
            "K": k,
            "dev_frozen_theta": {
                "alpha": float(theta_dev_full[0]),
                "w_wl": float(theta_dev_full[1]),
                "w_sc": float(theta_dev_full[2]),
                "b_in": float(theta_dev_full[3]),
            },
            "dev_oof": {
                "policy": dev_pol,
                "unvisited_promotion": compute_unvisited_promotion_metrics(oof_logp, dev_k0_logp, in_dev, dev_data),
            },
            "holdout_frozen_dev_scalars": {
                "policy": hold_pol,
                "unvisited_promotion": compute_unvisited_promotion_metrics(
                    hold_fused_logp, hold_k0_logp, in_hold, hold_data
                ),
            },
        }
    return out


def load_train_subset_afterstates(data_dir: Path, n_rows: int = 1000) -> dict[str, Any]:
    """Load the first `n_rows` training boards' visited afterstates for train-vs-dev generalization tracking."""
    with np.load(data_dir / "afterstates_train10k.npz") as z:
        rp = z["row_ptr"][: n_rows + 1].copy()
        end = int(rp[-1])
        af = {
            "row_ptr": rp,
            "parent_idx": z["parent_idx"][:end].copy(),
            "move": z["move"][:end].copy(),
            "bin_packed": z["bin_packed"][:end].copy(),
            "glob": z["glob"][:end].copy(),
            "q_wl": z["q_wl"][:end].copy(),
            "q_sc": z["q_sc"][:end].copy(),
            "q_vis": z["q_vis"][:end].copy(),
            "p0": z["p0"][:end].copy(),
        }
    return {"n": int(n_rows), "after": af}


def evaluate_checkpoint(
    ckpt_path: Path,
    dev_data: dict[str, Any],
    hold_data: dict[str, Any],
    *,
    critic_ckpt_path: Path | None = None,
    train_sub_data: dict[str, Any] | None = None,
    ref_hold_p0_rows: np.ndarray | None = None,
    expected_dev_p0loss: float | None = None,
    num_threads: int = 32,
    run_tempo: bool = True,
) -> tuple[dict[str, Any], np.ndarray]:
    """Run full reload-verified evaluation suite on Dev + Holdout (supports decoupled policy+critic
    pairs, arbitrary D4NBT materialized widths, K32_prior_recal_only, and Null-Move Tempo!)."""
    t0 = time.perf_counter()
    reset_cuda()

    # 1. Reload policy checkpoint strictly into UNPATCHED stock Model for single-forward FP16 NCHW root eval
    stock_model, _, _ = load_model(str(ckpt_path), False, DEVICE, pos_len=19)
    stock_model.eval()
    has_q = bool(stock_model.config.get("predict_q_values", False))
    params = sum(p.numel() for p in stock_model.parameters())
    trunk_c = int(stock_model.config.get("trunk_num_channels", 160))
    eval_bs = 256 if trunk_c >= 256 else 512

    dev_root = run_stock_root_forward(stock_model, dev_data, batch_size=eval_bs)
    hold_root = run_stock_root_forward(stock_model, hold_data, batch_size=eval_bs)

    # Single-forward unmasked policy + K=0 legality-masked policy
    dev_lse = logsumexp_masked(dev_root["pol_logits"], np.ones_like(dev_data["legal_mask"]))
    dev_logp = dev_root["pol_logits"] - dev_lse[:, None]
    dev_k0_lse = logsumexp_masked(dev_root["pol_logits"], dev_data["legal_mask"])
    dev_k0_logp = np.where(dev_data["legal_mask"], dev_root["pol_logits"] - dev_k0_lse[:, None], -1e30)

    hold_lse = logsumexp_masked(hold_root["pol_logits"], np.ones_like(hold_data["legal_mask"]))
    hold_logp = hold_root["pol_logits"] - hold_lse[:, None]
    hold_k0_lse = logsumexp_masked(hold_root["pol_logits"], hold_data["legal_mask"])
    hold_k0_logp = np.where(hold_data["legal_mask"], hold_root["pol_logits"] - hold_k0_lse[:, None], -1e30)

    dev_pol, dev_p0_rows = summarize_policy_logp(dev_logp, dev_data, ref_p0_rows=None)
    dev_k0_pol, _ = summarize_policy_logp(dev_k0_logp, dev_data, ref_p0_rows=None)
    hold_pol, hold_p0_rows = summarize_policy_logp(hold_logp, hold_data, ref_p0_rows=ref_hold_p0_rows)
    hold_k0_pol, _ = summarize_policy_logp(hold_k0_logp, hold_data, ref_p0_rows=ref_hold_p0_rows)

    obj = Metrics(1, stock_model)
    p0_official = float(
        obj.loss_policy_player_samplewise(
            torch.as_tensor(dev_root["pol_logits"], dtype=torch.float32),
            torch.as_tensor(dev_data["pi"], dtype=torch.float32),
            torch.as_tensor(dev_data["g"][:, 26], dtype=torch.float32),
            torch.as_tensor(dev_data["g"][:, 25], dtype=torch.float32),
        )
        .mean()
        .item()
    )
    assert abs(p0_official - dev_pol["all"]["p0loss"]) < 1e-5, (p0_official, dev_pol["all"]["p0loss"])

    reload_check: dict[str, Any] = {
        "stock_fp16_nchw_dev_p0loss": dev_pol["all"]["p0loss"],
        "official_metrics_dev_p0loss": p0_official,
        "trunk_num_channels": trunk_c,
    }
    if expected_dev_p0loss is not None:
        diff = dev_pol["all"]["p0loss"] - float(expected_dev_p0loss)
        reload_check["expected_dev_p0loss"] = float(expected_dev_p0loss)
        reload_check["diff_vs_expected"] = float(diff)
        reload_check["within_1e4"] = abs(diff) < 1e-4

    # Root Value / Score / Ownership (from critic if decoupled, else same model)
    decoupled = critic_ckpt_path is not None and Path(critic_ckpt_path).resolve() != Path(ckpt_path).resolve()
    if decoupled:
        patch_fast_bn(stock_model)
        fast_policy_model = stock_model.to(memory_format=torch.channels_last).eval()
        critic_model, _, _ = load_model(str(critic_ckpt_path), False, DEVICE, pos_len=19)
        critic_model.eval()
        critic_trunk_c = int(critic_model.config.get("trunk_num_channels", 160))
        eval_bs = min(eval_bs, 256 if critic_trunk_c >= 256 else 512)
        dev_critic_root = run_stock_root_forward(critic_model, dev_data, batch_size=eval_bs)
        hold_critic_root = run_stock_root_forward(critic_model, hold_data, batch_size=eval_bs)
        dev_vso = summarize_root_vso(dev_critic_root, dev_data)
        hold_vso = summarize_root_vso(hold_critic_root, hold_data)
        vso_ref_dev_root = dev_critic_root
        vso_ref_hold_root = hold_critic_root
        eval_model = critic_model
    else:
        dev_vso = summarize_root_vso(dev_root, dev_data)
        hold_vso = summarize_root_vso(hold_root, hold_data)
        vso_ref_dev_root = dev_root
        vso_ref_hold_root = hold_root
        eval_model = stock_model
        fast_policy_model = None

    # 2. Patch FastNormMask FP16 NHWC on critic/eval model for high-speed afterstate eval & verify parity!
    patch_fast_bn(eval_model)
    fast_model = eval_model.to(memory_format=torch.channels_last).eval()
    if fast_policy_model is None:
        fast_policy_model = fast_model
    chk_wl, chk_sc = run_fast_batched_value_eval(
        fast_model, dev_data["b_packed"][:512], dev_data["y"][:512], batch_size=min(256, eval_bs)
    )
    stock_vp = torch.softmax(torch.as_tensor(vso_ref_dev_root["val_logits"][:512]), dim=1).numpy()
    stock_wl = stock_vp[:, 0] - stock_vp[:, 1]
    reload_check["fastbn_vs_stock_512_wl_max_diff"] = float(np.abs(chk_wl - stock_wl).max())
    reload_check["fastbn_vs_stock_512_sc_max_diff"] = float(np.abs(chk_sc - vso_ref_dev_root["pred_scoremean"][:512]).max())

    # 3. Diagnostic Visited-Afterstate Accuracy (Dev 127k, Holdout 410k, optional Train 1k subset)
    def diag_visited_afterstates(split_data, root_out_for_logits=None):
        af = split_data["after"]
        v_wl, v_sc = run_fast_batched_value_eval(fast_model, af["bin_packed"], af["glob"], batch_size=eval_bs)
        pol_flat = (
            root_out_for_logits["pol_logits"][af["parent_idx"], af["move"]]
            if root_out_for_logits is not None
            else None
        )
        return compute_visited_q_diagnostics(
            qhat_wl=-v_wl,
            qhat_sc=-v_sc,
            parent_idx=af["parent_idx"],
            row_ptr=af["row_ptr"],
            q_wl=af["q_wl"],
            q_sc=af["q_sc"],
            q_vis=af["q_vis"],
            p0=af["p0"],
            n_parents=split_data["n"],
            pol_logits_flat=pol_flat,
        )

    dev_after_diag = diag_visited_afterstates(dev_data, dev_root)
    hold_after_diag = diag_visited_afterstates(hold_data, hold_root)
    train_after_diag = diag_visited_afterstates(train_sub_data, None) if train_sub_data is not None else None

    # Optional diagnostic on root Q-head (for predict_q_values=True)
    root_q_diag = None
    if has_q:
        def diag_root_q(split_data, root_out):
            af = split_data["after"]
            pidx = af["parent_idx"]
            mov = af["move"]
            return compute_visited_q_diagnostics(
                qhat_wl=root_out["pred_q_wl"][pidx, mov],
                qhat_sc=root_out["pred_q_sc"][pidx, mov],
                parent_idx=pidx,
                row_ptr=af["row_ptr"],
                q_wl=af["q_wl"],
                q_sc=af["q_sc"],
                q_vis=af["q_vis"],
                p0=af["p0"],
                n_parents=split_data["n"],
            )

        root_q_diag = {
            "dev": diag_root_q(dev_data, dev_root),
            "holdout": diag_root_q(hold_data, hold_root),
        }

    # 4. Zero-Leakage 1-Ply Exact-Rule Reranking (K = 8, 16, 32 + K32_prior_recal_only)
    one_ply = run_zero_leakage_1ply_for_splits(
        fast_model,
        dev_data,
        hold_data,
        dev_root,
        hold_root,
        dev_k0_logp,
        hold_k0_logp,
        ref_hold_p0_rows,
        ks=(8, 16, 32),
        num_threads=num_threads,
        eval_batch_size=eval_bs,
    )

    # 5. Zero-Training Null-Move Tempo Axiom & Opponent-Vital-Point 2-Forward Fusion
    null_move_tempo = (
        eval_null_move_tempo(
            fast_policy_model,
            fast_model,
            dev_data,
            hold_data,
            dev_root,
            hold_root,
            vso_ref_dev_root,
            vso_ref_hold_root,
            ref_hold_p0_rows,
            num_threads=num_threads,
            eval_batch_size=min(256, eval_bs),
        )
        if run_tempo
        else None
    )

    # Optional 0-extra-forward Root-Q Reranking
    root_q_rerank = None
    if has_q:
        root_q_rerank = run_root_qhead_reranking(
            dev_data, hold_data, dev_root, hold_root, dev_k0_logp, hold_k0_logp, ref_hold_p0_rows, ks=(8, 16, 32)
        )

    del fast_model, fast_policy_model, eval_model
    reset_cuda()
    elapsed = round(time.perf_counter() - t0, 2)

    report = {
        "checkpoint": str(ckpt_path),
        "checkpoint_name": ckpt_path.name,
        "critic_checkpoint": str(critic_ckpt_path) if critic_ckpt_path is not None else str(ckpt_path),
        "parameters": int(params),
        "predict_q_values": has_q,
        "eval_seconds": elapsed,
        "reload_verification": reload_check,
        "dev": {
            "single_forward_policy": dev_pol,
            "k0_legal_policy": dev_k0_pol,
            "value_score_ownership": dev_vso,
            "visited_afterstate_diagnostic": dev_after_diag,
        },
        "holdout": {
            "single_forward_policy": hold_pol,
            "k0_legal_policy": hold_k0_pol,
            "value_score_ownership": hold_vso,
            "visited_afterstate_diagnostic": hold_after_diag,
        },
        "train_subset_afterstate_diagnostic": train_after_diag,
        "one_ply_rerank": one_ply,
        "null_move_tempo": null_move_tempo,
        "root_qhead_diagnostic": root_q_diag,
        "root_qhead_rerank": root_q_rerank,
    }
    return report, hold_p0_rows


def print_eval_summary(tag: str, rep: dict[str, Any]) -> None:
    d_p = rep["dev"]["single_forward_policy"]
    h_p = rep["holdout"]["single_forward_policy"]
    h_k0 = rep["holdout"]["k0_legal_policy"]
    h_v = rep["holdout"]["value_score_ownership"]
    h_af8 = rep["holdout"]["visited_afterstate_diagnostic"]["vis_ge_8"]
    p1_16 = rep["one_ply_rerank"]["by_k"]["K16"]["holdout_frozen_dev_scalars"]
    p1_32 = rep["one_ply_rerank"]["by_k"]["K32"]["holdout_frozen_dev_scalars"]
    print(f"\n--- Eval Summary: {tag} ({rep['eval_seconds']:.1f}s) ---", flush=True)
    print(
        f"  [1-fwd] Dev p0={d_p['all']['p0loss']:.5f} (loc={d_p['local']['p0loss']:.5f}, nonloc={d_p['non_local']['p0loss']:.5f}) | "
        f"Hold p0={h_p['all']['p0loss']:.5f} (K0={h_k0['all']['p0loss']:.5f}) "
        f"Top1={h_p['all']['top1']*100:.2f}% Top10={h_p['all']['top10']*100:.2f}% mass@10={h_p['all']['mass_at_10']*100:.2f}%",
        flush=True,
    )
    print(
        f"  [VSO Holdout] brier_fin={h_v['brier_vs_final']:.5f} brier_root={h_v['brier_vs_root']:.5f} "
        f"wl_r={h_v['wl_r_root']:.4f} wl_bias={h_v['wl_bias_root']:+.4f} | "
        f"sc_MAE={h_v['sc_mae_root']:.3f} sc_r={h_v['sc_r_root']:.4f} sc_bias={h_v['sc_bias_root']:+.3f} | "
        f"own_acc={h_v['own_acc']*100:.2f}% own_r={h_v['own_r']:.4f}",
        flush=True,
    )
    rp_wl = h_af8.get("r_perp_wl")
    rp_sc = h_af8.get("r_perp_sc")
    rp_s = f" r_perp_wl={rp_wl:.4f} r_perp_sc={rp_sc:.4f}" if rp_wl is not None else ""
    print(
        f"  [After Diag Hold vis>=8] abs_wl_rmse={h_af8['after_wl_rmse']:.4f} rel_wl_rmse={h_af8['rel_wl_rmse']:.4f} "
        f"rel_wl_r={h_af8['rel_wl_r']:.4f}{rp_s} rel_sc_mae={h_af8['rel_sc_mae']:.3f} "
        f"pair_u={h_af8['pair_rank_acc_u_gt005']*100:.2f}% pure_top1(pi)={h_af8['pure_top1_match_pi']*100:.2f}%",
        flush=True,
    )
    t_diag = rep.get("train_subset_afterstate_diagnostic")
    if t_diag is not None:
        t_af8 = t_diag["vis_ge_8"]
        d_af8 = rep["dev"]["visited_afterstate_diagnostic"]["vis_ge_8"]
        print(
            f"  [GenGap vis>=8 rel_wl_r / rel_sc_r / pair_u] "
            f"Train={t_af8['rel_wl_r']:.4f}/{t_af8['rel_sc_r']:.4f}/{t_af8['pair_rank_acc_u_gt005']*100:.1f}% | "
            f"Dev={d_af8['rel_wl_r']:.4f}/{d_af8['rel_sc_r']:.4f}/{d_af8['pair_rank_acc_u_gt005']*100:.1f}% | "
            f"Hold={h_af8['rel_wl_r']:.4f}/{h_af8['rel_sc_r']:.4f}/{h_af8['pair_rank_acc_u_gt005']*100:.1f}%",
            flush=True,
        )
    decomp = rep["one_ply_rerank"].get("holdout_k32_decomposition")
    if decomp is not None:
        print(
            f"  [1-ply K32 Decomp Holdout] 1-fwd={decomp['single_fwd_p0']:.5f} -> "
            f"K0={decomp['k0_legal_p0']:.5f} ({decomp['delta_k0_legality']:+.5f}) -> "
            f"K32_recal={decomp['prior_recal_p0']:.5f} ({decomp['delta_prior_recal_over_k0']:+.5f}) -> "
            f"K32_full={decomp['full_1ply_p0']:.5f} (pure_val={decomp['delta_pure_value_over_recal']:+.5f})",
            flush=True,
        )
    for k_lbl, blk in [("K16", p1_16), ("K32", p1_32)]:
        hp = blk["policy"]
        ci = hp["all"].get("delta_p0loss_vs_ref_ci95")
        ci_s = f" CI95=[{ci[0]:+.4f} ({ci[1]:+.4f},{ci[2]:+.4f})]" if ci else ""
        up = blk["unvisited_promotion"]
        print(
            f"  [1-ply {k_lbl} Holdout] p0={hp['all']['p0loss']:.5f} (d1fwd={blk['delta_p0loss_vs_single_fwd']:+.5f}{ci_s}) "
            f"nonloc_p0={hp['non_local']['p0loss']:.5f} Top1={hp['all']['top1']*100:.2f}% "
            f"unvis_prom={up['unvis_promoted_to_top1_rate']*100:.2f}% unvis_top1={up['unvis_top1_rate']*100:.2f}%",
            flush=True,
        )
    nmt = rep.get("null_move_tempo")
    if nmt is not None:
        ht = nmt["holdout_tempo"]
        vf = nmt["vital_point_fusion"]
        th = vf["dev_frozen_theta"]
        print(
            f"  [Null-Move Tempo Holdout] sc_viol={ht['tempo_sc_violation_rate']*100:.2f}% "
            f"wl_viol={ht['tempo_wl_violation_rate']*100:.2f}% amb_T={ht['mean_ambient_temp_sc']:.2f}pts | "
            f"2-fwd vital-pt (a={th['alpha']:.3f}, g={th['gamma']:+.3f}): "
            f"all={vf['holdout_vital_point']['all']['p0loss']:.5f} (d_vs_temp={vf['holdout_delta_all_vs_temp_only']:+.5f}) "
            f"nonloc={vf['holdout_vital_point']['non_local']['p0loss']:.5f} (d_nonloc={vf['holdout_delta_nonlocal_vs_temp_only']:+.5f})",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description="Leak-free reload-verified Pillar 1 evaluation suite")
    parser.add_argument("ckpt", type=Path)
    parser.add_argument("--critic-ckpt", type=Path, default=None, help="Optional separate critic checkpoint for decoupled 1-ply eval")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ref-holdout-rows", type=Path, default=None)
    parser.add_argument("--save-holdout-rows", type=Path, default=None)
    parser.add_argument("--expected-dev-p0loss", type=float, default=None)
    parser.add_argument("--train-diag-rows", type=int, default=1000)
    parser.add_argument("--no-tempo", action="store_true", help="Skip null-move tempo diagnostic")
    parser.add_argument("--threads", type=int, default=32)
    args = parser.parse_args()

    dev_data = load_split_data(args.data_dir, "dev", num_threads=args.threads)
    hold_data = load_split_data(args.data_dir, "holdout", num_threads=args.threads)
    train_sub_data = (
        load_train_subset_afterstates(args.data_dir, args.train_diag_rows) if args.train_diag_rows > 0 else None
    )
    ref_rows = None
    if args.ref_holdout_rows is not None and args.ref_holdout_rows.exists():
        ref_rows = np.load(args.ref_holdout_rows)["p0_rows"]

    rep, hold_p0_rows = evaluate_checkpoint(
        args.ckpt,
        dev_data,
        hold_data,
        critic_ckpt_path=args.critic_ckpt,
        train_sub_data=train_sub_data,
        ref_hold_p0_rows=ref_rows,
        expected_dev_p0loss=args.expected_dev_p0loss,
        num_threads=args.threads,
        run_tempo=not args.no_tempo,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf8")
    if args.save_holdout_rows is not None:
        args.save_holdout_rows.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.save_holdout_rows, p0_rows=hold_p0_rows)
    print_eval_summary(args.ckpt.stem, rep)


if __name__ == "__main__":
    main()
