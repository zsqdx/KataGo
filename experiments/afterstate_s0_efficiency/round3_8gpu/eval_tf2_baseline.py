"""Fast (<25s) KataGo C++ CUDA baseline evaluator for official `kata1-tf2-b10c384-s2941M-d5872M.bin.gz`.

Scores official `kata1-tf2-b10c384` via `katago_nn_eval` on:
  - Dec 2026 Dev (`dec2026_dev_8192.npz`)
  - Dec 2026 Holdout (`dec2026_holdout_16384.npz`)
  - Round 1/2 Holdout (`holdout19.npz` + `holdout19_extra.npz`)
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np


def _neighbors4(mask: np.ndarray) -> np.ndarray:
    z = np.pad(mask, ((0, 0), (1, 1), (1, 1)), constant_values=False)
    return z[:, 1:-1, :-2] | z[:, 1:-1, 2:] | z[:, :-2, 1:-1] | z[:, 2:, 1:-1]


def compute_local_mask(planes_bool: np.ndarray, pi: np.ndarray) -> np.ndarray:
    n = len(planes_bool)
    recent = planes_bool[:, 9].copy()
    for _ in range(3):
        recent = recent | _neighbors4(recent)
    local_pts = (recent | _neighbors4(planes_bool[:, 3] | planes_bool[:, 4])) & ~(
        planes_bool[:, 1] | planes_bool[:, 2] | planes_bool[:, 6]
    )
    return (pi[:, :361] * local_pts.reshape(n, 361)).sum(axis=1) >= 0.5


def load_eval_split(npz_path: Path, extra_path: Path | None = None) -> dict[str, np.ndarray]:
    with np.load(npz_path) as z:
        if "binaryInputNCHWPacked" in z.files:
            packed = z["binaryInputNCHWPacked"]
            glob = z["globalInputNC"].astype(np.float32)
            gt = z["globalTargetsNC"].astype(np.float32)
            p_raw = z["policyTargetsNCMove"][:, 0, :].astype(np.float32)
            v_tgt = z["valueTargetsNCHW"].astype(np.float32) if "valueTargetsNCHW" in z.files else None
        else:
            packed = z["b"]
            glob = z["y"].astype(np.float32)
            gt = z["g"].astype(np.float32)
            p_raw = z["p"].astype(np.float32)
            v_tgt = None
    if v_tgt is None and extra_path is not None and extra_path.is_file():
        with np.load(extra_path) as ze:
            if "v" in ze.files:
                v_tgt = ze["v"].astype(np.float32)

    n = len(glob)
    planes_bool = np.unpackbits(packed, axis=2)[:, :, :361].reshape(n, 22, 19, 19).astype(bool)
    pi = np.maximum(p_raw, 0.0)
    pi_sum = pi.sum(axis=1, keepdims=True)
    pi = np.where(pi_sum > 0, pi / np.maximum(pi_sum, 1e-12), 0.0)
    out = {
        "x_f32": planes_bool.astype(np.float32),
        "planes_bool": planes_bool,
        "glob": glob,
        "gt": gt,
        "pi": pi,
    }
    if v_tgt is not None:
        out["v_tgt"] = v_tgt
    return out


class CppEvalClient:
    def __init__(self, nn_eval_bin: Path, model_path: Path, max_batch: int = 512, use_fp16: bool = True):
        self.shm_dir = Path("/dev/shm") if Path("/dev/shm").is_dir() else Path(tempfile.gettempdir())
        self.tag = f"eval_tf2_{os.getpid()}_{int(time.time()*1e6)}"
        cmd = [str(nn_eval_bin), "--serve", str(model_path), str(int(max_batch)), "1" if use_fp16 else "0"]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)
        assert self.proc.stdout is not None and self.proc.stdin is not None
        ready = self.proc.stdout.readline().strip()
        if not ready.startswith("READY "):
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"katago_nn_eval failed: {ready!r} | {err!r}")
        self.ready = ready

    def __enter__(self) -> "CppEvalClient":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.proc.poll() is None:
            try:
                assert self.proc.stdin is not None
                self.proc.stdin.write("QUIT\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=10)
            except Exception:
                self.proc.kill()
        for suf in ("x.bin", "g.bin", "pol.bin", "val.bin", "sc.bin", "own.bin"):
            p = self.shm_dir / f"{self.tag}_{suf}"
            if p.exists():
                try:
                    p.unlink()
                except OSError:
                    pass

    def run_all(self, x_f32: np.ndarray, glob: np.ndarray, need_own: bool, chunk: int = 4096):
        n = len(x_f32)
        pol_all = np.empty((n, 362), dtype=np.float32)
        val_all = np.empty((n, 3), dtype=np.float32)
        sc_all = np.empty((n,), dtype=np.float32)
        own_all = np.empty((n, 19, 19), dtype=np.float32) if need_own else None
        x_p = self.shm_dir / f"{self.tag}_x.bin"
        g_p = self.shm_dir / f"{self.tag}_g.bin"
        pol_p = self.shm_dir / f"{self.tag}_pol.bin"
        val_p = self.shm_dir / f"{self.tag}_val.bin"
        sc_p = self.shm_dir / f"{self.tag}_sc.bin"
        own_p = self.shm_dir / f"{self.tag}_own.bin"
        assert self.proc.stdin is not None and self.proc.stdout is not None
        for i in range(0, n, chunk):
            j = min(n, i + chunk)
            m = j - i
            np.ascontiguousarray(x_f32[i:j], dtype=np.float32).tofile(x_p)
            np.ascontiguousarray(glob[i:j], dtype=np.float32).tofile(g_p)
            self.proc.stdin.write(f"EVAL {m} {1 if need_own else 0} {x_p} {g_p} {pol_p} {val_p} {sc_p} {own_p}\n")
            self.proc.stdin.flush()
            resp = self.proc.stdout.readline().strip()
            if not resp.startswith("OK "):
                raise RuntimeError(f"EVAL failed: {resp!r}")
            pol_all[i:j] = np.fromfile(pol_p, dtype=np.float32).reshape(m, 362)
            val_all[i:j] = np.fromfile(val_p, dtype=np.float32).reshape(m, 3)
            sc_all[i:j] = np.fromfile(sc_p, dtype=np.float32).reshape(m)
            if need_own and own_all is not None:
                own_all[i:j] = np.fromfile(own_p, dtype=np.float32).reshape(m, 19, 19)
        return pol_all, val_all, sc_all, own_all


def _weighted_ce(logits: np.ndarray, pi: np.ndarray, w: np.ndarray, temp: float = 1.0) -> float:
    lg = logits * float(temp)
    m = lg.max(axis=1, keepdims=True)
    lse = m[:, 0] + np.log(np.exp(lg - m).sum(axis=1))
    ce = lse - (pi * lg).sum(axis=1)
    return float((ce * w).sum() / max(float(w.sum()), 1e-12))


def _fit_temp(logits: np.ndarray, pi: np.ndarray, w: np.ndarray) -> float:
    # Fast golden-section search in [0.3, 2.5]
    lo, hi = 0.3, 2.5
    phi = (5.0 ** 0.5 - 1.0) / 2.0
    c = hi - phi * (hi - lo)
    d = lo + phi * (hi - lo)
    fc = _weighted_ce(logits, pi, w, c)
    fd = _weighted_ce(logits, pi, w, d)
    for _ in range(30):
        if fc < fd:
            hi, d, fd = d, c, fc
            c = hi - phi * (hi - lo)
            fc = _weighted_ce(logits, pi, w, c)
        else:
            lo, c, fc = c, d, fd
            d = lo + phi * (hi - lo)
            fd = _weighted_ce(logits, pi, w, d)
    return 0.5 * (lo + hi)


def compute_metrics(
    split: dict[str, np.ndarray],
    pol_logits: np.ndarray,
    val_logits: np.ndarray,
    pred_sc: np.ndarray,
    pred_own: np.ndarray | None,
    recal_temp: float | None = None,
) -> dict[str, Any]:
    gt = split["gt"]
    pi = split["pi"]
    gw = gt[:, 25]
    pw = gw * gt[:, 26]
    vw = gw * gt[:, 27]

    # Exact p0loss (raw + recalibrated)
    p0_raw = _weighted_ce(pol_logits, pi, pw, 1.0)
    fit_t = _fit_temp(pol_logits, pi, pw) if recal_temp is None else recal_temp
    p0_recal = _weighted_ce(pol_logits, pi, pw, fit_t)

    # Local vs non-local
    local_mask = compute_local_mask(split["planes_bool"], pi)
    p0_loc = _weighted_ce(pol_logits[local_mask], pi[local_mask], pw[local_mask], 1.0)
    p0_nonloc = _weighted_ce(pol_logits[~local_mask], pi[~local_mask], pw[~local_mask], 1.0)
    p0_loc_rec = _weighted_ce(pol_logits[local_mask], pi[local_mask], pw[local_mask], fit_t)
    p0_nonloc_rec = _weighted_ce(pol_logits[~local_mask], pi[~local_mask], pw[~local_mask], fit_t)

    # Top-1, Top-10, mass@10
    valid_p = pw > 0
    pv = pw[valid_p]
    pred_top1 = pol_logits[valid_p].argmax(axis=1)
    tgt_top1 = pi[valid_p].argmax(axis=1)
    top1 = float(((pred_top1 == tgt_top1) * pv).sum() / pv.sum())
    top10_idx = np.argpartition(pol_logits[valid_p], -10, axis=1)[:, -10:]
    in_top10 = (top10_idx == tgt_top1[:, None]).any(axis=1)
    top10 = float((in_top10 * pv).sum() / pv.sum())
    mass10 = float((np.take_along_axis(pi[valid_p], top10_idx, axis=1).sum(axis=1) * pv).sum() / pv.sum())

    # Value & score metrics (true [0, 1] Brier matching eval_suite.py + [-1, +1] WL MSE)
    vp = np.exp(val_logits - val_logits.max(axis=1, keepdims=True))
    vp = vp / vp.sum(axis=1, keepdims=True)
    pred_win = vp[:, 0] + 0.5 * vp[:, 2]
    pred_wl = vp[:, 0] - vp[:, 1]
    tgt_win_fin = gt[:, 0] + 0.5 * gt[:, 2]
    tgt_win_rt = gt[:, 16] + 0.5 * gt[:, 18]
    tgt_wl_fin = gt[:, 0] - gt[:, 1]
    tgt_wl_rt = gt[:, 16] - gt[:, 17]
    tgt_sc_rt = gt[:, 19]

    # Exact active value mask matching eval_suite.py / metrics_pytorch.py (non-noresult, active value head)
    val_active = (gt[:, 35] < 1.0) & (gt[:, 2] == 0.0) & (gw > 0.0)
    if val_active.any():
        w_va = gw[val_active] * (1.0 - gt[val_active, 35])
        w_va_sum = max(float(w_va.sum()), 1e-12)
        brier_fin_active = float((((pred_win[val_active] - tgt_win_fin[val_active]) ** 2) * w_va).sum() / w_va_sum)
        wl_mse_fin_active = float((((pred_wl[val_active] - tgt_wl_fin[val_active]) ** 2) * w_va).sum() / w_va_sum)
    else:
        brier_fin_active = float("nan")
        wl_mse_fin_active = float("nan")

    v_mask = vw > 0
    w_v = vw[v_mask]
    w_v_sum = max(float(w_v.sum()), 1e-12)
    brier_fin_ownmask = float((((pred_win[v_mask] - tgt_win_fin[v_mask]) ** 2) * w_v).sum() / w_v_sum)
    brier_rt = float((((pred_win[v_mask] - tgt_win_rt[v_mask]) ** 2) * w_v).sum() / w_v_sum)
    wl_mse_fin = float((((pred_wl[v_mask] - tgt_wl_fin[v_mask]) ** 2) * w_v).sum() / w_v_sum)
    wl_mse_rt = float((((pred_wl[v_mask] - tgt_wl_rt[v_mask]) ** 2) * w_v).sum() / w_v_sum)
    wl_rmse_rt = float(np.sqrt(wl_mse_rt))
    wl_bias_rt = float(((pred_wl[v_mask] - tgt_wl_rt[v_mask]) * w_v).sum() / w_v_sum)
    wl_r_rt = float(np.corrcoef(pred_wl[v_mask], tgt_wl_rt[v_mask])[0, 1])

    sc_err = pred_sc[v_mask] - tgt_sc_rt[v_mask]
    sc_mae_rt = float((np.abs(sc_err) * w_v).sum() / w_v_sum)
    sc_rmse_rt = float(np.sqrt(((sc_err ** 2) * w_v).sum() / w_v_sum))
    sc_bias_rt = float((sc_err * w_v).sum() / w_v_sum)
    sc_r_rt = float(np.corrcoef(pred_sc[v_mask], tgt_sc_rt[v_mask])[0, 1])

    # Large-score slope (|true_sc_rt| >= 10)
    gt10 = v_mask & (np.abs(tgt_sc_rt) >= 10.0)
    if gt10.sum() >= 20:
        x_s = tgt_sc_rt[gt10]
        y_s = pred_sc[gt10]
        sc_slope_gt10 = float(np.cov(x_s, y_s)[0, 1] / max(float(np.var(x_s)), 1e-12))
    else:
        sc_slope_gt10 = float("nan")

    brier_fin = brier_fin_active if np.isfinite(brier_fin_active) else brier_fin_ownmask
    res: dict[str, Any] = {
        "n_rows": int(len(gt)),
        "p0loss_raw": round(p0_raw, 5),
        "p0loss_recal": round(p0_recal, 5),
        "recal_temp": round(fit_t, 5),
        "p0loss_local_raw": round(p0_loc, 5),
        "p0loss_nonlocal_raw": round(p0_nonloc, 5),
        "p0loss_local_recal": round(p0_loc_rec, 5),
        "p0loss_nonlocal_recal": round(p0_nonloc_rec, 5),
        "top1": round(top1, 5),
        "top10": round(top10, 5),
        "mass10": round(mass10, 5),
        "brier_fin": round(brier_fin, 5),
        "brier_fin_ownmask": round(brier_fin_ownmask, 5),
        "brier_rt": round(brier_rt, 5),
        "wl_mse_fin": round(wl_mse_fin_active if np.isfinite(wl_mse_fin_active) else wl_mse_fin, 5),
        "wl_mse_fin_ownmask": round(wl_mse_fin, 5),
        "wl_mse_rt": round(wl_mse_rt, 5),
        "wl_rmse_rt": round(wl_rmse_rt, 5),
        "wl_bias_rt": round(wl_bias_rt, 5),
        "wl_r_rt": round(wl_r_rt, 5),
        "sc_mae_rt": round(sc_mae_rt, 4),
        "sc_rmse_rt": round(sc_rmse_rt, 4),
        "sc_bias_rt": round(sc_bias_rt, 4),
        "sc_r_rt": round(sc_r_rt, 5),
        "sc_slope_gt10": round(sc_slope_gt10, 4),
    }

    if pred_own is not None and "v_tgt" in split:
        own_t = split["v_tgt"][:, 0, :, :]
        own_valid = v_mask & (np.abs(own_t).sum(axis=(1, 2)) > 0)
        if own_valid.any():
            po = pred_own[own_valid].reshape(-1)
            to = own_t[own_valid].reshape(-1)
            nz = to != 0
            res["own_acc"] = round(float(((po[nz] > 0) == (to[nz] > 0)).mean()), 5)
            res["own_r"] = round(float(np.corrcoef(po, to)[0, 1]), 5)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--nn-eval", type=Path, required=True)
    ap.add_argument("--dec-dev", type=Path, default=Path("/root/autodl-tmp/katago_r3/data_2mo/eval/dec2026_dev_8192.npz"))
    ap.add_argument("--dec-hold", type=Path, default=Path("/root/autodl-tmp/katago_r3/data_2mo/eval/dec2026_holdout_16384.npz"))
    ap.add_argument("--r12-hold", type=Path, default=Path("/root/autodl-tmp/katago_r3/data/holdout19.npz"))
    ap.add_argument("--r12-extra", type=Path, default=Path("/root/autodl-tmp/katago_r3/data/holdout19_extra.npz"))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    out: dict[str, Any] = {"model": str(args.model), "splits": {}}
    t0 = time.perf_counter()
    with CppEvalClient(args.nn_eval, args.model, max_batch=512, use_fp16=True) as ev:
        out["cpp_ready"] = ev.ready
        dec_temp = None
        for name, p, ep in (
            ("dec2026_dev_8192", args.dec_dev, None),
            ("dec2026_holdout_16384", args.dec_hold, None),
            ("r12_holdout_12452", args.r12_hold, args.r12_extra),
        ):
            if not p.is_file():
                continue
            ts = time.perf_counter()
            sp = load_eval_split(p, ep)
            need_own = "v_tgt" in sp
            pol, val, sc, own = ev.run_all(sp["x_f32"], sp["glob"], need_own=need_own)
            use_t = dec_temp if name == "dec2026_holdout_16384" else None
            m = compute_metrics(sp, pol, val, sc, own, recal_temp=use_t)
            if name == "dec2026_dev_8192":
                dec_temp = m["recal_temp"]
            m["eval_sec"] = round(time.perf_counter() - ts, 2)
            out["splits"][name] = m
            print(
                f"[{name:22s}] p0={m['p0loss_raw']:.5f} (recal={m['p0loss_recal']:.5f} @T={m['recal_temp']:.3f}) | "
                f"Top1={100*m['top1']:.2f}% Top10={100*m['top10']:.2f}% | "
                f"NonLoc={m['p0loss_nonlocal_raw']:.5f} | "
                f"Brier_fin={m['brier_fin']:.5f} Brier_rt={m['brier_rt']:.5f} bias={m['wl_bias_rt']:+.4f} | "
                f"sc_MAE={m['sc_mae_rt']:.3f} sc_r={m['sc_r_rt']:.4f} slp10={m['sc_slope_gt10']:.3f} | "
                f"Own={100*m.get('own_acc', 0):.2f}% ({m['eval_sec']}s)",
                flush=True,
            )
    out["total_sec"] = round(time.perf_counter() - t0, 2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf8")
    print(f"Saved {args.out} ({out['total_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
