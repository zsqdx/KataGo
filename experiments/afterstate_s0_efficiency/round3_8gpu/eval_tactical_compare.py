"""Exact C++ CUDA Tactical Q-Geometry & Null-Move Tempo Comparison (Round 3).

Evaluates any list of KataGo `.bin.gz` models identically through `katago_nn_eval` on a
`dec2026_holdout_16384.npz` slice (default 2,048 rows) stepping ALL visited `q_vis >= 1`
counterfactual moves + null-move `PASS` on the fly via exact C++ `libafterstate19.so`:
  - Root single-forward policy/value/score/ownership (BOTH [0,1] Brier AND [-1,+1] WL MSE)
  - Counterfactual afterstate Q-geometry (`RelWL_r`, `RelSc_r`, `r_perp_wl`, `r_perp_sc`,
    `PairU`, `pure_afterstate_top1`, absolute `after_wl_rmse/bias`, `after_sc_mae/bias`,
    and tactical blunder slope/corr on `|q_sc - q_sc_best| >= 5 / 15 pts`)
  - Null-Move Tempo Thermography (`tempo_sc_viol`, `tempo_wl_viol`, `ambient_temp_pts`)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

ROUND3_DIR = Path(__file__).resolve().parent
PILLAR1_DIR = ROUND3_DIR.parent
for _p in (ROUND3_DIR, PILLAR1_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import afterstate19 as af19
from eval_tf2_baseline import CppEvalClient, compute_local_mask, _weighted_ce, _fit_temp


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3:
        return float("nan")
    sx = float(np.std(x))
    sy = float(np.std(y))
    if sx < 1e-12 or sy < 1e-12:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def _partial_corr(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    """Exact partial correlation corr(x, y | z) via OLS residualization."""
    if len(x) < 5:
        return float("nan")
    z_c = z - z.mean()
    vz = float(np.dot(z_c, z_c))
    if vz < 1e-12:
        return _pearson(x, y)
    x_c = x - x.mean()
    y_c = y - y.mean()
    rx = x_c - (float(np.dot(x_c, z_c)) / vz) * z_c
    ry = y_c - (float(np.dot(y_c, z_c)) / vz) * z_c
    return _pearson(rx, ry)


def build_holdout_bundle(npz_path: Path, n_rows: int, so_path: Path, cpp_threads: int = 16) -> dict[str, Any]:
    t0 = time.perf_counter()
    with np.load(npz_path) as z:
        total = len(z["globalInputNC"])
        n = min(int(n_rows), total)
        packed = np.ascontiguousarray(z["binaryInputNCHWPacked"][:n], dtype=np.uint8)
        glob = np.ascontiguousarray(z["globalInputNC"][:n], dtype=np.float32)
        gt = np.ascontiguousarray(z["globalTargetsNC"][:n], dtype=np.float32)
        p_raw = np.ascontiguousarray(z["policyTargetsNCMove"][:n, 0, :], dtype=np.float32)
        v_tgt = np.ascontiguousarray(z["valueTargetsNCHW"][:n], dtype=np.float32) if "valueTargetsNCHW" in z.files else None
        q_raw = np.ascontiguousarray(z["qValueTargetsNCMove"][:n], dtype=np.int16)  # [N, 3, 362]

    planes_bool = np.unpackbits(packed, axis=2)[:, :, :361].reshape(n, 22, 19, 19).astype(bool)
    x_root = planes_bool.astype(np.float32)
    pi = np.maximum(p_raw, 0.0)
    ps = pi.sum(axis=1, keepdims=True)
    pi = np.where(ps > 0, pi / np.maximum(ps, 1e-12), 0.0).astype(np.float32)
    local_mask = compute_local_mask(planes_bool, pi)

    # Extract all visited transitions (q_vis >= 1) and step via C++ libafterstate19.so
    q_vis_all = q_raw[:, 2, :].astype(np.int32)
    q_wl_all = q_raw[:, 0, :].astype(np.float32) / 32000.0
    q_sc_all = q_raw[:, 1, :].astype(np.float32) / 60.0

    parents, moves = np.nonzero(q_vis_all >= 1)
    parents = parents.astype(np.int32)
    moves = moves.astype(np.int16)
    af_q_wl = q_wl_all[parents, moves]
    af_q_sc = q_sc_all[parents, moves]
    af_q_vis = q_vis_all[parents, moves].astype(np.float32)

    af_bin, af_glob, af_flags = af19.step_batch(
        packed[parents], glob[parents], moves, num_threads=cpp_threads, so_path=so_path
    )
    af_ok = ((af_flags & af19.FLAG_LEGAL) != 0) & ((af_flags & af19.FLAG_ENDED_OR_PHASE) == 0)
    parents = parents[af_ok]
    moves = moves[af_ok]
    af_q_wl = af_q_wl[af_ok]
    af_q_sc = af_q_sc[af_ok]
    af_q_vis = af_q_vis[af_ok]
    af_bin = af_bin[af_ok]
    af_glob = af_glob[af_ok]
    x_af = np.unpackbits(af_bin, axis=2)[:, :, :361].reshape(len(parents), 22, 19, 19).astype(np.float32)

    # Build CSR indptr over parents
    counts = np.bincount(parents, minlength=n)
    indptr = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(counts, out=indptr[1:])

    # Null-move PASS transitions for Tempo Thermography (g14 == 0, legal & non-ended)
    pass_mv = np.full(n, 361, dtype=np.int16)
    pass_bin, pass_glob, pass_flags = af19.step_batch(packed, glob, pass_mv, num_threads=cpp_threads, so_path=so_path)
    tempo_ok = (glob[:, 14] == 0.0) & ((pass_flags & af19.FLAG_LEGAL) != 0) & ((pass_flags & af19.FLAG_ENDED_OR_PHASE) == 0)
    x_pass = np.unpackbits(pass_bin, axis=2)[:, :, :361].reshape(n, 22, 19, 19).astype(np.float32)

    print(
        f"[BUNDLE] {npz_path.name} [: {n}] -> {len(parents):,} visited transitions "
        f"({len(parents)/n:.1f}/row), {int(tempo_ok.sum())}/{n} valid pass boards ({time.perf_counter()-t0:.2f}s)",
        flush=True,
    )
    return {
        "n": n,
        "x_root": x_root,
        "glob": glob,
        "gt": gt,
        "pi": pi,
        "v_tgt": v_tgt,
        "local_mask": local_mask,
        "parents": parents,
        "moves": moves,
        "indptr": indptr,
        "af_q_wl": af_q_wl,
        "af_q_sc": af_q_sc,
        "af_q_vis": af_q_vis,
        "x_af": x_af,
        "af_glob": af_glob,
        "x_pass": x_pass,
        "pass_glob": pass_glob,
        "tempo_ok": tempo_ok,
    }


def evaluate_model_on_bundle(
    name: str,
    model_path: Path,
    nn_eval_bin: Path,
    bundle: dict[str, Any],
    use_fp16: bool = True,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    with CppEvalClient(nn_eval_bin, model_path, max_batch=512, use_fp16=use_fp16) as cli:
        ready = cli.ready
        r_pol, r_val, r_sc, r_own = cli.run_all(bundle["x_root"], bundle["glob"], need_own=(bundle["v_tgt"] is not None))
        _, af_val, af_sc, _ = cli.run_all(bundle["x_af"], bundle["af_glob"], need_own=False)
        _, p_val, p_sc, _ = cli.run_all(bundle["x_pass"], bundle["pass_glob"], need_own=False)

    dt = time.perf_counter() - t0
    gt = bundle["gt"]
    pi = bundle["pi"]
    loc = bundle["local_mask"]
    gw = gt[:, 25]
    pw = gw * gt[:, 26]
    vw = gw * gt[:, 27]

    # 1. Root Single-Forward Policy / Value / Score / Ownership
    p0_raw = _weighted_ce(r_pol, pi, pw, 1.0)
    fit_t = _fit_temp(r_pol, pi, pw)
    p0_rec = _weighted_ce(r_pol, pi, pw, fit_t)
    p0_loc = _weighted_ce(r_pol[loc], pi[loc], pw[loc], 1.0)
    p0_nonloc = _weighted_ce(r_pol[~loc], pi[~loc], pw[~loc], 1.0)

    vp_m = pw > 0
    pv = pw[vp_m]
    pt1 = r_pol[vp_m].argmax(axis=1)
    tt1 = pi[vp_m].argmax(axis=1)
    top1 = float(((pt1 == tt1) * pv).sum() / pv.sum())
    t10_idx = np.argpartition(r_pol[vp_m], -10, axis=1)[:, -10:]
    top10 = float((((t10_idx == tt1[:, None]).any(axis=1)) * pv).sum() / pv.sum())

    vp = np.exp(r_val - r_val.max(axis=1, keepdims=True))
    vp /= vp.sum(axis=1, keepdims=True)
    r_win = vp[:, 0] + 0.5 * vp[:, 2]
    r_wl = vp[:, 0] - vp[:, 1]
    t_win_fin = gt[:, 0] + 0.5 * gt[:, 2]
    t_win_rt = gt[:, 16] + 0.5 * gt[:, 18]
    t_wl_fin = gt[:, 0] - gt[:, 1]
    t_wl_rt = gt[:, 16] - gt[:, 17]
    t_sc_rt = gt[:, 19]

    val_active = (gt[:, 35] < 1.0) & (gt[:, 2] == 0.0) & (gw > 0.0)
    w_va = gw[val_active] * (1.0 - gt[val_active, 35])
    brier_fin = float((((r_win[val_active] - t_win_fin[val_active]) ** 2) * w_va).sum() / max(float(w_va.sum()), 1e-12))
    wl_mse_fin = float((((r_wl[val_active] - t_wl_fin[val_active]) ** 2) * w_va).sum() / max(float(w_va.sum()), 1e-12))

    vm = vw > 0
    wv = vw[vm]
    wvs = max(float(wv.sum()), 1e-12)
    brier_rt = float((((r_win[vm] - t_win_rt[vm]) ** 2) * wv).sum() / wvs)
    wl_mse_rt = float((((r_wl[vm] - t_wl_rt[vm]) ** 2) * wv).sum() / wvs)
    wl_bias = float(((r_wl[vm] - t_wl_rt[vm]) * wv).sum() / wvs)
    wl_r = _pearson(r_wl[vm], t_wl_rt[vm])
    sc_err = r_sc[vm] - t_sc_rt[vm]
    sc_mae = float((np.abs(sc_err) * wv).sum() / wvs)
    sc_rmse = float(np.sqrt(((sc_err ** 2) * wv).sum() / wvs))
    sc_bias = float((sc_err * wv).sum() / wvs)
    sc_r = _pearson(r_sc[vm], t_sc_rt[vm])
    gt10 = vm & (np.abs(t_sc_rt) >= 10.0)
    slp10 = float(np.cov(t_sc_rt[gt10], r_sc[gt10])[0, 1] / max(float(np.var(t_sc_rt[gt10])), 1e-12)) if gt10.sum() >= 20 else float("nan")

    own_acc = float("nan")
    if r_own is not None and bundle["v_tgt"] is not None:
        to = bundle["v_tgt"][vm, 0].reshape(-1)
        po = r_own[vm].reshape(-1)
        nz = to != 0
        if nz.any():
            own_acc = float(((po[nz] > 0) == (to[nz] > 0)).mean())

    # 2. Tactical Counterfactual Q-Geometry (-V(T(s, a)) vs exact q_wl / q_sc!)
    af_p = np.exp(af_val - af_val.max(axis=1, keepdims=True))
    af_p /= af_p.sum(axis=1, keepdims=True)
    qhat_wl = -(af_p[:, 0] - af_p[:, 1])  # parent pla perspective
    qhat_sc = -af_sc                     # parent pla perspective
    q_wl = bundle["af_q_wl"]
    q_sc = bundle["af_q_sc"]
    q_vis = bundle["af_q_vis"]
    parents = bundle["parents"]
    moves = bundle["moves"]
    indptr = bundle["indptr"]
    r_logits_af = r_pol[parents, moves]

    def _q_block(min_vis: int) -> dict[str, Any]:
        c_qh_wl, c_q_wl = [], []
        c_qh_sc, c_q_sc = [], []
        c_lg = []
        abs_e_wl, abs_e_sc = [], []
        bl5_qh_sc, bl5_q_sc = [], []
        bl15_qh_sc, bl15_q_sc = [], []
        pair_ok = 0
        pair_tot = 0
        top1_ok = 0
        top1_tot = 0

        for i in range(bundle["n"]):
            s, e = int(indptr[i]), int(indptr[i + 1])
            if e <= s:
                continue
            vis_i = q_vis[s:e]
            m = vis_i >= min_vis
            cnt = int(m.sum())
            if cnt == 0:
                continue
            qh_w = qhat_wl[s:e][m]
            qt_w = q_wl[s:e][m]
            qh_s = qhat_sc[s:e][m]
            qt_s = q_sc[s:e][m]
            lg_i = r_logits_af[s:e][m]
            abs_e_wl.append(qh_w - qt_w)
            abs_e_sc.append(qh_s - qt_s)

            if cnt >= 2:
                c_qh_wl.append(qh_w - qh_w.mean())
                c_q_wl.append(qt_w - qt_w.mean())
                c_qh_sc.append(qh_s - qh_s.mean())
                c_q_sc.append(qt_s - qt_s.mean())
                c_lg.append(lg_i - lg_i.mean())

                u_h = qh_w + 0.03 * qh_s
                u_t = qt_w + 0.03 * qt_s
                top1_tot += 1
                if int(u_h.argmax()) == int(u_t.argmax()):
                    top1_ok += 1

                # Pairwise ranking accuracy on |u_i - u_j| > 0.05
                du_t = u_t[:, None] - u_t[None, :]
                du_h = u_h[:, None] - u_h[None, :]
                mask_p = du_t > 0.05
                if mask_p.any():
                    pair_tot += int(mask_p.sum())
                    pair_ok += int((du_h[mask_p] > 0.0).sum())

                # Tactical blunder deltas vs board's best visited move
                best_idx = int(u_t.argmax())
                ds_t = qt_s - qt_s[best_idx]
                ds_h = qh_s - qh_s[best_idx]
                m5 = ds_t <= -5.0
                if m5.any():
                    bl5_qh_sc.append(ds_h[m5])
                    bl5_q_sc.append(ds_t[m5])
                m15 = ds_t <= -15.0
                if m15.any():
                    bl15_qh_sc.append(ds_h[m15])
                    bl15_q_sc.append(ds_t[m15])

        ew = np.concatenate(abs_e_wl)
        es = np.concatenate(abs_e_sc)
        rw_h = np.concatenate(c_qh_wl)
        rw_t = np.concatenate(c_q_wl)
        rs_h = np.concatenate(c_qh_sc)
        rs_t = np.concatenate(c_q_sc)
        rlg = np.concatenate(c_lg)

        out = {
            "n_trans": int(len(ew)),
            "after_wl_rmse": round(float(np.sqrt(np.mean(ew ** 2))), 5),
            "after_wl_bias": round(float(np.mean(ew)), 5),
            "after_sc_mae": round(float(np.mean(np.abs(es))), 4),
            "after_sc_bias": round(float(np.mean(es)), 4),
            "rel_wl_rmse": round(float(np.sqrt(np.mean((rw_h - rw_t) ** 2))), 5),
            "rel_sc_mae": round(float(np.mean(np.abs(rs_h - rs_t))), 4),
            "rel_wl_r": round(_pearson(rw_h, rw_t), 5),
            "rel_sc_r": round(_pearson(rs_h, rs_t), 5),
            "r_perp_wl": round(_partial_corr(rw_h, rw_t, rlg), 5),
            "r_perp_sc": round(_partial_corr(rs_h, rs_t, rlg), 5),
            "logit_q_wl_r": round(_pearson(rlg, rw_t), 5),
            "pair_u_acc": round(float(pair_ok / max(pair_tot, 1)), 5),
            "pure_after_top1": round(float(top1_ok / max(top1_tot, 1)), 5),
        }
        if bl5_q_sc:
            x5, y5 = np.concatenate(bl5_q_sc), np.concatenate(bl5_qh_sc)
            out["blunder_ge5_mae"] = round(float(np.mean(np.abs(y5 - x5))), 4)
            out["blunder_ge5_ratio"] = round(float(np.mean(y5) / min(float(np.mean(x5)), -1e-6)), 4)
        if bl15_q_sc:
            x15, y15 = np.concatenate(bl15_q_sc), np.concatenate(bl15_qh_sc)
            out["blunder_ge15_mae"] = round(float(np.mean(np.abs(y15 - x15))), 4)
            out["blunder_ge15_ratio"] = round(float(np.mean(y15) / min(float(np.mean(x15)), -1e-6)), 4)
        return out

    q_v1 = _q_block(1)
    q_v8 = _q_block(8)

    # 3. Null-Move Tempo Thermography
    pp = np.exp(p_val - p_val.max(axis=1, keepdims=True))
    pp /= pp.sum(axis=1, keepdims=True)
    p_wl = pp[:, 0] - pp[:, 1]
    tm = bundle["tempo_ok"]
    sum_sc = r_sc[tm] + p_sc[tm]
    sum_wl = r_wl[tm] + p_wl[tm]
    tempo = {
        "n_rows": int(tm.sum()),
        "tempo_sc_viol_rate": round(float((sum_sc < 0.0).mean()), 5),
        "tempo_wl_viol_rate": round(float((sum_wl < 0.0).mean()), 5),
        "ambient_temp_pts": round(float(0.5 * sum_sc.mean()), 4),
        "ambient_temp_wl": round(float(0.5 * sum_wl.mean()), 5),
    }

    return {
        "name": name,
        "model_path": str(model_path),
        "cpp_ready": ready,
        "eval_sec": round(dt, 2),
        "root": {
            "p0_raw": round(p0_raw, 5),
            "p0_recal": round(p0_rec, 5),
            "recal_temp": round(fit_t, 5),
            "p0_local": round(p0_loc, 5),
            "p0_nonlocal": round(p0_nonloc, 5),
            "top1": round(top1, 5),
            "top10": round(top10, 5),
            "brier_fin": round(brier_fin, 5),
            "wl_mse_fin": round(wl_mse_fin, 5),
            "brier_rt": round(brier_rt, 5),
            "wl_mse_rt": round(wl_mse_rt, 5),
            "wl_bias": round(wl_bias, 5),
            "wl_r": round(wl_r, 5),
            "sc_mae": round(sc_mae, 4),
            "sc_rmse": round(sc_rmse, 4),
            "sc_bias": round(sc_bias, 4),
            "sc_r": round(sc_r, 5),
            "slp10": round(slp10, 4),
            "own_acc": round(own_acc, 5),
        },
        "afterstate_vis1": q_v1,
        "afterstate_vis8": q_v8,
        "tempo": tempo,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--holdout-npz", type=Path, required=True)
    ap.add_argument("--n-rows", type=int, default=2048)
    ap.add_argument("--nn-eval-bin", type=Path, required=True)
    ap.add_argument("--so-path", type=Path, default=PILLAR1_DIR / "libafterstate19.so")
    ap.add_argument("--models", nargs="+", required=True, help="name=path pairs")
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--fp32", action="store_true")
    args = ap.parse_args()

    bundle = build_holdout_bundle(args.holdout_npz, args.n_rows, args.so_path)
    results: dict[str, Any] = {
        "holdout_npz": str(args.holdout_npz),
        "n_rows": bundle["n"],
        "n_visited_trans": int(len(bundle["parents"])),
        "models": {},
    }
    for spec in args.models:
        name, path_s = spec.split("=", 1)
        print(f"\n[EVAL] {name} -> {path_s}", flush=True)
        res = evaluate_model_on_bundle(name, Path(path_s), args.nn_eval_bin, bundle, use_fp16=(not args.fp32))
        results["models"][name] = res

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf8")

    print("\n================ SIDE-BY-SIDE TACTICAL & TEMPO COMPARISON ================")
    for name, r in results["models"].items():
        rt, q1, q8, tm = r["root"], r["afterstate_vis1"], r["afterstate_vis8"], r["tempo"]
        print(f"\n[{name}] ({r['eval_sec']}s) | {r['cpp_ready']}")
        print(
            f"  ROOT  : p0={rt['p0_raw']:.5f} (rec={rt['p0_recal']:.5f}, loc={rt['p0_local']:.5f}, nonloc={rt['p0_nonlocal']:.5f}) "
            f"Top1={100*rt['top1']:.2f}% | Brier_fin={rt['brier_fin']:.5f} (wl_mse={rt['wl_mse_fin']:.5f}) "
            f"Brier_rt={rt['brier_rt']:.5f} bias={rt['wl_bias']:+.4f} | sc_MAE={rt['sc_mae']:.3f} sc_r={rt['sc_r']:.4f} "
            f"slp10={rt['slp10']:.3f} Own={100*rt['own_acc']:.2f}%"
        )
        print(
            f"  Q v>=1: RelWL_r={q1['rel_wl_r']:.4f} RelSc_r={q1['rel_sc_r']:.4f} | r_perp_wl={q1['r_perp_wl']:.4f} "
            f"r_perp_sc={q1['r_perp_sc']:.4f} | PairU={100*q1['pair_u_acc']:.2f}% AfTop1={100*q1['pure_after_top1']:.2f}% | "
            f"Af_WL_RMSE={q1['after_wl_rmse']:.4f} (bias={q1['after_wl_bias']:+.4f}) Af_Sc_MAE={q1['after_sc_mae']:.3f} "
            f"bl5_ratio={q1.get('blunder_ge5_ratio')} bl15_ratio={q1.get('blunder_ge15_ratio')}"
        )
        print(
            f"  Q v>=8: RelWL_r={q8['rel_wl_r']:.4f} RelSc_r={q8['rel_sc_r']:.4f} | r_perp_wl={q8['r_perp_wl']:.4f} "
            f"r_perp_sc={q8['r_perp_sc']:.4f} | PairU={100*q8['pair_u_acc']:.2f}% AfTop1={100*q8['pure_after_top1']:.2f}% | "
            f"Af_WL_RMSE={q8['after_wl_rmse']:.4f} (bias={q8['after_wl_bias']:+.4f}) Af_Sc_MAE={q8['after_sc_mae']:.3f} "
            f"bl5_ratio={q8.get('blunder_ge5_ratio')} bl15_ratio={q8.get('blunder_ge15_ratio')}"
        )
        print(
            f"  TEMPO : sc_viol={100*tm['tempo_sc_viol_rate']:.2f}% wl_viol={100*tm['tempo_wl_viol_rate']:.2f}% | "
            f"amb_T={tm['ambient_temp_pts']:+.2f} pts ({tm['ambient_temp_wl']:+.4f} wl)"
        )
    print(f"\nSaved {args.out_json}")


if __name__ == "__main__":
    main()
