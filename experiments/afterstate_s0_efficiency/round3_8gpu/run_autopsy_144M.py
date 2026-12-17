import os, re, json, math
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
from collections import Counter, defaultdict

ROOT = "/root/autodl-tmp/katago_r3"
OUT_JSON = f"{ROOT}/results/autopsy_r3_p1v2_144M.json"

MOVE_RE = re.compile(r';([BW])\[([a-s]{0,2})\](?:C\[([^\]]*)\])?')
PROP_RE = re.compile(r'(PB|PW|RE|GN|KM)\[([^\]]*)\]')

def parse_sgf_line(line):
    props = dict(PROP_RE.findall(line[:700]))
    if "PB" not in props or "PW" not in props:
        return None
    moves = []
    for idx, m in enumerate(MOVE_RE.finditer(line)):
        col, coord, cmt = m.group(1), m.group(2), m.group(3) or ""
        p_w, p_b, p_nr, sc, vis = None, None, None, None, None
        parts = cmt.strip().split()
        if len(parts) >= 4:
            try:
                p_w, p_b, p_nr, sc = float(parts[0]), float(parts[1]), float(parts[2]), float(parts[3])
                for pt in parts[4:]:
                    if pt.startswith("v="):
                        vis = int(pt[2:])
            except ValueError:
                pass
        if len(coord) == 2:
            x, y, is_pass = ord(coord[0]) - ord('a'), ord(coord[1]) - ord('a'), False
        else:
            x, y, is_pass = -1, -1, True
        moves.append({
            "ply": idx + 1, "color": col, "coord": coord, "x": x, "y": y,
            "is_pass": is_pass, "p0": p_w, "sc": sc, "vis": vis
        })
    return {"props": props, "moves": moves}

def load_games(sgf_path):
    games = []
    with open(sgf_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if line.startswith("(;"):
                g = parse_sgf_line(line)
                if g:
                    games.append(g)
    return games

def phase_of(ply):
    if ply <= 50: return "Opening (1-50)"
    elif ply <= 110: return "Early-Mid (51-110)"
    elif ply <= 180: return "Mid-Late (111-180)"
    else: return "Endgame (181+)"

PHASES = ["Opening (1-50)", "Early-Mid (51-110)", "Mid-Late (111-180)", "Endgame (181+)"]

def autopsy_match(label, match_dir):
    sgf_path = os.path.join(match_dir, "games.sgf")
    pr_path = os.path.join(match_dir, "paired_results.jsonl")
    games = load_games(sgf_path)
    paired_rows = []
    if os.path.exists(pr_path):
        with open(pr_path) as f:
            for line in f:
                if line.strip():
                    paired_rows.append(json.loads(line))

    w_tot, l_tot = 0, 0
    w_B, l_B, w_W, l_W = 0, 0, 0, 0
    resign_w, scored_w, resign_l, scored_l = 0, 0, 0, 0
    lens_w, lens_l = [], []
    early_ours_B, early_ours_W, early_tgt_B, early_tgt_W = [], [], [], []
    sc_pairs = []
    abs_wr_gap_ph, opt_wr_ph = defaultdict(list), defaultdict(list)
    abs_sc_gap_ph, opt_sc_ph = defaultdict(list), defaultdict(list)
    tgt_sc_at, our_sc_at = defaultdict(list), defaultdict(list)

    l_c70, l_c80, l_c95 = [], [], []
    our_wr_at_tgt90, our_sc_at_tgt90, tgt_sc_at_tgt90, lag_loss = [], [], [], []
    bleed_ph, bleed_gm = defaultdict(list), defaultdict(list)
    bleed_bkts = Counter()
    pts_bkts = defaultdict(float)

    our_cliffs_25, tgt_cliffs_25 = [], []
    our_cliffs_20, tgt_cliffs_20 = [], []
    our_sc8, tgt_sc8 = [], []
    gap_at_cliff25, gap_after1_cliff25 = [], []
    loss_had_cliff25 = 0
    blown_75_losses = 0
    comeback_25_wins = 0
    win_details = []
    early_pass_ours = 0

    for gi, g in enumerate(games):
        pb, pw, re_str = g["props"]["PB"], g["props"]["PW"], g["props"]["RE"]
        tgt_col = "B" if "tf2_b10c384" in pb else "W"
        our_col = "W" if tgt_col == "B" else "B"
        our_won = re_str.startswith(our_col + "+")
        is_res = "+R" in re_str
        moves = g["moves"]
        by_ply = {m["ply"]: m for m in moves}

        if our_won:
            w_tot += 1
            lens_w.append(len(moves))
            if our_col == "B": w_B += 1
            else: w_W += 1
            if is_res: resign_w += 1
            else: scored_w += 1
        else:
            l_tot += 1
            lens_l.append(len(moves))
            if our_col == "B": l_B += 1
            else: l_W += 1
            if is_res: resign_l += 1
            else: scored_l += 1

        def wr_for(m, col): return m["p0"] if col == "W" else (1.0 - m["p0"])
        def sc_for(m, col): return m["sc"] if col == "W" else -m["sc"]

        tgt_evals = [m for m in moves if m["color"] == tgt_col and m["p0"] is not None]
        our_evals = [m for m in moves if m["color"] == our_col and m["p0"] is not None]

        # Check early pass
        for m in our_evals:
            if m["is_pass"] and m["ply"] < 150:
                early_pass_ours += 1

        if tgt_evals:
            max_our_wr = max(wr_for(m, our_col) for m in tgt_evals)
            min_our_wr = min(wr_for(m, our_col) for m in tgt_evals)
            if (not our_won) and max_our_wr >= 0.75:
                blown_75_losses += 1
            if our_won and min_our_wr <= 0.25:
                comeback_25_wins += 1

        if our_won:
            swings = []
            for k in range(len(tgt_evals) - 1):
                t0, t1 = tgt_evals[k], tgt_evals[k+1]
                dwr = wr_for(t1, our_col) - wr_for(t0, our_col)
                dsc = sc_for(t1, our_col) - sc_for(t0, our_col)
                if abs(dwr) >= 0.15 or abs(dsc) >= 6.0:
                    swings.append((round(dwr, 3), round(dsc, 1), t0["ply"]+1, round(wr_for(t0, our_col), 2), round(wr_for(t1, our_col), 2)))
            swings.sort(key=lambda x: abs(x[0]), reverse=True)
            win_details.append({
                "gi": gi, "gn": g["props"].get("GN"), "our_col": our_col, "re": re_str, "plies": len(moves),
                "min_our_wr_tgt": round(min(wr_for(m, our_col) for m in tgt_evals), 3) if tgt_evals else None,
                "ply_our_80": next((m["ply"] for m in tgt_evals if wr_for(m, our_col) >= 0.80), None),
                "top_swings": swings[:4],
            })

        for tp in [30, 60, 90, 120, 150, 180]:
            nt = [m for m in tgt_evals if abs(m["ply"] - tp) <= 1]
            if nt: tgt_sc_at[tp].append(sc_for(nt[0], tgt_col))
            no = [m for m in our_evals if abs(m["ply"] - tp) <= 1]
            if no: our_sc_at[tp].append(sc_for(no[0], tgt_col))

        if not our_won:
            c70 = next((m["ply"] for m in tgt_evals if wr_for(m, tgt_col) >= 0.70), None)
            c80 = next((m["ply"] for m in tgt_evals if wr_for(m, tgt_col) >= 0.80), None)
            c95 = next((m["ply"] for m in tgt_evals if wr_for(m, tgt_col) >= 0.95), None)
            if c70: l_c70.append(c70)
            if c80: l_c80.append(c80)
            if c95: l_c95.append(c95)
            m90 = next((m for m in tgt_evals if wr_for(m, tgt_col) >= 0.90), None)
            if m90:
                oa = [m for m in our_evals if m["ply"] > m90["ply"]]
                if oa:
                    our_wr_at_tgt90.append(wr_for(oa[0], our_col))
                    our_sc_at_tgt90.append(sc_for(oa[0], our_col))
                    tgt_sc_at_tgt90.append(sc_for(m90, tgt_col))
                    lag = next((k for k, om in enumerate(oa) if wr_for(om, our_col) <= 0.20), len(oa))
                    lag_loss.append(lag)

        for m in moves:
            if m["p0"] is None: continue
            if m["ply"] <= 12:
                if m["color"] == our_col:
                    (early_ours_B if our_col == "B" else early_ours_W).append((m["p0"], m["sc"]))
                else:
                    (early_tgt_B if tgt_col == "B" else early_tgt_W).append((m["p0"], m["sc"]))
            if m["color"] == our_col:
                nxt = by_ply.get(m["ply"] + 1)
                if nxt and nxt["color"] == tgt_col and nxt["p0"] is not None:
                    wo, wt = wr_for(m, our_col), wr_for(nxt, our_col)
                    so, st = sc_for(m, our_col), sc_for(nxt, our_col)
                    sc_pairs.append((st, so, wt, wo, m["ply"]))
                    ph = phase_of(m["ply"])
                    abs_wr_gap_ph[ph].append(abs(wo - wt))
                    opt_wr_ph[ph].append(wo - wt)
                    abs_sc_gap_ph[ph].append(abs(so - st))
                    opt_sc_ph[ph].append(so - st)

        had_oc25 = False
        for k in range(len(tgt_evals) - 1):
            t0, t1 = tgt_evals[k], tgt_evals[k+1]
            if t1["ply"] != t0["ply"] + 2: continue
            om = by_ply.get(t0["ply"] + 1)
            if om is None or om["color"] != our_col: continue
            wt0 = wr_for(t0, tgt_col)
            if wt0 <= 0.10 or wt0 >= 0.90: continue
            dwr = wr_for(t1, tgt_col) - wt0
            dsc = sc_for(t1, tgt_col) - sc_for(t0, tgt_col)
            ph = phase_of(om["ply"])
            if om["is_pass"] or t0["is_pass"]: geom = "Pass"
            else:
                d = max(abs(om["x"] - t0["x"]), abs(om["y"] - t0["y"]))
                geom = "Local (<=3)" if d <= 3 else ("Near (4-6)" if d <= 6 else "Non-local (>6)")
            bleed_ph[ph].append(dsc)
            bleed_gm[geom].append(dsc)
            if dsc < 0: bkt = "<0 (gain)"
            elif dsc < 1.0: bkt = "0-1 pt"
            elif dsc < 3.0: bkt = "1-3 pts"
            elif dsc < 6.0: bkt = "3-6 pts"
            elif dsc < 10.0: bkt = "6-10 pts"
            else: bkt = ">=10 pts"
            bleed_bkts[bkt] += 1
            pts_bkts[bkt] += dsc

            rec = {"gi": gi, "ply": om["ply"], "phase": ph, "geom": geom, "dwr": round(dwr, 3), "dsc": round(dsc, 2)}
            if dwr >= 0.25:
                had_oc25 = True; our_cliffs_25.append(rec)
                if om["p0"] is not None:
                    gap_at_cliff25.append(wr_for(om, our_col) - wr_for(t1, our_col))
                oa1 = by_ply.get(t1["ply"] + 1)
                if oa1 and oa1["p0"] is not None:
                    gap_after1_cliff25.append(wr_for(oa1, our_col) - wr_for(t1, our_col))
            if dwr <= -0.25: tgt_cliffs_25.append(rec)
            if dwr >= 0.20: our_cliffs_20.append(rec)
            if dwr <= -0.20: tgt_cliffs_20.append(rec)
            if dsc >= 8.0: our_sc8.append(rec)
            if dsc <= -8.0: tgt_sc8.append(rec)
        if (not our_won) and had_oc25:
            loss_had_cliff25 += 1

    # Summarize
    arr = np.array(sc_pairs)
    slope_stats = {}
    for lbl_r, mask in [
        ("all", np.ones(len(arr), dtype=bool)),
        ("comp_pm25", np.abs(arr[:,0]) <= 25),
        ("losing_m40_m10", (arr[:,0] >= -40) & (arr[:,0] <= -10)),
        ("winning_p10_p40", (arr[:,0] >= 10) & (arr[:,0] <= 40)),
        ("ply_51_150", (arr[:,4] >= 51) & (arr[:,4] <= 150)),
    ]:
        sub = arr[mask]
        if len(sub) < 10: continue
        A = np.vstack([sub[:,0], np.ones(len(sub))]).T
        sl, ic = np.linalg.lstsq(A, sub[:,1], rcond=None)[0]
        r = float(np.corrcoef(sub[:,0], sub[:,1])[0,1])
        slope_stats[lbl_r] = {
            "n": int(len(sub)), "slope": round(float(sl), 4), "intercept": round(float(ic), 3),
            "r": round(r, 4), "mean_tgt": round(float(sub[:,0].mean()), 2), "mean_ours": round(float(sub[:,1].mean()), 2),
        }

    def fmt_early(lst):
        a = np.array(lst)
        return {"n": int(len(a)), "white_wr": round(float(a[:,0].mean()), 4), "white_sc": round(float(a[:,1].mean()), 3)} if len(a) else {}

    n_comp_mv = sum(len(v) for v in bleed_ph.values())
    tot_net_bleed = float(sum(sum(v) for v in bleed_ph.values()))
    out = {
        "label": label, "n_games": len(games),
        "record": {"W": w_tot, "L": l_tot, "wr": round(w_tot/max(len(games),1), 4),
                   "asB": f"{w_B}-{l_B}", "asW": f"{w_W}-{l_W}",
                   "resign_W": resign_w, "scored_W": scored_w, "resign_L": resign_l, "scored_L": scored_l,
                   "mean_len_W": round(float(np.mean(lens_w)), 1) if lens_w else None,
                   "mean_len_L": round(float(np.mean(lens_l)), 1) if lens_l else None,
                   "med_len_L": round(float(np.median(lens_l)), 1) if lens_l else None,
                   "blown_75_losses": blown_75_losses, "comeback_25_wins": comeback_25_wins,
                   "early_pass_lt150": early_pass_ours},
        "early_bias_ply12_white_view": {
            "tgt_as_B": fmt_early(early_tgt_B), "tgt_as_W": fmt_early(early_tgt_W),
            "ours_as_B": fmt_early(early_ours_B), "ours_as_W": fmt_early(early_ours_W),
        },
        "score_compression": slope_stats,
        "phase_calibration": {
            ph: {
                "n": len(abs_wr_gap_ph[ph]),
                "mae_wr": round(float(np.mean(abs_wr_gap_ph[ph])), 4),
                "opt_wr": round(float(np.mean(opt_wr_ph[ph])), 4),
                "mae_sc": round(float(np.mean(abs_sc_gap_ph[ph])), 3),
                "opt_sc": round(float(np.mean(opt_sc_ph[ph])), 3),
            } for ph in PHASES if abs_wr_gap_ph[ph]
        },
        "loss_crossings": {
            lbl: {
                "n": len(a), "med": round(float(np.median(a)), 1), "mean": round(float(np.mean(a)), 1),
                "p25": round(float(np.percentile(a, 25)), 1), "p75": round(float(np.percentile(a, 75)), 1),
                "by_phase": dict(Counter(phase_of(x) for x in a))
            } for lbl, a in [("WR70", l_c70), ("WR80", l_c80), ("WR95", l_c95)] if a
        },
        "at_tgt_first_90": {
            "n": len(our_wr_at_tgt90),
            "our_wr_mean": round(float(np.mean(our_wr_at_tgt90)), 4) if our_wr_at_tgt90 else None,
            "our_wr_med": round(float(np.median(our_wr_at_tgt90)), 4) if our_wr_at_tgt90 else None,
            "frac_ge35": round(float(np.mean(np.array(our_wr_at_tgt90) >= 0.35)), 4) if our_wr_at_tgt90 else None,
            "tgt_sc_mean": round(float(np.mean(tgt_sc_at_tgt90)), 2) if tgt_sc_at_tgt90 else None,
            "our_sc_mean": round(float(np.mean(our_sc_at_tgt90)), 2) if our_sc_at_tgt90 else None,
            "lag_turns_mean": round(float(np.mean(lag_loss)), 2) if lag_loss else None,
            "lag_turns_med": round(float(np.median(lag_loss)), 1) if lag_loss else None,
        },
        "milestones_tgt_lead": {
            str(tp): {
                "n": len(tgt_sc_at[tp]),
                "tgt_lead": round(float(np.mean(tgt_sc_at[tp])), 2),
                "our_est_of_tgt_lead": round(float(np.mean(our_sc_at[tp])), 2),
                "opt_bias": round(float(np.mean(tgt_sc_at[tp]) - np.mean(our_sc_at[tp])), 2),
            } for tp in [30, 60, 90, 120, 150, 180] if tgt_sc_at[tp]
        },
        "bleed_comp_10_90": {
            "n_moves": n_comp_mv, "mean_pts_per_mv": round(tot_net_bleed / max(n_comp_mv, 1), 4),
            "total_net_pts": round(tot_net_bleed, 1),
            "by_phase": {
                ph: {"n": len(bleed_ph[ph]), "mean": round(float(np.mean(bleed_ph[ph])), 4),
                     "net": round(float(np.sum(bleed_ph[ph])), 1),
                     "share_pct": round(float(np.sum(bleed_ph[ph]) / max(tot_net_bleed, 1e-6) * 100), 1)}
                for ph in PHASES if bleed_ph[ph]
            },
            "by_geom": {
                gm: {"n": len(bleed_gm[gm]), "mean": round(float(np.mean(bleed_gm[gm])), 4),
                     "net": round(float(np.sum(bleed_gm[gm])), 1),
                     "share_pct": round(float(np.sum(bleed_gm[gm]) / max(tot_net_bleed, 1e-6) * 100), 1)}
                for gm in ["Local (<=3)", "Near (4-6)", "Non-local (>6)", "Pass"] if bleed_gm[gm]
            },
            "by_bucket": {
                bkt: {"count": bleed_bkts[bkt], "pct_moves": round(bleed_bkts[bkt]/max(n_comp_mv,1)*100, 1),
                      "net_pts": round(pts_bkts[bkt], 1)}
                for bkt in ["<0 (gain)", "0-1 pt", "1-3 pts", "3-6 pts", "6-10 pts", ">=10 pts"]
            }
        },
        "cliffs_10_90": {
            "our_dWR25": len(our_cliffs_25), "tgt_dWR25": len(tgt_cliffs_25),
            "our_dWR20": len(our_cliffs_20), "tgt_dWR20": len(tgt_cliffs_20),
            "our_dSC8": len(our_sc8), "tgt_dSC8": len(tgt_sc8),
            "loss_had_cliff25_pct": round(loss_had_cliff25 / max(l_tot, 1) * 100, 1),
            "slow_bleed_loss_pct": round((l_tot - loss_had_cliff25) / max(l_tot, 1) * 100, 1),
            "our_dWR25_by_phase": dict(Counter(r["phase"] for r in our_cliffs_25)),
            "our_dWR25_by_geom": dict(Counter(r["geom"] for r in our_cliffs_25)),
            "our_dSC8_by_phase": dict(Counter(r["phase"] for r in our_sc8)),
            "our_dSC8_by_geom": dict(Counter(r["geom"] for r in our_sc8)),
            "cliff25_blindness_at_move": round(float(np.mean(gap_at_cliff25)), 4) if gap_at_cliff25 else None,
            "cliff25_blindness_after1": round(float(np.mean(gap_after1_cliff25)), 4) if gap_after1_cliff25 else None,
        },
        "wins": win_details,
    }
    return out

m_v64 = autopsy_match("v64 (200g)", f"{ROOT}/matches/r3_p1v2_144M_vs_tf2_b10c384_v64_cn")
m_v400 = autopsy_match("v400 (100g)", f"{ROOT}/matches/r3_p1v2_144M_vs_tf2_b10c384_v400_cn")

# =========================================================================
# PART 2: METRICS.JSONL TRAJECTORY, SCALING FIT & LOSS-SHARE DIAGNOSTIC
# =========================================================================
tr_rows, dev_rows = [], []
with open(f"{ROOT}/runs/r3_b10c384_pillar1_144M/metrics.jsonl") as f:
    for line in f:
        d = json.loads(line)
        if d.get("type") == "train":
            tr_rows.append(d)
        elif d.get("type") == "dev":
            dev_rows.append(d)

# Build cumulative integrated LR (sum of lr * d_steps) across train log for LR-adjusted progress!
tr_steps = np.array([r["step"] for r in tr_rows], dtype=np.float64)
tr_lrs = np.array([r["lr"] for r in tr_rows], dtype=np.float64)
# Trapezoidal integral of lr over steps
cum_int_lr = np.zeros_like(tr_steps)
for i in range(1, len(tr_steps)):
    cum_int_lr[i] = cum_int_lr[i-1] + 0.5 * (tr_lrs[i] + tr_lrs[i-1]) * (tr_steps[i] - tr_steps[i-1])

def interp_lr_and_int(step_val):
    lr_v = float(np.interp(step_val, tr_steps, tr_lrs))
    int_v = float(np.interp(step_val, tr_steps, cum_int_lr))
    return lr_v, int_v

dev_traj = []
for i, d in enumerate(dev_rows):
    lr_v, int_v = interp_lr_and_int(d["step"])
    dp0 = d["dev_p0"] - dev_rows[i-1]["dev_p0"] if i > 0 else 0.0
    d_int = int_v - dev_traj[i-1]["cum_int_lr"] if i > 0 else 0.0
    dp0_per_lr = dp0 / d_int if d_int > 1e-9 else 0.0
    dev_traj.append({
        "step": d["step"], "roots_M": round(d["root_rows_seen"] / 1e6, 2),
        "lr": round(lr_v, 7), "cum_int_lr": round(int_v, 3),
        "p0": round(d["dev_p0"], 5), "dp0": round(dp0, 5), "dp0_per_unit_int_lr": round(dp0_per_lr, 6),
        "p0_loc": round(d["dev_p0_local"], 4), "p0_nl": round(d["dev_p0_nonlocal"], 4),
        "top1": round(d["dev_top1"], 4),
        "br_fin": round(d["dev_brier_fin"], 5), "br_rt": round(d["dev_brier_rt"], 5),
        "wl_bias": round(d["dev_wl_bias"], 5), "sc_mae": round(d["dev_sc_mae"], 4),
        "sc_bias": round(d["dev_sc_bias"], 4), "slp10": round(d["dev_sc_slope_gt10"], 4),
        "own_acc": round(d["dev_own_acc"], 4), "comp": round(d["dev_composite"], 5),
    })

# Fit power-law scaling on mid-training high-LR window (15M..95M) and extrapolate to 144.4M vs actual!
# Note: Dec-Dev H(p0) ~ 1.0 (or fit p0 = c + A * N^-alpha via grid over c in [1.0, 1.85])
r_M = np.array([x["roots_M"] for x in dev_traj])
p0_arr = np.array([x["p0"] for x in dev_traj])
br_rt_arr = np.array([x["br_rt"] for x in dev_traj])
sc_mae_arr = np.array([x["sc_mae"] for x in dev_traj])
fit_mask = (r_M >= 15.0) & (r_M <= 95.0)

best_pl = None
for c_asym in np.linspace(1.20, 1.90, 71):
    y = p0_arr[fit_mask] - c_asym
    if np.any(y <= 0.01): continue
    A = np.vstack([np.log(r_M[fit_mask]), np.ones(fit_mask.sum())]).T
    slope, ic = np.linalg.lstsq(A, np.log(y), rcond=None)[0]
    pred_fit = c_asym + np.exp(ic + slope * np.log(r_M[fit_mask]))
    rmse = float(np.sqrt(np.mean((pred_fit - p0_arr[fit_mask])**2)))
    if best_pl is None or rmse < best_pl["rmse_15_95M"]:
        pred_144 = float(c_asym + np.exp(ic + slope * np.log(144.4)))
        pred_115 = float(c_asym + np.exp(ic + slope * np.log(115.0)))
        best_pl = {
            "c_asym": round(float(c_asym), 3), "alpha": round(float(-slope), 4),
            "rmse_15_95M": round(rmse, 6), "pred_115M": round(pred_115, 5), "pred_144M": round(pred_144, 5),
            "actual_115M": float(np.interp(115.0, r_M, p0_arr)), "actual_144M": float(p0_arr[-1]),
        }

# Also fit p0 vs cum_int_lr (effective optimization distance!) across 15M..144M
int_arr = np.array([x["cum_int_lr"] for x in dev_traj])
best_lr_pl = None
for c_asym in np.linspace(1.20, 1.90, 71):
    y = p0_arr[fit_mask] - c_asym
    if np.any(y <= 0.01): continue
    A = np.vstack([np.log(int_arr[fit_mask]), np.ones(fit_mask.sum())]).T
    slope, ic = np.linalg.lstsq(A, np.log(y), rcond=None)[0]
    pred_all = c_asym + np.exp(ic + slope * np.log(int_arr[r_M >= 15.0]))
    rmse_fit = float(np.sqrt(np.mean((c_asym + np.exp(ic + slope * np.log(int_arr[fit_mask])) - p0_arr[fit_mask])**2)))
    rmse_tail = float(np.sqrt(np.mean((c_asym + np.exp(ic + slope * np.log(int_arr[r_M >= 100.0])) - p0_arr[r_M >= 100.0])**2)))
    if best_lr_pl is None or rmse_fit < best_lr_pl["rmse_15_95M"]:
        best_lr_pl = {
            "c_asym": round(float(c_asym), 3), "alpha_int_lr": round(float(-slope), 4),
            "rmse_15_95M": round(rmse_fit, 6), "rmse_tail_100_144M": round(rmse_tail, 6),
            "pred_144M_given_actual_int_lr": round(float(c_asym + np.exp(ic + slope * np.log(int_arr[-1]))), 5),
            "actual_144M": round(float(p0_arr[-1]), 5),
            "total_int_lr": round(float(int_arr[-1]), 2),
            "int_lr_last_25M_roots": round(float(int_arr[-1] - np.interp(119.4, r_M, int_arr)), 2),
            "int_lr_prev_25M_roots_75_100M": round(float(np.interp(100.0, r_M, int_arr) - np.interp(75.0, r_M, int_arr)), 2),
        }

# Loss component snapshots & shares across training windows!
loss_keys = [
    "loss_total", "loss_root_total", "loss_root_p0", "loss_root_val", "loss_root_sc", "loss_root_own",
    "loss_s0_full", "loss_cf_rel_q", "loss_cf_rel_wl", "loss_cf_rel_sc",
    "loss_cf_abs_vis", "loss_cf_tail_q", "loss_cf_infonce", "loss_cf_cql",
    "loss_cf_delta_own", "loss_tempo_pass", "loss_attn_cap", "gnorm", "lr"
]
stage_windows = [
    ("05M (4k-5k)", 4000, 5000),
    ("25M (21k-22k)", 21000, 22000),
    ("50M (43k-44k)", 43000, 44000),
    ("75M (64k-66k)", 64000, 66000),
    ("100M (86k-88k)", 86000, 88000),
    ("115M (99k-101k)", 99000, 101000),
    ("130M (112k-114k)", 112000, 114000),
    ("144M (123k-125k)", 123000, 125400),
]
loss_stages = {}
for sname, s0, s1 in stage_windows:
    sub = [r for r in tr_rows if s0 <= r["step"] <= s1]
    if not sub: continue
    avg = {k: round(float(np.mean([r[k] for r in sub])), 5) for k in loss_keys}
    # Compute exact shares of loss_total and of value/score-head loss!
    cf_tot = avg["loss_cf_rel_q"] + avg["loss_cf_abs_vis"] + avg["loss_cf_tail_q"] + avg["loss_cf_infonce"] + avg["loss_cf_cql"] + avg["loss_cf_delta_own"] + avg["loss_tempo_pass"]
    avg["loss_cf_sum"] = round(cf_tot, 5)
    avg["share_root_pct"] = round(avg["loss_root_total"] / avg["loss_total"] * 100, 2)
    avg["share_s0_pct"] = round(avg["loss_s0_full"] / avg["loss_total"] * 100, 2)
    avg["share_cf_pct"] = round(cf_tot / avg["loss_total"] * 100, 2)
    avg["frac_cql_nonzero"] = round(float(np.mean([r["loss_cf_cql"] > 0 for r in sub])), 4)
    avg["frac_tempo_nonzero"] = round(float(np.mean([r["loss_tempo_pass"] > 0 for r in sub])), 4)
    loss_stages[sname] = avg

report = {
    "sgf_autopsy": {"v64": m_v64, "v400": m_v400},
    "training_trajectory": {
        "dev_points": dev_traj,
        "power_law_vs_roots": best_pl,
        "power_law_vs_integrated_lr": best_lr_pl,
        "loss_stages": loss_stages,
    }
}

with open(OUT_JSON, "w") as f:
    json.dump(report, f, indent=2)

# Concise readable printout
print("=== 1. SGF AUTOPSY COMPARISON: v64 (200g) vs v400 (100g) ===")
for m in [m_v64, m_v400]:
    print(f"\n[{m['label']}] Record={m['record']}")
    print("  Early ply<=12 White view:", m["early_bias_ply12_white_view"])
    print("  Score compression:", m["score_compression"])
    print("  Phase calibration:", m["phase_calibration"])
    print("  Loss crossings:", m["loss_crossings"])
    print("  At tgt first>=90%:", m["at_tgt_first_90"])
    print("  Milestones tgt_lead:", m["milestones_tgt_lead"])
    print("  Bleed comp (10-90%):", m["bleed_comp_10_90"])
    print("  Cliffs (10-90%):", m["cliffs_10_90"])
    print("  Wins:", m["wins"])

print("\n=== 2. DEV TRAJECTORY (5M -> 144.4M) ===")
hdr = f"{'RootsM':>6s} | {'LR':>8s} | {'p0':>7s} | {'dp0':>7s} | {'dp0/dILR':>9s} | {'p0Loc':>6s} | {'p0NL':>6s} | {'BrFin':>7s} | {'BrRt':>7s} | {'wlBias':>7s} | {'scMAE':>6s} | {'scBias':>6s} | {'slp10':>5s} | {'Comp':>7s}"
print(hdr)
print("-" * len(hdr))
for x in dev_traj:
    print(f"{x['roots_M']:6.1f} | {x['lr']:8.2e} | {x['p0']:7.4f} | {x['dp0']:+7.4f} | {x['dp0_per_unit_int_lr']:+9.5f} | {x['p0_loc']:6.3f} | {x['p0_nl']:6.3f} | {x['br_fin']:7.4f} | {x['br_rt']:7.4f} | {x['wl_bias']:+7.4f} | {x['sc_mae']:6.3f} | {x['sc_bias']:+6.3f} | {x['slp10']:5.3f} | {x['comp']:7.4f}")

print("\n=== 3. SCALING FITS ===")
print("  Power-law vs roots (15-95M fit):", best_pl)
print("  Power-law vs integrated LR (15-95M fit):", best_lr_pl)

print("\n=== 4. LOSS STAGE SNAPSHOTS ===")
for sname, av in loss_stages.items():
    print(f"  {sname:17s}: tot={av['loss_total']:.3f} | rt={av['loss_root_total']:.2f}({av['share_root_pct']:.1f}%) [p0={av['loss_root_p0']:.3f} val={av['loss_root_val']:.3f} sc={av['loss_root_sc']:.3f} own={av['loss_root_own']:.3f}] | s0={av['loss_s0_full']:.2f}({av['share_s0_pct']:.1f}%) | cf={av['loss_cf_sum']:.3f}({av['share_cf_pct']:.1f}%) [rel={av['loss_cf_rel_q']:.3f} abs={av['loss_cf_abs_vis']:.3f} tail={av['loss_cf_tail_q']:.3f} nce={av['loss_cf_infonce']:.3f} cql={av['loss_cf_cql']:.4f}({av['frac_cql_nonzero']*100:.0f}%) down={av['loss_cf_delta_own']:.4f} tmp={av['loss_tempo_pass']:.4f}({av['frac_tempo_nonzero']*100:.0f}%)] | gnorm={av['gnorm']:.2f}")
