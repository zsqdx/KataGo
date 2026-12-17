import os, sys, io, json, time, tarfile, hashlib
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
from collections import Counter, defaultdict

sys.path.insert(0, "/root/autodl-tmp/katago_r3/pillar1_afterstate")
import afterstate19

TGZ_PATH = "/root/autodl-tmp/katago_r3/raw_tgz/2026-12-11npzs.tgz"
OUT_JSON = "/root/autodl-tmp/katago_r3/results/dec2026_data_audit.json"
REF_HOLD = "/root/autodl-tmp/katago_r3/data/holdout19.npz"
REF_HOLD_EX = "/root/autodl-tmp/katago_r3/data/holdout19_extra.npz"

t0 = time.time()

# Pass over ALL members in 2026-12-11npzs.tgz (streaming, zero disk extraction!)
teacher_files = Counter()
teacher_bytes = Counter()
teacher_total_rows = Counter()
teacher_19_rows = Counter()
board_area_counts = Counter()
schema_signatures = Counter()
mtimes = []
file_stats = []

# Game-level leakage tracking across ALL 19x19 rows in the day
# Store gameHash as int64 pair (h0, h1) -> set of file indices (or count of files)
game_first_file = {}
game_cross_file_count = 0
game_row_counts = Counter()
cross_file_games = set()

# Sample reservoir (first ~200,000 19x19 rows) for deep schema, Q-value, consecutive-turn & afterstate verification
SAMPLE_CAP = 200000
s_bin, s_gin, s_ptgt, s_gtgt, s_sd, s_vtgt, s_qtgt, s_fidx = [], [], [], [], [], [], [], []
sample_rows = 0

# Running sparsity & distribution accumulators across ALL 19x19 rows
tot_19 = 0
tot_rows_all = 0
sum_q_nnz_1 = 0
sum_q_nnz_2 = 0
sum_q_nnz_4 = 0
sum_q_nnz_8 = 0
sum_q_nnz_16 = 0
sum_p0_nnz = 0
sum_p1_nnz = 0
sum_g28 = 0
sum_g27 = 0
sum_g33 = 0
sum_g34 = 0
sum_g29 = 0
sum_g64 = 0
sum_area = 0
sum_terr = 0
sum_btn = 0
sum_encore = 0
q_nnz_hist = Counter()
p0_nnz_hist = Counter()
p1_nnz_hist = Counter()

# Check intra-file game ordering on first 20 npz files
intra_file_runs = []

print(f"Streaming {TGZ_PATH} (single-threaded, zero-GPU)...", flush=True)
fidx = 0
with tarfile.open(TGZ_PATH, "r|gz") as tf:
    for m in tf:
        if not m.isfile() or not m.name.endswith(".npz"):
            continue
        fidx += 1
        parts = m.name.split("/")
        teacher = parts[1] if len(parts) >= 3 else "ROOT"
        teacher_files[teacher] += 1
        teacher_bytes[teacher] += m.size
        mtimes.append(m.mtime)

        raw = tf.extractfile(m).read()
        with np.load(io.BytesIO(raw)) as z:
            keys = sorted(z.files)
            sig = tuple((k, tuple(z[k].shape[1:]), str(z[k].dtype)) for k in keys)
            schema_signatures[str(sig)] += 1

            b = z["binaryInputNCHWPacked"]
            n = b.shape[0]
            tot_rows_all += n
            teacher_total_rows[teacher] += n

            # Check board size from plane 0 (on-board mask) popcount!
            # Fast unpack of plane 0 only: [n, 46] -> [n, 368] -> sum(:361)
            p0_bits = np.unpackbits(b[:, 0, :], axis=-1)[:, :361]
            areas = p0_bits.sum(axis=1)
            for a_val, a_cnt in zip(*np.unique(areas, return_counts=True)):
                board_area_counts[int(a_val)] += int(a_cnt)

            m19 = (areas == 361)
            n19 = int(m19.sum())
            teacher_19_rows[teacher] += n19
            if n19 == 0:
                continue

            tot_19 += n19
            gin = z["globalInputNC"][m19]
            gt = z["globalTargetsNC"][m19]
            pt = z["policyTargetsNCMove"][m19]
            qt = z["qValueTargetsNCMove"][m19]

            # Pack gameHash (g_tgt[:, 41:47]) into two uint64 values:
            # h0 = g41 + (g42 << 22) + (g43 << 44), h1 = g44 + (g45 << 22) + (g46 << 44)
            h0 = (gt[:, 41].astype(np.int64)
                  | (gt[:, 42].astype(np.int64) << 22)
                  | (gt[:, 43].astype(np.int64) << 44))
            h1 = (gt[:, 44].astype(np.int64)
                  | (gt[:, 45].astype(np.int64) << 22)
                  | (gt[:, 46].astype(np.int64) << 44))

            # Check intra-file game grouping on first 20 files
            if fidx <= 20:
                gh_pairs = list(zip(h0.tolist(), h1.tolist()))
                uniq_in_f = len(set(gh_pairs))
                adj_same = sum(1 for i in range(len(gh_pairs)-1) if gh_pairs[i] == gh_pairs[i+1])
                intra_file_runs.append({
                    "file": m.name, "n_total": n, "n19": n19,
                    "unique_games": uniq_in_f, "adj_same_game_frac": round(adj_same / max(n19-1, 1), 4),
                    "mtime": m.mtime,
                })

            # Unique games in this file for cross-file leakage check
            # Vectorized unique via structured array
            gh_struct = np.empty(n19, dtype=[("h0", np.int64), ("h1", np.int64)])
            gh_struct["h0"] = h0
            gh_struct["h1"] = h1
            u_gh, u_cnt = np.unique(gh_struct, return_counts=True)
            for row_u, cnt_u in zip(u_gh, u_cnt):
                k_gh = (int(row_u["h0"]), int(row_u["h1"]))
                game_row_counts[k_gh] += int(cnt_u)
                prev_f = game_first_file.get(k_gh)
                if prev_f is None:
                    game_first_file[k_gh] = fidx
                elif prev_f != fidx:
                    cross_file_games.add(k_gh)

            # Sparsity & target flags across ALL 19x19 rows
            vis = qt[:, 2, :]
            qn1 = (vis >= 1).sum(axis=1)
            sum_q_nnz_1 += int(qn1.sum())
            sum_q_nnz_2 += int((vis >= 2).sum())
            sum_q_nnz_4 += int((vis >= 4).sum())
            sum_q_nnz_8 += int((vis >= 8).sum())
            sum_q_nnz_16 += int((vis >= 16).sum())
            for v_u, c_u in zip(*np.unique(qn1, return_counts=True)):
                q_nnz_hist[int(v_u)] += int(c_u)

            p0n = (pt[:, 0, :] > 0).sum(axis=1)
            p1n = (pt[:, 1, :] > 0).sum(axis=1)
            sum_p0_nnz += int(p0n.sum())
            sum_p1_nnz += int(p1n[gt[:, 28] > 0].sum())
            for v_u, c_u in zip(*np.unique(p0n, return_counts=True)):
                p0_nnz_hist[int(v_u)] += int(c_u)
            if (gt[:, 28] > 0).any():
                for v_u, c_u in zip(*np.unique(p1n[gt[:, 28] > 0], return_counts=True)):
                    p1_nnz_hist[int(v_u)] += int(c_u)

            sum_g28 += int((gt[:, 28] > 0).sum())
            sum_g27 += int((gt[:, 27] > 0).sum())
            sum_g33 += int((gt[:, 33] > 0).sum())
            sum_g34 += int((gt[:, 34] > 0).sum())
            sum_g29 += int((gt[:, 29] > 0).sum())
            sum_g64 += int((gt[:, 64] > 0).sum())
            sum_terr += int((gin[:, 9] > 0.5).sum())
            sum_area += int((gin[:, 9] <= 0.5).sum())
            sum_btn += int((gin[:, 17] > 0.5).sum())
            sum_encore += int(((gin[:, 12] > 0.5) | (gin[:, 13] > 0.5)).sum())

            file_stats.append((m.name, teacher, m.size, m.mtime, n, n19, len(u_gh)))

            # Collect first SAMPLE_CAP 19x19 rows for deep analysis
            if sample_rows < SAMPLE_CAP:
                take = min(n19, SAMPLE_CAP - sample_rows)
                s_bin.append(b[m19][:take].copy())
                s_gin.append(gin[:take].copy())
                s_ptgt.append(pt[:take].copy())
                s_gtgt.append(gt[:take].copy())
                s_sd.append(z["scoreDistrN"][m19][:take].copy())
                s_vtgt.append(z["valueTargetsNCHW"][m19][:take].copy())
                s_qtgt.append(qt[:take].copy())
                s_fidx.append(np.full(take, fidx, dtype=np.int32))
                sample_rows += take

        if fidx % 100 == 0:
            print(f"  scanned {fidx} files, tot_rows={tot_rows_all:,}, 19x19={tot_19:,}, elapsed={time.time()-t0:.1f}s", flush=True)

scan_sec = time.time() - t0
print(f"Scan complete: {fidx} files, {tot_rows_all:,} total rows, {tot_19:,} 19x19 rows ({tot_19/max(tot_rows_all,1)*100:.2f}%) in {scan_sec:.1f}s", flush=True)

# Concatenate sample arrays
B = np.concatenate(s_bin, axis=0)
GIN = np.concatenate(s_gin, axis=0)
PT = np.concatenate(s_ptgt, axis=0)
GT = np.concatenate(s_gtgt, axis=0)
SD = np.concatenate(s_sd, axis=0)
VT = np.concatenate(s_vtgt, axis=0)
QT = np.concatenate(s_qtgt, axis=0)
FIDX = np.concatenate(s_fidx, axis=0)
Ns = B.shape[0]
print(f"Deep sample loaded: Ns={Ns:,} 19x19 rows", flush=True)

# =========================================================================
# 2. SCHEMA, CHANNELS, RANGES, Q-VALUE SCALE & NEW TARGETS CHECK
# =========================================================================
gin_summary = {}
for c in range(GIN.shape[1]):
    col = GIN[:, c]
    gin_summary[f"g_in_{c}"] = {
        "nz_pct": round(float(np.mean(col != 0) * 100), 3),
        "min": round(float(col.min()), 5),
        "mean": round(float(col.mean()), 5),
        "max": round(float(col.max()), 5),
    }

gtgt_nz = {}
for c in range(GT.shape[1]):
    col = GT[:, c]
    nz = float(np.mean(col != 0))
    if nz > 0:
        gtgt_nz[f"g_{c}"] = {
            "nz_pct": round(nz * 100, 3),
            "min": round(float(col.min()), 5),
            "mean": round(float(col.mean()), 5),
            "max": round(float(col.max()), 5),
            "std": round(float(col.std()), 5),
        }

# Check valueTargetsNCHW ranges and scoreDistrN exact properties
vt_summary = {}
for c in range(VT.shape[1]):
    col = VT[:, c]
    vt_summary[f"v_{c}"] = {
        "nz_pct": round(float(np.mean(col != 0) * 100), 3),
        "min": int(col.min()), "max": int(col.max()),
        "unique_cnt": int(len(np.unique(col))),
    }

sd_sums = SD.astype(np.int32).sum(axis=1)
sd_nnz = (SD != 0).sum(axis=1)
centers = np.arange(842, dtype=np.float64) - 420.5
sd_mean = (SD.astype(np.float64) / 100.0) @ centers
w_own = GT[:, 27] > 0
sd_check = {
    "sum_min": int(sd_sums.min()), "sum_max": int(sd_sums.max()),
    "nnz_counts": {int(k): int(v) for k, v in zip(*np.unique(sd_nnz, return_counts=True))},
    "max_abs_g3_minus_g20_on_w_own": float(np.max(np.abs(GT[w_own, 3] - GT[w_own, 20]))),
    "max_abs_g3_minus_sdmean_on_w_own": float(np.max(np.abs(GT[w_own, 3] - sd_mean[w_own]))),
    "edge_bin_mass_count": int(((SD[:, 0] > 0) | (SD[:, -1] > 0)).sum()),
}

# Check Q-value scale & sign vs root g[16:20] and unreducedNumVisits g[60]!
vis_s = QT[:, 2, :]
q_wl_s = QT[:, 0, :].astype(np.float64) / 32000.0
q_sc_s = QT[:, 1, :].astype(np.float64) / 60.0
m0 = np.argmax(vis_s, axis=1)
idx_s = np.arange(Ns)
vis_m0 = vis_s[idx_s, m0]
vis_sum_per_row = vis_s.astype(np.int64).sum(axis=1)
# Check ratio of sum(q_vis) to g[60] (unreducedNumVisits)!
# If q[:,2] is raw visits, sum(q_vis) ~ g[60]; if sqrt_visits, ratio would be tiny!
valid_m0 = vis_m0 > 0
root_wl = GT[:, 16] - GT[:, 17]
root_sc = GT[:, 19]
q_scale_check = {
    "q0_min_max": [int(QT[:, 0, :].min()), int(QT[:, 0, :].max())],
    "q1_min_max": [int(QT[:, 1, :].min()), int(QT[:, 1, :].max())],
    "q2_min_max": [int(QT[:, 2, :].min()), int(QT[:, 2, :].max())],
    "corr_qwl_m0_vs_root_wl": round(float(np.corrcoef(q_wl_s[idx_s[valid_m0], m0[valid_m0]], root_wl[valid_m0])[0, 1]), 6),
    "corr_qsc_m0_vs_root_sc": round(float(np.corrcoef(q_sc_s[idx_s[valid_m0], m0[valid_m0]], root_sc[valid_m0])[0, 1]), 6),
    "mean_qwl_m0_minus_root_wl": round(float(np.mean(q_wl_s[idx_s[valid_m0], m0[valid_m0]] - root_wl[valid_m0])), 5),
    "mean_qsc_m0_minus_root_sc": round(float(np.mean(q_sc_s[idx_s[valid_m0], m0[valid_m0]] - root_sc[valid_m0])), 5),
    "median_sum_qvis": float(np.median(vis_sum_per_row)),
    "median_g60_unreduced_visits": float(np.median(GT[:, 60])),
    "median_ratio_sum_qvis_over_g60": round(float(np.median(vis_sum_per_row / np.maximum(GT[:, 60], 1.0))), 4),
    "frac_rows_qvis_ge1_ge2moves": round(float(np.mean((vis_s >= 1).sum(axis=1) >= 2)), 5),
    "frac_rows_qvis_ge8_ge2moves": round(float(np.mean((vis_s >= 8).sum(axis=1) >= 2)), 5),
    "frac_rows_qvis_ge16_ge2moves": round(float(np.mean((vis_s >= 16).sum(axis=1) >= 2)), 5),
}

# Check fp8 verified s'_0 coverage on Ns=200k
m0_safe = np.minimum(m0, 360)
b_own = np.unpackbits(B[:, 1, :], axis=-1)[:, :361]
b_opp = np.unpackbits(B[:, 2, :], axis=-1)[:, :361]
occ_m0 = (b_own[idx_s, m0_safe] | b_opp[idx_s, m0_safe]) > 0
p1_m0 = PT[idx_s, 1, m0]
fp8_m0 = VT[:, 2].reshape(Ns, 361)[idx_s, m0_safe]
elig_s0 = (GT[:, 28] > 0) & (m0 < 361) & (~occ_m0) & (p1_m0 == 0) & (GT[:, 33] > 0) & (fp8_m0 > 0)
s0_coverage = {
    "sample_n": Ns,
    "g28_gt0_pct": round(float((GT[:, 28] > 0).mean() * 100), 3),
    "elig_s0_fp8_pct": round(float(elig_s0.mean() * 100), 3),
    "elig_g27_gt0_pct": round(float((GT[elig_s0, 27] > 0).mean() * 100), 3),
    "elig_g34_gt0_pct": round(float((GT[elig_s0, 34] > 0).mean() * 100), 3),
    "elig_g35_eq0_pct": round(float((GT[elig_s0, 35] == 0).mean() * 100), 3),
    "elig_g24_eq0_pct": round(float((GT[elig_s0, 24] == 0).mean() * 100), 3),
    "elig_g64_gt0_reanalyzed_pct": round(float((GT[elig_s0, 64] > 0).mean() * 100), 3),
    "all_g64_gt0_reanalyzed_pct": round(float((GT[:, 64] > 0).mean() * 100), 3),
}

# =========================================================================
# 3. CONSECUTIVE (t, t+1) PAIRS + libafterstate19.so + TD1/2/3 ALGEBRAIC VERIFICATION
# =========================================================================
h0_s = (GT[:, 41].astype(np.int64) | (GT[:, 42].astype(np.int64) << 22) | (GT[:, 43].astype(np.int64) << 44))
h1_s = (GT[:, 44].astype(np.int64) | (GT[:, 45].astype(np.int64) << 22) | (GT[:, 46].astype(np.int64) << 44))
turns_s = GT[:, 51].astype(np.int64)

by_game = defaultdict(list)
for i in range(Ns):
    by_game[(int(h0_s[i]), int(h1_s[i]))].append((int(turns_s[i]), i))

consec_raw = []
for key, lst in by_game.items():
    if len(lst) < 2:
        continue
    lst.sort()
    for a in range(len(lst) - 1):
        t_a, i0 = lst[a]
        t_b, i1 = lst[a + 1]
        if t_b == t_a + 1:
            consec_raw.append((i0, i1, t_a, t_b))

# Filter to exact main-game consecutive pairs (both g27>0 and p1[t] == p0[t+1])
normal_pairs = []
side_ex = 0
pmis_ex = 0
for i0, i1, t_a, t_b in consec_raw:
    if GT[i0, 27] <= 0 or GT[i1, 27] <= 0 or GT[i0, 28] <= 0:
        side_ex += 1
        continue
    p1_0 = PT[i0, 1].astype(np.float64); p1_0 /= max(p1_0.sum(), 1.0)
    p0_1 = PT[i1, 0].astype(np.float64); p0_1 /= max(p0_1.sum(), 1.0)
    if np.max(np.abs(p1_0 - p0_1)) < 1e-6:
        normal_pairs.append((i0, i1, t_a, t_b))
    else:
        pmis_ex += 1

print(f"Consecutive pairs in {Ns:,} sample: raw={len(consec_raw)}, side_excl={side_ex}, p_mismatch={pmis_ex}, exact_normal={len(normal_pairs)}", flush=True)

i0s = np.array([x[0] for x in normal_pairs], dtype=np.int64)
i1s = np.array([x[1] for x in normal_pairs], dtype=np.int64)

# Extract exact played move from b[t+1] plane 9 / globalInputNC[t+1, 0] (pass)
# Also verify via libafterstate19.so!
b1_unp = np.unpackbits(B[i1s], axis=-1)[:, :, :361] # [P, 22, 361]
b0_unp = np.unpackbits(B[i0s], axis=-1)[:, :, :361]
played_moves = np.full(len(normal_pairs), -1, dtype=np.int16)
for k in range(len(normal_pairs)):
    nz = np.where(b1_unp[k, 9] > 0)[0]
    if len(nz) == 1:
        played_moves[k] = int(nz[0])
    elif GIN[i1s[k], 0] > 0.5:
        played_moves[k] = 361
    else:
        # History masked out (g36==0); deduce from stone diff!
        # Next turn's plane 2 = prev turn's plane 1 + played stone!
        added = np.where((b1_unp[k, 2] == 1) & (b0_unp[k, 1] == 0))[0]
        if len(added) == 1:
            played_moves[k] = int(added[0])
        elif len(added) == 0:
            played_moves[k] = 361

valid_pm = played_moves >= 0
# Run libafterstate19.so on ALL valid consecutive pairs (1 thread!)
out_b, out_g, out_fl = afterstate19.step_batch(B[i0s[valid_pm]], GIN[i0s[valid_pm]], played_moves[valid_pm], num_threads=1)
out_b_unp = np.unpackbits(out_b, axis=-1)[:, :, :361]
tgt_b_unp = b1_unp[valid_pm]
tgt_g = GIN[i1s[valid_pm]]

# Exact match check on planes 0..5 (mask, own, opp, lib1, lib2, lib3), ko plane 6, move hist 9, ladders 14..17, globalInputNC!
# Note: only compare history planes 9..13 & pass history g[0..4] on rows where history wasn't randomly masked (g36..40 == 1)
full_hist_mask = (GT[i0s[valid_pm], 36] > 0.5) & (GT[i1s[valid_pm], 36] > 0.5) & (GT[i0s[valid_pm], 40] > 0.5) & (GT[i1s[valid_pm], 40] > 0.5)
board_core_match = np.all(out_b_unp[:, :6, :] == tgt_b_unp[:, :6, :], axis=(1, 2))
ko_match = np.all(out_b_unp[:, 6, :] == tgt_b_unp[:, 6, :], axis=1)
ladder_match = np.all(out_b_unp[:, 14:18, :] == tgt_b_unp[:, 14:18, :], axis=(1, 2))
area_match = np.all(out_b_unp[:, 18:20, :] == tgt_b_unp[:, 18:20, :], axis=(1, 2))
# Global input match (channels 5..18 are rules/komi/pda/button/parity; 0..4 are pass hist)
g_rules_diff = np.max(np.abs(out_g[:, 5:] - tgt_g[:, 5:]), axis=1)
g_komi_diff = np.max(np.abs(out_g[:, 5] - tgt_g[:, 5]))
g_all_fullhist_diff = np.max(np.abs(out_g[full_hist_mask] - tgt_g[full_hist_mask])) if full_hist_mask.any() else -1.0
b_all_fullhist_match = float(np.all(out_b_unp[full_hist_mask] == tgt_b_unp[full_hist_mask], axis=(1, 2)).mean()) if full_hist_mask.any() else -1.0

# Also check which rows have s_{t+1} == T(s_t, a_0) where a_0 = m0 = argmax(q_vis)
m0_p = m0[i0s]
is_m0_played = (m0_p == played_moves)
elig_p = elig_s0[i0s]

# Algebraic verification on ALL normal_pairs (split Area vs Territory)
is_terr_p = GIN[i0s, 9] > 0.5
alphas = [
    ("TD1", 4, 1.0 / (1.0 + 361 * 0.176)),
    ("TD2", 8, 1.0 / (1.0 + 361 * 0.056)),
    ("TD3", 12, 1.0 / (1.0 + 361 * 0.016)),
]

def verify_subset(mask_arr):
    ii0 = i0s[mask_arr]
    ii1 = i1s[mask_arr]
    if len(ii0) == 0:
        return {"n": 0}
    res = {"n": int(len(ii0))}
    res["val_0_3_swap_max_err"] = float(np.max(np.abs(GT[ii0, 0] - GT[ii1, 1]) + np.abs(GT[ii0, 1] - GT[ii1, 0]) + np.abs(GT[ii0, 2] - GT[ii1, 2])))
    res["g3_neg_max_err"] = float(np.max(np.abs(GT[ii0, 3] + GT[ii1, 3])))
    res["g20_neg_max_err"] = float(np.max(np.abs(GT[ii0, 20] + GT[ii1, 20])))
    res["scoreDistr_flip_max_err"] = int(np.max(np.abs(SD[ii1] - SD[ii0, ::-1])))
    res["scoreDistr_flip_exact_pct"] = round(float(np.all(SD[ii1] == SD[ii0, ::-1], axis=1).mean() * 100), 4)
    res["own_neg_max_err"] = int(np.max(np.abs(VT[ii0, 0] + VT[ii1, 0])))
    seki_nz = np.any((VT[ii0, 1] != 0) | (VT[ii1, 1] != 0), axis=(1, 2))
    res["seki_nz_pairs"] = int(seki_nz.sum())
    if seki_nz.any():
        res["seki_neg_max_err"] = int(np.max(np.abs(VT[ii0[seki_nz], 1] + VT[ii1[seki_nz], 1])))
    sc_pix_err = np.abs(VT[ii0, 4].astype(np.float32) + VT[ii1, 4].astype(np.float32)) / 120.0
    res["scoring_neg_mean_err"] = round(float(sc_pix_err.mean()), 6)
    res["scoring_neg_max_err"] = round(float(sc_pix_err.max()), 6)
    res["fp8_neg_match_pct"] = round(float(np.mean((-VT[ii0, 2]) == VT[ii1, 2]) * 100), 4)
    res["fp32_neg_match_pct"] = round(float(np.mean((-VT[ii0, 3]) == VT[ii1, 3]) * 100), 4)
    res["komi_sum_counts"] = {str(k): int(v) for k, v in Counter(np.round((GIN[ii0, 5] + GIN[ii1, 5]) * 20.0, 3).tolist()).most_common(6)}

    r_w, r_l, r_nr, r_sc = GT[ii0, 16], GT[ii0, 17], GT[ii0, 18], GT[ii0, 19]
    td_out = {}
    for td_name, col, a in alphas:
        td_w, td_l, td_nr, td_sc = GT[ii0, col], GT[ii0, col+1], GT[ii0, col+2], GT[ii0, col+3]
        pw = (td_l - a * r_l) / (1.0 - a)
        pl = (td_w - a * r_w) / (1.0 - a)
        pnr = (td_nr - a * r_nr) / (1.0 - a)
        psc = -(td_sc - a * r_sc) / (1.0 - a)
        ew = np.abs(pw - GT[ii1, col])
        el = np.abs(pl - GT[ii1, col+1])
        enr = np.abs(pnr - GT[ii1, col+2])
        esc = np.abs(psc - GT[ii1, col+3])
        # Also empirically estimate alpha directly from score equation: td_sc[t] + td_sc[t+1] = alpha * (r_sc[t] + td_sc[t+1])
        denom = r_sc + GT[ii1, col+3]
        good_d = np.abs(denom) > 2.0
        emp_a = float(np.median((td_sc[good_d] + GT[ii1[good_d], col+3]) / denom[good_d])) if good_d.any() else -1.0
        td_out[td_name] = {
            "assumed_alpha": round(a, 10),
            "empirical_median_alpha": round(emp_a, 10),
            "val_max_err": float(max(ew.max(), el.max(), enr.max())),
            "val_med_err": float(np.median(ew)),
            "sc_max_err": float(esc.max()),
            "sc_med_err": float(np.median(esc)),
        }
    res["TD_inversion"] = td_out
    return res

consec_verify = {
    "total_normal_pairs": len(normal_pairs),
    "afterstate_engine_verify": {
        "n_tested": int(valid_pm.sum()),
        "all_legal_pct": round(float(((out_fl & afterstate19.FLAG_LEGAL) != 0).mean() * 100), 4),
        "board_planes_0_5_exact_pct": round(float(board_core_match.mean() * 100), 4),
        "ko_plane_6_exact_pct": round(float(ko_match.mean() * 100), 4),
        "ladder_planes_14_17_exact_pct": round(float(ladder_match.mean() * 100), 4),
        "area_planes_18_19_exact_pct": round(float(area_match.mean() * 100), 4),
        "global_rules_5_18_max_diff": float(g_rules_diff.max()),
        "global_rules_5_18_exact_1e5_pct": round(float((g_rules_diff < 1e-5).mean() * 100), 4),
        "global_komi_5_max_diff": float(g_komi_diff),
        "full_hist_n": int(full_hist_mask.sum()),
        "full_hist_all_22_planes_exact_pct": round(b_all_fullhist_match * 100, 4),
        "full_hist_all_19_globals_max_diff": float(g_all_fullhist_diff),
    },
    "s0_m0_purity": {
        "unfiltered_m0_eq_played_pct": round(float(is_m0_played[valid_pm].mean() * 100), 3),
        "fp8_filtered_n": int((valid_pm & elig_p).sum()),
        "fp8_filtered_m0_eq_played_pct": round(float(is_m0_played[valid_pm & elig_p].mean() * 100), 3),
    },
    "ALL": verify_subset(np.ones(len(normal_pairs), dtype=bool)),
    "AREA": verify_subset(~is_terr_p),
    "TERRITORY": verify_subset(is_terr_p),
}

# =========================================================================
# 4. ZERO-LEAKAGE GAME HASH & SPLIT ARCHITECTURE AUDIT
# =========================================================================
tot_unique_games = len(game_first_file)
n_cross_file_games = len(cross_file_games)
rows_per_game = np.array(list(game_row_counts.values()), dtype=np.int64)
mtimes_arr = np.array(mtimes, dtype=np.int64)

# Also check if holding out the last K files (sorted by mtime or name) leaks ANY games into earlier files!
sorted_by_mtime = sorted(file_stats, key=lambda x: (x[3], x[0]))
# Count how many files from the end needed for 24,576 rows (8,192 dev + 16,384 holdout)
cum = 0
tail_files = set()
for row in reversed(sorted_by_mtime):
    tail_files.add(row[0])
    cum += row[5]
    if cum >= 24576:
        break

split_audit = {
    "total_npz_files": fidx,
    "total_19x19_rows": tot_19,
    "total_unique_games": tot_unique_games,
    "mean_19x19_rows_per_game": round(tot_19 / max(tot_unique_games, 1), 3),
    "median_rows_per_game": float(np.median(rows_per_game)),
    "p95_rows_per_game": float(np.percentile(rows_per_game, 95)),
    "max_rows_per_game": int(rows_per_game.max()),
    "games_spanning_multiple_npz_files": n_cross_file_games,
    "pct_games_spanning_multiple_npz_files": round(n_cross_file_games / max(tot_unique_games, 1) * 100, 4),
    "mtime_min": int(mtimes_arr.min()),
    "mtime_max": int(mtimes_arr.max()),
    "mtime_span_hours": round((int(mtimes_arr.max()) - int(mtimes_arr.min())) / 3600.0, 2),
    "unique_mtimes": int(len(np.unique(mtimes_arr))),
    "tail_files_for_24576_rows": len(tail_files),
    "intra_file_sample_first5": intra_file_runs[:5],
}

# =========================================================================
# 5. COMPACT SHARD LAYOUT & EXACT BYTES/ROW CALCULATION
# =========================================================================
def pct_from_hist(hist, q):
    items = sorted(hist.items())
    tot = sum(c for _, c in items)
    acc = 0
    for k, c in items:
        acc += c
        if acc >= tot * q:
            return k
    return items[-1][0]

mean_q_nnz = sum_q_nnz_1 / max(tot_19, 1)
med_q_nnz = pct_from_hist(q_nnz_hist, 0.50)
p95_q_nnz = pct_from_hist(q_nnz_hist, 0.95)
mean_p0_nnz = sum_p0_nnz / max(tot_19, 1)
p95_p0_nnz = pct_from_hist(p0_nnz_hist, 0.95)
mean_p1_nnz_active = sum_p1_nnz / max(sum_g28, 1)
mean_p1_nnz_all = sum_p1_nnz / max(tot_19, 1)

# Dense raw bytes/row:
# bin: 22*46 = 1012 B (uint8)
# gin: 19*4 = 76 B (f32)
# ptgt: 2*362*2 = 1448 B (i16)
# gtgt: 80*4 = 320 B (f32)
# sdist: 842*1 = 842 B (i8)
# vtgt: 5*361*1 = 1805 B (i8)
# qtgt: 3*362*2 = 2172 B (i16)
dense_bpr = 1012 + 76 + 1448 + 320 + 842 + 1805 + 2172 # = 7675 B/row

# Option A (Exact Zero-Loss CSR-Q + CSR-P + 3B ScoreDistr + Full Dense V + Compact 28-ch GT + 16B GameHash):
# bin: 1012 B
# gin: 76 B
# gtgt (all 36 target/weight f32s + 16B gameHash + 8B meta = 168 B; or full 80*f32 = 320 B — let's quote BOTH!)
# sdist: 3 B (uint16 lowerIdx + uint8 upperProp; 100% bit-exact since <=2 adjacent bins summing to 100!)
# vtgt: 1805 B dense int8 (or bit-packed Option B: 4 ternary planes @ 2 bits = 4*91 = 364 B + scoring int8 361 B = 725 B -> saves 1080 B/row!)
# CSR Q (vis>=1): 4B row_ptr + mean_q_nnz * (2B move_idx u16 + 2B wl i16 + 2B sc i16 + 2B vis i16 = 8 B/nnz) = 4 + 8 * mean_q_nnz
# CSR P0+P1: 8B row_ptrs + (mean_p0_nnz + mean_p1_nnz_all) * (2B move_idx u16 + 2B count i16 = 4 B/nnz)
csr_q_bpr = 4.0 + 8.0 * mean_q_nnz
csr_q_k24_mean = sum(min(k, 24) * c for k, c in q_nnz_hist.items()) / max(tot_19, 1)
csr_q_k24_bpr = 4.0 + 8.0 * csr_q_k24_mean
csr_p_bpr = 8.0 + 4.0 * (mean_p0_nnz + mean_p1_nnz_all)

optA_bpr = 1012 + 76 + 320 + 3 + 1805 + csr_q_bpr + csr_p_bpr # zero-loss, dense vtgt, full 80-ch gtgt
optB_bpr = 1012 + 76 + 168 + 3 + 725 + csr_q_bpr + csr_p_bpr  # zero-loss, 2-bit packed ternary vtgt, 42-ch gtgt
optC_bpr = 1012 + 76 + 168 + 3 + 725 + csr_q_k24_bpr + csr_p_bpr # K_cache=24 capped CSR-Q

def gib(bpr, nrows): return round(bpr * nrows / (1024**3), 2)

storage_calc = {
    "empirical_sparsity_all_19x19": {
        "mean_q_vis1": round(mean_q_nnz, 3),
        "median_q_vis1": int(med_q_nnz),
        "p95_q_vis1": int(p95_q_nnz),
        "mean_q_vis2": round(sum_q_nnz_2 / max(tot_19, 1), 3),
        "mean_q_vis4": round(sum_q_nnz_4 / max(tot_19, 1), 3),
        "mean_q_vis8": round(sum_q_nnz_8 / max(tot_19, 1), 3),
        "mean_q_vis16": round(sum_q_nnz_16 / max(tot_19, 1), 3),
        "mean_q_cap24": round(csr_q_k24_mean, 3),
        "mean_p0_nnz": round(mean_p0_nnz, 3),
        "p95_p0_nnz": int(p95_p0_nnz),
        "mean_p1_nnz_on_active": round(mean_p1_nnz_active, 3),
        "mean_p1_nnz_all_rows": round(mean_p1_nnz_all, 3),
    },
    "bytes_per_row": {
        "raw_dense_all": dense_bpr,
        "optA_csrQP_3Bsd_denseV_full80G": round(optA_bpr, 1),
        "optB_csrQP_3Bsd_2bitV_compactG": round(optB_bpr, 1),
        "optC_optB_plus_K24_cap": round(optC_bpr, 1),
        "component_csr_q_all": round(csr_q_bpr, 1),
        "component_csr_q_k24": round(csr_q_k24_bpr, 1),
        "component_csr_p01": round(csr_p_bpr, 1),
    },
    "total_GiB": {
        "15M_rows_6days": {
            "raw_dense": gib(dense_bpr, 15_000_000),
            "optA_zero_loss_fast": gib(optA_bpr, 15_000_000),
            "optB_zero_loss_compact": gib(optB_bpr, 15_000_000),
            "optC_compact_K24": gib(optC_bpr, 15_000_000),
        },
        "25M_rows_10days": {
            "raw_dense": gib(dense_bpr, 25_000_000),
            "optA_zero_loss_fast": gib(optA_bpr, 25_000_000),
            "optB_zero_loss_compact": gib(optB_bpr, 25_000_000),
            "optC_compact_K24": gib(optC_bpr, 25_000_000),
        },
    }
}

# Compare against 2026-09-22 holdout19.npz for schema parity check
ref_cmp = {}
if os.path.exists(REF_HOLD):
    rh = np.load(REF_HOLD)
    ref_g = rh["g"]
    ref_nz_cols = [c for c in range(ref_g.shape[1]) if np.any(ref_g[:, c] != 0)]
    dec_nz_cols = [int(k.split("_")[1]) for k in gtgt_nz.keys()]
    ref_cmp = {
        "ref_2026_09_22_nz_g_cols": ref_nz_cols,
        "dec_2026_12_11_nz_g_cols": dec_nz_cols,
        "new_in_dec_2026": sorted(list(set(dec_nz_cols) - set(ref_nz_cols))),
        "missing_in_dec_2026": sorted(list(set(ref_nz_cols) - set(dec_nz_cols))),
    }

report = {
    "tgz_path": TGZ_PATH,
    "scan_seconds": round(scan_sec, 2),
    "q1_provenance": {
        "teachers_file_counts": dict(teacher_files),
        "teachers_tgz_bytes": dict(teacher_bytes),
        "teachers_total_rows": dict(teacher_total_rows),
        "teachers_19x19_rows": dict(teacher_19_rows),
        "total_rows_all_boards": tot_rows_all,
        "total_19x19_rows": tot_19,
        "frac_19x19": round(tot_19 / max(tot_rows_all, 1), 5),
        "board_area_distribution_top10": dict(board_area_counts.most_common(10)),
    },
    "q2_schema_and_distributions": {
        "unique_schema_signatures": dict(schema_signatures),
        "all_19x19_flags": {
            "g28_p1_active_pct": round(sum_g28 / max(tot_19, 1) * 100, 3),
            "g27_own_active_pct": round(sum_g27 / max(tot_19, 1) * 100, 3),
            "g33_fp_active_pct": round(sum_g33 / max(tot_19, 1) * 100, 3),
            "g34_scoring_active_pct": round(sum_g34 / max(tot_19, 1) * 100, 3),
            "g29_lead_active_pct": round(sum_g29 / max(tot_19, 1) * 100, 3),
            "g64_reanalyzed_pct": round(sum_g64 / max(tot_19, 1) * 100, 3),
            "area_pct": round(sum_area / max(tot_19, 1) * 100, 3),
            "territory_pct": round(sum_terr / max(tot_19, 1) * 100, 3),
            "button_pct": round(sum_btn / max(tot_19, 1) * 100, 3),
            "encore_pct": round(sum_encore / max(tot_19, 1) * 100, 3),
        },
        "globalInputNC_sample200k": gin_summary,
        "globalTargetsNC_nonzero_sample200k": gtgt_nz,
        "valueTargetsNCHW_sample200k": vt_summary,
        "scoreDistrN_check": sd_check,
        "qValueTargets_scale_check": q_scale_check,
        "s0_coverage_check": s0_coverage,
        "diff_vs_2026_09_22": ref_cmp,
    },
    "q3_consecutive_algebra_verify": consec_verify,
    "q4_split_and_leakage": split_audit,
    "q5_storage_layout": storage_calc,
}

with open(OUT_JSON, "w") as f:
    json.dump(report, f, indent=2)

print("\n=== AUDIT SAVED TO", OUT_JSON, "===")
print(json.dumps({
    "q1_provenance": report["q1_provenance"],
    "q2_flags": report["q2_schema_and_distributions"]["all_19x19_flags"],
    "q2_schemas": list(schema_signatures.keys()),
    "q2_sd": sd_check,
    "q2_qscale": q_scale_check,
    "q2_s0": s0_coverage,
    "q2_diff_vs_sep2026": ref_cmp,
    "q3_consec": consec_verify,
    "q4_split": split_audit,
    "q5_storage": storage_calc,
}, indent=2))
