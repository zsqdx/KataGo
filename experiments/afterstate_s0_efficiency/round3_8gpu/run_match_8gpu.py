"""8-GPU Parallel Strict-Paired KataGo C++ CUDA Match Harness (`katago_paired_match`).

Splits N paired games (N/2 unique openings x B/W color swap, temp=0.0, equal or asymmetric visits)
deterministically across 8 RTX 4090 D GPUs (zero duplicate openings, disjoint CPU core affinity per GPU,
CUDA_VISIBLE_DEVICES=g with cudaGpuToUse=0 inside each worker), then merges all 8 shards into ONE
unified match directory with:
  - Combined W-L-D, Black/White splits (B: W-L-D, W: W-L-D)
  - Paired-opening 2-0 / 1.5-0.5 / 1-1 / 0.5-1.5 / 0-2 concordance table
  - Exact MLE Elo, 95% Wilson CI (winrate & Elo), paired-opening bootstrap 95% CI (winrate & Elo)
  - Exact two-sided McNemar binomial p-value on discordant pairs (2-0 vs 0-2), exact game binomial p-value,
    and paired-bootstrap two-sided p-value
  - Merged `games.sgf` (with globally unique GN[op<global>_t<t>] tags) + raw `sgfs/gpu{g}_*.sgfs` +
    merged `paired_results.jsonl` + full per-GPU NN batching & throughput telemetry
  - `--dry-run` mode validating CLI flags, opening shard plan, and `katago_paired_match -dry-run` with ZERO GPU touches.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np

# Reuse exact config/SGF helpers from pillar1_afterstate/elo_match.py
_PARENT_DIR = Path(__file__).resolve().parent.parent
if str(_PARENT_DIR) not in sys.path:
    sys.path.insert(0, str(_PARENT_DIR))

from elo_match import (  # noqa: E402
    RULESETS,
    build_match_cfg,
    load_openings_jsonl,
    match_opening_id,
    parse_match_log_nn_stats,
    parse_single_sgf,
    winrate_to_elo,
)

DEFAULT_ROOT = Path("/root/autodl-tmp/katago_r3")
DEFAULT_PAIRED_BIN = DEFAULT_ROOT / "pillar1_afterstate" / "katago_paired_match"
DEFAULT_OPENINGS = DEFAULT_ROOT / "pillar1_afterstate" / "openings_100.startposes.txt"
DEFAULT_MATCHES_DIR = DEFAULT_ROOT / "matches"

# Tuned per-GPU defaults for 8x RTX 4090 D (24 GiB VRAM each, ~15 CPU cores/GPU)
VISIT_PROFILES = {
    1:    {"game_threads": 32, "search_threads": 1, "max_batch_size": 64,  "nn_cache_pow2": 20, "nn_mutex_pow2": 16},
    17:   {"game_threads": 32, "search_threads": 1, "max_batch_size": 64,  "nn_cache_pow2": 20, "nn_mutex_pow2": 16},
    64:   {"game_threads": 32, "search_threads": 2, "max_batch_size": 64,  "nn_cache_pow2": 20, "nn_mutex_pow2": 16},
    400:  {"game_threads": 32, "search_threads": 4, "max_batch_size": 128, "nn_cache_pow2": 21, "nn_mutex_pow2": 17},
    1200: {"game_threads": 26, "search_threads": 4, "max_batch_size": 128, "nn_cache_pow2": 21, "nn_mutex_pow2": 17},
}


def pick_profile(max_visits: int) -> dict[str, int]:
    if max_visits in VISIT_PROFILES:
        return dict(VISIT_PROFILES[max_visits])
    if max_visits <= 32:
        return dict(VISIT_PROFILES[17])
    if max_visits <= 128:
        return dict(VISIT_PROFILES[64])
    if max_visits <= 600:
        return dict(VISIT_PROFILES[400])
    return dict(VISIT_PROFILES[1200])


def wilson_95ci(successes: float, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Exact 95% Wilson score interval for win rate (handles fractional half-point draws cleanly)."""
    if n <= 0:
        return (0.0, 1.0)
    p = max(0.0, min(1.0, successes / n))
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def exact_two_sided_binom_p(k: int, n: int) -> float:
    """Exact two-sided binomial p-value for H0: p = 0.5 (falls back cleanly if scipy unavailable)."""
    if n <= 0:
        return 1.0
    try:
        from scipy.stats import binomtest
        return float(binomtest(k, n, p=0.5, alternative="two-sided").pvalue)
    except Exception:
        m = min(k, n - k)
        tot = sum(math.comb(n, i) for i in range(m + 1))
        return float(min(1.0, 2.0 * tot / (2.0 ** n)))


def fmt_elo(val: float) -> float | str:
    return round(val, 2) if math.isfinite(val) else str(val)


def get_available_cpus() -> list[int]:
    try:
        return sorted(os.sched_getaffinity(0))
    except AttributeError:
        cnt = os.cpu_count() or 8
        return list(range(cnt))


def format_cpu_list(cpus: list[int]) -> str:
    if not cpus:
        return ""
    ranges = []
    start = prev = cpus[0]
    for c in cpus[1:]:
        if c == prev + 1:
            prev = c
        else:
            ranges.append(f"{start}-{prev}" if start != prev else f"{start}")
            start = prev = c
    ranges.append(f"{start}-{prev}" if start != prev else f"{start}")
    return ",".join(ranges)


def shard_openings_across_gpus(openings: list[dict], gpus: list[int]) -> list[tuple[int, list[dict]]]:
    """Deterministic disjoint round-robin sharding so all GPUs get balanced opening plies and ZERO duplicates."""
    buckets: list[list[dict]] = [[] for _ in gpus]
    for i, op in enumerate(openings):
        buckets[i % len(gpus)].append(op)
    shards = [(g, b) for g, b in zip(gpus, buckets) if len(b) > 0]
    # Assert strict disjointness and exact coverage
    seen_ids = [op["id"] for _, b in shards for op in b]
    assert len(seen_ids) == len(openings), f"Shard count mismatch {len(seen_ids)} != {len(openings)}"
    assert len(set(seen_ids)) == len(openings), "Duplicate opening across GPU shards!"
    return shards


_GN_RE = re.compile(r"GN\[op(\d+)_t(\d+)\]")


def run_one_gpu_shard(
    gpu_idx: int,
    shard_slot: int,
    cpu_slice: list[int],
    shard_openings: list[dict],
    args: argparse.Namespace,
    match_dir: Path,
    profile: dict[str, int],
) -> dict[str, Any]:
    gpu_dir = match_dir / f"gpu_{gpu_idx}"
    sgf_dir = gpu_dir / "sgfs"
    gpu_dir.mkdir(parents=True, exist_ok=True)
    sgf_dir.mkdir(parents=True, exist_ok=True)

    sp_file = gpu_dir / "openings_shard.startposes.txt"
    sp_file.write_text("\n".join(op["line"] for op in shard_openings) + "\n", encoding="utf8")

    n_games_gpu = 2 * len(shard_openings) * args.repeats
    g_threads = min(profile["game_threads"], n_games_gpu)
    v_cand = args.visits_cand if args.visits_cand is not None else args.visits
    v_base = args.visits_base if args.visits_base is not None else args.visits

    cfg_text = build_match_cfg(
        cand_model=args.cand.resolve(),
        base_model=args.base.resolve(),
        cand_name=args.cand_name,
        base_name=args.base_name,
        max_visits=args.visits,
        max_visits_cand=v_cand,
        max_visits_base=v_base,
        num_games_total=n_games_gpu,
        hint_poses_dir=None,
        ruleset=args.ruleset,
        num_game_threads=g_threads,
        nn_max_batch_size=profile["max_batch_size"],
        num_search_threads=profile["search_threads"],
        nn_cache_pow2=profile["nn_cache_pow2"],
        nn_mutex_pow2=profile["nn_mutex_pow2"],
        nn_server_threads=args.nn_server_threads,
        allow_resignation=args.allow_resign,
        temp_early=args.temp_early,
        temp=args.temp,
        nn_randomize=not args.no_nn_randomize,
        cuda_gpu=0,  # CRITICAL: CUDA_VISIBLE_DEVICES=gpu_idx exposes a single GPU 0!
        log_games_every=max(4, min(20, n_games_gpu // 2)),
    )
    cfg_path = gpu_dir / "match.cfg"
    log_path = gpu_dir / "match.log"
    results_jsonl = gpu_dir / "paired_results.jsonl"
    cfg_path.write_text(cfg_text, encoding="utf8")

    gpu_seed = f"{args.seed}_gpu{gpu_idx}"
    base_cmd = [
        str(args.paired_bin),
        "-config", str(cfg_path),
        "-startposes", str(sp_file),
        "-sgf-output-dir", str(sgf_dir),
        "-log-file", str(log_path),
        "-results-jsonl", str(results_jsonl),
        "-repeats", str(args.repeats),
        "-seed", gpu_seed,
    ]
    cpu_str = format_cpu_list(cpu_slice)
    if cpu_str and shutil.which("taskset") and not args.no_taskset:
        cmd = ["taskset", "-c", cpu_str] + base_cmd
    else:
        cmd = base_cmd

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)

    t0 = time.perf_counter()
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    elapsed = time.perf_counter() - t0
    if res.returncode != 0:
        raise RuntimeError(
            f"[GPU {gpu_idx}] katago_paired_match failed (rc={res.returncode}):\n"
            f"STDERR:\n{res.stderr[-2000:]}\nSTDOUT:\n{res.stdout[-2000:]}"
        )

    # Read raw SGF lines, map local opening_id -> exact global opening_id, and verify count!
    merged_sgfs_dir = match_dir / "sgfs"
    merged_sgfs_dir.mkdir(parents=True, exist_ok=True)
    raw_sgf_files = sorted(list(sgf_dir.glob("*.sgfs")) + list(sgf_dir.glob("*.sgf")))
    parsed_games: list[dict] = []
    rewritten_sgf_records: list[tuple[int, int, str]] = []  # (global_op_id, cand_is_white, sgf_line)

    for fi, sf in enumerate(raw_sgf_files):
        raw_text = sf.read_text(encoding="utf8", errors="replace")
        # Preserve raw untouched copy in unified sgfs/ directory
        (merged_sgfs_dir / f"gpu{gpu_idx}_{fi:02d}_{sf.name}").write_text(raw_text, encoding="utf8")
        for line in raw_text.splitlines():
            s = line.strip()
            if not s.startswith("(;"):
                continue
            g = parse_single_sgf(s)
            if g is None:
                continue
            local_op = g.get("opening_id")
            if local_op is not None and 0 <= local_op < len(shard_openings):
                global_op = shard_openings[local_op]["id"]
                expected_prefix = shard_openings[local_op]["moves_sgf"]
                if tuple(g["moves"][: len(expected_prefix)]) != expected_prefix:
                    raise RuntimeError(
                        f"[GPU {gpu_idx}] Opening prefix mismatch on local_op={local_op} (global_op={global_op})!"
                    )
            else:
                global_op = match_opening_id(g["moves"], shard_openings)
            g["local_opening_id"] = local_op
            g["opening_id"] = global_op
            g["gpu_id"] = gpu_idx

            # Rewrite GN tag in merged games.sgf to globally unique opening ID
            m_gn = _GN_RE.search(s)
            if m_gn:
                t_idx = int(m_gn.group(2))
                s_glob = _GN_RE.sub(f"GN[op{global_op:03d}_t{t_idx}]", s, count=1)
            else:
                s_glob = s
            cand_is_w = 1 if g["pw"] == args.cand_name else 0
            rewritten_sgf_records.append((global_op, cand_is_w, s_glob))
            parsed_games.append(g)

    if len(parsed_games) != n_games_gpu:
        raise RuntimeError(
            f"[GPU {gpu_idx}] Expected {n_games_gpu} SGF games, parsed {len(parsed_games)}!"
        )

    jsonl_rows: list[dict] = []
    if results_jsonl.is_file():
        for ln in results_jsonl.read_text(encoding="utf8").splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            loc_op = int(row.get("opening_idx", -1))
            row["gpu_id"] = gpu_idx
            row["local_opening_idx"] = loc_op
            row["global_opening_id"] = shard_openings[loc_op]["id"] if 0 <= loc_op < len(shard_openings) else -1
            jsonl_rows.append(row)
        if len(jsonl_rows) != n_games_gpu:
            raise RuntimeError(
                f"[GPU {gpu_idx}] Expected {n_games_gpu} paired_results.jsonl rows, got {len(jsonl_rows)}!"
            )

    nn_stats = (
        parse_match_log_nn_stats(log_path.read_text(encoding="utf8", errors="replace"))
        if log_path.is_file()
        else []
    )
    print(
        f"[GPU {gpu_idx} DONE] {len(parsed_games)} games ({len(shard_openings)} pairs) in {elapsed:.1f}s "
        f"({60.0*len(parsed_games)/max(elapsed,0.1):.1f} g/min) | cpus={cpu_str or 'all'}",
        flush=True,
    )
    return {
        "gpu_id": gpu_idx,
        "cpu_affinity": cpu_str,
        "num_openings": len(shard_openings),
        "global_opening_ids": [op["id"] for op in shard_openings],
        "num_games": len(parsed_games),
        "elapsed_s": round(elapsed, 3),
        "games_per_min": round(60.0 * len(parsed_games) / max(elapsed, 1e-6), 2),
        "nn_stats": nn_stats,
        "_games": parsed_games,
        "_sgf_records": rewritten_sgf_records,
        "_jsonl_rows": jsonl_rows,
    }


def summarize_merged_match(
    games: list[dict],
    cand_name: str,
    base_name: str,
    openings: list[dict],
    elapsed_s: float,
    gpu_reports: list[dict],
    bootstrap_n: int = 20000,
    seed: int = 20261216,
) -> dict[str, Any]:
    cand_b_w = cand_b_l = cand_b_d = 0
    cand_w_w = cand_w_l = cand_w_d = 0
    scores_all: list[float] = []
    by_opening: dict[int, dict[str, list[float]]] = {}
    lengths: list[int] = []
    resigns = 0
    scored_w = scored_l = scored_d = 0
    resign_w = resign_l = 0
    early_pass_60_cnt = 0
    early_dp_80_cnt = 0
    ru_tags: set[str] = set()
    km_tags: set[str] = set()
    ignored = 0

    for g in games:
        pb, pw, win = g["pb"], g["pw"], g["winner"]
        if pb == cand_name and pw == base_name:
            cand_color = "B"
            sc = 1.0 if win == "B" else (0.0 if win == "W" else 0.5)
            if sc == 1.0:
                cand_b_w += 1
            elif sc == 0.0:
                cand_b_l += 1
            else:
                cand_b_d += 1
        elif pb == base_name and pw == cand_name:
            cand_color = "W"
            sc = 1.0 if win == "W" else (0.0 if win == "B" else 0.5)
            if sc == 1.0:
                cand_w_w += 1
            elif sc == 0.0:
                cand_w_l += 1
            else:
                cand_w_d += 1
        else:
            ignored += 1
            continue

        scores_all.append(sc)
        lengths.append(g["num_moves"])
        if g.get("ru"):
            ru_tags.add(g["ru"])
        if g.get("km"):
            km_tags.add(g["km"])
        if g["resigned"]:
            resigns += 1
            if sc == 1.0:
                resign_w += 1
            elif sc == 0.0:
                resign_l += 1
        else:
            if sc == 1.0:
                scored_w += 1
            elif sc == 0.0:
                scored_l += 1
            else:
                scored_d += 1
        if g["early_pass_le60"]:
            early_pass_60_cnt += 1
        if g["early_double_pass_lt80"]:
            early_dp_80_cnt += 1

        op_id = g.get("opening_id")
        if op_id is None or op_id < 0:
            op_id = match_opening_id(g["moves"], openings)
        if op_id >= 0:
            by_opening.setdefault(op_id, {"B": [], "W": []})[cand_color].append(sc)

    n_games = len(scores_all)
    assert n_games > 0, "No matched games found!"
    wins = cand_b_w + cand_w_w
    losses = cand_b_l + cand_w_l
    draws = cand_b_d + cand_w_d
    score_sum = wins + 0.5 * draws
    win_rate = float(score_sum / n_games)
    elo_diff = winrate_to_elo(win_rate)

    # Exact 95% Wilson CI
    w_lo, w_hi = wilson_95ci(score_sum, n_games)
    w_elo_lo, w_elo_hi = winrate_to_elo(w_lo), winrate_to_elo(w_hi)
    game_binom_p = exact_two_sided_binom_p(wins, wins + losses)

    # Paired-opening concordance table (2-0 / 1.5-0.5 / 1-1 / 0.5-1.5 / 0-2)
    paired_scores: list[float] = []
    pair_outcomes = {"2-0": 0, "1.5-0.5": 0, "1-1": 0, "0.5-1.5": 0, "0-2": 0}
    for op_id, d in sorted(by_opening.items()):
        m = min(len(d["B"]), len(d["W"]))
        for k in range(m):
            tot = d["B"][k] + d["W"][k]
            paired_scores.append(0.5 * tot)
            if tot == 2.0:
                pair_outcomes["2-0"] += 1
            elif tot == 1.5:
                pair_outcomes["1.5-0.5"] += 1
            elif tot == 1.0:
                pair_outcomes["1-1"] += 1
            elif tot == 0.5:
                pair_outcomes["0.5-1.5"] += 1
            else:
                pair_outcomes["0-2"] += 1

    # Exact McNemar / discordant-pair binomial p-value (n_20 vs n_02)
    n20 = pair_outcomes["2-0"]
    n02 = pair_outcomes["0-2"]
    mcnemar_exact_p = exact_two_sided_binom_p(n20, n20 + n02)

    # Paired-opening bootstrap 95% CI
    rng = np.random.default_rng(seed)
    pr_arr = np.asarray(paired_scores, dtype=np.float64)
    if len(pr_arr) >= 2:
        idx_p = rng.integers(0, len(pr_arr), size=(bootstrap_n, len(pr_arr)))
        boot_p = pr_arr[idx_p].mean(axis=1)
        p_wr_lo, p_wr_hi = float(np.quantile(boot_p, 0.025)), float(np.quantile(boot_p, 0.975))
        p_elo_lo, p_elo_hi = winrate_to_elo(p_wr_lo), winrate_to_elo(p_wr_hi)
        paired_wr = float(pr_arr.mean())
        paired_elo = winrate_to_elo(paired_wr)
        paired_se = float(pr_arr.std(ddof=1) / math.sqrt(len(pr_arr)))
        p_boot_two_sided = float(min(1.0, 2.0 * min(float(np.mean(boot_p >= 0.5)), float(np.mean(boot_p <= 0.5)))))
    else:
        p_wr_lo = p_wr_hi = p_elo_lo = p_elo_hi = paired_wr = paired_elo = paired_se = p_boot_two_sided = None

    # Aggregate NN stats across all GPUs
    tot_nn_rows = sum(s["nn_rows"] for gr in gpu_reports for s in gr["nn_stats"])
    tot_nn_batches = sum(s["nn_batches"] for gr in gpu_reports for s in gr["nn_stats"])
    agg_avg_bs = round(tot_nn_rows / tot_nn_batches, 2) if tot_nn_batches > 0 else None

    return {
        "cand_name": cand_name,
        "base_name": base_name,
        "num_games": n_games,
        "ignored_games": ignored,
        "W_L_D": f"{wins}-{losses}-{draws}",
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "cand_as_black": {"W": cand_b_w, "L": cand_b_l, "D": cand_b_d},
        "cand_as_white": {"W": cand_w_w, "L": cand_w_l, "D": cand_w_d},
        "win_rate": round(win_rate, 6),
        "elo_diff": fmt_elo(elo_diff),
        "wilson_95ci": {
            "win_rate": [round(w_lo, 6), round(w_hi, 6)],
            "elo_diff": [fmt_elo(w_elo_lo), fmt_elo(w_elo_hi)],
        },
        "game_binom_p_two_sided": round(game_binom_p, 6),
        "paired_openings": {
            "num_matched_pairs": len(paired_scores),
            "distinct_openings_seen": len(by_opening),
            "pair_outcomes": pair_outcomes,
            "paired_win_rate": round(paired_wr, 6) if paired_wr is not None else None,
            "paired_se": round(paired_se, 6) if paired_se is not None else None,
            "paired_elo_diff": fmt_elo(paired_elo) if paired_elo is not None else None,
            "bootstrap_95ci_win_rate": [round(p_wr_lo, 6), round(p_wr_hi, 6)] if p_wr_lo is not None else None,
            "bootstrap_95ci_elo_diff": [fmt_elo(p_elo_lo), fmt_elo(p_elo_hi)] if p_elo_lo is not None else None,
            "mcnemar_exact_p_two_sided": round(mcnemar_exact_p, 6),
            "bootstrap_p_two_sided": round(p_boot_two_sided, 6) if p_boot_two_sided is not None else None,
        },
        "diagnostics": {
            "mean_game_length": round(float(np.mean(lengths)), 2),
            "median_game_length": round(float(np.median(lengths)), 1),
            "min_game_length": int(min(lengths)),
            "max_game_length": int(max(lengths)),
            "resign_count": resigns,
            "resign_rate": round(resigns / n_games, 4),
            "resigned_only": {
                "W": resign_w,
                "L": resign_l,
                "num_games": resign_w + resign_l,
                "win_rate": round(resign_w / (resign_w + resign_l), 6) if (resign_w + resign_l) > 0 else None,
            },
            "scored_only": {
                "W": scored_w,
                "L": scored_l,
                "D": scored_d,
                "num_games": scored_w + scored_l + scored_d,
                "win_rate": round((scored_w + 0.5 * scored_d) / (scored_w + scored_l + scored_d), 6)
                if (scored_w + scored_l + scored_d) > 0
                else None,
            },
            "early_pass_le60_count": early_pass_60_cnt,
            "early_double_pass_lt80_count": early_dp_80_cnt,
            "sgf_ru_tags": sorted(ru_tags),
            "sgf_km_tags": sorted(km_tags),
        },
        "timing": {
            "wall_elapsed_s": round(elapsed_s, 3),
            "games_per_min": round(60.0 * n_games / max(elapsed_s, 1e-6), 2),
            "total_nn_rows": tot_nn_rows,
            "total_nn_batches": tot_nn_batches,
            "aggregate_avg_batch_size": agg_avg_bs,
        },
        "per_gpu": [
            {k: v for k, v in gr.items() if not k.startswith("_")}
            for gr in sorted(gpu_reports, key=lambda x: x["gpu_id"])
        ],
    }


def run_dry_run(
    args: argparse.Namespace,
    openings: list[dict],
    shards: list[tuple[int, list[dict]]],
    cpu_slices: list[list[int]],
    profile: dict[str, int],
) -> None:
    """CPU-only dry-run: verifies opening sharding, CPU affinity, and katago_paired_match -dry-run (0 GPU!)."""
    with tempfile.TemporaryDirectory(prefix="match8gpu_dry_") as td:
        tmp = Path(td)
        g0, ops0 = shards[0]
        sp0 = tmp / "shard0.startposes.txt"
        sp0.write_text("\n".join(op["line"] for op in ops0) + "\n", encoding="utf8")
        v_cand = args.visits_cand if args.visits_cand is not None else args.visits
        v_base = args.visits_base if args.visits_base is not None else args.visits
        cfg_text = build_match_cfg(
            cand_model=args.cand,
            base_model=args.base,
            cand_name=args.cand_name,
            base_name=args.base_name,
            max_visits=args.visits,
            max_visits_cand=v_cand,
            max_visits_base=v_base,
            num_games_total=2 * len(ops0) * args.repeats,
            hint_poses_dir=None,
            ruleset=args.ruleset,
            num_game_threads=min(profile["game_threads"], 2 * len(ops0) * args.repeats),
            nn_max_batch_size=profile["max_batch_size"],
            num_search_threads=profile["search_threads"],
            nn_cache_pow2=profile["nn_cache_pow2"],
            nn_mutex_pow2=profile["nn_mutex_pow2"],
            nn_server_threads=args.nn_server_threads,
            allow_resignation=args.allow_resign,
            temp_early=args.temp_early,
            temp=args.temp,
            nn_randomize=not args.no_nn_randomize,
            cuda_gpu=0,
        )
        cfg0 = tmp / "shard0.cfg"
        cfg0.write_text(cfg_text, encoding="utf8")

        dry_line = None
        if args.paired_bin.is_file():
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = ""  # Strict zero-GPU guarantee in dry-run!
            proc = subprocess.run(
                [str(args.paired_bin), "-config", str(cfg0), "-startposes", str(sp0), "-dry-run"],
                env=env,
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"katago_paired_match -dry-run failed:\n{proc.stderr}\n{proc.stdout}")
            hits = [ln for ln in proc.stdout.splitlines() if "DRY_RUN_OK" in ln]
            dry_line = hits[-1] if hits else "OK"

    plan = {
        "dry_run": True,
        "match_name": args.match_name,
        "paired_bin": str(args.paired_bin),
        "paired_bin_exists": args.paired_bin.is_file(),
        "paired_bin_dry_run": dry_line,
        "cand_model": str(args.cand),
        "cand_exists": args.cand.is_file(),
        "base_model": str(args.base),
        "base_exists": args.base.is_file(),
        "ruleset": args.ruleset,
        "visits": args.visits,
        "visits_cand": args.visits_cand or args.visits,
        "visits_base": args.visits_base or args.visits,
        "num_openings": len(openings),
        "repeats": args.repeats,
        "total_games": 2 * len(openings) * args.repeats,
        "profile_per_gpu": profile,
        "gpu_shards": [
            {
                "gpu_id": g,
                "num_openings": len(ops),
                "num_games": 2 * len(ops) * args.repeats,
                "cpu_slice": format_cpu_list(cpus),
                "opening_ids_preview": [op["id"] for op in ops[:4]] + (["..."] if len(ops) > 4 else []),
            }
            for (g, ops), cpus in zip(shards, cpu_slices)
        ],
    }
    print(json.dumps(plan, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--match-name", type=str, required=True, help="Output directory name under --matches-dir")
    ap.add_argument("--cand", type=Path, required=True, help="Candidate model (.bin.gz or .txt.gz)")
    ap.add_argument("--base", type=Path, required=True, help="Baseline/target model (.bin.gz or .txt.gz)")
    ap.add_argument("--cand-name", type=str, default="candidate")
    ap.add_argument("--base-name", type=str, default="baseline")
    ap.add_argument("--visits", type=int, default=64, help="Visits per move (64, 400, 1200, ...)")
    ap.add_argument("--visits-cand", type=int, default=None, help="Optional asymmetric candidate visits")
    ap.add_argument("--visits-base", type=int, default=None, help="Optional asymmetric baseline visits")
    ap.add_argument("--num-games", type=int, default=200, help="Total paired games (must be even; N/2 unique openings)")
    ap.add_argument("--repeats", type=int, default=1, help="Paired repeats per opening (default 1)")
    ap.add_argument("--ruleset", choices=list(RULESETS), default="chinese")
    ap.add_argument("--gpus", type=str, default="0,1,2,3,4,5,6,7", help="Comma-separated GPU IDs")
    ap.add_argument("--openings", type=Path, default=DEFAULT_OPENINGS)
    ap.add_argument("--paired-bin", type=Path, default=DEFAULT_PAIRED_BIN)
    ap.add_argument("--matches-dir", type=Path, default=DEFAULT_MATCHES_DIR)
    ap.add_argument("--game-threads", type=int, default=None, help="Override numGameThreads per GPU")
    ap.add_argument("--search-threads", type=int, default=None, help="Override numSearchThreads per game")
    ap.add_argument("--max-batch-size", type=int, default=None, help="Override nnMaxBatchSize per GPU")
    ap.add_argument("--nn-cache-pow2", type=int, default=None, help="Override nnCacheSizePowerOfTwo")
    ap.add_argument("--nn-mutex-pow2", type=int, default=None, help="Override nnMutexPoolSizePowerOfTwo")
    ap.add_argument("--nn-server-threads", type=int, default=1)
    ap.add_argument("--allow-resign", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--temp-early", type=float, default=0.0)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--no-nn-randomize", action="store_true")
    ap.add_argument("--no-taskset", action="store_true")
    ap.add_argument("--seed", type=str, default="20261216")
    ap.add_argument("--dry-run", action="store_true", help="Zero-GPU validation of CLI, sharding, and C++ config")
    args = ap.parse_args()

    if args.num_games <= 0 or args.num_games % (2 * args.repeats) != 0:
        raise ValueError(f"--num-games ({args.num_games}) must be a positive multiple of 2*repeats ({2*args.repeats})")
    num_openings = args.num_games // (2 * args.repeats)
    all_openings = load_openings_jsonl(args.openings)
    if num_openings > len(all_openings):
        raise ValueError(
            f"Requested {num_openings} unique openings ({args.num_games} games / repeats={args.repeats}) "
            f"but {args.openings} only contains {len(all_openings)} openings!"
        )
    openings = all_openings[:num_openings]

    gpus = [int(x.strip()) for x in args.gpus.split(",") if x.strip() != ""]
    shards = shard_openings_across_gpus(openings, gpus)

    # Partition available cgroup CPUs cleanly into disjoint slices across active GPUs
    avail_cpus = get_available_cpus()
    n_sh = len(shards)
    per_gpu_cpus = max(1, len(avail_cpus) // n_sh)
    cpu_slices = [
        avail_cpus[i * per_gpu_cpus : (i + 1) * per_gpu_cpus] if i < n_sh - 1 else avail_cpus[i * per_gpu_cpus :]
        for i in range(n_sh)
    ]

    profile = pick_profile(max(args.visits, args.visits_cand or 0, args.visits_base or 0))
    if args.game_threads is not None:
        profile["game_threads"] = args.game_threads
    if args.search_threads is not None:
        profile["search_threads"] = args.search_threads
    if args.max_batch_size is not None:
        profile["max_batch_size"] = args.max_batch_size
    if args.nn_cache_pow2 is not None:
        profile["nn_cache_pow2"] = args.nn_cache_pow2
    if args.nn_mutex_pow2 is not None:
        profile["nn_mutex_pow2"] = args.nn_mutex_pow2

    if args.dry_run:
        run_dry_run(args, openings, shards, cpu_slices, profile)
        return

    if not args.paired_bin.is_file():
        raise FileNotFoundError(f"katago_paired_match not found: {args.paired_bin}")
    if not args.cand.is_file():
        raise FileNotFoundError(f"Candidate model not found: {args.cand}")
    if not args.base.is_file():
        raise FileNotFoundError(f"Baseline model not found: {args.base}")

    match_dir = args.matches_dir / args.match_name
    match_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[START 8-GPU MATCH] {args.match_name}: {args.cand_name} vs {args.base_name} | "
        f"{args.num_games} paired games ({num_openings} openings x B/W x rep={args.repeats}) | "
        f"visits={args.visits} ({args.ruleset}) | {len(shards)} GPUs={gpus} | profile={profile}",
        flush=True,
    )
    t0 = time.perf_counter()
    gpu_reports: list[dict] = []
    with ThreadPoolExecutor(max_workers=len(shards)) as pool:
        futs = [
            pool.submit(run_one_gpu_shard, g, slot, cpus, ops, args, match_dir, profile)
            for slot, ((g, ops), cpus) in enumerate(zip(shards, cpu_slices))
        ]
        for fut in as_completed(futs):
            gpu_reports.append(fut.result())
    wall_s = time.perf_counter() - t0

    # Merge all games, globally-tagged games.sgf, and paired_results.jsonl cleanly!
    all_games: list[dict] = []
    all_sgf_records: list[tuple[int, int, str]] = []
    all_jsonl_rows: list[dict] = []
    for gr in sorted(gpu_reports, key=lambda x: x["gpu_id"]):
        all_games.extend(gr["_games"])
        all_sgf_records.extend(gr["_sgf_records"])
        all_jsonl_rows.extend(gr["_jsonl_rows"])

    all_sgf_records.sort(key=lambda x: (x[0], x[1]))
    merged_sgf_path = match_dir / "games.sgf"
    merged_sgf_path.write_text("\n".join(r[2] for r in all_sgf_records) + "\n", encoding="utf8")

    all_jsonl_rows.sort(key=lambda r: (int(r.get("global_opening_id", -1)), int(r.get("task_idx", 0))))
    merged_jsonl_path = match_dir / "paired_results.jsonl"
    merged_jsonl_path.write_text(
        "\n".join(json.dumps(r, separators=(",", ":")) for r in all_jsonl_rows) + "\n",
        encoding="utf8",
    )

    summary = summarize_merged_match(
        games=all_games,
        cand_name=args.cand_name,
        base_name=args.base_name,
        openings=openings,
        elapsed_s=wall_s,
        gpu_reports=gpu_reports,
    )
    summary["match_name"] = args.match_name
    summary["config"] = {
        "ruleset": args.ruleset,
        "visits": args.visits,
        "visits_cand": args.visits_cand or args.visits,
        "visits_base": args.visits_base or args.visits,
        "num_games": args.num_games,
        "num_openings": num_openings,
        "repeats": args.repeats,
        "gpus": gpus,
        "profile_per_gpu": profile,
        "allow_resign": args.allow_resign,
        "temp_early": args.temp_early,
        "temp": args.temp,
        "cand_model": str(args.cand.resolve()),
        "base_model": str(args.base.resolve()),
        "openings_file": str(args.openings.resolve()),
        "merged_sgf": str(merged_sgf_path),
        "merged_jsonl": str(merged_jsonl_path),
    }

    summary_path = match_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")

    p_o = summary["paired_openings"]["pair_outcomes"]
    print(
        f"\n[MATCH COMPLETE] {args.match_name}: {args.cand_name} vs {args.base_name} "
        f"| W-L-D = {summary['W_L_D']} ({summary['win_rate']*100:.2f}%) "
        f"| B={summary['cand_as_black']['W']}-{summary['cand_as_black']['L']}-{summary['cand_as_black']['D']} "
        f"W={summary['cand_as_white']['W']}-{summary['cand_as_white']['L']}-{summary['cand_as_white']['D']} "
        f"| Pairs 2-0:{p_o['2-0']} 1-1:{p_o['1-1']} 0-2:{p_o['0-2']} "
        f"| Elo = {summary['elo_diff']} (Wilson 95% CI {summary['wilson_95ci']['elo_diff']}, "
        f"Paired Boot 95% CI {summary['paired_openings']['bootstrap_95ci_elo_diff']}) "
        f"| McNemar p={summary['paired_openings']['mcnemar_exact_p_two_sided']:.5f} "
        f"| wall={wall_s:.1f}s ({summary['timing']['games_per_min']:.1f} g/min)",
        flush=True,
    )


if __name__ == "__main__":
    main()
