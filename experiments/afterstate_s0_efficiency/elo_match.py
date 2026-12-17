"""Real KataGo C++ CUDA Elo Match Harness (`katago match`) with Paired-Opening Bootstrap 95% CI.

Supports:
  - Exact 19x19 Chinese rules (area scoring, simple ko, no tax, no multi-stone suicide, no button, komi=7.5).
  - Visit presets:
      v1  : 1 visit  (raw policy + value)
      v17 : 17 visits (equal net evals to 1-ply K=16)
      v64 : 64 visits (standard tactical search)
  - Three pairing modes around KataGo C++ CUDA:
      strict-fast : (DEFAULT) single-process `katago_paired_match` running 32 concurrent games with
                    `nnMaxBatchSize=64` AND exact 1-to-1 Black/White color swap on EVERY opening
                    (100 openings x 2 = 200 strictly paired games at full GPU batch speed!)
      batched     : single-process stock `katago match` with 32 game threads & nnMaxBatchSize=64
                    (exact 50/50 color balance, openings sampled uniformly via `hintPosesDir`)
      strict      : per-opening stock `katago match` (`numGamesTotal=2` per opening)
  - Full SGF + log parser reporting W/L/D (total + B/W split), win rate, Elo delta, paired-opening bootstrap 95% CI,
    average/median game length, early-pass anomalies, NN batching stats, and games/minute.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import numpy as np

COLS_GTP = "ABCDEFGHJKLMNOPQRST"
COLS_SGF = "abcdefghijklmnopqrs"

PRESETS = {
    "v1": {
        "maxVisits": 1,
        "numSearchThreads": 1,
        "game_threads": 64,
        "max_batch_size": 64,
        "nn_cache_pow2": 20,
        "nn_mutex_pow2": 16,
    },
    "v17": {
        "maxVisits": 17,
        "numSearchThreads": 1,
        "game_threads": 64,
        "max_batch_size": 64,
        "nn_cache_pow2": 20,
        "nn_mutex_pow2": 16,
    },
    "v64": {
        "maxVisits": 64,
        "numSearchThreads": 1,
        "game_threads": 64,
        "max_batch_size": 64,
        "nn_cache_pow2": 20,
        "nn_mutex_pow2": 16,
    },
    "v1200": {
        "maxVisits": 1200,
        "numSearchThreads": 2,
        "game_threads": 100,
        "max_batch_size": 256,
        "nn_cache_pow2": 22,
        "nn_mutex_pow2": 17,
    },
}

RULESETS = {
    "chinese": {
        "comment": "Exact Chinese 19x19 rules (Area, Simple Ko, No Tax, No Multi-Stone Suicide, No Button, Komi 7.5)",
        "koRules": "SIMPLE",
        "scoringRules": "AREA",
        "taxRules": "NONE",
        "multiStoneSuicideLegals": "false",
        "hasButtons": "false",
        "komiMean": "7.5",
    },
    "japanese": {
        "comment": "Exact Japanese Territory 19x19 rules (Territory, Simple Ko, Seki Tax, No Multi-Stone Suicide, No Button, Komi 6.5)",
        "koRules": "SIMPLE",
        "scoringRules": "TERRITORY",
        "taxRules": "SEKI",
        "multiStoneSuicideLegals": "false",
        "hasButtons": "false",
        "komiMean": "6.5",
    },
}


def gtp_to_sgf(coord: str) -> str:
    c = coord.strip().upper()
    if c == "PASS":
        return ""
    x = COLS_GTP.index(c[0])
    y = 19 - int(c[1:])
    return f"{COLS_SGF[x]}{COLS_SGF[y]}"


def load_openings_jsonl(path: Path) -> list[dict]:
    openings = []
    for idx, line in enumerate(path.read_text(encoding="utf8").splitlines()):
        s = line.strip()
        if not s:
            continue
        obj = json.loads(s)
        moves_gtp = obj.get("moveLocs", [])
        moves_sgf = tuple(
            ("B" if i % 2 == 0 else "W", gtp_to_sgf(m))
            for i, m in enumerate(moves_gtp)
        )
        openings.append({
            "id": idx,
            "metadata": obj.get("metadata", f"op{idx:03d}"),
            "line": s,
            "ply": len(moves_gtp),
            "moves_gtp": moves_gtp,
            "moves_sgf": moves_sgf,
        })
    if not openings:
        raise ValueError(f"No openings loaded from {path}")
    return openings


def build_match_cfg(
    cand_model: Path,
    base_model: Path,
    cand_name: str,
    base_name: str,
    max_visits: int,
    num_games_total: int,
    hint_poses_dir: Path | None,
    ruleset: str = "chinese",
    num_game_threads: int = 32,
    nn_max_batch_size: int = 64,
    num_search_threads: int = 1,
    max_visits_cand: int | None = None,
    max_visits_base: int | None = None,
    nn_cache_pow2: int = 20,
    nn_mutex_pow2: int = 16,
    nn_server_threads: int = 1,
    allow_resignation: bool = True,
    resign_threshold: float = -0.95,
    resign_consec_turns: int = 6,
    temp_early: float = 0.0,
    temp: float = 0.0,
    nn_randomize: bool = True,
    cuda_gpu: int = 0,
    max_moves_per_game: int = 1200,
    log_games_every: int = 20,
) -> str:
    """Render a zero-unused-key KataGo match config (validated against match.cpp/play.cpp/playsettings.cpp)."""
    if ruleset not in RULESETS:
        raise ValueError(f"Unsupported ruleset={ruleset!r}; expected one of {list(RULESETS)}")
    rs = RULESETS[ruleset]
    lines = [
        f"# Auto-generated by elo_match.py ({ruleset} 19x19, komi={rs['komiMean']}, exact startposes)",
        "logSearchInfo = false",
        "logMoves = false",
        f"logGamesEvery = {int(log_games_every)}",
        "logToStdout = true",
        "",
        "numBots = 2",
        f"botName0 = {base_name}",
        f"botName1 = {cand_name}",
        f"nnModelFile0 = {base_model}",
        f"nnModelFile1 = {cand_model}",
        "",
        f"numGameThreads = {int(num_game_threads)}",
        f"numGamesTotal = {int(num_games_total)}",
        f"maxMovesPerGame = {int(max_moves_per_game)}",
        "",
        f"allowResignation = {'true' if allow_resignation else 'false'}",
        f"resignThreshold = {resign_threshold}",
        f"resignConsecTurns = {int(resign_consec_turns)}",
        "initGamesWithPolicy = false",
        "",
        f"# {rs['comment']}",
        f"koRules = {rs['koRules']}",
        f"scoringRules = {rs['scoringRules']}",
        f"taxRules = {rs['taxRules']}",
        f"multiStoneSuicideLegals = {rs['multiStoneSuicideLegals']}",
        f"hasButtons = {rs['hasButtons']}",
        "bSizes = 19",
        "bSizeRelProbs = 1",
        f"komiMean = {rs['komiMean']}",
        "komiStdev = 0.0",
        "komiAllowIntegerProb = 0.0",
        "handicapProb = 0.0",
        "handicapCompensateKomiProb = 0.0",
        "sgfCompensateKomiProb = 0.0",
    ]
    if hint_poses_dir is not None:
        lines.extend([
            "",
            "# Exact opening positions via hintPosesDir (.startposes.txt with exactStart=true)",
            f"hintPosesDir = {hint_poses_dir}",
            "hintPosesProb = 1.0",
        ])
    v_base = int(max_visits_base) if max_visits_base is not None else int(max_visits)
    v_cand = int(max_visits_cand) if max_visits_cand is not None else int(max_visits)
    lines.extend([
        "",
        "# Search limits",
    ])
    if v_base == v_cand:
        lines.append(f"maxVisits = {v_base}")
    else:
        lines.append(f"maxVisits0 = {v_base}")
        lines.append(f"maxVisits1 = {v_cand}")
    lines.extend([
        f"numSearchThreads = {int(num_search_threads)}",
        "",
        "# RTX 4090 D CUDA batching settings",
        f"nnMaxBatchSize = {int(nn_max_batch_size)}",
        f"nnCacheSizePowerOfTwo = {int(nn_cache_pow2)}",
        f"nnMutexPoolSizePowerOfTwo = {int(nn_mutex_pow2)}",
        f"nnRandomize = {'true' if nn_randomize else 'false'}",
        f"numNNServerThreadsPerModel = {int(nn_server_threads)}",
        f"cudaGpuToUse = {int(cuda_gpu)}",
        "cudaUseFP16 = true",
        "cudaUseNHWC = true",
        "",
        "# Move selection temperature",
        f"chosenMoveTemperatureEarly = {temp_early}",
        f"chosenMoveTemperature = {temp}",
        "chosenMoveSubtract = 0",
        "chosenMovePrune = 1",
    ])
    return "\n".join(lines) + "\n"


_TAG_RE = re.compile(r"([A-Z]{1,3})\[([^\]]*)\]")
_MOVE_RE = re.compile(r";([BW])\[([a-s]{0,2}|tt)\]")


def parse_single_sgf(sgf_line: str) -> dict | None:
    s = sgf_line.strip()
    if not s.startswith("(;"):
        return None
    # Split root header (up to first move node ';B[' or ';W[')
    first_move = _MOVE_RE.search(s, 2)
    header_str = s[2:first_move.start()] if first_move else s[2:]
    tags = dict(_TAG_RE.findall(header_str))

    moves = []
    for m in _MOVE_RE.finditer(s, 2):
        col = m.group(1)
        coord = m.group(2)
        if coord == "tt":
            coord = ""
        moves.append((col, coord))

    re_str = tags.get("RE", "").strip()
    winner = "D"
    resigned = False
    margin = None
    if re_str.startswith("B+"):
        winner = "B"
        rest = re_str[2:]
        if rest.startswith("R"):
            resigned = True
        else:
            try:
                margin = float(rest)
            except ValueError:
                pass
    elif re_str.startswith("W+"):
        winner = "W"
        rest = re_str[2:]
        if rest.startswith("R"):
            resigned = True
        else:
            try:
                margin = float(rest)
            except ValueError:
                pass
    elif re_str in ("0", "Draw", "Void", ""):
        winner = "D"

    # Pass & early-pass anomaly diagnostics
    pass_plies = [i + 1 for i, (_, coord) in enumerate(moves) if coord == ""]
    early_pass_60 = any(p <= 60 for p in pass_plies)
    ended_by_double_pass = len(moves) >= 2 and moves[-1][1] == "" and moves[-2][1] == ""
    early_double_pass_80 = ended_by_double_pass and (len(moves) < 80)

    gn_str = tags.get("GN", "").strip()
    gn_m = re.match(r"^op(\d+)_t(\d+)$", gn_str)
    opening_id_from_tag = int(gn_m.group(1)) if gn_m else None

    return {
        "pb": tags.get("PB", ""),
        "pw": tags.get("PW", ""),
        "re": re_str,
        "km": tags.get("KM", ""),
        "ru": tags.get("RU", ""),
        "gn": gn_str,
        "opening_id": opening_id_from_tag,
        "winner": winner,
        "resigned": resigned,
        "margin": margin,
        "num_moves": len(moves),
        "moves": moves,
        "num_passes": len(pass_plies),
        "early_pass_le60": early_pass_60,
        "early_double_pass_lt80": early_double_pass_80,
    }


def match_opening_id(moves: list[tuple[str, str]], openings: list[dict]) -> int:
    """Match a finished game's move sequence to the longest matching opening prefix in the book."""
    best_id = -1
    best_ply = -1
    for op in openings:
        ply = op["ply"]
        if ply > len(moves):
            continue
        if ply > best_ply and tuple(moves[:ply]) == op["moves_sgf"]:
            best_ply = ply
            best_id = op["id"]
    return best_id


def winrate_to_elo(p: float) -> float:
    if p <= 0.0:
        return float("-inf")
    if p >= 1.0:
        return float("inf")
    return float(-400.0 * math.log10(1.0 / p - 1.0))


def parse_match_log_nn_stats(log_text: str) -> list[dict]:
    """Extract NN rows / batches / avg batch size lines emitted by match.cpp."""
    stats = []
    lines = log_text.splitlines()
    for i, line in enumerate(lines):
        if "NN rows:" in line and i + 2 < len(lines) and "NN batches:" in lines[i + 1] and "NN avg batch size:" in lines[i + 2]:
            model_line = lines[i - 1].strip() if i > 0 else ""
            try:
                rows = int(line.split("NN rows:")[-1].strip())
                batches = int(lines[i + 1].split("NN batches:")[-1].strip())
                avg_bs = float(lines[i + 2].split("NN avg batch size:")[-1].strip())
                stats.append({"model_hint": model_line, "nn_rows": rows, "nn_batches": batches, "avg_batch_size": avg_bs})
            except ValueError:
                pass
    return stats


def summarize_match(
    games: list[dict],
    cand_name: str,
    base_name: str,
    openings: list[dict],
    elapsed_s: float | None = None,
    bootstrap_n: int = 10000,
    seed: int = 20260922,
    nn_stats: list[dict] | None = None,
) -> dict:
    """Compute exact W/L/D, Elo difference, paired-opening bootstrap 95% CI, and game diagnostics."""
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
        if op_id is None:
            op_id = match_opening_id(g["moves"], openings)
        if op_id >= 0:
            slot = by_opening.setdefault(op_id, {"B": [], "W": []})
            slot[cand_color].append(sc)

    n_games = len(scores_all)
    if n_games == 0:
        raise ValueError(f"No games found matching cand={cand_name!r} vs base={base_name!r}")

    wins = cand_b_w + cand_w_w
    losses = cand_b_l + cand_w_l
    draws = cand_b_d + cand_w_d
    win_rate = float(np.mean(scores_all))
    elo_diff = winrate_to_elo(win_rate)

    # Extract matched paired-opening scores (each matched pair averages 1 cand-as-B and 1 cand-as-W on same opening)
    paired_scores = []
    pair_outcomes = {"2-0": 0, "1.5-0.5": 0, "1-1": 0, "0.5-1.5": 0, "0-2": 0}
    for op_id, d in sorted(by_opening.items()):
        m = min(len(d["B"]), len(d["W"]))
        for k in range(m):
            s_pair = 0.5 * (d["B"][k] + d["W"][k])
            paired_scores.append(s_pair)
            tot = d["B"][k] + d["W"][k]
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

    rng = np.random.default_rng(seed)
    # 1. Game-level bootstrap 95% CI
    sc_arr = np.asarray(scores_all, dtype=np.float64)
    idx_g = rng.integers(0, n_games, size=(bootstrap_n, n_games))
    boot_g = sc_arr[idx_g].mean(axis=1)
    wr_ci_game = [float(np.quantile(boot_g, 0.025)), float(np.quantile(boot_g, 0.975))]
    elo_ci_game = [winrate_to_elo(wr_ci_game[0]), winrate_to_elo(wr_ci_game[1])]

    # 2. Paired-opening bootstrap 95% CI (gold standard when all openings are paired)
    if len(paired_scores) >= 2:
        pr_arr = np.asarray(paired_scores, dtype=np.float64)
        idx_p = rng.integers(0, len(pr_arr), size=(bootstrap_n, len(pr_arr)))
        boot_p = pr_arr[idx_p].mean(axis=1)
        wr_ci_paired = [float(np.quantile(boot_p, 0.025)), float(np.quantile(boot_p, 0.975))]
        elo_ci_paired = [winrate_to_elo(wr_ci_paired[0]), winrate_to_elo(wr_ci_paired[1])]
        paired_wr = float(pr_arr.mean())
        paired_elo = winrate_to_elo(paired_wr)
        # Paired two-sided bootstrap p-value against H0: win_rate == 0.5
        p_ge = float(np.mean(boot_p >= 0.5))
        p_le = float(np.mean(boot_p <= 0.5))
        paired_p_val = float(min(1.0, 2.0 * min(p_ge, p_le)))
    else:
        wr_ci_paired = None
        elo_ci_paired = None
        paired_wr = None
        paired_elo = None
        paired_p_val = None

    summary = {
        "cand_name": cand_name,
        "base_name": base_name,
        "num_games": n_games,
        "ignored_games": ignored,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "cand_as_black": {"W": cand_b_w, "L": cand_b_l, "D": cand_b_d},
        "cand_as_white": {"W": cand_w_w, "L": cand_w_l, "D": cand_w_d},
        "win_rate": round(win_rate, 6),
        "elo_diff": round(elo_diff, 2) if math.isfinite(elo_diff) else str(elo_diff),
        "game_bootstrap_95ci": {
            "win_rate": [round(wr_ci_game[0], 6), round(wr_ci_game[1], 6)],
            "elo_diff": [
                round(elo_ci_game[0], 2) if math.isfinite(elo_ci_game[0]) else str(elo_ci_game[0]),
                round(elo_ci_game[1], 2) if math.isfinite(elo_ci_game[1]) else str(elo_ci_game[1]),
            ],
        },
        "paired_openings": {
            "num_matched_pairs": len(paired_scores),
            "distinct_openings_seen": len(by_opening),
            "pair_outcomes": pair_outcomes,
            "paired_win_rate": round(paired_wr, 6) if paired_wr is not None else None,
            "paired_elo_diff": (
                round(paired_elo, 2) if (paired_elo is not None and math.isfinite(paired_elo)) else (str(paired_elo) if paired_elo is not None else None)
            ),
            "bootstrap_95ci_win_rate": [round(wr_ci_paired[0], 6), round(wr_ci_paired[1], 6)] if wr_ci_paired else None,
            "bootstrap_95ci_elo_diff": (
                [
                    round(elo_ci_paired[0], 2) if math.isfinite(elo_ci_paired[0]) else str(elo_ci_paired[0]),
                    round(elo_ci_paired[1], 2) if math.isfinite(elo_ci_paired[1]) else str(elo_ci_paired[1]),
                ]
                if elo_ci_paired
                else None
            ),
            "bootstrap_p_value_two_sided": round(paired_p_val, 5) if paired_p_val is not None else None,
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
            "elapsed_s": round(elapsed_s, 3) if elapsed_s is not None else None,
            "games_per_min": round(60.0 * n_games / elapsed_s, 2) if (elapsed_s and elapsed_s > 0) else None,
        },
        "nn_stats": nn_stats or [],
    }
    return summary


def load_sgfs_from_dir(sgf_dir: Path) -> list[dict]:
    games = []
    for p in sorted(list(sgf_dir.glob("*.sgfs")) + list(sgf_dir.glob("*.sgf"))):
        for line in p.read_text(encoding="utf8", errors="replace").splitlines():
            g = parse_single_sgf(line)
            if g is not None:
                games.append(g)
    return games


def run_strict_opening_pair(
    katago_bin: Path,
    opening: dict,
    cand_model: Path,
    base_model: Path,
    cand_name: str,
    base_name: str,
    max_visits: int,
    work_dir: Path,
    allow_resignation: bool,
    temp_early: float,
    temp: float,
    nn_randomize: bool,
    cuda_gpu: int,
    ruleset: str = "chinese",
) -> tuple[list[dict], str]:
    op_id = opening["id"]
    op_dir = work_dir / f"op_{op_id:03d}"
    pose_dir = op_dir / "poses"
    sgf_dir = op_dir / "sgfs"
    pose_dir.mkdir(parents=True, exist_ok=True)
    sgf_dir.mkdir(parents=True, exist_ok=True)
    (pose_dir / "single.startposes.txt").write_text(opening["line"] + "\n", encoding="utf8")

    cfg_text = build_match_cfg(
        cand_model=cand_model,
        base_model=base_model,
        cand_name=cand_name,
        base_name=base_name,
        max_visits=max_visits,
        num_games_total=2,
        hint_poses_dir=pose_dir,
        ruleset=ruleset,
        num_game_threads=2,
        nn_max_batch_size=8,
        num_search_threads=1,
        allow_resignation=allow_resignation,
        temp_early=temp_early,
        temp=temp,
        nn_randomize=nn_randomize,
        cuda_gpu=cuda_gpu,
        log_games_every=2,
    )
    cfg_path = op_dir / "match.cfg"
    log_path = op_dir / "match.log"
    cfg_path.write_text(cfg_text, encoding="utf8")

    cmd = [
        str(katago_bin),
        "match",
        "-config", str(cfg_path),
        "-log-file", str(log_path),
        "-sgf-output-dir", str(sgf_dir),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"katago match failed on opening {op_id} (rc={res.returncode}):\n{res.stderr}\n{res.stdout[-1000:]}")

    games = load_sgfs_from_dir(sgf_dir)
    for g in games:
        g["opening_id"] = op_id
    log_txt = log_path.read_text(encoding="utf8", errors="replace") if log_path.is_file() else ""
    return games, log_txt


def resolve_runtime_params(args: argparse.Namespace) -> dict:
    p = PRESETS[args.preset]
    max_visits = args.visits if args.visits is not None else p["maxVisits"]
    visits_cand = args.visits_cand if args.visits_cand is not None else max_visits
    visits_base = args.visits_base if args.visits_base is not None else max_visits
    return {
        "max_visits": int(max_visits),
        "visits_cand": int(visits_cand),
        "visits_base": int(visits_base),
        "search_threads": int(args.search_threads if args.search_threads is not None else p["numSearchThreads"]),
        "game_threads": int(args.game_threads if args.game_threads is not None else p["game_threads"]),
        "max_batch_size": int(args.max_batch_size if args.max_batch_size is not None else p["max_batch_size"]),
        "nn_cache_pow2": int(args.nn_cache_pow2 if args.nn_cache_pow2 is not None else p["nn_cache_pow2"]),
        "nn_mutex_pow2": int(args.nn_mutex_pow2 if args.nn_mutex_pow2 is not None else p["nn_mutex_pow2"]),
        "nn_server_threads": int(args.nn_server_threads),
    }


def run_dry_run_self_check(args: argparse.Namespace, openings: list[dict]) -> dict:
    """Validate config generation, opening book integrity, and SGF/bootstrap parser with zero GPU usage."""
    rt = resolve_runtime_params(args)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        pose_dir = tmp / "poses"
        pose_dir.mkdir()
        sp_subset = pose_dir / "openings.startposes.txt"
        sp_subset.write_text("\n".join(op["line"] for op in openings) + "\n", encoding="utf8")
        cfg_text = build_match_cfg(
            cand_model=args.cand,
            base_model=args.base,
            cand_name=args.cand_name,
            base_name=args.base_name,
            max_visits=rt["max_visits"],
            max_visits_cand=rt["visits_cand"],
            max_visits_base=rt["visits_base"],
            num_games_total=2 * len(openings),
            hint_poses_dir=None if args.pairing == "strict-fast" else pose_dir,
            ruleset=args.ruleset,
            num_game_threads=rt["game_threads"],
            nn_max_batch_size=rt["max_batch_size"],
            num_search_threads=rt["search_threads"],
            nn_cache_pow2=rt["nn_cache_pow2"],
            nn_mutex_pow2=rt["nn_mutex_pow2"],
            nn_server_threads=rt["nn_server_threads"],
            allow_resignation=args.allow_resign,
            temp_early=args.temp_early,
            temp=args.temp,
            nn_randomize=not args.no_nn_randomize,
            cuda_gpu=args.gpu,
        )

        paired_bin_dry_run = None
        if args.pairing == "strict-fast" and args.paired_bin.is_file():
            cfg_path = tmp / "paired_dry.cfg"
            cfg_path.write_text(cfg_text, encoding="utf8")
            proc = subprocess.run(
                [
                    str(args.paired_bin),
                    "-config", str(cfg_path),
                    "-startposes", str(sp_subset),
                    "-dry-run",
                ],
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"katago_paired_match -dry-run failed (rc={proc.returncode}):\n{proc.stderr}\n{proc.stdout}")
            paired_bin_dry_run = [ln for ln in proc.stdout.splitlines() if "DRY_RUN_OK" in ln][-1]

        # Synthetic paired SGF parser + paired bootstrap verification
        rng = np.random.default_rng(20260922)
        synth_lines = []
        early_op_id = openings[min(5, len(openings) - 1)]["id"]
        for op in openings:
            prefix = "".join(f";{c}[{m}]" for c, m in op["moves_sgf"])
            # Simulate candidate winning ~60% (slightly stronger) across paired colors
            tail_normal = "".join(f";{'B' if (op['ply'] + k) % 2 == 0 else 'W'}[jj]" for k in range(160))
            tail_early_pass = ";B[];W[]"
            # Game 1: cand=B, base=W
            win1 = "B+R" if rng.random() < 0.62 else "W+4.5"
            t1 = tail_early_pass if op["id"] == early_op_id else tail_normal
            synth_lines.append(f"(;FF[4]GM[1]SZ[19]PB[{args.cand_name}]PW[{args.base_name}]HA[0]KM[7.5]RU[Chinese]RE[{win1}]{prefix}{t1})")
            # Game 2: base=B, cand=W
            win2 = "W+R" if rng.random() < 0.58 else "B+7.5"
            synth_lines.append(f"(;FF[4]GM[1]SZ[19]PB[{args.base_name}]PW[{args.cand_name}]HA[0]KM[7.5]RU[Chinese]RE[{win2}]{prefix}{tail_normal})")

        sgf_dir = tmp / "sgfs"
        sgf_dir.mkdir()
        (sgf_dir / "synthetic.sgfs").write_text("\n".join(synth_lines) + "\n", encoding="utf8")
        parsed = load_sgfs_from_dir(sgf_dir)
        assert len(parsed) == 2 * len(openings)
        summary = summarize_match(parsed, args.cand_name, args.base_name, openings, elapsed_s=45.0)
        assert summary["paired_openings"]["num_matched_pairs"] == len(openings), (
            f"Expected {len(openings)} matched opening pairs, got {summary['paired_openings']['num_matched_pairs']}"
        )
        assert summary["diagnostics"]["early_double_pass_lt80_count"] == 1
        assert summary["diagnostics"]["early_pass_le60_count"] == 1

    return {
        "dry_run": True,
        "katago_bin_exists": args.katago.is_file(),
        "paired_bin_exists": args.paired_bin.is_file(),
        "paired_bin_dry_run": paired_bin_dry_run,
        "cand_model_exists": args.cand.is_file(),
        "base_model_exists": args.base.is_file(),
        "num_openings": len(openings),
        "ruleset": args.ruleset,
        "preset": args.preset,
        "runtime": rt,
        "pairing": args.pairing,
        "sample_cfg_lines": len(cfg_text.splitlines()),
        "synthetic_parser_check": {
            "num_games": summary["num_games"],
            "matched_pairs": summary["paired_openings"]["num_matched_pairs"],
            "win_rate": summary["win_rate"],
            "elo_diff": summary["elo_diff"],
            "paired_95ci_elo": summary["paired_openings"]["bootstrap_95ci_elo_diff"],
            "early_double_pass_detected": summary["diagnostics"]["early_double_pass_lt80_count"],
        },
        "rendered_cfg": cfg_text,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--katago", type=Path, default=Path("/root/autodl-tmp/katago_se/official/build_cuda/katago"))
    ap.add_argument("--paired-bin", type=Path, default=Path(__file__).resolve().parent / "katago_paired_match")
    ap.add_argument("--cand", type=Path, required=True, help="Candidate model .bin.gz")
    ap.add_argument("--base", type=Path, required=True, help="Baseline model .bin.gz")
    ap.add_argument("--cand-name", type=str, default="candidate")
    ap.add_argument("--base-name", type=str, default="baseline")
    ap.add_argument("--ruleset", choices=list(RULESETS), default="chinese", help="Ruleset (chinese|japanese)")
    ap.add_argument("--preset", choices=list(PRESETS), default="v17")
    ap.add_argument("--visits", type=int, default=None, help="Override maxVisits from preset")
    ap.add_argument("--visits-cand", type=int, default=None, help="Override maxVisits for candidate bot (maxVisits1)")
    ap.add_argument("--visits-base", type=int, default=None, help="Override maxVisits for baseline bot (maxVisits0)")
    ap.add_argument("--openings", type=Path, default=Path(__file__).resolve().parent / "openings_100.startposes.txt")
    ap.add_argument("--num-openings", type=int, default=100, help="Use first N openings from book (2*N games total)")
    ap.add_argument("--repeats", type=int, default=1, help="Number of paired repeats per opening (strict-fast)")
    ap.add_argument("--pairing", choices=["strict-fast", "batched", "strict"], default="strict-fast")
    ap.add_argument("--game-threads", type=int, default=None, help="Concurrent games (default from preset)")
    ap.add_argument("--search-threads", type=int, default=None, help="numSearchThreads per game (default from preset)")
    ap.add_argument("--max-batch-size", type=int, default=None, help="nnMaxBatchSize (default from preset)")
    ap.add_argument("--nn-cache-pow2", type=int, default=None, help="nnCacheSizePowerOfTwo (default from preset)")
    ap.add_argument("--nn-mutex-pow2", type=int, default=None, help="nnMutexPoolSizePowerOfTwo (default from preset)")
    ap.add_argument("--nn-server-threads", type=int, default=1, help="numNNServerThreadsPerModel (default 1)")
    ap.add_argument("--strict-workers", type=int, default=1, help="Parallel katago procs in strict mode (1 recommended for GPU)")
    ap.add_argument("--allow-resign", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--temp-early", type=float, default=0.0)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--no-nn-randomize", action="store_true")
    ap.add_argument("--seed", type=str, default="20260922")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--parse-only", type=Path, default=None, help="Re-parse an existing SGF output dir without running katago")
    ap.add_argument("--dry-run", action="store_true", help="CPU-only config & parser validation (no GPU)")
    args = ap.parse_args()

    openings = load_openings_jsonl(args.openings)[: args.num_openings]

    if args.dry_run:
        res = run_dry_run_self_check(args, openings)
        print(json.dumps({k: v for k, v in res.items() if k != "rendered_cfg"}, indent=2), flush=True)
        return

    if args.parse_only is not None:
        games = load_sgfs_from_dir(args.parse_only)
        summary = summarize_match(games, args.cand_name, args.base_name, openings)
        print(json.dumps(summary, indent=2), flush=True)
        return

    if not args.cand.is_file():
        raise FileNotFoundError(f"Candidate model not found: {args.cand}")
    if not args.base.is_file():
        raise FileNotFoundError(f"Baseline model not found: {args.base}")

    rt = resolve_runtime_params(args)
    max_visits = rt["max_visits"]
    out_dir = args.out_dir or (Path(__file__).resolve().parent / f"match_{args.cand_name}_vs_{args.base_name}_{args.preset}")
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    all_games: list[dict] = []
    nn_stats: list[dict] = []

    if args.pairing == "strict-fast":
        if not args.paired_bin.is_file():
            raise FileNotFoundError(f"katago_paired_match binary not found: {args.paired_bin}")
        sgf_dir = out_dir / "sgfs"
        sgf_dir.mkdir(parents=True, exist_ok=True)
        sp_file = out_dir / "openings_selected.startposes.txt"
        sp_file.write_text("\n".join(op["line"] for op in openings) + "\n", encoding="utf8")

        cfg_text = build_match_cfg(
            cand_model=args.cand.resolve(),
            base_model=args.base.resolve(),
            cand_name=args.cand_name,
            base_name=args.base_name,
            max_visits=rt["max_visits"],
            max_visits_cand=rt["visits_cand"],
            max_visits_base=rt["visits_base"],
            num_games_total=2 * len(openings) * args.repeats,
            hint_poses_dir=None,
            ruleset=args.ruleset,
            num_game_threads=rt["game_threads"],
            nn_max_batch_size=rt["max_batch_size"],
            num_search_threads=rt["search_threads"],
            nn_cache_pow2=rt["nn_cache_pow2"],
            nn_mutex_pow2=rt["nn_mutex_pow2"],
            nn_server_threads=rt["nn_server_threads"],
            allow_resignation=args.allow_resign,
            temp_early=args.temp_early,
            temp=args.temp,
            nn_randomize=not args.no_nn_randomize,
            cuda_gpu=args.gpu,
        )
        cfg_path = out_dir / "match.cfg"
        log_path = out_dir / "match.log"
        results_jsonl = out_dir / "paired_results.jsonl"
        cfg_path.write_text(cfg_text, encoding="utf8")

        cmd = [
            str(args.paired_bin),
            "-config", str(cfg_path),
            "-startposes", str(sp_file),
            "-sgf-output-dir", str(sgf_dir),
            "-log-file", str(log_path),
            "-results-jsonl", str(results_jsonl),
            "-repeats", str(args.repeats),
            "-seed", str(args.seed),
        ]
        res = subprocess.run(cmd)
        if res.returncode != 0:
            raise RuntimeError(f"katago_paired_match exited with code {res.returncode} (see {log_path})")
        all_games = load_sgfs_from_dir(sgf_dir)
        # Verify SGF game count matches paired_results.jsonl exact count
        if results_jsonl.is_file():
            jsonl_rows = [json.loads(ln) for ln in results_jsonl.read_text(encoding="utf8").splitlines() if ln.strip()]
            if len(jsonl_rows) != 2 * len(openings) * args.repeats:
                raise RuntimeError(
                    f"Expected {2 * len(openings) * args.repeats} paired results, got {len(jsonl_rows)}"
                )
        if log_path.is_file():
            nn_stats = parse_match_log_nn_stats(log_path.read_text(encoding="utf8", errors="replace"))
    elif args.pairing == "batched":
        if not args.katago.is_file():
            raise FileNotFoundError(f"KataGo binary not found: {args.katago}")
        pose_dir = out_dir / "poses"
        sgf_dir = out_dir / "sgfs"
        pose_dir.mkdir(parents=True, exist_ok=True)
        sgf_dir.mkdir(parents=True, exist_ok=True)
        (pose_dir / "openings.startposes.txt").write_text(
            "\n".join(op["line"] for op in openings) + "\n", encoding="utf8"
        )
        cfg_text = build_match_cfg(
            cand_model=args.cand.resolve(),
            base_model=args.base.resolve(),
            cand_name=args.cand_name,
            base_name=args.base_name,
            max_visits=rt["max_visits"],
            max_visits_cand=rt["visits_cand"],
            max_visits_base=rt["visits_base"],
            num_games_total=2 * len(openings) * args.repeats,
            hint_poses_dir=pose_dir.resolve(),
            ruleset=args.ruleset,
            num_game_threads=rt["game_threads"],
            nn_max_batch_size=rt["max_batch_size"],
            num_search_threads=rt["search_threads"],
            nn_cache_pow2=rt["nn_cache_pow2"],
            nn_mutex_pow2=rt["nn_mutex_pow2"],
            nn_server_threads=rt["nn_server_threads"],
            allow_resignation=args.allow_resign,
            temp_early=args.temp_early,
            temp=args.temp,
            nn_randomize=not args.no_nn_randomize,
            cuda_gpu=args.gpu,
        )
        cfg_path = out_dir / "match.cfg"
        log_path = out_dir / "match.log"
        cfg_path.write_text(cfg_text, encoding="utf8")

        cmd = [
            str(args.katago),
            "match",
            "-config", str(cfg_path),
            "-log-file", str(log_path),
            "-sgf-output-dir", str(sgf_dir),
        ]
        res = subprocess.run(cmd)
        if res.returncode != 0:
            raise RuntimeError(f"katago match exited with code {res.returncode} (see {log_path})")
        all_games = load_sgfs_from_dir(sgf_dir)
        if log_path.is_file():
            nn_stats = parse_match_log_nn_stats(log_path.read_text(encoding="utf8", errors="replace"))
    else:
        if not args.katago.is_file():
            raise FileNotFoundError(f"KataGo binary not found: {args.katago}")
        # Strict 1-to-1 paired Black/White swap on every single opening (per-opening stock katago match)
        strict_root = out_dir / "strict_runs"
        strict_root.mkdir(parents=True, exist_ok=True)
        if args.strict_workers <= 1:
            for op in openings:
                gs, ltxt = run_strict_opening_pair(
                    args.katago, op, args.cand.resolve(), args.base.resolve(),
                    args.cand_name, args.base_name, max_visits, strict_root,
                    args.allow_resign, args.temp_early, args.temp, not args.no_nn_randomize, args.gpu,
                    ruleset=args.ruleset,
                )
                all_games.extend(gs)
        else:
            with ThreadPoolExecutor(max_workers=args.strict_workers) as pool:
                futs = [
                    pool.submit(
                        run_strict_opening_pair,
                        args.katago, op, args.cand.resolve(), args.base.resolve(),
                        args.cand_name, args.base_name, max_visits, strict_root,
                        args.allow_resign, args.temp_early, args.temp, not args.no_nn_randomize, args.gpu,
                        args.ruleset,
                    )
                    for op in openings
                ]
                for fut in as_completed(futs):
                    gs, _ = fut.result()
                    all_games.extend(gs)

        # Merge all strict SGFs into a single convenient file
        merged = out_dir / "all_games.sgfs"
        with merged.open("w", encoding="utf8") as f:
            for p in sorted(strict_root.glob("op_*/sgfs/*.sgfs")):
                f.write(p.read_text(encoding="utf8", errors="replace"))

    elapsed_s = time.perf_counter() - t0
    summary = summarize_match(
        all_games, args.cand_name, args.base_name, openings, elapsed_s=elapsed_s, nn_stats=nn_stats
    )
    summary["config"] = {
        "ruleset": args.ruleset,
        "preset": args.preset,
        "max_visits": max_visits,
        "visits_cand": rt["visits_cand"],
        "visits_base": rt["visits_base"],
        "search_threads": rt["search_threads"],
        "game_threads": rt["game_threads"],
        "max_batch_size": rt["max_batch_size"],
        "nn_cache_pow2": rt["nn_cache_pow2"],
        "pairing": args.pairing,
        "num_openings": len(openings),
        "allow_resign": args.allow_resign,
        "temp_early": args.temp_early,
        "temp": args.temp,
        "cand_model": str(args.cand),
        "base_model": str(args.base),
    }
    out_json = out_dir / "summary.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
