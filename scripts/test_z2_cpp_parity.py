#!/usr/bin/env python3
"""Verify exact numerical parity between PyTorch Z2 model and C++ CUDA katago (FP32 & FP16)."""

import argparse
import os
import re
import subprocess
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
from katago.game.board import Board
from katago.game.features import Features
from katago.game.gamestate import GameState
from katago.train.load_model import load_model


GTP_COLS = "ABCDEFGHJKLMNOPQRST"


def gtp_to_xy(move_str: str, board_size: int):
    move_str = move_str.strip().upper()
    if move_str == "PASS":
        return None
    col = GTP_COLS.index(move_str[0])
    row = board_size - int(move_str[1:])
    return col, row


def parse_raw_nn_output(block: str, board_size: int):
    scalars = {}
    lines = [ln.strip() for ln in block.strip().splitlines() if ln.strip()]
    policy_rows = []
    own_rows = []
    mode = None
    for ln in lines:
        if ln == "policy":
            mode = "policy"
            continue
        if ln == "whiteOwnership":
            mode = "own"
            continue
        if ln.startswith("policyPass "):
            scalars["policyPass"] = float(ln.split()[1])
            mode = None
            continue
        if mode == "policy":
            toks = ln.split()
            if len(toks) == board_size:
                policy_rows.append([np.nan if t == "NAN" else float(t) for t in toks])
                if len(policy_rows) == board_size:
                    mode = None
                continue
            mode = None
        if mode == "own":
            toks = ln.split()
            if len(toks) == board_size:
                own_rows.append([float(t) for t in toks])
                if len(own_rows) == board_size:
                    mode = None
                continue
            mode = None
        parts = ln.split()
        if len(parts) == 2:
            try:
                scalars[parts[0]] = float(parts[1])
            except ValueError:
                pass
    return scalars, np.array(policy_rows, dtype=np.float64), np.array(own_rows, dtype=np.float64)


def run_katago_raw_nn(katago_bin: str, model_bin: str, gpu_idx: int, use_fp16: bool, cases):
    cfg = f"""
logAllGTPCommunication = false
logSearchInfo = false
logToStderr = true
logTimeStamp = false
numSearchThreads = 1
nnMaxBatchSize = 8
nnCacheSizePowerOfTwo = 14
nnMutexPoolSizePowerOfTwo = 10
cudaDeviceToUse = {gpu_idx}
cudaUseFP16 = {'true' if use_fp16 else 'false'}
cudaUseNHWC = true
numNNServerThreadsPerModel = 1
nnRandomize = false
rootPolicyOptimism = 0.0
policyOptimism = 0.0
rules = chinese
maxVisits = 1
"""
    gtp_lines = []
    for name, bsize, komi, moves in cases:
        gtp_lines.append(f"boardsize {bsize}")
        gtp_lines.append("clear_board")
        gtp_lines.append("kata-set-rules chinese")
        gtp_lines.append(f"komi {komi}")
        for pla, mv in moves:
            gtp_lines.append(f"play {pla} {mv}")
        gtp_lines.append("kata-raw-nn 0 0.0")
    gtp_lines.append("quit")

    with tempfile.NamedTemporaryFile("w", suffix=".cfg", delete=False) as f:
        f.write(cfg)
        cfg_path = f.name
    try:
        env = dict(os.environ)
        env["NVIDIA_TF32_OVERRIDE"] = "0"
        proc = subprocess.run(
            [katago_bin, "gtp", "-model", model_bin, "-config", cfg_path],
            input="\n".join(gtp_lines) + "\n",
            text=True,
            capture_output=True,
            check=True,
            env=env,
        )
    finally:
        os.unlink(cfg_path)

    responses = [r.strip() for r in proc.stdout.split("\n\n") if r.strip()]
    raw_blocks = [r for r in responses if "whiteWin" in r and "whiteOwnership" in r]
    assert len(raw_blocks) == len(cases), f"Expected {len(cases)} raw_nn blocks, got {len(raw_blocks)}. stderr:\n{proc.stderr}"
    parsed = []
    for (_, bsize, _, _), blk in zip(cases, raw_blocks):
        parsed.append(parse_raw_nn_output(blk, bsize))
    return parsed


def eval_pytorch_case(model, bsize: int, komi: float, moves):
    rules = dict(GameState.RULES_CHINESE)
    rules["whiteKomi"] = komi
    gs = GameState(bsize, rules)
    for pla_str, mv in moves:
        pla = Board.BLACK if pla_str.upper() == "B" else Board.WHITE
        xy = gtp_to_xy(mv, bsize)
        loc = Board.PASS_LOC if xy is None else gs.board.loc(xy[0], xy[1])
        gs.play(pla, loc)

    features = Features(model.config, model.pos_len)
    bin_in, glob_in = gs.get_input_features(features)
    with torch.no_grad():
        outs = model(
            torch.tensor(bin_in, dtype=torch.float32, device=model.device),
            torch.tensor(glob_in, dtype=torch.float32, device=model.device),
        )
        raw_pol, raw_val, raw_misc, raw_moremisc, raw_own = (x[0] for x in outs[0][:5])

    # Legal-masked policy softmax matching C++ kata-raw-nn
    logits0 = raw_pol[0].cpu().numpy().astype(np.float64)
    board = gs.board
    pol_grid = np.full((bsize, bsize), np.nan, dtype=np.float64)
    legal_vals = []
    legal_coords = []
    for y in range(bsize):
        for x in range(bsize):
            loc = board.loc(x, y)
            if board.would_be_legal(board.pla, loc):
                pos = features.loc_to_tensor_pos(loc, board)
                legal_vals.append(logits0[pos])
                legal_coords.append((y, x))
    pass_logit = logits0[-1]
    all_logits = np.array(legal_vals + [pass_logit], dtype=np.float64)
    all_logits -= all_logits.max()
    probs = np.exp(all_logits)
    probs /= probs.sum()
    for (y, x), p in zip(legal_coords, probs[:-1]):
        pol_grid[y, x] = p
    pass_prob = float(probs[-1])

    val_probs = torch.softmax(raw_val.double(), dim=0).cpu().numpy()
    sign = 1.0 if board.pla == Board.WHITE else -1.0
    white_win = float(val_probs[0] if board.pla == Board.WHITE else val_probs[1])
    white_loss = float(val_probs[1] if board.pla == Board.WHITE else val_probs[0])
    no_res = float(val_probs[2])
    # Exact nneval.cpp postprocessing (v14+): unconditional score/lead & softPlus(0.5*x)
    scoremean_raw = float(raw_misc[0].item()) * model.scoremean_multiplier
    lead_raw = float(raw_misc[2].item()) * model.lead_multiplier
    white_score = float(sign * scoremean_raw * (1.0 - no_res))
    white_lead = float(sign * lead_raw * (1.0 - no_res))
    sp_v = float(np.log1p(np.exp(0.5 * float(raw_moremisc[0].item()))))
    sp_s = float(np.log1p(np.exp(0.5 * float(raw_moremisc[1].item()))))
    estv = float(np.sqrt(sp_v * sp_v * model.shortterm_value_error_multiplier))
    ests = float(np.sqrt(sp_s * sp_s * model.shortterm_score_error_multiplier))

    own_flat = torch.tanh(raw_own).cpu().numpy().reshape(-1).astype(np.float64)
    own_grid = np.zeros((bsize, bsize), dtype=np.float64)
    for y in range(bsize):
        for x in range(bsize):
            loc = board.loc(x, y)
            pos = features.loc_to_tensor_pos(loc, board)
            own_grid[y, x] = sign * own_flat[pos]

    scalars = {
        "whiteWin": white_win,
        "whiteLoss": white_loss,
        "noResult": no_res,
        "whiteLead": white_lead,
        "whiteScoreSelfplay": white_score,
        "shorttermWinlossError": estv,
        "shorttermScoreError": ests,
        "policyPass": pass_prob,
    }
    return scalars, pol_grid, own_grid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--bin", required=True)
    ap.add_argument("--katago", required=True)
    ap.add_argument("--gpu-idx", type=int, default=0)
    ap.add_argument("--use-swa", action="store_true")
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = f"cuda:{args.gpu_idx}" if torch.cuda.is_available() else "cpu"
    model, swa_model, _ = load_model(args.ckpt, args.use_swa, device=device, verbose=False)
    m = swa_model if swa_model is not None else model
    m.eval()

    cases = [
        ("empty_19_B", 19, 7.5, []),
        (
            "opening_19_W",
            19,
            7.5,
            [
                ("B", "Q16"), ("W", "D4"), ("B", "Q4"), ("W", "D16"),
                ("B", "F3"), ("W", "C6"), ("B", "D3"), ("W", "C4"),
                ("B", "O3"),
            ],
        ),
        (
            "fight_19_B",
            19,
            6.5,
            [
                ("B", "Q16"), ("W", "D4"), ("B", "Q4"), ("W", "D16"),
                ("B", "R14"), ("W", "O17"), ("B", "Q14"), ("W", "R17"),
                ("B", "Q17"), ("W", "Q18"), ("B", "P17"), ("W", "P18"),
                ("B", "O18"), ("W", "R16"),
            ],
        ),
        (
            "masked_9_B",
            9,
            7.5,
            [
                ("B", "E5"), ("W", "C3"), ("B", "G7"), ("W", "C7"),
                ("B", "G3"), ("W", "E7"),
            ],
        ),
    ]

    pt_results = [eval_pytorch_case(m, bsize, komi, moves) for _, bsize, komi, moves in cases]

    for use_fp16 in (False, True):
        mode_name = "FP16" if use_fp16 else "FP32"
        tol_scalar = 1e-2 if use_fp16 else 5e-4
        tol_score = 0.15 if use_fp16 else 2e-3
        cpp_results = run_katago_raw_nn(args.katago, args.bin, args.gpu_idx, use_fp16, cases)
        print(f"\n=== PyTorch (FP32) vs C++ CUDA ({mode_name}) ===")
        all_ok = True
        for (cname, _, _, _), (ps, pp, po), (cs, cp, co) in zip(cases, pt_results, cpp_results):
            valid = ~np.isnan(pp)
            assert np.array_equal(valid, ~np.isnan(cp)), f"{cname}: legal policy mask mismatch!"
            max_pol = float(np.max(np.abs(pp[valid] - cp[valid])))
            max_own = float(np.max(np.abs(po - co)))
            d_win = abs(ps["whiteWin"] - cs["whiteWin"])
            d_loss = abs(ps["whiteLoss"] - cs["whiteLoss"])
            d_lead = abs(ps["whiteLead"] - cs["whiteLead"])
            d_score = abs(ps["whiteScoreSelfplay"] - cs["whiteScoreSelfplay"])
            d_stv = abs(ps["shorttermWinlossError"] - cs["shorttermWinlossError"])
            d_sts = abs(ps["shorttermScoreError"] - cs["shorttermScoreError"])
            d_pass = abs(ps["policyPass"] - cs["policyPass"])
            ok = (
                max_pol < tol_scalar
                and max_own < tol_scalar
                and d_win < tol_scalar
                and d_loss < tol_scalar
                and d_pass < tol_scalar
                and d_lead < tol_score
                and d_score < tol_score
                and d_stv < tol_scalar
                and d_sts < tol_score
            )
            all_ok &= ok
            print(
                f"  [{cname:13s}] {'PASS' if ok else 'FAIL'} | "
                f"max|dPol|={max_pol:.2e} max|dOwn|={max_own:.2e} "
                f"dWin={d_win:.2e} dLead={d_lead:.2e} dScore={d_score:.2e} "
                f"dStv={d_stv:.2e} dSts={d_sts:.2e} dPass={d_pass:.2e}"
            )
        if not all_ok:
            raise SystemExit(f"PARITY FAILED in {mode_name} mode!")
    print("\nALL PARITY CHECKS PASSED (FP32 & FP16, 19x19 & 9x9 masked)!")


if __name__ == "__main__":
    main()
