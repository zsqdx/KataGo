"""Exact KataGo V7 antithetic 1-ply afterstate (s'_0 = T(s, a_0)) augmentation.

Uses KataGo's own C++ Board, Rules, BoardHistory (including v1.19+ BoardHistoryModes),
and NNInputs::fillRowV7 via libkatago_afterstate.{so,dylib} to pair eligible training rows
with their exact 1-ply played-move continuation s'_0 (opposite side-to-move, full targets
including p1 as next p0 and exact per-board-area TD1/2/3 algebraic inversion).

Supports all board sizes 2..19 x 2..19 (square and rectangular) directly on official .npz
training shards before unpackbits, apply_history_matrices, and apply_symmetry.
"""
from __future__ import annotations

import ctypes
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

FLAG_LEGAL = 1 << 0
FLAG_CAPTURE = 1 << 1
FLAG_PASS_FOR_KO = 1 << 2
FLAG_MULTI_SUICIDE = 1 << 3
FLAG_ENDED_OR_PHASE = 1 << 4

# Exact KataGo TD decay constants (cpp/dataio/trainingwrite.cpp):
# alpha_k(board_area) = 1.0 / (1.0 + board_area * c_k)
_TD_AREA_COEFFS = (0.176, 0.056, 0.016)
_TD_VTIME_STEP_OFFSET = 0.29

_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.int32)
_LIB_CACHE: dict[Path, ctypes.CDLL] = {}


@dataclass(frozen=True)
class AfterstateS0Config:
    mode: str = "off"                     # "off" | "antithetic" | "root-cooldown"
    prob: float = 1.0                     # probability an eligible row is paired with s'_0
    weight: float = 1.0                   # multiplier on s'_0 global_weight (g[:, 25])
    low_p0_weight: float = 0.85           # weight multiplier when p0[a_0] < 0.50
    cooldown_samples: Optional[int] = None  # for root-cooldown: disable once global_step_samples >= this
    so_path: Optional[str] = None
    num_threads: int = 2

    def is_enabled(self, global_step_samples: int = 0) -> bool:
        if self.mode == "off" or self.prob <= 0.0 or self.weight <= 0.0:
            return False
        if self.mode == "root-cooldown" and self.cooldown_samples is not None:
            return global_step_samples < self.cooldown_samples
        return True


def _default_lib_path() -> Path:
    env_path = os.environ.get("KATAGO_AFTERSTATE_LIB")
    if env_path:
        return Path(env_path)
    repo_root = Path(__file__).resolve().parents[3]
    tools_dir = repo_root / "cpp" / "tools"
    for ext in (".so", ".dylib"):
        p = tools_dir / f"libkatago_afterstate{ext}"
        if p.exists():
            return p
    return tools_dir / "libkatago_afterstate.so"


def load_afterstate_lib(so_path: Optional[str | Path] = None) -> ctypes.CDLL:
    path = Path(so_path).resolve() if so_path is not None else _default_lib_path().resolve()
    cached = _LIB_CACHE.get(path)
    if cached is not None:
        return cached
    if not path.exists():
        raise FileNotFoundError(
            f"Afterstate shared library not found: {path}. "
            "Build it with: bash scripts/build_afterstate_lib.sh"
        )
    lib = ctypes.CDLL(str(path))
    u8p = ctypes.POINTER(ctypes.c_uint8)
    f32p = ctypes.POINTER(ctypes.c_float)
    i16p = ctypes.POINTER(ctypes.c_int16)
    i64p = ctypes.POINTER(ctypes.c_int64)
    f64p = ctypes.POINTER(ctypes.c_double)

    lib.katago_afterstate_init.argtypes = []
    lib.katago_afterstate_init.restype = None

    lib.katago_afterstate_step_batch.argtypes = [
        ctypes.c_int, u8p, f32p, u8p, i16p, u8p, f32p, u8p, ctypes.c_int,
    ]
    lib.katago_afterstate_step_batch.restype = None

    lib.katago_afterstate_selftest_rect.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint8, i64p, f64p,
    ]
    lib.katago_afterstate_selftest_rect.restype = None

    lib.katago_afterstate_init()
    _LIB_CACHE[path] = lib
    return lib


def step_batch(
    in_bin_packed: np.ndarray,
    in_glob: np.ndarray,
    in_modes: np.ndarray,
    moves: np.ndarray,
    num_threads: int = 2,
    so_path: Optional[str | Path] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lib = load_afterstate_lib(so_path)
    bin_c = np.ascontiguousarray(in_bin_packed, dtype=np.uint8)
    glob_c = np.ascontiguousarray(in_glob, dtype=np.float32)
    modes_c = np.ascontiguousarray(in_modes, dtype=np.uint8)
    mov_c = np.ascontiguousarray(moves, dtype=np.int16)

    n = int(bin_c.shape[0])
    assert bin_c.shape == (n, 22, 46), f"Expected (N, 22, 46), got {bin_c.shape}"
    assert glob_c.shape == (n, 19), f"Expected (N, 19), got {glob_c.shape}"
    assert modes_c.shape == (n,), f"Expected ({n},), got {modes_c.shape}"
    assert mov_c.shape == (n,), f"Expected ({n},), got {mov_c.shape}"

    out_bin = np.empty_like(bin_c)
    out_glob = np.empty_like(glob_c)
    out_flags = np.empty((n,), dtype=np.uint8)

    u8p = ctypes.POINTER(ctypes.c_uint8)
    f32p = ctypes.POINTER(ctypes.c_float)
    i16p = ctypes.POINTER(ctypes.c_int16)
    lib.katago_afterstate_step_batch(
        n,
        bin_c.ctypes.data_as(u8p),
        glob_c.ctypes.data_as(f32p),
        modes_c.ctypes.data_as(u8p),
        mov_c.ctypes.data_as(i16p),
        out_bin.ctypes.data_as(u8p),
        out_glob.ctypes.data_as(f32p),
        out_flags.ctypes.data_as(u8p),
        int(num_threads),
    )
    return out_bin, out_glob, out_flags


def _select_top_move(q_targets_raw: np.ndarray, policy_targets: np.ndarray) -> np.ndarray:
    """Select rank-0 move a_0 by descending (q_vis, p0, -move_idx)."""
    # q_targets_raw: (N, 3, 362) int16/float; channel 2 = child visits.
    # policy_targets: (N, 2, 362) float32; channel 0 = p0 counts.
    n, _, num_moves = q_targets_raw.shape
    q_vis = q_targets_raw[:, 2, :].astype(np.int64)
    p0 = policy_targets[:, 0, :].astype(np.int64)
    move_tie = (num_moves - 1) - np.arange(num_moves, dtype=np.int64)[None, :]
    # Pack lex key into int64: q_vis (up to ~1e6) << 36 | p0 (clipped to 2^25) << 10 | move_tie
    key = (np.maximum(q_vis, 0) << 36) | (np.clip(p0, 0, (1 << 25) - 1) << 10) | move_tie
    return np.argmax(key, axis=1).astype(np.int16)


def _packed_bit_at(plane_packed: np.ndarray, pos: np.ndarray) -> np.ndarray:
    """Vectorized lookup of bit `pos[i]` in big-endian packed `plane_packed[i]` of shape (N, 46)."""
    idx = np.arange(plane_packed.shape[0])
    byte_val = plane_packed[idx, pos >> 3]
    shift = (7 - (pos & 7)).astype(np.uint8)
    return ((byte_val >> shift) & 1) != 0


def _board_area_from_plane0(plane0_packed: np.ndarray) -> np.ndarray:
    """Exact on-board area for each row from packed plane 0 (N, 46)."""
    area = _POPCOUNT_LUT[plane0_packed[:, :45]].sum(axis=1)
    area += ((plane0_packed[:, 45] & 0x80) != 0).astype(np.int32)
    return area


def augment_shard_with_s0(
    binary_packed: np.ndarray,
    global_input: np.ndarray,
    policy_targets: np.ndarray,
    global_targets: np.ndarray,
    score_distr: np.ndarray,
    value_targets: np.ndarray,
    q_targets_raw: np.ndarray,
    include_qvalues: bool,
    config: AfterstateS0Config,
    rand: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Pair every row in a shard with its exact 1-ply played-move afterstate s'_0 at (2i, 2i+1).

    Emits exact 2*N interleaved rows (so every even batch_size holds exact B/2 antithetic pairs
    with shared symmetry and zero DDP rank-count drift across shards). Ineligible rows (~16.6%)
    duplicate the on-policy parent board with global_weight g[:, 25] = 0.0 and safe dummy targets.
    """
    n = binary_packed.shape[0]
    if n == 0:
        return (
            binary_packed, global_input, policy_targets, global_targets,
            score_distr, value_targets,
            q_targets_raw.astype(np.float32) if include_qvalues else None,
        )

    assert binary_packed.shape[1:] == (22, 46), f"afterstate_s0 requires pos_len=19 packed (22,46), got {binary_packed.shape}"
    assert policy_targets.shape[2] == 362

    m0 = _select_top_move(q_targets_raw, policy_targets)
    row_idx = np.arange(n)
    q_vis_m0 = q_targets_raw[row_idx, 2, m0]

    p0 = policy_targets[:, 0, :]
    p1 = policy_targets[:, 1, :]
    p1_sum = p1.sum(axis=1)
    p0_sum = p0.sum(axis=1)
    p1_at_m0 = p1[row_idx, m0]

    # futurepos +8 stone check at m0 (value_targets[:, 2, y, x] > 0)
    m0_clip = np.minimum(m0, 360)
    m0_y = m0_clip // 19
    m0_x = m0_clip % 19
    fp8_hit = value_targets[row_idx, 2, m0_y, m0_x] > 0.0

    # Pre-filter candidates before calling C++ transition library.
    cand_mask = (
        (q_vis_m0 > 0)
        & (m0 < 361)
        & (global_targets[:, 25] > 0.0)
        & (global_targets[:, 28] > 0.0)
        & (global_targets[:, 33] > 0.0)
        & (global_targets[:, 64] == 0.0)   # exclude reanalyzed rows for 100% trajectory purity
        & (p1_sum > 0.0)
        & (p1_at_m0 == 0.0)
        & fp8_hit
    )
    if config.prob < 1.0:
        cand_mask &= rand.random(n) < config.prob

    # Initialize slot-1 (s'_0) buffers as zero-weighted safe parent copies for ineligible rows.
    s0_bin_all = binary_packed.copy()
    s0_glob_all = global_input.copy()
    pol_next_all = np.ones((n, 2, 362), dtype=policy_targets.dtype)
    g_next_all = global_targets.copy()
    g_next_all[:, 24] = 1.0
    g_next_all[:, 25] = 0.0
    g_next_all[:, 26] = 0.0
    g_next_all[:, 27] = 0.0
    g_next_all[:, 28] = 0.0
    g_next_all[:, 29] = 0.0
    g_next_all[:, 33] = 0.0
    g_next_all[:, 34] = 0.0
    g_next_all[:, 35] = 1.0
    sd_next_all = score_distr[:, ::-1].copy()
    val_next_all = np.zeros_like(value_targets)

    cand_idx = np.flatnonzero(cand_mask)
    if cand_idx.size > 0:
        modes = (
            (global_targets[cand_idx, 68] > 0.5).astype(np.uint8)
            | ((global_targets[cand_idx, 69] > 0.5).astype(np.uint8) << 1)
        )
        s0_bin, s0_glob, s0_flags = step_batch(
            binary_packed[cand_idx],
            global_input[cand_idx],
            modes,
            m0[cand_idx],
            num_threads=config.num_threads,
            so_path=config.so_path,
        )

        # Verify legal, non-ended/non-phase-change, and zero collision between p1 support and s'_0 stones.
        ok = ((s0_flags & FLAG_LEGAL) != 0) & ((s0_flags & FLAG_ENDED_OR_PHASE) == 0)
        if np.any(ok):
            occ_packed = s0_bin[:, 1, :] | s0_bin[:, 2, :]
            occ_bits = np.unpackbits(occ_packed, axis=1)[:, :361].astype(bool)
            p1_cand = p1[cand_idx, :361] > 0.0
            ok &= ~np.any(p1_cand & occ_bits, axis=1)

        keep_local = np.flatnonzero(ok)
        if keep_local.size > 0:
            src = cand_idx[keep_local]
            s0_bin = s0_bin[keep_local]
            s0_glob = s0_glob[keep_local]

            s0_bin_all[src] = s0_bin
            s0_glob_all[src] = s0_glob

            g_src = global_targets[src]
            g_next = g_src.copy()

            # Final win/loss/no-result swap & score negation (no Territory +1 shift)
            g_next[:, 0] = g_src[:, 1]
            g_next[:, 1] = g_src[:, 0]
            g_next[:, 2] = g_src[:, 2]
            g_next[:, 3] = -g_src[:, 3]
            g_next[:, 20] = -g_src[:, 20]

            # Exact per-row board-area TD1/2/3 inversion:
            # KataGo globalTargetsNC layout (cpp/dataio/trainingwrite.cpp):
            #   TD1: [4,5,6]=w,l,nr, [7]=score
            #   TD2: [8,9,10]=w,l,nr, [11]=score
            #   TD3: [12,13,14]=w,l,nr, [15]=score
            # td(t) = alpha * r(t) + (1 - alpha) * td_opp(t+1)
            areas = _board_area_from_plane0(s0_bin[:, 0, :]).astype(np.float32)
            r_w = g_src[:, 16]
            r_l = g_src[:, 17]
            r_nr = g_src[:, 18]
            r_sc = g_src[:, 19]
            for td_i, c_td in enumerate(_TD_AREA_COEFFS):
                alpha = 1.0 / (1.0 + areas * np.float32(c_td))
                inv_one_minus = 1.0 / (1.0 - alpha)
                v_off = 4 + 4 * td_i
                s_off = v_off + 3
                nw = np.clip((g_src[:, v_off + 1] - alpha * r_l) * inv_one_minus, 0.0, 1.0)
                nl = np.clip((g_src[:, v_off + 0] - alpha * r_w) * inv_one_minus, 0.0, 1.0)
                nnr = np.clip((g_src[:, v_off + 2] - alpha * r_nr) * inv_one_minus, 0.0, 1.0)
                denom = np.maximum(nw + nl + nnr, 1e-6)
                g_next[:, v_off + 0] = nw / denom
                g_next[:, v_off + 1] = nl / denom
                g_next[:, v_off + 2] = nnr / denom
                g_next[:, s_off] = -((g_src[:, s_off] - alpha * r_sc) * inv_one_minus)

            # Short-term root value placeholders (not used in loss, kept consistent)
            q_wl = q_targets_raw[src, 0, m0[src]].astype(np.float32) / 32000.0
            q_sc = q_targets_raw[src, 1, m0[src]].astype(np.float32) / 60.0
            g_next[:, 16] = np.clip(0.5 * (1.0 - q_wl), 0.0, 1.0)
            g_next[:, 17] = np.clip(0.5 * (1.0 + q_wl), 0.0, 1.0)
            g_next[:, 18] = 0.0
            g_next[:, 19] = -q_sc

            # Variance time offset, mask out invalid 1-ply targets (p1, lead, futurepos)
            g_next[:, 22] = np.maximum(g_src[:, 22] - np.float32(_TD_VTIME_STEP_OFFSET), 0.0)
            g_next[:, 26] = 1.0
            g_next[:, 28] = 0.0
            g_next[:, 29] = 0.0
            g_next[:, 33] = 0.0

            p0_frac = p0[src, m0[src]].astype(np.float32) / np.maximum(p0_sum[src].astype(np.float32), np.float32(1e-6))
            s0_w = np.where(p0_frac >= 0.50, np.float32(1.0), np.float32(config.low_p0_weight))
            g_next[:, 25] = g_src[:, 25] * g_src[:, 28] * s0_w * np.float32(config.weight)

            g_next_all[src] = g_next
            pol_next_all[src, 0, :] = p1[src]
            val_next_all[src, 0] = -value_targets[src, 0]
            val_next_all[src, 1] = -value_targets[src, 1]
            val_next_all[src, 4] = -value_targets[src, 4]

    def _interleave(root_arr: np.ndarray, s0_arr: np.ndarray) -> np.ndarray:
        out = np.empty((2 * n, *root_arr.shape[1:]), dtype=root_arr.dtype)
        out[0::2] = root_arr
        out[1::2] = s0_arr
        return out

    out_bin = _interleave(binary_packed, s0_bin_all)
    out_glob = _interleave(global_input, s0_glob_all)
    out_pol = _interleave(policy_targets, pol_next_all)
    out_gtgt = _interleave(global_targets, g_next_all)
    out_sd = _interleave(score_distr, sd_next_all)
    out_val = _interleave(value_targets, val_next_all)

    if include_qvalues:
        q_root = q_targets_raw.astype(np.float32)
        q_next = np.zeros_like(q_root)
        out_q = _interleave(q_root, q_next)
    else:
        out_q = None

    return out_bin, out_glob, out_pol, out_gtgt, out_sd, out_val, out_q


def run_selftest(so_path: Optional[str | Path] = None) -> None:
    """Verify exact C++ transitions across square, rectangular, and v1.19+ BoardHistoryModes."""
    lib = load_afterstate_lib(so_path)
    cases = [
        (19, 19, 0, 12),
        (19, 19, 3, 12),
        (13, 13, 0, 12),
        (13, 13, 3, 12),
        (9, 9, 3, 16),
        (18, 19, 3, 12),
        (15, 17, 2, 12),
    ]
    for xs, ys, mode_bits, num_games in cases:
        stats = np.zeros(4, dtype=np.int64)
        max_g = ctypes.c_double(0.0)
        lib.katago_afterstate_selftest_rect(
            num_games, xs, ys, mode_bits,
            stats.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            ctypes.byref(max_g),
        )
        total, illegal, bin_diffs, glob_diffs = [int(x) for x in stats]
        print(
            f"afterstate selftest {xs}x{ys} modes={mode_bits}: "
            f"steps={total} illegal={illegal} bin_diffs={bin_diffs} glob_diffs={glob_diffs} max_g={max_g.value:.2e}"
        )
        assert total > 0 and illegal == 0 and bin_diffs == 0 and glob_diffs == 0, (
            f"Self-test failed for {xs}x{ys} modes={mode_bits}: {stats}, max_g={max_g.value}"
        )
    print("ALL AFTERSTATE SELF-TESTS PASSED")


if __name__ == "__main__":
    run_selftest()
