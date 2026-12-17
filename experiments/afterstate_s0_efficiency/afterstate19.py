"""Python ctypes wrapper for exact KataGo C++ V7 afterstate transitions (libafterstate19.so)."""
from __future__ import annotations

import ctypes
import time
from pathlib import Path
import numpy as np

FLAG_LEGAL = 1 << 0
FLAG_CAPTURE = 1 << 1
FLAG_PASS_FOR_KO = 1 << 2
FLAG_MULTI_SUICIDE = 1 << 3
FLAG_ENDED_OR_PHASE = 1 << 4

_LIB_CACHE: dict[Path, ctypes.CDLL] = {}


def load_lib(so_path: str | Path | None = None) -> ctypes.CDLL:
    if so_path is None:
        so_path = Path(__file__).resolve().parent / "libafterstate19.so"
    else:
        so_path = Path(so_path).resolve()

    if so_path in _LIB_CACHE:
        return _LIB_CACHE[so_path]

    if not so_path.exists():
        raise FileNotFoundError(f"Shared library not found: {so_path}")

    lib = ctypes.CDLL(str(so_path))

    u8p = ctypes.POINTER(ctypes.c_uint8)
    f32p = ctypes.POINTER(ctypes.c_float)
    i16p = ctypes.POINTER(ctypes.c_int16)
    i64p = ctypes.POINTER(ctypes.c_int64)
    f64p = ctypes.POINTER(ctypes.c_double)

    lib.afterstate_init.argtypes = []
    lib.afterstate_init.restype = None

    lib.afterstate_step_batch.argtypes = [
        ctypes.c_int, u8p, f32p, i16p, u8p, f32p, u8p, ctypes.c_int,
    ]
    lib.afterstate_step_batch.restype = None

    lib.afterstate_reconstruct_check_batch.argtypes = [
        ctypes.c_int, u8p, f32p, i64p, f64p, ctypes.c_int,
    ]
    lib.afterstate_reconstruct_check_batch.restype = None

    lib.afterstate_selftest_trajectories.argtypes = [
        ctypes.c_int, ctypes.c_int, i64p, f64p, ctypes.c_int,
    ]
    lib.afterstate_selftest_trajectories.restype = None

    lib.afterstate_init()
    _LIB_CACHE[so_path] = lib
    return lib


def step_batch(
    in_bin_packed: np.ndarray,
    in_glob: np.ndarray,
    moves: np.ndarray,
    num_threads: int = 0,
    so_path: str | Path | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact KataGo V7 afterstates (s, a) -> s' in parallel via OpenMP.

    Args:
        in_bin_packed: [N, 22, 46] uint8 (KataGo big-endian packed V7 spatial planes)
        in_glob:       [N, 19] float32 (KataGo V7 global inputs)
        moves:         [N] int16 (0..360 for y*19+x, 361 for pass)
        num_threads:   OpenMP thread count (0 = all available cores)

    Returns:
        (out_bin_packed [N, 22, 46] uint8,
         out_glob       [N, 19] float32,
         out_flags      [N] uint8)
    """
    lib = load_lib(so_path)
    bin_c = np.ascontiguousarray(in_bin_packed, dtype=np.uint8)
    glob_c = np.ascontiguousarray(in_glob, dtype=np.float32)
    mov_c = np.ascontiguousarray(moves, dtype=np.int16)

    if bin_c.ndim != 3 or bin_c.shape[1:] != (22, 46):
        raise ValueError(f"Expected in_bin_packed shape (N, 22, 46), got {bin_c.shape}")
    n = int(bin_c.shape[0])
    if glob_c.shape != (n, 19):
        raise ValueError(f"Expected in_glob shape ({n}, 19), got {glob_c.shape}")
    if mov_c.shape != (n,):
        raise ValueError(f"Expected moves shape ({n},), got {mov_c.shape}")

    out_bin = np.empty((n, 22, 46), dtype=np.uint8)
    out_glob = np.empty((n, 19), dtype=np.float32)
    out_flags = np.empty((n,), dtype=np.uint8)

    lib.afterstate_step_batch(
        n,
        bin_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        glob_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        mov_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        out_bin.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        out_glob.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out_flags.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        int(num_threads),
    )
    return out_bin, out_glob, out_flags


def reconstruct_check_batch(
    in_bin_packed: np.ndarray,
    in_glob: np.ndarray,
    num_threads: int = 0,
    so_path: str | Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct state s without playing a move and compare fillRowV7(s) against input."""
    lib = load_lib(so_path)
    bin_c = np.ascontiguousarray(in_bin_packed, dtype=np.uint8)
    glob_c = np.ascontiguousarray(in_glob, dtype=np.float32)
    n = int(bin_c.shape[0])
    plane_diffs = np.zeros((22,), dtype=np.int64)
    glob_max = np.zeros((19,), dtype=np.float64)
    lib.afterstate_reconstruct_check_batch(
        n,
        bin_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        glob_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        plane_diffs.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        glob_max.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        int(num_threads),
    )
    return plane_diffs, glob_max


def selftest_trajectories(
    num_games: int = 600,
    seed: int = 20260922,
    num_threads: int = 16,
    so_path: str | Path | None = None,
) -> dict:
    """Run KataGo C++ gold-standard multi-move trajectory parity self-test."""
    lib = load_lib(so_path)
    stats = np.zeros((64,), dtype=np.int64)
    glob_max = np.zeros((19,), dtype=np.float64)
    t0 = time.perf_counter()
    lib.afterstate_selftest_trajectories(
        int(num_games),
        int(seed),
        stats.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        glob_max.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        int(num_threads),
    )
    dt = time.perf_counter() - t0
    return {
        "num_games": int(num_games),
        "seed": int(seed),
        "elapsed_s": dt,
        "total_transitions": int(stats[0]),
        "illegal_pred_count": int(stats[1]),
        "plane_bit_mismatches": [int(stats[2 + c]) for c in range(22)],
        "plane6_unobservable_superko_or_encore_diffs": int(stats[24]),
        "plane6_unexpected_diffs": int(stats[25]),
        "g14_unobservable_spightlike_diffs": int(stats[26]),
        "g14_unexpected_diffs": int(stats[27]),
        "glob_gt_1e5_diffs": int(stats[28]),
        "glob_max_abs_diff": [float(glob_max[j]) for j in range(19)],
        "max_glob_abs_diff_overall": float(glob_max.max()),
        "coverage": {
            "captures": int(stats[29]),
            "simple_ko_created": int(stats[30]),
            "multi_suicide": int(stats[31]),
            "button_pass": int(stats[32]),
            "territory_chill": int(stats[33]),
            "encore1_moves": int(stats[34]),
            "encore2_moves": int(stats[35]),
            "pass_for_ko": int(stats[36]),
            "phase_transitions": int(stats[37]),
            "game_end_passes": int(stats[38]),
            "pda_transitions": int(stats[39]),
            "area_rules": int(stats[40]),
            "territory_rules": int(stats[41]),
            "tax_seki": int(stats[42]),
            "tax_all": int(stats[43]),
            "ladders_active_out": int(stats[44]),
            "area_active_out": int(stats[45]),
            "early_history_lt5": int(stats[46]),
            "noresult_cycles": int(stats[47]),
        },
    }


def build_precomputed_afterstates(
    npz_path: str | Path,
    out_path: str | Path,
    row_slice: slice | None = None,
    include_policy_gt0: bool = True,
    num_threads: int = 0,
    so_path: str | Path | None = None,
) -> dict:
    """Precompute exact packed V7 afterstates for all visited moves in a KataGo npz.

    Stores:
      parent_row:       [M] int32 (index into selected rows)
      move_pos:         [M] int16 (0..361)
      row_offsets:      [R+1] int32 (CSR offsets per parent row)
      after_bin_packed: [M, 22, 46] uint8
      after_glob:       [M, 19] float32
      after_flags:      [M] uint8
    """
    with np.load(npz_path) as d:
        bin_p = d["binaryInputNCHWPacked"]
        glob = d["globalInputNC"]
        q = d["qValueTargetsNCMove"]
        pol = d["policyTargetsNCMove"]
        if row_slice is not None:
            bin_p = bin_p[row_slice]
            glob = glob[row_slice]
            q = q[row_slice]
            pol = pol[row_slice]
        mask = q[:, 2, :] > 0
        if include_policy_gt0:
            mask = mask | (pol[:, 0, :] > 0)

    parent_row, move_pos = np.nonzero(mask)
    parent_row = parent_row.astype(np.int32)
    move_pos = move_pos.astype(np.int16)
    counts = mask.sum(axis=1, dtype=np.int32)
    row_offsets = np.zeros((len(bin_p) + 1,), dtype=np.int32)
    np.cumsum(counts, out=row_offsets[1:])

    in_bin = np.ascontiguousarray(bin_p[parent_row])
    in_g = np.ascontiguousarray(glob[parent_row])

    t0 = time.perf_counter()
    out_bin, out_g, out_flags = step_batch(in_bin, in_g, move_pos, num_threads=num_threads, so_path=so_path)
    dt = time.perf_counter() - t0

    illegal = int(((out_flags & FLAG_LEGAL) == 0).sum())
    if illegal != 0:
        raise RuntimeError(f"Encountered {illegal} illegal transitions while precomputing {npz_path}")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        parent_row=parent_row,
        move_pos=move_pos,
        row_offsets=row_offsets,
        after_bin_packed=out_bin,
        after_glob=out_g,
        after_flags=out_flags,
    )
    return {
        "rows": int(len(bin_p)),
        "transitions": int(len(move_pos)),
        "elapsed_s": dt,
        "transitions_per_s": float(len(move_pos) / max(dt, 1e-9)),
        "out_bytes": int(out_path.stat().st_size),
    }
