"""Round 3 Locked-Spec Zero-Leakage Chronological Splitter & 64-Shard Global-Shuffle Packer (Opt A).

Implements the exact data-analyst locked specification for Dec-2026 KataGo training data:
  Stage A (Chronological Zero-Leakage Eval Split from 2026-12-11npzs.tgz ONLY):
    - Sorts all 2026-12-11 19x19 games chronologically by (tar mtime, filename).
    - Holds out the newest 2,500 games:
        * Dec-Holdout (16,384 rows): balanced uniform sample (~11 rows/game, seeded) from newest 1,500 games
          -> <out-dir>/eval/dec2026_holdout_16384.npz (standard 7-key dense KataGo .npz)
        * Dec-Dev (8,192 rows): balanced uniform sample (~8 rows/game, seeded) from preceding 1,000 games
          -> <out-dir>/eval/dec2026_dev_8192.npz (standard 7-key dense KataGo .npz)
    - Writes <out-dir>/split_manifest.json with all held-out filenames, mtimes, 24-byte game hashes, and uint64 game_ids.

  Stage B (Globally-Shuffled 64-Shard Train Packer — Opt A, ~3,572 B/row, 100% lossless, zero-copy mmap):
    - Streams all 6 daily `*npzs.tgz` archives in parallel (excluding all 2,500 held-out games, all holdout19.npz games,
      AND any row whose (binaryInputNCHWPacked, globalInputNC) board hash collides with any eval row!).
    - Deterministically scatters every training row across 64 global buckets, then permutes every bucket i.i.d.
      across all 6 days and all ~225k games so every shard is a uniform global mixture (trivial DDP sharding!).
    - Exact locked `.npy` files per shard `<out-dir>/train/shard_000/` .. `shard_063/`:
        * binaryInputNCHWPacked.npy : (N, 22, 46) uint8
        * globalInputNC.npy         : (N, 19)     float32
        * globalTargetsNC.npy       : (N, 80)     float32
        * valueTargetsNCHW.npy      : (N, 5, 19, 19) int8
        * scoreDistrLowerIdx.npy    : (N,)        uint16   (asserts 0 residual vs scoreDistrN on EVERY row!)
        * scoreDistrUpperProp.npy   : (N,)        uint8
        * p0_indptr.npy (N+1,) int64, p0_move.npy (M0,) uint16, p0_cnt.npy (M0,) int16
        * p1_indptr.npy (N+1,) int64, p1_move.npy (M1,) uint16, p1_cnt.npy (M1,) int16
        * q_indptr.npy  (N+1,) int64, q_move.npy  (Mq,) uint16, q_wl.npy (Mq,) int16, q_sc.npy (Mq,) int16, q_vis.npy (Mq,) int16
        * game_id.npy               : (N,)        uint64
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import io
import json
import shutil
import tarfile
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np

STANDARD_7_KEYS = (
    "binaryInputNCHWPacked",
    "globalInputNC",
    "policyTargetsNCMove",
    "globalTargetsNC",
    "scoreDistrN",
    "valueTargetsNCHW",
    "qValueTargetsNCMove",
)


def parse_npy_header(buf: bytes) -> tuple[tuple[int, ...], np.dtype, int]:
    assert buf[:6] == b"\x93NUMPY"
    ver = buf[6]
    if ver == 1:
        hlen = int.from_bytes(buf[8:10], "little")
        hdr = buf[10 : 10 + hlen].decode("latin1")
        off = 10 + hlen
    else:
        hlen = int.from_bytes(buf[8:12], "little")
        hdr = buf[12 : 12 + hlen].decode("latin1")
        off = 12 + hlen
    meta = eval(hdr)
    return tuple(meta["shape"]), np.dtype(meta["descr"]), off


def read_inner_npz(raw_bytes: bytes) -> dict[str, np.ndarray]:
    with zipfile.ZipFile(io.BytesIO(raw_bytes)) as z:
        out = {}
        for k in z.namelist():
            buf = z.read(k)
            shape, dt, off = parse_npy_header(buf[:256])
            out[k.removesuffix(".npy")] = np.frombuffer(buf, dt, offset=off).reshape(shape)
    return out


def hash_game_u64(gh_24bytes: bytes) -> int:
    return int.from_bytes(hashlib.blake2b(gh_24bytes, digest_size=8).digest(), "little")


def hash_board_16b(bin_row: np.ndarray, glob_row: np.ndarray) -> bytes:
    h = hashlib.blake2b(digest_size=16)
    h.update(bin_row.tobytes())
    h.update(glob_row.tobytes())
    return h.digest()


def encode_score_distr(sd: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Lossless 3-byte encoding of scoreDistrN (N, 842) int8 with strict 0-residual assertion on EVERY row."""
    n = sd.shape[0]
    lower_idx = np.full(n, 65535, dtype=np.uint16)
    upper_prop = np.zeros(n, dtype=np.uint8)
    nz = sd != 0
    has_nz = nz.any(axis=1)
    if has_nz.any():
        rows_nz = np.nonzero(has_nz)[0]
        first_idx = np.argmax(nz[rows_nz], axis=1).astype(np.uint16)
        lower_idx[rows_nz] = first_idx
        in_bounds = first_idx < 841
        r_ib = rows_nz[in_bounds]
        i_ib = first_idx[in_bounds].astype(np.int64) + 1
        upper_prop[r_ib] = sd[r_ib, i_ib].astype(np.uint8)
    recon = decode_score_distr(lower_idx, upper_prop)
    if not np.array_equal(recon, sd):
        bad = int(np.nonzero(np.any(recon != sd, axis=1))[0][0])
        nz_idx = np.nonzero(sd[bad] != 0)[0]
        raise AssertionError(
            f"scoreDistrN non-zero residual at row {bad}: nz_idx={nz_idx.tolist()}, vals={sd[bad, nz_idx].tolist()}"
        )
    return lower_idx, upper_prop


def decode_score_distr(lower_idx: np.ndarray, upper_prop: np.ndarray) -> np.ndarray:
    """Exact dense reconstruction of scoreDistrN (N, 842) int8."""
    n = len(lower_idx)
    out = np.zeros((n, 842), dtype=np.int8)
    valid = lower_idx < 842
    if valid.any():
        rv = np.nonzero(valid)[0]
        li = lower_idx[rv].astype(np.int64)
        up = upper_prop[rv].astype(np.int16)
        out[rv, li] = (100 - up).astype(np.int8)
        has_up = (up > 0) & (li < 841)
        if has_up.any():
            out[rv[has_up], li[has_up] + 1] = up[has_up].astype(np.int8)
    return out


def pack_csr_2d(arr: np.ndarray, val_dtype: np.dtype) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = arr.shape[0]
    mask = arr != 0
    rows, cols = np.nonzero(mask)
    counts = mask.sum(axis=1, dtype=np.int64)
    indptr = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(counts, out=indptr[1:])
    return indptr, np.ascontiguousarray(cols, dtype=np.uint16), np.ascontiguousarray(arr[rows, cols], dtype=val_dtype)


def pack_csr_q(q: np.ndarray, p0: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pack qValueTargetsNCMove [N,3,362] int16 into bit-exact CSR sorted desc by (q_vis, p0_cnt, -move)."""
    n = q.shape[0]
    vis = q[:, 2, :]
    mask = vis >= 1
    rows, moves = np.nonzero(mask)
    rows = rows.astype(np.int32, copy=False)
    moves_i32 = moves.astype(np.int32, copy=False)
    order = np.lexsort((moves_i32, -p0[rows, moves_i32].astype(np.int32), -vis[rows, moves_i32].astype(np.int32), rows))
    r_s = rows[order]
    m_s = moves_i32[order]
    counts = mask.sum(axis=1, dtype=np.int64)
    indptr = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(counts, out=indptr[1:])
    return (
        indptr,
        m_s.astype(np.uint16),
        np.ascontiguousarray(q[r_s, 0, m_s], dtype=np.int16),
        np.ascontiguousarray(q[r_s, 1, m_s], dtype=np.int16),
        np.ascontiguousarray(q[r_s, 2, m_s], dtype=np.int16),
    )


def sample_balanced_rows(
    games_arrays: list[dict[str, np.ndarray]], target_rows: int, seed: int
) -> dict[str, np.ndarray]:
    """Sample exact target_rows uniformly across games (~target_rows/len(games) per game, without replacement)."""
    rng = np.random.default_rng(seed)
    n_games = len(games_arrays)
    lens = [int(g["binaryInputNCHWPacked"].shape[0]) for g in games_arrays]
    total_avail = sum(lens)
    assert total_avail >= target_rows, f"Not enough rows: avail={total_avail} < target={target_rows}"

    # Balanced water-filling quota per game so every game contributes uniformly
    quotas = np.zeros(n_games, dtype=np.int64)
    rem = target_rows
    order = rng.permutation(n_games)
    # Round-robin increment up to game length
    while rem > 0:
        progressed = False
        for gi in order:
            if quotas[gi] < lens[gi]:
                quotas[gi] += 1
                rem -= 1
                progressed = True
                if rem == 0:
                    break
        assert progressed

    chunks: dict[str, list[np.ndarray]] = {k: [] for k in STANDARD_7_KEYS}
    for gi, g in enumerate(games_arrays):
        k_take = int(quotas[gi])
        if k_take == 0:
            continue
        chosen = np.sort(rng.choice(lens[gi], size=k_take, replace=False))
        for k in STANDARD_7_KEYS:
            chunks[k].append(np.ascontiguousarray(g[k][chosen]))

    out = {k: np.concatenate(chunks[k], axis=0) for k in STANDARD_7_KEYS}
    # Shuffle eval rows deterministically
    perm = rng.permutation(target_rows)
    out = {k: np.ascontiguousarray(v[perm]) for k, v in out.items()}
    assert int(out["binaryInputNCHWPacked"].shape[0]) == target_rows
    return out


def build_chronological_eval_splits(
    newest_tgz: Path,
    eval_dir: Path,
    n_holdout_games: int = 1500,
    n_dev_games: int = 1000,
    n_holdout_rows: int = 16384,
    n_dev_rows: int = 8192,
    seed: int = 20261214,
    max_members: int | None = None,
) -> dict:
    """Stage A: Hold out newest (n_holdout_games + n_dev_games) 19x19 games chronologically from newest_tgz."""
    t0 = time.perf_counter()
    # Pass 1: fast metadata scan (only keep raw bytes of top (n_holdout_games + n_dev_games) newest 19x19 games using a min-heap!)
    import heapq
    k_keep = n_holdout_games + n_dev_games
    heap: list[tuple[int, str, bytes, bytes]] = []  # (mtime, name, gh_24bytes, raw_npz_bytes)
    n_scanned = 0
    n_19_games = 0
    min_mtime = 1 << 62
    max_mtime = 0

    with gzip.open(newest_tgz, "rb") as gz, tarfile.open(fileobj=gz, mode="r|", bufsize=4 * 1024 * 1024) as tar:
        for m in tar:
            if not m.isfile() or not m.name.endswith(".npz"):
                continue
            n_scanned += 1
            raw = tar.extractfile(m).read()
            arrs = read_inner_npz(raw)
            b = arrs["binaryInputNCHWPacked"]
            is19 = np.unpackbits(b[:, 0], axis=1)[:, :361].sum(axis=1) == 361
            if not is19.any():
                if max_members is not None and n_scanned >= max_members:
                    break
                continue
            n_19_games += 1
            mt = int(m.mtime)
            if mt < min_mtime:
                min_mtime = mt
            if mt > max_mtime:
                max_mtime = mt
            gt19 = arrs["globalTargetsNC"][is19]
            gh24 = np.ascontiguousarray(gt19[0, 41:47]).view(np.uint8).tobytes()
            key = (mt, m.name)
            if len(heap) < k_keep:
                heapq.heappush(heap, (mt, m.name, gh24, raw))
            elif key > (heap[0][0], heap[0][1]):
                heapq.heapreplace(heap, (mt, m.name, gh24, raw))
            if max_members is not None and n_scanned >= max_members:
                break

    assert len(heap) == k_keep, f"Only found {len(heap)} 19x19 games, need {k_keep}"
    held = sorted(heap, key=lambda x: (x[0], x[1]))  # oldest -> newest among the top k_keep
    dev_items = held[:n_dev_games]
    hold_items = held[n_dev_games:]

    def extract_19(items):
        gs = []
        for _, _, _, raw in items:
            arrs = read_inner_npz(raw)
            is19 = np.unpackbits(arrs["binaryInputNCHWPacked"][:, 0], axis=1)[:, :361].sum(axis=1) == 361
            gs.append({k: np.ascontiguousarray(arrs[k][is19]) for k in STANDARD_7_KEYS})
        return gs

    dev_games_arrs = extract_19(dev_items)
    hold_games_arrs = extract_19(hold_items)

    dev_ds = sample_balanced_rows(dev_games_arrs, n_dev_rows, seed=seed + 1)
    hold_ds = sample_balanced_rows(hold_games_arrs, n_holdout_rows, seed=seed + 2)

    # Verify zero game overlap between dev and holdout
    dev_ghs = {x[2] for x in dev_items}
    hold_ghs = {x[2] for x in hold_items}
    assert len(dev_ghs & hold_ghs) == 0, "Overlap between Dec-Dev and Dec-Holdout games!"

    eval_dir.mkdir(parents=True, exist_ok=True)
    dev_path = eval_dir / f"dec2026_dev_{n_dev_rows}.npz"
    hold_path = eval_dir / f"dec2026_holdout_{n_holdout_rows}.npz"
    np.savez(dev_path, **dev_ds)
    np.savez(hold_path, **hold_ds)

    # Collect eval board hashes for strict zero-board-collision enforcement against train
    eval_board_hashes = set()
    for ds in (dev_ds, hold_ds):
        b_arr, g_arr = ds["binaryInputNCHWPacked"], ds["globalInputNC"]
        for i in range(len(b_arr)):
            eval_board_hashes.add(hash_board_16b(b_arr[i], g_arr[i]))

    manifest = {
        "source_archive": str(newest_tgz),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "scanned_npz_files": n_scanned,
        "total_19x19_games_in_source": n_19_games,
        "source_mtime_range": [min_mtime, max_mtime],
        "dev": {
            "path": str(dev_path),
            "num_games": len(dev_items),
            "num_rows": n_dev_rows,
            "mtime_range": [dev_items[0][0], dev_items[-1][0]],
            "files": [x[1] for x in dev_items],
            "game_hashes_hex": [x[2].hex() for x in dev_items],
            "game_ids_u64": [hash_game_u64(x[2]) for x in dev_items],
        },
        "holdout": {
            "path": str(hold_path),
            "num_games": len(hold_items),
            "num_rows": n_holdout_rows,
            "mtime_range": [hold_items[0][0], hold_items[-1][0]],
            "files": [x[1] for x in hold_items],
            "game_hashes_hex": [x[2].hex() for x in hold_items],
            "game_ids_u64": [hash_game_u64(x[2]) for x in hold_items],
        },
        "_exclude_game_hashes": list(dev_ghs | hold_ghs),
        "_exclude_board_hashes": list(eval_board_hashes),
    }
    print(
        f"[Stage A] Built Dec-Dev ({n_dev_rows:,} rows, {len(dev_items)} games, mtime {dev_items[0][0]}..{dev_items[-1][0]}) "
        f"& Dec-Holdout ({n_holdout_rows:,} rows, {len(hold_items)} games, mtime {hold_items[0][0]}..{hold_items[-1][0]}) "
        f"in {manifest['elapsed_s']:.1f}s",
        flush=True,
    )
    return manifest


def _flush_temp_bucket(buf: dict[str, list[np.ndarray]], dst_dir: Path, chunk_idx: int) -> int:
    n = sum(len(x) for x in buf["binaryInputNCHWPacked"])
    if n == 0:
        return 0
    dst_dir.mkdir(parents=True, exist_ok=True)
    bin_a = np.concatenate(buf["binaryInputNCHWPacked"], axis=0)
    glob_a = np.concatenate(buf["globalInputNC"], axis=0)
    gt_a = np.concatenate(buf["globalTargetsNC"], axis=0)
    val_a = np.concatenate(buf["valueTargetsNCHW"], axis=0)
    sd_l = np.concatenate(buf["scoreDistrLowerIdx"], axis=0)
    sd_u = np.concatenate(buf["scoreDistrUpperProp"], axis=0)
    gid_a = np.concatenate(buf["game_id"], axis=0)
    p0_a = np.concatenate(buf["p0"], axis=0)
    p1_a = np.concatenate(buf["p1"], axis=0)
    q_a = np.concatenate(buf["q"], axis=0)

    p0_ind, p0_mv, p0_cnt = pack_csr_2d(p0_a, np.int16)
    p1_ind, p1_mv, p1_cnt = pack_csr_2d(p1_a, np.int16)
    q_ind, q_mv, q_wl, q_sc, q_vis = pack_csr_q(q_a, p0_a)

    np.savez(
        dst_dir / f"c{chunk_idx:04d}.npz",
        binaryInputNCHWPacked=bin_a,
        globalInputNC=glob_a,
        globalTargetsNC=gt_a,
        valueTargetsNCHW=val_a,
        scoreDistrLowerIdx=sd_l,
        scoreDistrUpperProp=sd_u,
        game_id=gid_a,
        p0_indptr=p0_ind, p0_move=p0_mv, p0_cnt=p0_cnt,
        p1_indptr=p1_ind, p1_move=p1_mv, p1_cnt=p1_cnt,
        q_indptr=q_ind, q_move=q_mv, q_wl=q_wl, q_sc=q_sc, q_vis=q_vis,
    )
    for k in buf:
        buf[k].clear()
    return n


def scatter_day_worker(job: dict) -> dict:
    """Phase 1 worker: streams one `.tgz` day, enforces strict zero-leakage, scatters rows into 64 global buckets."""
    archive = Path(job["archive"])
    day_name = job["day_name"]
    scratch_dir = Path(job["scratch_dir"]) / day_name
    num_shards = int(job["num_shards"])
    seed = int(job["seed"])
    exclude_games: set[bytes] = set(job["exclude_games"])
    exclude_boards: set[bytes] = set(job["exclude_boards"])
    max_members: int | None = job.get("max_members")
    flush_thresh = int(job.get("flush_thresh", 16000))

    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    keys = [
        "binaryInputNCHWPacked", "globalInputNC", "globalTargetsNC", "valueTargetsNCHW",
        "scoreDistrLowerIdx", "scoreDistrUpperProp", "game_id", "p0", "p1", "q",
    ]
    buckets = [{k: [] for k in keys} for _ in range(num_shards)]
    b_counts = [0] * num_shards
    b_chunks = [0] * num_shards

    n_npz = 0
    rows_19 = 0
    rows_kept = 0
    rows_excl_game = 0
    rows_excl_board = 0
    games_kept_u64: set[int] = set()
    g28_active = 0

    with gzip.open(archive, "rb") as gz, tarfile.open(fileobj=gz, mode="r|", bufsize=4 * 1024 * 1024) as tar:
        for m in tar:
            if not m.isfile() or not m.name.endswith(".npz"):
                continue
            n_npz += 1
            raw = tar.extractfile(m).read()
            arrs = read_inner_npz(raw)
            b = arrs["binaryInputNCHWPacked"]
            is19 = np.unpackbits(b[:, 0], axis=1)[:, :361].sum(axis=1) == 361
            if not is19.any():
                if max_members is not None and n_npz >= max_members:
                    break
                continue

            sub = {k: np.ascontiguousarray(v[is19]) for k, v in arrs.items()} if not is19.all() else arrs
            n19 = int(sub["binaryInputNCHWPacked"].shape[0])
            rows_19 += n19

            gh_u8 = np.ascontiguousarray(sub["globalTargetsNC"][:, 41:47]).view(np.uint8).reshape(n19, 24)
            gh0 = gh_u8[0].tobytes()
            if (gh_u8 == gh_u8[0]).all():
                if gh0 in exclude_games:
                    rows_excl_game += n19
                    if max_members is not None and n_npz >= max_members:
                        break
                    continue
                gid_arr = np.full(n19, hash_game_u64(gh0), dtype=np.uint64)
                keep_mask = np.ones(n19, dtype=bool)
            else:
                keep_mask = np.ones(n19, dtype=bool)
                gid_arr = np.empty(n19, dtype=np.uint64)
                for i in range(n19):
                    ghi = gh_u8[i].tobytes()
                    if ghi in exclude_games:
                        keep_mask[i] = False
                        rows_excl_game += 1
                    else:
                        gid_arr[i] = hash_game_u64(ghi)

            # Check board-hash collisions against ALL eval splits (Dec-Dev + Dec-Holdout + holdout19)
            if exclude_boards:
                b_sub, g_sub = sub["binaryInputNCHWPacked"], sub["globalInputNC"]
                for i in np.nonzero(keep_mask)[0]:
                    if hash_board_16b(b_sub[i], g_sub[i]) in exclude_boards:
                        keep_mask[i] = False
                        rows_excl_board += 1

            if not keep_mask.any():
                if max_members is not None and n_npz >= max_members:
                    break
                continue

            if not keep_mask.all():
                sub = {k: np.ascontiguousarray(v[keep_mask]) for k, v in sub.items()}
                gid_arr = gid_arr[keep_mask]

            nk = int(sub["binaryInputNCHWPacked"].shape[0])
            rows_kept += nk
            g28_active += int((sub["globalTargetsNC"][:, 28] > 0.5).sum())
            games_kept_u64.update(gid_arr.tolist())

            # Encode scoreDistrN losslessly with 0-residual assertion on every single row!
            sd_l, sd_u = encode_score_distr(sub["scoreDistrN"])

            # Uniform random assignment of each row to 1 of num_shards global buckets
            b_ids = rng.integers(0, num_shards, size=nk)
            for bid in np.unique(b_ids):
                idx = np.nonzero(b_ids == bid)[0]
                bi = int(bid)
                buf = buckets[bi]
                buf["binaryInputNCHWPacked"].append(np.ascontiguousarray(sub["binaryInputNCHWPacked"][idx]))
                buf["globalInputNC"].append(np.ascontiguousarray(sub["globalInputNC"][idx]))
                buf["globalTargetsNC"].append(np.ascontiguousarray(sub["globalTargetsNC"][idx]))
                buf["valueTargetsNCHW"].append(np.ascontiguousarray(sub["valueTargetsNCHW"][idx]))
                buf["scoreDistrLowerIdx"].append(np.ascontiguousarray(sd_l[idx]))
                buf["scoreDistrUpperProp"].append(np.ascontiguousarray(sd_u[idx]))
                buf["game_id"].append(np.ascontiguousarray(gid_arr[idx]))
                buf["p0"].append(np.ascontiguousarray(sub["policyTargetsNCMove"][idx, 0, :]))
                buf["p1"].append(np.ascontiguousarray(sub["policyTargetsNCMove"][idx, 1, :]))
                buf["q"].append(np.ascontiguousarray(sub["qValueTargetsNCMove"][idx]))
                b_counts[bi] += len(idx)
                if b_counts[bi] >= flush_thresh:
                    _flush_temp_bucket(buf, scratch_dir / f"b{bi:03d}", b_chunks[bi])
                    b_chunks[bi] += 1
                    b_counts[bi] = 0

            if max_members is not None and n_npz >= max_members:
                break

    for bi in range(num_shards):
        if b_counts[bi] > 0:
            _flush_temp_bucket(buckets[bi], scratch_dir / f"b{bi:03d}", b_chunks[bi])
            b_chunks[bi] += 1
            b_counts[bi] = 0

    return {
        "day_name": day_name,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "npz_scanned": n_npz,
        "rows_19x19": rows_19,
        "rows_kept": rows_kept,
        "rows_excl_game": rows_excl_game,
        "rows_excl_board": rows_excl_board,
        "g28_active_rows": g28_active,
        "unique_games_kept": len(games_kept_u64),
        "_games_u64": games_kept_u64,
    }


def _permute_csr(indptr: np.ndarray, arrays: list[np.ndarray], perm: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
    """Exact permutation of CSR rows by `perm` (vectorized gather, int64 indptr)."""
    starts = indptr[:-1][perm]
    lens = (indptr[1:] - indptr[:-1])[perm]
    new_indptr = np.zeros(len(perm) + 1, dtype=np.int64)
    np.cumsum(lens, out=new_indptr[1:])
    tot = int(new_indptr[-1])
    if tot == 0:
        return new_indptr, [np.empty(0, dtype=a.dtype) for a in arrays]
    # Build flat source gather indices vectorized (zero Python loop!)
    nz_mask = lens > 0
    rep_starts = np.repeat(starts[nz_mask], lens[nz_mask])
    rep_offsets = np.arange(tot, dtype=np.int64) - np.repeat(new_indptr[:-1][nz_mask], lens[nz_mask])
    gather_idx = rep_starts + rep_offsets
    return new_indptr, [np.ascontiguousarray(a[gather_idx]) for a in arrays]


def finalize_shard_worker(job: dict) -> dict:
    """Phase 2 worker: merges all days for bucket `b`, globally permutes i.i.d., writes Opt-A `.npy` shard."""
    shard_id = int(job["shard_id"])
    scratch_root = Path(job["scratch_dir"])
    out_dir = Path(job["out_dir"]) / "train" / f"shard_{shard_id:03d}"
    seed = int(job["seed"])
    t0 = time.perf_counter()

    chunk_files = sorted(scratch_root.glob(f"*/b{shard_id:03d}/c*.npz"))
    assert chunk_files, f"No scratch chunks found for shard {shard_id}"

    dense_keys = (
        "binaryInputNCHWPacked", "globalInputNC", "globalTargetsNC", "valueTargetsNCHW",
        "scoreDistrLowerIdx", "scoreDistrUpperProp", "game_id",
    )
    dense_lists = {k: [] for k in dense_keys}
    p0_i, p0_m, p0_c = [], [], []
    p1_i, p1_m, p1_c = [], [], []
    q_i, q_m, q_w, q_s, q_v = [], [], [], [], []
    p0_off = p1_off = q_off = 0

    for cf in chunk_files:
        with np.load(cf) as z:
            for k in dense_keys:
                dense_lists[k].append(z[k])
            i0 = z["p0_indptr"]; p0_i.append(i0[1:] + p0_off); p0_off += int(i0[-1])
            p0_m.append(z["p0_move"]); p0_c.append(z["p0_cnt"])
            i1 = z["p1_indptr"]; p1_i.append(i1[1:] + p1_off); p1_off += int(i1[-1])
            p1_m.append(z["p1_move"]); p1_c.append(z["p1_cnt"])
            iq = z["q_indptr"]; q_i.append(iq[1:] + q_off); q_off += int(iq[-1])
            q_m.append(z["q_move"]); q_w.append(z["q_wl"]); q_s.append(z["q_sc"]); q_v.append(z["q_vis"])

    dense = {k: np.concatenate(dense_lists[k], axis=0) for k in dense_keys}
    n = int(dense["binaryInputNCHWPacked"].shape[0])

    p0_ind = np.concatenate([np.zeros(1, dtype=np.int64), *p0_i])
    p0_mv = np.concatenate(p0_m); p0_cnt = np.concatenate(p0_c)
    p1_ind = np.concatenate([np.zeros(1, dtype=np.int64), *p1_i])
    p1_mv = np.concatenate(p1_m); p1_cnt = np.concatenate(p1_c)
    q_ind = np.concatenate([np.zeros(1, dtype=np.int64), *q_i])
    q_mv = np.concatenate(q_m); q_wl = np.concatenate(q_w); q_sc = np.concatenate(q_s); q_vis = np.concatenate(q_v)

    # Global i.i.d. permutation across all days & games inside shard_id
    rng = np.random.default_rng(seed + shard_id * 1000003)
    perm = rng.permutation(n)
    for k in dense_keys:
        dense[k] = np.ascontiguousarray(dense[k][perm])

    p0_ind, [p0_mv, p0_cnt] = _permute_csr(p0_ind, [p0_mv, p0_cnt], perm)
    p1_ind, [p1_mv, p1_cnt] = _permute_csr(p1_ind, [p1_mv, p1_cnt], perm)
    q_ind, [q_mv, q_wl, q_sc, q_vis] = _permute_csr(q_ind, [q_mv, q_wl, q_sc, q_vis], perm)

    out_dir.mkdir(parents=True, exist_ok=True)
    to_save = {
        **dense,
        "p0_indptr": p0_ind, "p0_move": p0_mv, "p0_cnt": p0_cnt,
        "p1_indptr": p1_ind, "p1_move": p1_mv, "p1_cnt": p1_cnt,
        "q_indptr": q_ind, "q_move": q_mv, "q_wl": q_wl, "q_sc": q_sc, "q_vis": q_vis,
    }
    total_bytes = 0
    for name, arr in to_save.items():
        fp = out_dir / f"{name}.npy"
        np.save(fp, np.ascontiguousarray(arr), allow_pickle=False)
        total_bytes += int(fp.stat().st_size)

    meta = {
        "shard_id": shard_id,
        "shard_dir": out_dir.name,
        "num_rows": n,
        "num_p0_entries": int(len(p0_mv)),
        "num_p1_entries": int(len(p1_mv)),
        "num_q_entries": int(len(q_mv)),
        "size_bytes": total_bytes,
        "bytes_per_row": round(total_bytes / n, 1),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf8")
    return meta


class MMapOptAShard:
    """Zero-copy read-only mmap reader for a locked Opt-A shard directory (shared across 8 DDP ranks)."""

    def __init__(self, shard_dir: Path):
        self.shard_dir = Path(shard_dir)
        self.meta = json.loads((self.shard_dir / "meta.json").read_text(encoding="utf8"))
        self.num_rows = int(self.meta["num_rows"])
        self._a: dict[str, np.ndarray] = {
            fp.stem: np.load(fp, mmap_mode="r", allow_pickle=False)
            for fp in sorted(self.shard_dir.glob("*.npy"))
        }

    def __getitem__(self, key: str) -> np.ndarray:
        return self._a[key]

    def get_batch_dense(self, indices: np.ndarray) -> dict[str, np.ndarray]:
        """Exact lossless dense reconstruction of all 7 KataGo arrays for batch `indices`."""
        idx = np.asarray(indices, dtype=np.int64)
        b = len(idx)
        out = {
            "binaryInputNCHWPacked": np.array(self._a["binaryInputNCHWPacked"][idx], copy=True),
            "globalInputNC": np.array(self._a["globalInputNC"][idx], copy=True),
            "globalTargetsNC": np.array(self._a["globalTargetsNC"][idx], copy=True),
            "valueTargetsNCHW": np.array(self._a["valueTargetsNCHW"][idx], copy=True),
            "scoreDistrN": decode_score_distr(
                np.array(self._a["scoreDistrLowerIdx"][idx], copy=True),
                np.array(self._a["scoreDistrUpperProp"][idx], copy=True),
            ),
        }
        pol = np.zeros((b, 2, 362), dtype=np.int16)
        for ch, pref in ((0, "p0"), (1, "p1")):
            ind, mv, cnt = self._a[f"{pref}_indptr"], self._a[f"{pref}_move"], self._a[f"{pref}_cnt"]
            for i, r in enumerate(idx):
                s0, s1 = int(ind[r]), int(ind[r + 1])
                if s1 > s0:
                    pol[i, ch, mv[s0:s1]] = cnt[s0:s1]
        out["policyTargetsNCMove"] = pol

        q = np.zeros((b, 3, 362), dtype=np.int16)
        qi, qm, qw, qs, qv = (
            self._a["q_indptr"], self._a["q_move"], self._a["q_wl"], self._a["q_sc"], self._a["q_vis"]
        )
        for i, r in enumerate(idx):
            s0, s1 = int(qi[r]), int(qi[r + 1])
            if s1 > s0:
                m = qm[s0:s1]
                q[i, 0, m] = qw[s0:s1]
                q[i, 1, m] = qs[s0:s1]
                q[i, 2, m] = qv[s0:s1]
        out["qValueTargetsNCMove"] = q
        return out


def run_dry_run_test(archive: Path, max_members: int = 100) -> dict:
    """Single-core (<2s) end-to-end test of Stage A (chronological eval split) + Stage B (4 global-shuffled Opt-A shards) + bit-exact verify."""
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        out_dir = root / "out"
        scratch = root / "scratch"
        # Stage A: hold out newest 15 games (10 holdout -> 64 rows, 5 dev -> 32 rows) from first 100 members
        eval_man = build_chronological_eval_splits(
            newest_tgz=archive,
            eval_dir=out_dir / "eval",
            n_holdout_games=10,
            n_dev_games=5,
            n_holdout_rows=64,
            n_dev_rows=32,
            seed=20261214,
            max_members=max_members,
        )
        excl_games = set(eval_man.pop("_exclude_game_hashes"))
        excl_boards = set(eval_man.pop("_exclude_board_hashes"))
        excl_gids = set(eval_man["dev"]["game_ids_u64"]) | set(eval_man["holdout"]["game_ids_u64"])

        # Reference raw rows from train games (for bit-exact round-trip check across shuffled shards!)
        ref_by_sig: dict[bytes, dict[str, np.ndarray]] = {}
        n_npz = 0
        with gzip.open(archive, "rb") as gz, tarfile.open(fileobj=gz, mode="r|") as tar:
            for m in tar:
                if not m.isfile() or not m.name.endswith(".npz"):
                    continue
                n_npz += 1
                arrs = read_inner_npz(tar.extractfile(m).read())
                is19 = np.unpackbits(arrs["binaryInputNCHWPacked"][:, 0], axis=1)[:, :361].sum(axis=1) == 361
                if is19.any():
                    sub = {k: np.ascontiguousarray(v[is19]) for k, v in arrs.items()}
                    gh0 = np.ascontiguousarray(sub["globalTargetsNC"][0, 41:47]).view(np.uint8).tobytes()
                    if gh0 not in excl_games:
                        for i in range(len(sub["binaryInputNCHWPacked"])):
                            sig = hash_board_16b(sub["binaryInputNCHWPacked"][i], sub["globalInputNC"][i])
                            if sig not in excl_boards:
                                ref_by_sig[sig] = {k: sub[k][i] for k in STANDARD_7_KEYS}
                if n_npz >= max_members:
                    break

        # Stage B Phase 1 + Phase 2 (4 global shards)
        day_res = scatter_day_worker({
            "archive": str(archive),
            "day_name": "2026-12-11",
            "scratch_dir": str(scratch),
            "num_shards": 4,
            "seed": 20261214,
            "exclude_games": list(excl_games),
            "exclude_boards": list(excl_boards),
            "max_members": max_members,
            "flush_thresh": 500,
        })
        assert len(day_res["_games_u64"] & excl_gids) == 0, "Train/eval game_id overlap!"

        shard_metas = [
            finalize_shard_worker({
                "shard_id": s, "scratch_dir": str(scratch), "out_dir": str(out_dir), "seed": 20261214
            })
            for s in range(4)
        ]

        # Reconstruct EVERY row across all 4 shuffled shards and verify bit-exact match + 0 eval overlap!
        checked = 0
        for sm in shard_metas:
            mm = MMapOptAShard(out_dir / "train" / sm["shard_dir"])
            gids = set(mm["game_id"].tolist())
            assert len(gids & excl_gids) == 0, "Shard game_id leaked from eval!"
            dense = mm.get_batch_dense(np.arange(mm.num_rows, dtype=np.int64))
            for i in range(mm.num_rows):
                sig = hash_board_16b(dense["binaryInputNCHWPacked"][i], dense["globalInputNC"][i])
                assert sig not in excl_boards, "Shard board hash leaked from eval!"
                ref_row = ref_by_sig[sig]
                for k in STANDARD_7_KEYS:
                    assert np.array_equal(dense[k][i], ref_row[k]), f"BIT MISMATCH on {k}!"
                checked += 1

        assert checked == day_res["rows_kept"]
        tot_b = sum(s["size_bytes"] for s in shard_metas)
        return {
            "dry_run_test": "PASSED",
            "members_tested": max_members,
            "eval_dev_rows": eval_man["dev"]["num_rows"],
            "eval_holdout_rows": eval_man["holdout"]["num_rows"],
            "train_rows_verified": checked,
            "zero_game_overlap": True,
            "zero_board_overlap": True,
            "all_7_arrays_bit_exact_after_global_shuffle": True,
            "scoreDistr_zero_residual_verified": True,
            "bytes_per_row": round(tot_b / checked, 1),
            "est_GiB_per_15M_rows": round((tot_b / checked) * 15e6 / (1024**3), 2),
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-dir", type=Path, default=Path("/root/autodl-tmp/katago_r3/raw_tgz"))
    ap.add_argument("--out-dir", type=Path, default=Path("/root/autodl-tmp/katago_r3/data_dec2026"))
    ap.add_argument("--scratch-dir", type=Path, default=Path("/dev/shm/r3_pack_tmp"))
    ap.add_argument("--num-shards", type=int, default=64)
    ap.add_argument("--holdout-games", type=int, default=1500)
    ap.add_argument("--dev-games", type=int, default=1000)
    ap.add_argument("--holdout-rows", type=int, default=16384)
    ap.add_argument("--dev-rows", type=int, default=8192)
    ap.add_argument("--exclude-holdout19", type=Path, default=Path("/root/autodl-tmp/katago_r3/data/holdout19.npz"))
    ap.add_argument("--day-workers", type=int, default=6)
    ap.add_argument("--shard-workers", type=int, default=32)
    ap.add_argument("--seed", type=int, default=20261214)
    ap.add_argument("--dry-run-test", type=Path, default=None, help="1-core (<2s) end-to-end test on first 100 npzs")
    args = ap.parse_args()

    if args.dry_run_test is not None:
        res = run_dry_run_test(args.dry_run_test, max_members=100)
        print(json.dumps(res, indent=2), flush=True)
        return

    t_all = time.perf_counter()
    archives = sorted(args.raw_dir.glob("*npzs.tgz"))
    if not archives:
        raise FileNotFoundError(f"No *npzs.tgz archives found in {args.raw_dir}")
    newest_tgz = archives[-1]
    print(f"Found {len(archives)} daily archives; chronological eval split from newest: {newest_tgz.name}", flush=True)

    # Stage A: Chronological eval split from newest day (2026-12-11)
    eval_man = build_chronological_eval_splits(
        newest_tgz=newest_tgz,
        eval_dir=args.out_dir / "eval",
        n_holdout_games=args.holdout_games,
        n_dev_games=args.dev_games,
        n_holdout_rows=args.holdout_rows,
        n_dev_rows=args.dev_rows,
        seed=args.seed,
    )
    excl_games = set(eval_man.pop("_exclude_game_hashes"))
    excl_boards = set(eval_man.pop("_exclude_board_hashes"))
    excl_gids_u64 = set(eval_man["dev"]["game_ids_u64"]) | set(eval_man["holdout"]["game_ids_u64"])

    # Also add external holdout19.npz games & board hashes to exclusion set
    h19_games = 0
    if args.exclude_holdout19 is not None and args.exclude_holdout19.is_file():
        with np.load(args.exclude_holdout19) as zh:
            hb = zh["b"]
            hy = zh["y"]
            hg = zh["g"]
            gh_u8 = np.ascontiguousarray(hg[:, 41:47]).view(np.uint8).reshape(len(hg), 24)
            for i in range(len(hg)):
                g24 = gh_u8[i].tobytes()
                excl_games.add(g24)
                excl_gids_u64.add(hash_game_u64(g24))
                excl_boards.add(hash_board_16b(hb[i], hy[i]))
            h19_games = len({gh_u8[i].tobytes() for i in range(len(hg))})
        print(f"Added {h19_games:,} holdout19 games + {len(hg):,} board hashes to strict exclusion set.", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    split_man_path = args.out_dir / "split_manifest.json"
    split_man_path.write_text(json.dumps(eval_man, indent=2) + "\n", encoding="utf8")

    # Stage B Phase 1: Parallel day scatter into 64 global buckets in scratch_dir
    if args.scratch_dir.exists():
        shutil.rmtree(args.scratch_dir)
    args.scratch_dir.mkdir(parents=True, exist_ok=True)

    day_jobs = [
        {
            "archive": str(arch),
            "day_name": arch.name.replace("npzs.tgz", ""),
            "scratch_dir": str(args.scratch_dir),
            "num_shards": args.num_shards,
            "seed": args.seed + 100 * idx,
            "exclude_games": list(excl_games),
            "exclude_boards": list(excl_boards),
        }
        for idx, arch in enumerate(archives)
    ]
    print(f"[Stage B Phase 1] Scattering {len(day_jobs)} days into {args.num_shards} global buckets ({min(args.day_workers, len(day_jobs))} workers)...", flush=True)
    with ProcessPoolExecutor(max_workers=min(args.day_workers, len(day_jobs))) as pool:
        day_results = list(pool.map(scatter_day_worker, day_jobs))

    all_train_gids: set[int] = set()
    for r in day_results:
        all_train_gids |= r.pop("_games_u64")
    assert len(all_train_gids & excl_gids_u64) == 0, "CRITICAL: Train/eval game_id overlap!"

    # Stage B Phase 2: Parallel shard merge + i.i.d. permutation -> final Opt-A `.npy` dirs
    print(f"[Stage B Phase 2] Merging & globally permuting {args.num_shards} Opt-A shards ({args.shard_workers} workers)...", flush=True)
    shard_jobs = [
        {"shard_id": s, "scratch_dir": str(args.scratch_dir), "out_dir": str(args.out_dir), "seed": args.seed}
        for s in range(args.num_shards)
    ]
    with ProcessPoolExecutor(max_workers=min(args.shard_workers, args.num_shards)) as pool:
        shard_metas = list(pool.map(finalize_shard_worker, shard_jobs))

    # Clean up scratch directory cleanly
    shutil.rmtree(args.scratch_dir, ignore_errors=True)

    tot_rows = sum(s["num_rows"] for s in shard_metas)
    tot_bytes = sum(s["size_bytes"] for s in shard_metas)
    tot_q = sum(s["num_q_entries"] for s in shard_metas)
    manifest = {
        "total_wall_s": round(time.perf_counter() - t_all, 2),
        "out_dir": str(args.out_dir),
        "num_shards": args.num_shards,
        "total_train_rows": tot_rows,
        "unique_train_games": len(all_train_gids),
        "total_train_q_entries": tot_q,
        "avg_q_per_row": round(tot_q / max(tot_rows, 1), 3),
        "total_train_size_bytes": tot_bytes,
        "total_train_size_gib": round(tot_bytes / (1024**3), 3),
        "avg_bytes_per_row": round(tot_bytes / max(tot_rows, 1), 1),
        "zero_eval_game_overlap": True,
        "zero_eval_board_overlap": True,
        "scoreDistr_zero_residual_verified": True,
        "eval_split_manifest": str(split_man_path),
        "days": day_results,
        "shards": shard_metas,
    }
    (args.out_dir / "train_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf8")
    print(json.dumps({k: v for k, v in manifest.items() if k not in ("days", "shards")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
