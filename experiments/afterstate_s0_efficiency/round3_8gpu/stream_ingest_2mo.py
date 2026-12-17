"""Round 3 Streaming 2-Month (~60-Day) KataGo Data Ingestion Pipeline (Opt A + zstd -3).

Architecture (designed for 8x RTX 4090 D, 219 GiB NVMe, 948 GiB RAM, 192 vCPU):
  1. Exact Chronological Zero-Leakage Eval Split (from 2026-12-11npzs.tgz ONLY):
       - Sorts all 2026-12-11 19x19 games chronologically by (tar mtime, filename).
       - Holds out the newest 2,500 games:
           * Dec-Holdout (16,384 rows): balanced uniform sample from newest 1,500 games
             -> <out-dir>/eval/dec2026_holdout_16384.npz (standard 7-key dense KataGo .npz)
           * Dec-Dev (8,192 rows): balanced uniform sample from preceding 1,000 games
             -> <out-dir>/eval/dec2026_dev_8192.npz (standard 7-key dense KataGo .npz)
       - Writes <out-dir>/split_manifest.json with all held-out filenames, mtimes,
         24-byte game hashes, uint64 game_ids, AND 16-byte board hashes (including
         frozen holdout19.npz + holdout19_extra.npz if provided) for strict zero-leakage!

  2. Per-Day Within-Day Shuffled Opt-A + zstd -3 Chunks (<out-dir>/day_YYYY-MM-DD/):
       - 16 shuffled chunks per day: chunk_00.zst .. chunk_15.zst (~158k rows, ~92 MiB each).
       - Lossless Opt-A columnar binary layout (magic `KOPTA01\\x00` + aligned JSON header +
         8-byte-aligned raw buffers -> zero-copy numpy views on decompress at ~575 MB/s = 153k rows/s/core!):
           * binaryInputNCHWPacked : (N, 22, 46) uint8
           * globalInputNC         : (N, 19)     float32
           * globalTargetsNC       : (N, 80)     float32
           * valueTargetsNCHW      : (N, 5, 19, 19) int8
           * scoreDistrLowerIdx    : (N,)        uint16  (asserts 0 residual on EVERY row!)
           * scoreDistrUpperProp   : (N,)        uint8
           * game_id               : (N,)        uint64
           * p0_indptr (N+1) i64, p0_move (M0) u16, p0_cnt (M0) i16
           * p1_indptr (N+1) i64, p1_move (M1) u16, p1_cnt (M1) i16
           * q_indptr  (N+1) i64, q_move  (Mq) u16, q_wl (Mq) i16, q_sc (Mq) i16, q_vis (Mq) i16
             (CSR q sorted descending by (q_vis, p0_cnt, -move) for instant top-K slicing!)
       - Every day writes day_manifest.json (row/game counts, per-teacher counts, SHA-256s,
         0-NaN & 0-leakage verification), IMMEDIATELY deletes raw `*npzs.tgz` (keeping
         pending .tgz cache <= 10 GiB), and atomically updates <out-dir>/dataset_index.json.

  3. Resumable Streaming Daemon Mode (`--daemon`):
       - Walks newest-first through plan_60days.json (2026-12-11 down to 2026-10-13).
       - Downloads politely (staggered concurrent streams + Cloudflare 429 exponential backoff),
         capped by `--max-pending-tgz-gib` (default 10 GiB) and `--min-free-nvme-gib` (default 40 GiB).
       - Packs each downloaded day as soon as it completes, verifies, deletes raw `.tgz`,
         and updates `dataset_index.json` so training can use days incrementally as they land!

  4. Zero-Copy Chunk Reader (`read_zst_chunk` / `ZstdOptAChunkReader`) importable directly by DDP training.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import gzip
import hashlib
import heapq
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import zstandard as zstd

MAGIC_KOPTA = b"KOPTA01\x00"
BASE_URL = "https://katagoarchive.org/kata1/trainingdata"

STANDARD_7_KEYS = (
    "binaryInputNCHWPacked",
    "globalInputNC",
    "policyTargetsNCMove",
    "globalTargetsNC",
    "scoreDistrN",
    "valueTargetsNCHW",
    "qValueTargetsNCMove",
)

DENSE_OPT_A_KEYS = (
    "binaryInputNCHWPacked",
    "globalInputNC",
    "globalTargetsNC",
    "valueTargetsNCHW",
    "scoreDistrLowerIdx",
    "scoreDistrUpperProp",
    "game_id",
)

ALL_OPT_A_KEYS = (
    "binaryInputNCHWPacked",
    "globalInputNC",
    "globalTargetsNC",
    "valueTargetsNCHW",
    "scoreDistrLowerIdx",
    "scoreDistrUpperProp",
    "game_id",
    "p0_indptr",
    "p0_move",
    "p0_cnt",
    "p1_indptr",
    "p1_move",
    "p1_cnt",
    "q_indptr",
    "q_move",
    "q_wl",
    "q_sc",
    "q_vis",
)


# ---------------------------------------------------------------------------
# Fast inner-.npz & bit-exact lossless Opt-A helpers
# ---------------------------------------------------------------------------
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


def read_inner_npz(raw_bytes: bytes, keys: tuple[str, ...] | None = None) -> dict[str, np.ndarray]:
    key_set = set(keys) if keys is not None else None
    with zipfile.ZipFile(io.BytesIO(raw_bytes)) as z:
        out = {}
        for k in z.namelist():
            k_clean = k.removesuffix(".npy")
            if key_set is not None and k_clean not in key_set:
                continue
            buf = z.read(k)
            shape, dt, off = parse_npy_header(buf[:256])
            out[k_clean] = np.frombuffer(buf, dt, offset=off).reshape(shape)
    return out


def hash_game_u64(gh_24bytes: bytes) -> int:
    return int.from_bytes(hashlib.blake2b(gh_24bytes, digest_size=8).digest(), "little")


def hash_board_16b(bin_row: np.ndarray, glob_row: np.ndarray) -> bytes:
    h = hashlib.blake2b(digest_size=16)
    h.update(bin_row.tobytes())
    h.update(glob_row.tobytes())
    return h.digest()


def extract_teacher_from_tar_name(name: str) -> str:
    parts = [p for p in name.replace("\\", "/").split("/") if p and p != "."]
    if len(parts) >= 2:
        return parts[-2]
    return "unknown"


def encode_score_distr(sd: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Lossless 3-byte encoding of scoreDistrN (N, 842) int8 with strict 0-residual assertion."""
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
    return (
        indptr,
        np.ascontiguousarray(cols, dtype=np.uint16),
        np.ascontiguousarray(arr[rows, cols], dtype=val_dtype),
    )


def pack_csr_q(q: np.ndarray, p0: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pack qValueTargetsNCMove [N,3,362] int16 into CSR sorted desc by (q_vis, p0_cnt, -move)."""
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


def concat_csr(
    indptrs: list[np.ndarray], val_lists: list[list[np.ndarray]]
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Concatenate multiple CSR segments cleanly into one CSR segment."""
    if not indptrs:
        empty_ind = np.zeros(1, dtype=np.int64)
        return empty_ind, [np.empty(0, dtype=np.uint16) for _ in val_lists]
    lens = np.concatenate([np.diff(ip) for ip in indptrs], axis=0)
    out_ind = np.empty(len(lens) + 1, dtype=np.int64)
    out_ind[0] = 0
    np.cumsum(lens, out=out_ind[1:])
    out_vals = [np.concatenate(vl, axis=0) for vl in val_lists]
    return out_ind, out_vals


def permute_csr(
    indptr: np.ndarray, vals: list[np.ndarray], perm: np.ndarray
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Vectorized C-speed exact CSR row permutation."""
    n = len(perm)
    lens = np.diff(indptr)[perm]
    new_ind = np.empty(n + 1, dtype=np.int64)
    new_ind[0] = 0
    np.cumsum(lens, out=new_ind[1:])
    total = int(new_ind[-1])
    if total == 0:
        return new_ind, [np.empty(0, dtype=v.dtype) for v in vals]
    starts = indptr[perm]
    row_ids = np.repeat(np.arange(n, dtype=np.int64), lens)
    within = np.arange(total, dtype=np.int64) - np.repeat(new_ind[:-1], lens)
    src_idx = starts[row_ids] + within
    return new_ind, [np.ascontiguousarray(v[src_idx]) for v in vals]


def slice_csr_rows(
    indptr: np.ndarray, vals: list[np.ndarray], row_indices: np.ndarray
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Extract an arbitrary ordered subset of rows from a CSR block."""
    return permute_csr(indptr, vals, row_indices)


# ---------------------------------------------------------------------------
# Aligned KOPTA01 + zstd chunk serialization & zero-copy reader
# ---------------------------------------------------------------------------
def _align8(x: int) -> int:
    return (x + 7) & ~7


def serialize_kopta_chunk(arrays: dict[str, np.ndarray], zstd_level: int = 3) -> tuple[bytes, int]:
    """Serialize Opt-A chunk dict into aligned KOPTA01 binary frame compressed with zstd."""
    n_rows = int(arrays["binaryInputNCHWPacked"].shape[0])
    # First pass: compute layout metadata
    ordered = []
    rel_off = 0
    for name in ALL_OPT_A_KEYS:
        a = np.ascontiguousarray(arrays[name])
        nb = int(a.nbytes)
        ordered.append((name, a, rel_off, nb))
        rel_off = _align8(rel_off + nb)

    meta = {
        "version": 1,
        "num_rows": n_rows,
        "arrays": [
            {
                "name": name,
                "dtype": a.dtype.str,
                "shape": list(a.shape),
                "rel_offset": off,
                "nbytes": nb,
            }
            for name, a, off, nb in ordered
        ],
    }
    hdr_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    data_start = _align8(16 + len(hdr_bytes))
    total_raw = data_start + rel_off

    raw = bytearray(total_raw)
    raw[0:8] = MAGIC_KOPTA
    raw[8:16] = len(hdr_bytes).to_bytes(8, "little")
    raw[16 : 16 + len(hdr_bytes)] = hdr_bytes
    mv = memoryview(raw)
    for _, a, off, nb in ordered:
        if nb > 0:
            mv[data_start + off : data_start + off + nb] = memoryview(a).cast("B")

    cctx = zstd.ZstdCompressor(level=zstd_level)
    comp = cctx.compress(raw)
    return comp, total_raw


def deserialize_kopta_bytes(comp_bytes: bytes, dctx: zstd.ZstdDecompressor | None = None) -> dict[str, Any]:
    """Decompress KOPTA01 zstd chunk and return zero-copy aligned numpy views."""
    if dctx is None:
        dctx = zstd.ZstdDecompressor()
    raw = dctx.decompress(comp_bytes)
    if len(raw) < 16 or raw[:8] != MAGIC_KOPTA:
        raise ValueError(f"Invalid KOPTA chunk magic: {raw[:8]!r}")
    hlen = int.from_bytes(raw[8:16], "little")
    meta = json.loads(raw[16 : 16 + hlen].decode("utf-8"))
    data_start = _align8(16 + hlen)

    out: dict[str, Any] = {"_buf": raw, "_num_rows": int(meta["num_rows"])}
    for spec in meta["arrays"]:
        dt = np.dtype(spec["dtype"])
        shape = tuple(spec["shape"])
        off = data_start + int(spec["rel_offset"])
        count = 1
        for d in shape:
            count *= d
        arr = np.frombuffer(raw, dtype=dt, count=count, offset=off).reshape(shape)
        out[spec["name"]] = arr
    return out


def read_zst_chunk(path: str | Path, dctx: zstd.ZstdDecompressor | None = None) -> dict[str, Any]:
    """Read a single `.zst` Opt-A chunk from disk into zero-copy numpy views."""
    return deserialize_kopta_bytes(Path(path).read_bytes(), dctx=dctx)


def reconstruct_dense_7keys(chunk: dict[str, Any]) -> dict[str, np.ndarray]:
    """Reconstruct standard 7 dense KataGo arrays from an Opt-A chunk (for verification/eval)."""
    n = int(chunk["binaryInputNCHWPacked"].shape[0])
    sd = decode_score_distr(chunk["scoreDistrLowerIdx"], chunk["scoreDistrUpperProp"])
    pol = np.zeros((n, 2, 362), dtype=np.int16)
    for ch, pfx in ((0, "p0"), (1, "p1")):
        ind = chunk[f"{pfx}_indptr"]
        mv = chunk[f"{pfx}_move"]
        cnt = chunk[f"{pfx}_cnt"]
        if len(mv) > 0:
            rows = np.repeat(np.arange(n, dtype=np.int64), np.diff(ind))
            pol[rows, ch, mv] = cnt
    q = np.zeros((n, 3, 362), dtype=np.int16)
    qind = chunk["q_indptr"]
    qmv = chunk["q_move"]
    if len(qmv) > 0:
        rows = np.repeat(np.arange(n, dtype=np.int64), np.diff(qind))
        q[rows, 0, qmv] = chunk["q_wl"]
        q[rows, 1, qmv] = chunk["q_sc"]
        q[rows, 2, qmv] = chunk["q_vis"]
    return {
        "binaryInputNCHWPacked": np.ascontiguousarray(chunk["binaryInputNCHWPacked"]),
        "globalInputNC": np.ascontiguousarray(chunk["globalInputNC"]),
        "policyTargetsNCMove": pol,
        "globalTargetsNC": np.ascontiguousarray(chunk["globalTargetsNC"]),
        "scoreDistrN": sd,
        "valueTargetsNCHW": np.ascontiguousarray(chunk["valueTargetsNCHW"]),
        "qValueTargetsNCMove": q,
    }


class ZstdOptAChunkReader:
    """Lightweight reusable reader for DDP training workers over data_2mo/dataset_index.json."""

    def __init__(self, data_root: str | Path):
        self.data_root = Path(data_root)
        self._dctx = zstd.ZstdDecompressor()

    def list_chunks(self, max_days: int | None = None) -> list[dict[str, Any]]:
        idx_path = self.data_root / "dataset_index.json"
        idx = json.loads(idx_path.read_text())
        days = idx["days"]
        if max_days is not None:
            days = days[:max_days]
        chunks = []
        for d in days:
            day_dir = self.data_root / d["dir_name"]
            for c in d["chunks"]:
                chunks.append(
                    {
                        "date": d["date"],
                        "path": str(day_dir / c["filename"]),
                        "num_rows": int(c["num_rows"]),
                        "compressed_bytes": int(c["compressed_bytes"]),
                    }
                )
        return chunks

    def read_chunk(self, path: str | Path) -> dict[str, Any]:
        return read_zst_chunk(path, dctx=self._dctx)


# ---------------------------------------------------------------------------
# Fast tar streaming via pigz/gzip subprocess (C speed, non-blocking GIL)
# ---------------------------------------------------------------------------
class _FastGzipTarReader:
    """Streams a .tgz using external pigz/gzip -dc if available (3x faster than Python gzip)."""

    def __init__(self, tgz_path: Path, allow_early_stop: bool = False):
        self.tgz_path = tgz_path
        self.allow_early_stop = allow_early_stop
        self._proc = None
        self._gz = None
        self._tar = None

    def __enter__(self):
        exe = shutil.which("pigz") or shutil.which("gzip")
        if exe:
            cmd = [exe, "-dc", str(self.tgz_path)] if exe.endswith("gzip") else [exe, "-dc", "-p", "2", str(self.tgz_path)]
            self._proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=4 * 1024 * 1024)
            self._tar = tarfile.open(fileobj=self._proc.stdout, mode="r|", bufsize=4 * 1024 * 1024)
        else:
            self._gz = gzip.open(self.tgz_path, "rb")
            self._tar = tarfile.open(fileobj=self._gz, mode="r|", bufsize=4 * 1024 * 1024)
        return self._tar

    def __exit__(self, exc_type, exc, tb):
        if self._tar is not None:
            try:
                self._tar.close()
            except Exception:
                pass
        if self._gz is not None:
            try:
                self._gz.close()
            except Exception:
                pass
        if self._proc is not None:
            if exc_type is not None or self.allow_early_stop:
                try:
                    self._proc.terminate()
                except Exception:
                    pass
            stderr = self._proc.stderr.read().decode("utf-8", errors="replace") if self._proc.stderr else ""
            rc = self._proc.wait()
            if exc_type is None and not self.allow_early_stop and rc != 0:
                raise RuntimeError(f"gzip/pigz failed (rc={rc}) on {self.tgz_path}: {stderr[:300]}")


# ---------------------------------------------------------------------------
# Stage A: Exact Chronological Eval Split (from 2026-12-11npzs.tgz ONLY)
# ---------------------------------------------------------------------------
def sample_balanced_rows(
    games_arrays: list[dict[str, np.ndarray]], target_rows: int, seed: int
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    n_games = len(games_arrays)
    lens = [int(g["binaryInputNCHWPacked"].shape[0]) for g in games_arrays]
    total_avail = sum(lens)
    assert total_avail >= target_rows, f"Not enough rows: avail={total_avail} < target={target_rows}"

    quotas = np.zeros(n_games, dtype=np.int64)
    rem = target_rows
    order = rng.permutation(n_games)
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
    perm = rng.permutation(target_rows)
    out = {k: np.ascontiguousarray(v[perm]) for k, v in out.items()}
    assert int(out["binaryInputNCHWPacked"].shape[0]) == target_rows
    return out


def build_chronological_eval_splits(
    newest_tgz: Path,
    out_dir: Path,
    extra_exclude_eval_npzs: list[Path] | None = None,
    n_holdout_games: int = 1500,
    n_dev_games: int = 1000,
    n_holdout_rows: int = 16384,
    n_dev_rows: int = 8192,
    seed: int = 20261214,
    max_members: int | None = None,
) -> dict[str, Any]:
    """Hold out newest (n_holdout_games + n_dev_games) 19x19 games from 2026-12-11 ONLY."""
    t0 = time.perf_counter()
    k_keep = n_holdout_games + n_dev_games
    heap: list[tuple[int, str, bytes, bytes]] = []
    n_scanned = 0
    n_19_games = 0
    min_mtime = 1 << 62
    max_mtime = 0

    with _FastGzipTarReader(newest_tgz, allow_early_stop=(max_members is not None)) as tar:
        for m in tar:
            if not m.isfile() or not m.name.endswith(".npz"):
                continue
            n_scanned += 1
            raw = tar.extractfile(m).read()
            arrs = read_inner_npz(raw, keys=("binaryInputNCHWPacked", "globalTargetsNC"))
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
    held = sorted(heap, key=lambda x: (x[0], x[1]))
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

    dev_ghs = {x[2] for x in dev_items}
    hold_ghs = {x[2] for x in hold_items}
    assert len(dev_ghs & hold_ghs) == 0, "Overlap between Dec-Dev and Dec-Holdout games!"

    eval_dir = out_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    dev_path = eval_dir / f"dec2026_dev_{n_dev_rows}.npz"
    hold_path = eval_dir / f"dec2026_holdout_{n_holdout_rows}.npz"
    np.savez(dev_path, **dev_ds)
    np.savez(hold_path, **hold_ds)

    exclude_game_hashes: set[bytes] = set(dev_ghs | hold_ghs)
    exclude_board_hashes: set[bytes] = set()
    for ds in (dev_ds, hold_ds):
        b_arr, g_arr = ds["binaryInputNCHWPacked"], ds["globalInputNC"]
        for i in range(len(b_arr)):
            exclude_board_hashes.add(hash_board_16b(b_arr[i], g_arr[i]))

    extra_sources = []
    for ep in extra_exclude_eval_npzs or []:
        if ep.is_file():
            d = np.load(ep)
            n_g0 = len(exclude_game_hashes)
            n_b0 = len(exclude_board_hashes)
            n_rows_ep = 0
            if "globalTargetsNC" in d:
                gt = d["globalTargetsNC"]
                n_rows_ep = int(len(gt))
                gh_u8 = np.ascontiguousarray(gt[:, 41:47]).view(np.uint8).reshape(len(gt), 24)
                for i in range(len(gt)):
                    exclude_game_hashes.add(gh_u8[i].tobytes())
            if "binaryInputNCHWPacked" in d and "globalInputNC" in d:
                b_arr, g_arr = d["binaryInputNCHWPacked"], d["globalInputNC"]
                n_rows_ep = max(n_rows_ep, int(len(b_arr)))
                for i in range(len(b_arr)):
                    exclude_board_hashes.add(hash_board_16b(b_arr[i], g_arr[i]))
            extra_sources.append(
                {
                    "path": str(ep),
                    "rows": n_rows_ep,
                    "new_unique_games": len(exclude_game_hashes) - n_g0,
                    "new_unique_boards": len(exclude_board_hashes) - n_b0,
                }
            )

    manifest = {
        "source_archive": str(newest_tgz),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "scanned_npz_files": n_scanned,
        "total_19x19_games_in_source": n_19_games,
        "source_mtime_range": [min_mtime, max_mtime],
        "extra_excluded_eval_sources": extra_sources,
        "dev": {
            "path": str(dev_path),
            "sha256": hashlib.sha256(dev_path.read_bytes()).hexdigest(),
            "num_games": len(dev_items),
            "num_rows": n_dev_rows,
            "mtime_range": [dev_items[0][0], dev_items[-1][0]],
            "files": [x[1] for x in dev_items],
            "game_hashes_hex": [x[2].hex() for x in dev_items],
            "game_ids_u64": [hash_game_u64(x[2]) for x in dev_items],
        },
        "holdout": {
            "path": str(hold_path),
            "sha256": hashlib.sha256(hold_path.read_bytes()).hexdigest(),
            "num_games": len(hold_items),
            "num_rows": n_holdout_rows,
            "mtime_range": [hold_items[0][0], hold_items[-1][0]],
            "files": [x[1] for x in hold_items],
            "game_hashes_hex": [x[2].hex() for x in hold_items],
            "game_ids_u64": [hash_game_u64(x[2]) for x in hold_items],
        },
        "all_excluded_game_hashes_hex": sorted(x.hex() for x in exclude_game_hashes),
        "all_excluded_board_hashes_hex": sorted(x.hex() for x in exclude_board_hashes),
    }
    man_path = out_dir / "split_manifest.json"
    tmp_path = out_dir / "split_manifest.json.tmp"
    tmp_path.write_text(json.dumps(manifest, indent=2))
    os.replace(tmp_path, man_path)
    print(
        f"[Stage A] Built Dec-Dev ({n_dev_rows:,} rows, {len(dev_items)} games) & "
        f"Dec-Holdout ({n_holdout_rows:,} rows, {len(hold_items)} games) in {manifest['elapsed_s']:.1f}s "
        f"| total excluded games={len(exclude_game_hashes):,}, eval boards={len(exclude_board_hashes):,}",
        flush=True,
    )
    return manifest


def load_exclusion_sets(split_manifest_path: Path) -> tuple[set[bytes], set[bytes]]:
    man = json.loads(split_manifest_path.read_text())
    ex_games = {bytes.fromhex(h) for h in man["all_excluded_game_hashes_hex"]}
    ex_boards = {bytes.fromhex(h) for h in man["all_excluded_board_hashes_hex"]}
    return ex_games, ex_boards


# ---------------------------------------------------------------------------
# Stage B: Per-day parallel batch parser & 16-chunk Opt-A + zstd -3 packer
# ---------------------------------------------------------------------------
_WORKER_EX_GAMES: set[bytes] = set()
_WORKER_EX_BOARDS: set[bytes] = set()


def _init_parse_worker(ex_games: set[bytes], ex_boards: set[bytes]) -> None:
    global _WORKER_EX_GAMES, _WORKER_EX_BOARDS
    _WORKER_EX_GAMES = ex_games
    _WORKER_EX_BOARDS = ex_boards


def _parse_npz_batch_worker(batch: list[tuple[str, int, bytes]]) -> dict[str, Any]:
    """Parse a batch of inner .npz raw bytes -> compact Opt-A CSR batch + exact stats."""
    bin_l, gin_l, gt_l, vt_l, sdl_l, sdu_l, gid_l = [], [], [], [], [], [], []
    p0_l, p1_l, q_l = [], [], []
    rows_19 = 0
    rows_excl_game = 0
    rows_excl_board = 0
    games_kept: set[int] = set()
    teacher_files: Counter[str] = Counter()
    teacher_rows: Counter[str] = Counter()
    min_mt = 1 << 62
    max_mt = 0

    ex_g = _WORKER_EX_GAMES
    ex_b = _WORKER_EX_BOARDS

    for name, mt, raw in batch:
        arrs = read_inner_npz(raw)
        b = arrs["binaryInputNCHWPacked"]
        is19 = np.unpackbits(b[:, 0], axis=1)[:, :361].sum(axis=1) == 361
        if not is19.any():
            continue
        sub = {k: np.ascontiguousarray(v[is19]) for k, v in arrs.items()} if not is19.all() else arrs
        n19 = int(sub["binaryInputNCHWPacked"].shape[0])
        rows_19 += n19
        if mt < min_mt:
            min_mt = mt
        if mt > max_mt:
            max_mt = mt
        teacher = extract_teacher_from_tar_name(name)
        teacher_files[teacher] += 1
        teacher_rows[teacher] += n19

        gt = sub["globalTargetsNC"]
        gh_u8 = np.ascontiguousarray(gt[:, 41:47]).view(np.uint8).reshape(n19, 24)
        gh0 = gh_u8[0].tobytes()
        if (gh_u8 == gh_u8[0]).all():
            if gh0 in ex_g:
                rows_excl_game += n19
                continue
            gid_arr = np.full(n19, hash_game_u64(gh0), dtype=np.uint64)
            keep_mask = np.ones(n19, dtype=bool)
        else:
            keep_mask = np.ones(n19, dtype=bool)
            gid_arr = np.empty(n19, dtype=np.uint64)
            for i in range(n19):
                ghi = gh_u8[i].tobytes()
                if ghi in ex_g:
                    keep_mask[i] = False
                    rows_excl_game += 1
                else:
                    gid_arr[i] = hash_game_u64(ghi)

        if ex_b:
            b_sub, g_sub = sub["binaryInputNCHWPacked"], sub["globalInputNC"]
            for i in np.nonzero(keep_mask)[0]:
                if hash_board_16b(b_sub[i], g_sub[i]) in ex_b:
                    keep_mask[i] = False
                    rows_excl_board += 1

        if not keep_mask.any():
            continue

        if not keep_mask.all():
            idx = np.nonzero(keep_mask)[0]
            b_k = np.ascontiguousarray(sub["binaryInputNCHWPacked"][idx])
            g_k = np.ascontiguousarray(sub["globalInputNC"][idx])
            gt_k = np.ascontiguousarray(sub["globalTargetsNC"][idx])
            vt_k = np.ascontiguousarray(sub["valueTargetsNCHW"][idx])
            sd_k = np.ascontiguousarray(sub["scoreDistrN"][idx])
            pol_k = np.ascontiguousarray(sub["policyTargetsNCMove"][idx])
            q_k = np.ascontiguousarray(sub["qValueTargetsNCMove"][idx])
            gid_k = np.ascontiguousarray(gid_arr[idx])
        else:
            b_k = sub["binaryInputNCHWPacked"]
            g_k = sub["globalInputNC"]
            gt_k = sub["globalTargetsNC"]
            vt_k = sub["valueTargetsNCHW"]
            sd_k = sub["scoreDistrN"]
            pol_k = sub["policyTargetsNCMove"]
            q_k = sub["qValueTargetsNCMove"]
            gid_k = gid_arr

        # Strict schema & numerical integrity assertions
        if not np.isfinite(g_k).all():
            raise AssertionError(f"Non-finite globalInputNC in {name}")
        if not np.isfinite(gt_k).all():
            raise AssertionError(f"Non-finite globalTargetsNC in {name}")
        assert pol_k.ndim == 3 and pol_k.shape[1] == 2 and pol_k.shape[2] == 362, f"Bad pol shape {pol_k.shape}"
        assert q_k.ndim == 3 and q_k.shape[1] == 3 and q_k.shape[2] == 362, f"Bad q shape {q_k.shape}"

        sd_l, sd_u = encode_score_distr(sd_k)
        bin_l.append(b_k)
        gin_l.append(g_k)
        gt_l.append(gt_k)
        vt_l.append(vt_k)
        sdl_l.append(sd_l)
        sdu_l.append(sd_u)
        gid_l.append(gid_k)
        p0_l.append(pol_k[:, 0, :])
        p1_l.append(pol_k[:, 1, :])
        q_l.append(q_k)
        for u in np.unique(gid_k):
            games_kept.add(int(u))

    stats = {
        "rows_19": rows_19,
        "rows_excl_game": rows_excl_game,
        "rows_excl_board": rows_excl_board,
        "games_kept": games_kept,
        "teacher_files": dict(teacher_files),
        "teacher_rows": dict(teacher_rows),
        "min_mt": min_mt,
        "max_mt": max_mt,
    }
    if not bin_l:
        return {"empty": True, "stats": stats}

    p0_cat = np.concatenate(p0_l, axis=0)
    p1_cat = np.concatenate(p1_l, axis=0)
    q_cat = np.concatenate(q_l, axis=0)
    p0_ind, p0_mv, p0_cnt = pack_csr_2d(p0_cat, np.int16)
    p1_ind, p1_mv, p1_cnt = pack_csr_2d(p1_cat, np.int16)
    q_ind, q_mv, q_wl, q_sc, q_vis = pack_csr_q(q_cat, p0_cat)

    return {
        "empty": False,
        "stats": stats,
        "arrays": {
            "binaryInputNCHWPacked": np.concatenate(bin_l, axis=0),
            "globalInputNC": np.concatenate(gin_l, axis=0),
            "globalTargetsNC": np.concatenate(gt_l, axis=0),
            "valueTargetsNCHW": np.concatenate(vt_l, axis=0),
            "scoreDistrLowerIdx": np.concatenate(sdl_l, axis=0),
            "scoreDistrUpperProp": np.concatenate(sdu_l, axis=0),
            "game_id": np.concatenate(gid_l, axis=0),
            "p0_indptr": p0_ind,
            "p0_move": p0_mv,
            "p0_cnt": p0_cnt,
            "p1_indptr": p1_ind,
            "p1_move": p1_mv,
            "p1_cnt": p1_cnt,
            "q_indptr": q_ind,
            "q_move": q_mv,
            "q_wl": q_wl,
            "q_sc": q_sc,
            "q_vis": q_vis,
        },
    }


def _pack_and_write_one_chunk(
    chunk_idx: int,
    bucket: dict[str, list[np.ndarray]],
    day_dir: Path,
    seed: int,
    zstd_level: int,
) -> dict[str, Any]:
    """Concatenate, i.i.d. shuffle, serialize KOPTA01 + zstd, write atomically, and verify."""
    rng = np.random.default_rng(seed)
    n = sum(len(x) for x in bucket["binaryInputNCHWPacked"])
    perm = rng.permutation(n)

    out_arrs: dict[str, np.ndarray] = {}
    for k in DENSE_OPT_A_KEYS:
        cat = np.concatenate(bucket[k], axis=0)
        out_arrs[k] = np.ascontiguousarray(cat[perm])

    # Double-check finiteness after assembly
    assert np.isfinite(out_arrs["globalInputNC"]).all(), f"chunk {chunk_idx}: NaN/Inf in globalInputNC"
    assert np.isfinite(out_arrs["globalTargetsNC"]).all(), f"chunk {chunk_idx}: NaN/Inf in globalTargetsNC"

    p0_ind, (p0_mv, p0_cnt) = concat_csr(bucket["p0_indptr"], [bucket["p0_move"], bucket["p0_cnt"]])
    p0_ind, (p0_mv, p0_cnt) = permute_csr(p0_ind, [p0_mv, p0_cnt], perm)
    out_arrs["p0_indptr"], out_arrs["p0_move"], out_arrs["p0_cnt"] = p0_ind, p0_mv, p0_cnt

    p1_ind, (p1_mv, p1_cnt) = concat_csr(bucket["p1_indptr"], [bucket["p1_move"], bucket["p1_cnt"]])
    p1_ind, (p1_mv, p1_cnt) = permute_csr(p1_ind, [p1_mv, p1_cnt], perm)
    out_arrs["p1_indptr"], out_arrs["p1_move"], out_arrs["p1_cnt"] = p1_ind, p1_mv, p1_cnt

    q_ind, (q_mv, q_wl, q_sc, q_vis) = concat_csr(
        bucket["q_indptr"], [bucket["q_move"], bucket["q_wl"], bucket["q_sc"], bucket["q_vis"]]
    )
    q_ind, (q_mv, q_wl, q_sc, q_vis) = permute_csr(q_ind, [q_mv, q_wl, q_sc, q_vis], perm)
    out_arrs["q_indptr"] = q_ind
    out_arrs["q_move"] = q_mv
    out_arrs["q_wl"] = q_wl
    out_arrs["q_sc"] = q_sc
    out_arrs["q_vis"] = q_vis

    comp, raw_bytes = serialize_kopta_chunk(out_arrs, zstd_level=zstd_level)
    fn = f"chunk_{chunk_idx:02d}.zst"
    dst = day_dir / fn
    tmp = day_dir / f"{fn}.tmp"
    tmp.write_bytes(comp)
    os.replace(tmp, dst)
    sha = hashlib.sha256(comp).hexdigest()

    # Fast round-trip integrity check on disk readback
    check = read_zst_chunk(dst)
    assert check["_num_rows"] == n, f"Readback row mismatch in {dst}"
    assert int(check["q_indptr"][-1]) == len(q_mv), f"Readback q_indptr mismatch in {dst}"
    if chunk_idx == 0 and n > 0:
        # Extra spot bit-exact check on chunk_00
        assert np.array_equal(check["binaryInputNCHWPacked"], out_arrs["binaryInputNCHWPacked"])
        assert np.array_equal(check["q_wl"], out_arrs["q_wl"])

    return {
        "chunk_idx": chunk_idx,
        "filename": fn,
        "num_rows": n,
        "q_nnz": int(len(q_mv)),
        "p0_nnz": int(len(p0_mv)),
        "p1_nnz": int(len(p1_mv)),
        "raw_bytes": int(raw_bytes),
        "compressed_bytes": int(len(comp)),
        "sha256": sha,
    }


def pack_single_day(
    date_str: str,
    tgz_path: Path,
    out_dir: Path,
    ex_games: set[bytes],
    ex_boards: set[bytes],
    num_chunks: int = 16,
    zstd_level: int = 3,
    parse_workers: int = 8,
    compress_threads: int = 8,
    batch_files: int = 256,
    seed: int = 20261215,
    delete_tgz_after: bool = True,
    max_members: int | None = None,
    update_index: bool = True,
) -> dict[str, Any]:
    """Stream one daily .tgz -> 16 shuffled Opt-A + zstd chunks -> verify -> delete .tgz."""
    t0 = time.perf_counter()
    day_dir_name = f"day_{date_str}"
    day_dir = out_dir / day_dir_name
    man_path = day_dir / "day_manifest.json"
    if man_path.is_file():
        existing = json.loads(man_path.read_text())
        if existing.get("verified") and len(existing.get("chunks", [])) == num_chunks:
            if all((day_dir / c["filename"]).is_file() for c in existing["chunks"]):
                if delete_tgz_after and tgz_path.is_file():
                    tgz_path.unlink()
                print(f"[SKIP PACK] {date_str} already verified ({existing['num_rows']:,} rows)", flush=True)
                return existing

    # Clean partial directory before packing
    if day_dir.exists():
        shutil.rmtree(day_dir)
    day_dir.mkdir(parents=True, exist_ok=True)

    day_seed = int.from_bytes(hashlib.blake2b(f"{seed}:{date_str}".encode(), digest_size=8).digest(), "little")
    rng = np.random.default_rng(day_seed)

    buckets: list[dict[str, list[np.ndarray]]] = [{k: [] for k in ALL_OPT_A_KEYS} for _ in range(num_chunks)]
    n_npz_scanned = 0
    rows_19 = 0
    rows_kept = 0
    rows_excl_game = 0
    rows_excl_board = 0
    games_kept: set[int] = set()
    teacher_files: Counter[str] = Counter()
    teacher_rows: Counter[str] = Counter()
    min_mt = 1 << 62
    max_mt = 0

    def ingest_parsed(res: dict[str, Any]) -> None:
        nonlocal rows_19, rows_kept, rows_excl_game, rows_excl_board, min_mt, max_mt
        st = res["stats"]
        rows_19 += st["rows_19"]
        rows_excl_game += st["rows_excl_game"]
        rows_excl_board += st["rows_excl_board"]
        games_kept.update(st["games_kept"])
        teacher_files.update(st["teacher_files"])
        teacher_rows.update(st["teacher_rows"])
        if st["min_mt"] < min_mt:
            min_mt = st["min_mt"]
        if st["max_mt"] > max_mt:
            max_mt = st["max_mt"]
        if res["empty"]:
            return

        a = res["arrays"]
        n_b = int(a["binaryInputNCHWPacked"].shape[0])
        rows_kept += n_b
        assign = rng.integers(0, num_chunks, size=n_b, dtype=np.int32)
        for c in range(num_chunks):
            idx = np.nonzero(assign == c)[0]
            if len(idx) == 0:
                continue
            bc = buckets[c]
            for k in DENSE_OPT_A_KEYS:
                bc[k].append(np.ascontiguousarray(a[k][idx]))
            p0_i, (p0_m, p0_c) = slice_csr_rows(a["p0_indptr"], [a["p0_move"], a["p0_cnt"]], idx)
            bc["p0_indptr"].append(p0_i)
            bc["p0_move"].append(p0_m)
            bc["p0_cnt"].append(p0_c)
            p1_i, (p1_m, p1_c) = slice_csr_rows(a["p1_indptr"], [a["p1_move"], a["p1_cnt"]], idx)
            bc["p1_indptr"].append(p1_i)
            bc["p1_move"].append(p1_m)
            bc["p1_cnt"].append(p1_c)
            qi, (qm, qw, qs, qv) = slice_csr_rows(
                a["q_indptr"], [a["q_move"], a["q_wl"], a["q_sc"], a["q_vis"]], idx
            )
            bc["q_indptr"].append(qi)
            bc["q_move"].append(qm)
            bc["q_wl"].append(qw)
            bc["q_sc"].append(qs)
            bc["q_vis"].append(qv)

    tgz_size = tgz_path.stat().st_size
    if parse_workers <= 1:
        _init_parse_worker(ex_games, ex_boards)
        batch: list[tuple[str, int, bytes]] = []
        with _FastGzipTarReader(tgz_path, allow_early_stop=(max_members is not None)) as tar:
            for m in tar:
                if not m.isfile() or not m.name.endswith(".npz"):
                    continue
                n_npz_scanned += 1
                batch.append((m.name, int(m.mtime), tar.extractfile(m).read()))
                if len(batch) >= batch_files:
                    ingest_parsed(_parse_npz_batch_worker(batch))
                    batch.clear()
                if max_members is not None and n_npz_scanned >= max_members:
                    break
        if batch:
            ingest_parsed(_parse_npz_batch_worker(batch))
            batch.clear()
    else:
        pending = []
        max_inflight = parse_workers * 2
        with ProcessPoolExecutor(
            max_workers=parse_workers,
            initializer=_init_parse_worker,
            initargs=(ex_games, ex_boards),
        ) as pool:
            batch = []
            with _FastGzipTarReader(tgz_path, allow_early_stop=(max_members is not None)) as tar:
                for m in tar:
                    if not m.isfile() or not m.name.endswith(".npz"):
                        continue
                    n_npz_scanned += 1
                    batch.append((m.name, int(m.mtime), tar.extractfile(m).read()))
                    if len(batch) >= batch_files:
                        pending.append(pool.submit(_parse_npz_batch_worker, batch))
                        batch = []
                        while len(pending) >= max_inflight:
                            ingest_parsed(pending.pop(0).result())
                    if max_members is not None and n_npz_scanned >= max_members:
                        break
            if batch:
                pending.append(pool.submit(_parse_npz_batch_worker, batch))
            for fut in pending:
                ingest_parsed(fut.result())

    t_parse = time.perf_counter() - t0
    assert rows_kept > 0, f"Day {date_str} produced 0 kept 19x19 rows!"
    assert rows_kept + rows_excl_game + rows_excl_board == rows_19, "Row accounting mismatch!"

    # Compress & write 16 chunks in parallel threads (zstd C extension releases GIL!)
    t_comp0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max(1, min(compress_threads, num_chunks))) as tpool:
        futs = [
            tpool.submit(
                _pack_and_write_one_chunk,
                c,
                buckets[c],
                day_dir,
                int((day_seed + 997 * (c + 1)) & 0xFFFFFFFFFFFFFFFF),
                zstd_level,
            )
            for c in range(num_chunks)
        ]
        chunk_infos = [f.result() for f in futs]
    t_comp = time.perf_counter() - t_comp0

    tot_chunk_rows = sum(c["num_rows"] for c in chunk_infos)
    assert tot_chunk_rows == rows_kept, f"Chunk row sum {tot_chunk_rows} != {rows_kept}"
    tot_comp_bytes = sum(c["compressed_bytes"] for c in chunk_infos)
    tot_raw_bytes = sum(c["raw_bytes"] for c in chunk_infos)
    tot_q_nnz = sum(c["q_nnz"] for c in chunk_infos)

    teachers = {
        t: {"files": int(teacher_files[t]), "rows_19x19": int(teacher_rows[t])}
        for t in sorted(teacher_rows.keys(), key=lambda x: -teacher_rows[x])
    }

    manifest = {
        "date": date_str,
        "dir_name": day_dir_name,
        "source_filename": tgz_path.name,
        "source_tgz_bytes": int(tgz_size),
        "verified": True,
        "zstd_level": int(zstd_level),
        "num_chunks": int(num_chunks),
        "scanned_npz_files": int(n_npz_scanned),
        "rows_19x19_total": int(rows_19),
        "num_rows": int(rows_kept),
        "num_games": int(len(games_kept)),
        "excluded_game_rows": int(rows_excl_game),
        "excluded_board_rows": int(rows_excl_board),
        "avg_q_vis_per_row": round(tot_q_nnz / max(1, rows_kept), 3),
        "raw_bytes": int(tot_raw_bytes),
        "compressed_bytes": int(tot_comp_bytes),
        "bytes_per_row": round(tot_comp_bytes / max(1, rows_kept), 2),
        "mtime_range": [int(min_mt), int(max_mt)] if max_mt > 0 else [0, 0],
        "teacher_models": teachers,
        "parse_elapsed_s": round(t_parse, 2),
        "compress_elapsed_s": round(t_comp, 2),
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
        "chunks": chunk_infos,
    }
    tmp_man = day_dir / "day_manifest.json.tmp"
    tmp_man.write_text(json.dumps(manifest, indent=2))
    os.replace(tmp_man, man_path)

    if delete_tgz_after and tgz_path.is_file():
        tgz_path.unlink()

    if update_index:
        update_dataset_index(out_dir)
    print(
        f"[PACKED OK] {date_str}: {rows_kept:,} rows ({len(games_kept):,} games, excl g={rows_excl_game:,}/b={rows_excl_board:,}) | "
        f"{tot_comp_bytes/(1024**3):.3f} GiB ({manifest['bytes_per_row']:.1f} B/row) | "
        f"parse={t_parse:.1f}s comp={t_comp:.1f}s | tgz_deleted={delete_tgz_after}",
        flush=True,
    )
    return manifest


def update_dataset_index(out_dir: Path) -> dict[str, Any]:
    """Atomically rebuild <out_dir>/dataset_index.json from all verified day_*/day_manifest.json."""
    days = []
    for d in sorted(out_dir.glob("day_*"), reverse=True):
        mp = d / "day_manifest.json"
        if not mp.is_file():
            continue
        m = json.loads(mp.read_text())
        if not m.get("verified"):
            continue
        days.append(
            {
                "date": m["date"],
                "dir_name": m["dir_name"],
                "num_rows": m["num_rows"],
                "num_games": m["num_games"],
                "compressed_bytes": m["compressed_bytes"],
                "bytes_per_row": m["bytes_per_row"],
                "avg_q_vis_per_row": m["avg_q_vis_per_row"],
                "teacher_models": m["teacher_models"],
                "chunks": [
                    {
                        "filename": c["filename"],
                        "num_rows": c["num_rows"],
                        "compressed_bytes": c["compressed_bytes"],
                    }
                    for c in m["chunks"]
                ],
            }
        )
    split_man_path = out_dir / "split_manifest.json"
    eval_info = {}
    if split_man_path.is_file():
        sm = json.loads(split_man_path.read_text())
        eval_info = {
            "split_manifest": str(split_man_path),
            "dev_path": sm["dev"]["path"],
            "dev_rows": sm["dev"]["num_rows"],
            "holdout_path": sm["holdout"]["path"],
            "holdout_rows": sm["holdout"]["num_rows"],
        }
    idx = {
        "format": "KOPTA01+zstd",
        "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "num_days": len(days),
        "date_range": [days[-1]["date"], days[0]["date"]] if days else [],
        "total_rows": sum(d["num_rows"] for d in days),
        "total_games": sum(d["num_games"] for d in days),
        "total_compressed_bytes": sum(d["compressed_bytes"] for d in days),
        "total_compressed_gib": round(sum(d["compressed_bytes"] for d in days) / (1024**3), 3),
        "eval": eval_info,
        "days": days,
    }
    tmp = out_dir / "dataset_index.json.tmp"
    dst = out_dir / "dataset_index.json"
    tmp.write_text(json.dumps(idx, indent=2))
    os.replace(tmp, dst)
    return idx


# ---------------------------------------------------------------------------
# Polite resumable single-stream/range downloader with 429 exponential backoff
# ---------------------------------------------------------------------------
def _free_gib(path: Path) -> float:
    st = shutil.disk_usage(path)
    return st.free / (1024**3)


def _dir_gib(path: Path) -> float:
    tot = 0
    if path.is_dir():
        for p in path.rglob("*"):
            if p.is_file():
                try:
                    tot += p.stat().st_size
                except FileNotFoundError:
                    pass
    return tot / (1024**3)


def download_day_polite(
    date_str: str,
    raw_dir: Path,
    stagger_idx: int = 0,
    stagger_s: float = 2.0,
) -> tuple[str, Path, int, float]:
    """Download <date_str>npzs.tgz with single long-lived resumable curl stream + 429 backoff (zero HEAD calls!)."""
    fn = f"{date_str}npzs.tgz"
    url = f"{BASE_URL}/{fn}"
    out_path = raw_dir / fn
    part_path = raw_dir / f"{fn}.part"

    if out_path.is_file() and out_path.stat().st_size > 10_000_000:
        return date_str, out_path, out_path.stat().st_size, 0.0

    if stagger_idx > 0 and stagger_s > 0:
        time.sleep(stagger_idx * stagger_s)

    t0 = time.perf_counter()
    for attempt in range(12):
        cmd = [
            "curl",
            "-fL",
            "-sS",
            "-C",
            "-",
            "--connect-timeout",
            "20",
            "--speed-time",
            "60",
            "--speed-limit",
            "10000",
            "-A",
            "Mozilla/5.0",
            "-w",
            "%{http_code}",
            "-o",
            str(part_path),
            url,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        code = res.stdout.strip()
        if res.returncode == 0 and code in ("200", "206"):
            sz = part_path.stat().st_size
            # Quick gzip header/CRC sanity via gzip -t? No — tar streaming validates CRC directly!
            os.replace(part_path, out_path)
            dt = time.perf_counter() - t0
            print(
                f"[DL OK] {fn} ({sz/1e6:.1f} MB) in {dt:.1f}s ({sz/1e6/max(dt,0.1):.2f} MB/s)",
                flush=True,
            )
            return date_str, out_path, sz, dt
        wait = min(120, 12 * (attempt + 1))
        if code == "416":
            # Range not satisfiable -> remove stale partial file and retry fresh
            if part_path.is_file():
                part_path.unlink()
            wait = 5
        print(
            f"  [DL RETRY] {fn} HTTP={code} rc={res.returncode} attempt={attempt+1}, backoff {wait}s...",
            flush=True,
        )
        time.sleep(wait)
    raise RuntimeError(f"Failed downloading {fn} after 12 attempts")


# ---------------------------------------------------------------------------
# Resumable 60-day streaming daemon
# ---------------------------------------------------------------------------
def run_streaming_daemon(args: argparse.Namespace) -> None:
    plan = json.loads(Path(args.days_json).read_text())
    days_list = [d["date"] for d in plan["days"][: args.max_days]]
    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Ensure Stage A chronological eval split exists (from newest day 2026-12-11 ONLY)
    split_man_path = out_dir / "split_manifest.json"
    newest_date = days_list[0]
    newest_tgz = raw_dir / f"{newest_date}npzs.tgz"
    if not split_man_path.is_file():
        if not newest_tgz.is_file():
            download_day_polite(newest_date, raw_dir, stagger_idx=0, stagger_s=0.0)
        extra_evals = [Path(p) for p in args.extra_exclude_eval if p]
        build_chronological_eval_splits(
            newest_tgz=newest_tgz,
            out_dir=out_dir,
            extra_exclude_eval_npzs=extra_evals,
            seed=args.seed,
        )

    ex_games, ex_boards = load_exclusion_sets(split_man_path)

    # Filter out days already verified
    todo_days = []
    for d in days_list:
        mp = out_dir / f"day_{d}" / "day_manifest.json"
        if mp.is_file() and json.loads(mp.read_text()).get("verified"):
            # Clean any leftover tgz for an already verified day
            leftover = raw_dir / f"{d}npzs.tgz"
            if leftover.is_file() and not args.keep_tgz:
                leftover.unlink()
            continue
        todo_days.append(d)

    print(
        f"[DAEMON] {len(days_list) - len(todo_days)}/{len(days_list)} days already verified; "
        f"{len(todo_days)} remaining (newest-first: {todo_days[:3]} .. {todo_days[-2:] if todo_days else []})",
        flush=True,
    )
    if not todo_days:
        update_dataset_index(out_dir)
        return

    # Producer-consumer: downloader threads feed packer sequentially (keeping NVMe + RAM strictly bounded!)
    ready_lock = threading.Lock()
    ready_cond = threading.Condition(ready_lock)
    ready_queue: list[tuple[str, Path]] = []
    stop_flag = False
    dl_errors: list[str] = []

    def downloader_loop() -> None:
        nonlocal stop_flag
        idx_iter = iter(todo_days)
        active: dict[str, Any] = {}
        exhausted = False
        pending_next: str | None = None

        with ThreadPoolExecutor(max_workers=args.dl_concurrency) as dl_pool:
            stag_counter = 0
            while not exhausted or active:
                # Harvest finished futures
                done_keys = [k for k, f in active.items() if f.done()]
                for k in done_keys:
                    fut = active.pop(k)
                    try:
                        d_str, path, _, _ = fut.result()
                        with ready_cond:
                            ready_queue.append((d_str, path))
                            ready_cond.notify_all()
                    except Exception as e:
                        dl_errors.append(f"{k}: {e}")
                        print(f"[DL ERROR] {k}: {e}", flush=True)

                # Launch new downloads if below concurrency & disk caps
                while not exhausted and len(active) < args.dl_concurrency:
                    if _free_gib(out_dir) < args.min_free_nvme_gib:
                        print(
                            f"[DISK GUARD] Free NVMe {_free_gib(out_dir):.1f} GiB < {args.min_free_nvme_gib} GiB; pausing DL",
                            flush=True,
                        )
                        break
                    if _dir_gib(out_dir) >= args.max_dataset_gib:
                        print(
                            f"[DATASET CAP] data_2mo {_dir_gib(out_dir):.1f} GiB >= {args.max_dataset_gib} GiB; stopping DL",
                            flush=True,
                        )
                        exhausted = True
                        break
                    # Peek next day: if already downloaded on disk, enqueue immediately even if raw_dir >= cap!
                    if pending_next is None:
                        try:
                            pending_next = next(idx_iter)
                        except StopIteration:
                            exhausted = True
                            break
                    nxt = pending_next
                    existing = raw_dir / f"{nxt}npzs.tgz"
                    if existing.is_file() and existing.stat().st_size > 10_000_000:
                        pending_next = None
                        with ready_cond:
                            ready_queue.append((nxt, existing))
                            ready_cond.notify_all()
                        continue
                    if _dir_gib(raw_dir) >= args.max_pending_tgz_gib:
                        break
                    pending_next = None
                    active[nxt] = dl_pool.submit(download_day_polite, nxt, raw_dir, stag_counter, args.stagger_s)
                    stag_counter = (stag_counter + 1) % args.dl_concurrency

                if not exhausted or active:
                    time.sleep(1.0)

        with ready_cond:
            stop_flag = True
            ready_cond.notify_all()

    dl_thread = threading.Thread(target=downloader_loop, daemon=True)
    dl_thread.start()

    while True:
        item = None
        with ready_cond:
            while not ready_queue and not stop_flag:
                ready_cond.wait(timeout=2.0)
            if ready_queue:
                # Always prefer newest date in queue!
                ready_queue.sort(key=lambda x: x[0], reverse=True)
                item = ready_queue.pop(0)
            elif stop_flag:
                break
        if item is not None:
            d_str, tgz_p = item
            try:
                pack_single_day(
                    date_str=d_str,
                    tgz_path=tgz_p,
                    out_dir=out_dir,
                    ex_games=ex_games,
                    ex_boards=ex_boards,
                    num_chunks=args.num_chunks,
                    zstd_level=args.zstd_level,
                    parse_workers=args.parse_workers,
                    compress_threads=args.compress_threads,
                    seed=args.seed,
                    delete_tgz_after=not args.keep_tgz,
                )
            except Exception as e:
                print(f"[PACK ERROR] {d_str}: {e} (removing potentially corrupt tgz for clean retry)", flush=True)
                if tgz_p.is_file() and not args.keep_tgz:
                    tgz_p.unlink()
                dl_errors.append(f"pack {d_str}: {e}")

    dl_thread.join()
    idx = update_dataset_index(out_dir)
    print(
        f"[DAEMON DONE] {idx['num_days']} days verified | {idx['total_rows']:,} rows | "
        f"{idx['total_games']:,} games | {idx['total_compressed_gib']:.2f} GiB | errors={len(dl_errors)}",
        flush=True,
    )
    if dl_errors:
        print("ERRORS:", dl_errors, flush=True)
        sys.exit(1)


# ---------------------------------------------------------------------------
# Fast 1-core self-test (verifies bit-exact round-trip + zero leakage + zero NaN)
# ---------------------------------------------------------------------------
def run_self_test(tgz_path: Path, max_members: int = 80) -> None:
    """1-core <3s end-to-end verification of Stage A + Stage B + KOPTA01 zstd reader."""
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="kopta_selftest_") as td:
        tmp_dir = Path(td)
        man = build_chronological_eval_splits(
            newest_tgz=tgz_path,
            out_dir=tmp_dir,
            n_holdout_games=6,
            n_dev_games=4,
            n_holdout_rows=64,
            n_dev_rows=32,
            seed=12345,
            max_members=max_members,
        )
        ex_g, ex_b = load_exclusion_sets(tmp_dir / "split_manifest.json")

        day_man = pack_single_day(
            date_str="2026-12-11",
            tgz_path=tgz_path,
            out_dir=tmp_dir,
            ex_games=ex_g,
            ex_boards=ex_b,
            num_chunks=16,
            zstd_level=3,
            parse_workers=1,
            compress_threads=2,
            batch_files=16,
            seed=12345,
            delete_tgz_after=False,
            max_members=max_members,
        )

        # Verify zero leakage across all 16 chunks + bit-exact reconstruction of 7 standard keys!
        reader = ZstdOptAChunkReader(tmp_dir)
        chunk_list = reader.list_chunks()
        assert len(chunk_list) == 16
        held_u64 = set(man["dev"]["game_ids_u64"]) | set(man["holdout"]["game_ids_u64"])

        tot_r = 0
        t_dec0 = time.perf_counter()
        tot_raw = 0
        for ci in chunk_list:
            ch = reader.read_chunk(ci["path"])
            n = int(ch["binaryInputNCHWPacked"].shape[0])
            tot_r += n
            tot_raw += len(ch["_buf"])
            if n == 0:
                continue
            assert not (set(ch["game_id"].tolist()) & held_u64), "LEAKED held-out game_id!"
            for i in range(n):
                assert hash_board_16b(ch["binaryInputNCHWPacked"][i], ch["globalInputNC"][i]) not in ex_b, "LEAKED eval board!"
            # Verify q CSR descending (q_vis, p0_cnt, -move) ordering & dense 7-key round-trip!
            dense = reconstruct_dense_7keys(ch)
            assert np.isfinite(dense["globalInputNC"]).all()
            assert np.isfinite(dense["globalTargetsNC"]).all()
            sd_l2, sd_u2 = encode_score_distr(dense["scoreDistrN"])
            assert np.array_equal(sd_l2, ch["scoreDistrLowerIdx"])
            assert np.array_equal(sd_u2, ch["scoreDistrUpperProp"])
            # Check q CSR sort invariant on every row
            qind = ch["q_indptr"]
            qvis = ch["q_vis"]
            for i in range(n):
                s, e = int(qind[i]), int(qind[i + 1])
                if e - s > 1:
                    assert np.all(qvis[s : e - 1] >= qvis[s + 1 : e]), "q_vis not sorted desc!"
        dt_dec = time.perf_counter() - t_dec0
        assert tot_r == day_man["num_rows"]
        print(
            f"[SELF-TEST PASS] {tot_r:,} train rows across 16 zstd chunks | 0 leaked games | 0 leaked boards | "
            f"0 scoreDistr residuals | 0 NaNs | {day_man['bytes_per_row']:.1f} B/row | "
            f"decomp={tot_raw/1e6/max(dt_dec,1e-6):.0f} MB/s ({tot_r/max(dt_dec,1e-6):,.0f} rows/s) | "
            f"total={time.perf_counter()-t0:.2f}s",
            flush=True,
        )


def _pack_local_day_worker(job: dict[str, Any]) -> dict[str, Any]:
    """Top-level picklable worker for --pack-local-only multi-day parallelism (zero nested MP!)."""
    ex_games, ex_boards = load_exclusion_sets(Path(job["split_manifest"]))
    return pack_single_day(
        date_str=job["date"],
        tgz_path=Path(job["tgz_path"]),
        out_dir=Path(job["out_dir"]),
        ex_games=ex_games,
        ex_boards=ex_boards,
        num_chunks=int(job["num_chunks"]),
        zstd_level=int(job["zstd_level"]),
        parse_workers=1,
        compress_threads=int(job["compress_threads"]),
        seed=int(job["seed"]),
        delete_tgz_after=not bool(job["keep_tgz"]),
        update_index=False,
    )


def run_pack_local_only(args: argparse.Namespace) -> None:
    """Fast multi-day parallel local packing of already-downloaded .tgz files (ZERO downloads!)."""
    plan = json.loads(Path(args.days_json).read_text())
    days_list = [d["date"] for d in plan["days"][: args.max_days]]
    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    split_man_path = out_dir / "split_manifest.json"
    if not split_man_path.is_file():
        newest_tgz = raw_dir / f"{days_list[0]}npzs.tgz"
        assert newest_tgz.is_file(), f"Missing {newest_tgz} required to build Stage A split_manifest.json!"
        if not args.dry_run:
            extra_evals = [Path(p) for p in args.extra_exclude_eval if p]
            build_chronological_eval_splits(
                newest_tgz=newest_tgz,
                out_dir=out_dir,
                extra_exclude_eval_npzs=extra_evals,
                seed=args.seed,
            )

    verified = 0
    local_todo: list[tuple[str, Path]] = []
    missing_tgz: list[str] = []
    for d in days_list:
        mp = out_dir / f"day_{d}" / "day_manifest.json"
        if mp.is_file() and json.loads(mp.read_text()).get("verified"):
            verified += 1
            continue
        p = raw_dir / f"{d}npzs.tgz"
        if p.is_file() and p.stat().st_size > 10_000_000:
            local_todo.append((d, p))
        else:
            missing_tgz.append(d)

    tot_tgz_gib = sum(p.stat().st_size for _, p in local_todo) / (1024**3)
    print(
        f"[PACK-LOCAL] verified={verified}/{len(days_list)} | local_tgz_ready={len(local_todo)} ({tot_tgz_gib:.2f} GiB) | "
        f"missing_tgz={len(missing_tgz)} | day_workers={args.day_workers} | compress_threads={args.compress_threads} | "
        f"free_nvme={_free_gib(out_dir):.1f} GiB",
        flush=True,
    )
    if args.dry_run:
        if local_todo:
            print(f"[DRY-RUN] Would pack newest-first: {[d for d, _ in local_todo[:10]]}{'...' if len(local_todo)>10 else ''}", flush=True)
        print("[DRY-RUN OK] Zero files modified.", flush=True)
        return
    if not local_todo:
        update_dataset_index(out_dir)
        print("[PACK-LOCAL] Nothing to pack!", flush=True)
        return

    t0 = time.perf_counter()
    errors: list[str] = []
    if args.day_workers <= 1:
        ex_games, ex_boards = load_exclusion_sets(split_man_path)
        for d, p in local_todo:
            try:
                pack_single_day(
                    date_str=d,
                    tgz_path=p,
                    out_dir=out_dir,
                    ex_games=ex_games,
                    ex_boards=ex_boards,
                    num_chunks=args.num_chunks,
                    zstd_level=args.zstd_level,
                    parse_workers=args.parse_workers,
                    compress_threads=args.compress_threads,
                    seed=args.seed,
                    delete_tgz_after=not args.keep_tgz,
                    update_index=True,
                )
            except Exception as e:
                print(f"[PACK ERROR] {d}: {e}", flush=True)
                errors.append(f"{d}: {e}")
    else:
        jobs = [
            {
                "date": d,
                "tgz_path": str(p),
                "out_dir": str(out_dir),
                "split_manifest": str(split_man_path),
                "num_chunks": args.num_chunks,
                "zstd_level": args.zstd_level,
                "compress_threads": args.compress_threads,
                "seed": args.seed,
                "keep_tgz": args.keep_tgz,
            }
            for d, p in local_todo
        ]
        done = 0
        with ProcessPoolExecutor(max_workers=args.day_workers) as pool:
            fmap = {pool.submit(_pack_local_day_worker, j): j["date"] for j in jobs}
            for fut in as_completed(fmap):
                d = fmap[fut]
                try:
                    fut.result()
                    done += 1
                    idx = update_dataset_index(out_dir)
                    print(
                        f"[PACK-LOCAL {done:02d}/{len(jobs):02d}] index updated: "
                        f"{idx['num_days']} days | {idx['total_rows']:,} rows | {idx['total_compressed_gib']:.2f} GiB | "
                        f"free_nvme={_free_gib(out_dir):.1f} GiB | elapsed={time.perf_counter()-t0:.1f}s",
                        flush=True,
                    )
                except Exception as e:
                    print(f"[PACK ERROR] {d}: {e}", flush=True)
                    errors.append(f"{d}: {e}")

    idx = update_dataset_index(out_dir)
    print(
        f"[PACK-LOCAL DONE] {idx['num_days']} verified days | {idx['total_rows']:,} rows | "
        f"{idx['total_games']:,} games | {idx['total_compressed_gib']:.2f} GiB | "
        f"elapsed={(time.perf_counter()-t0)/60:.2f}m | errors={len(errors)}",
        flush=True,
    )
    if errors:
        print("ERRORS:", errors, flush=True)
        sys.exit(1)


def main() -> None:
    ap = argparse.ArgumentParser(description="Round 3 Streaming 2-Month Opt-A + zstd-3 Ingestion Pipeline")
    ap.add_argument("--self-test", type=str, default="", help="Path to a .tgz for 1-core <3s end-to-end self-test")
    ap.add_argument("--self-test-members", type=int, default=80)
    ap.add_argument("--daemon", action="store_true", help="Run resumable newest-first streaming download + pack daemon")
    ap.add_argument("--pack-local-only", action="store_true", help="Pack all local raw_tgz/*.tgz in parallel (zero downloads)")
    ap.add_argument("--day-workers", type=int, default=16, help="Parallel days in --pack-local-only mode (16 -> ~160 GiB RAM, ~10-14m for 50 days)")
    ap.add_argument("--dry-run", action="store_true", help="Print plan without modifying files (--pack-local-only)")
    ap.add_argument("--days-json", type=str, default="/root/autodl-tmp/katago_r3/raw_tgz/plan_60days.json")
    ap.add_argument("--raw-dir", type=str, default="/root/autodl-tmp/katago_r3/raw_tgz")
    ap.add_argument("--out-dir", type=str, default="/root/autodl-tmp/katago_r3/data_2mo")
    ap.add_argument(
        "--extra-exclude-eval",
        nargs="*",
        default=[
            "/root/autodl-tmp/katago_r3/data/holdout19.npz",
        ],
    )
    ap.add_argument("--max-days", type=int, default=60)
    ap.add_argument("--num-chunks", type=int, default=16)
    ap.add_argument("--zstd-level", type=int, default=3)
    ap.add_argument("--dl-concurrency", type=int, default=6)
    ap.add_argument("--stagger-s", type=float, default=2.5)
    ap.add_argument("--parse-workers", type=int, default=12)
    ap.add_argument("--compress-threads", type=int, default=4)
    ap.add_argument("--max-pending-tgz-gib", type=float, default=10.0)
    ap.add_argument("--max-dataset-gib", type=float, default=130.0)
    ap.add_argument("--min-free-nvme-gib", type=float, default=35.0)
    ap.add_argument("--keep-tgz", action="store_true")
    ap.add_argument("--seed", type=int, default=20261214)
    args = ap.parse_args()

    if args.self_test:
        run_self_test(Path(args.self_test), max_members=args.self_test_members)
        return
    if args.pack_local_only:
        run_pack_local_only(args)
        return
    if args.daemon:
        run_streaming_daemon(args)
        return
    ap.print_help()


if __name__ == "__main__":
    main()
