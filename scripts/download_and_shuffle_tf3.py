#!/usr/bin/env python3
"""Download, filter, audit, shuffle, and GCS-sync the complete KataGo tf3 dataset.

End-to-end Spot-safe pipeline for GCP (asia-south2):
  1. Discovers all daily `*npzs.tgz` archives on katagoarchive.org from --start-date
     through latest available (plus optional probe for recent unindexed days).
  2. Downloads politely (staggered curl with -C - resume & 429/5xx backoff), pulling
     from GCS first if already mirrored, and immediately mirroring finished `.tgz`
     files to `gs://<bucket>/raw_tgz/` so Spot preemption never loses completed days.
  3. Extracts ONLY `kata1-tf3-*` `.npz` files in parallel, preserving tar mtimes,
     recording exact row/file/teacher stats per day, and writing a KataGo `shuffle.py`
     `-summary-file` so shuffling starts in <2s without re-scanning 500k files.
  4. Holds out the newest `--holdout-games` files from the newest tf3 day strictly
     chronologically, producing leak-free 19x19 `eval/tf3_dev_8192.npz` and
     `eval/tf3_holdout_16384.npz` (standard 7-key KataGo `.npz` with qvalues), and
     excludes all held-out files from BOTH `train/` and `val/`.
  5. Runs official `python/shuffle.py` (all board sizes, q-values included) to build
     `val/` (1% MD5 split) and `train/` (99% MD5 split, wave-shuffled), plus
     consolidated `index.json` files for instant `train.py` startup.
  6. Uploads `shuffled_tf3_all/` (train, val, eval, manifests) to GCS.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import datetime
import io
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tarfile
import threading
import time
import urllib.request
import zipfile
from typing import Any

BASE_URL = "https://katagoarchive.org/kata1/trainingdata"
INDEX_URL = f"{BASE_URL}/index.html"
STANDARD_7_KEYS = (
    "binaryInputNCHWPacked",
    "globalInputNC",
    "policyTargetsNCMove",
    "globalTargetsNC",
    "scoreDistrN",
    "valueTargetsNCHW",
    "qValueTargetsNCMove",
)


def free_gib(path: Path) -> float:
    return shutil.disk_usage(path).free / (1024 ** 3)


def parse_size_gib(s: str) -> float:
    s = s.strip().upper()
    if s.endswith("T"):
        return float(s[:-1]) * 1024.0
    if s.endswith("G"):
        return float(s[:-1])
    if s.endswith("M"):
        return float(s[:-1]) / 1024.0
    if s.endswith("K"):
        return float(s[:-1]) / (1024.0 ** 2)
    return float(s) / (1024.0 ** 3)


def discover_archive_days(start_date: str, end_date: str | None, probe_after_latest: int = 3) -> list[dict[str, Any]]:
    req = urllib.request.Request(INDEX_URL, headers={"User-Agent": "Mozilla/5.0"})
    html = urllib.request.urlopen(req, timeout=30).read().decode("utf-8", "ignore")
    cleaned = html.replace("&nbsp;", " ")
    matches = re.findall(r"\[\s*([0-9.]+[KMGT]?)\]\s*<a href=\"\./(\d{4}-\d{2}-\d{2})npzs\.tgz\"", cleaned)
    if not matches:
        raise RuntimeError(f"Failed to parse any daily archives from {INDEX_URL}")

    days: list[dict[str, Any]] = []
    seen: set[str] = set()
    for sz_str, d in matches:
        if d < start_date:
            continue
        if end_date is not None and d > end_date:
            continue
        if d in seen:
            continue
        seen.add(d)
        days.append({
            "date": d,
            "filename": f"{d}npzs.tgz",
            "index_size_str": sz_str,
            "approx_gib": round(parse_size_gib(sz_str), 4),
        })

    # Politely probe up to `probe_after_latest` days beyond the last indexed day
    if days and probe_after_latest > 0 and end_date is None:
        last_d = datetime.date.fromisoformat(days[-1]["date"])
        for delta in range(1, probe_after_latest + 1):
            cand = (last_d + datetime.timedelta(days=delta)).isoformat()
            url = f"{BASE_URL}/{cand}npzs.tgz"
            p = subprocess.run(
                ["curl", "-sI", "--connect-timeout", "15", "-A", "Mozilla/5.0", url],
                capture_output=True,
                text=True,
            )
            lines = p.stdout.splitlines()
            if lines and len(lines[0].split()) >= 2 and lines[0].split()[1] == "200":
                cl = None
                for ln in lines:
                    if ln.lower().startswith("content-length:"):
                        try:
                            cl = int(ln.split(":", 1)[1].strip())
                        except ValueError:
                            cl = None
                if cl and cl > 50_000_000:
                    days.append({
                        "date": cand,
                        "filename": f"{cand}npzs.tgz",
                        "index_size_str": f"{cl/(1024**3):.2f}G",
                        "approx_gib": round(cl / (1024 ** 3), 4),
                    })
                    print(f"[DISCOVER] Found unindexed recent day {cand} ({cl/(1024**3):.2f} GiB)", flush=True)
            time.sleep(1.5)

    days.sort(key=lambda x: x["date"])
    return days


def gcs_list_filenames(gcs_prefix: str) -> set[str]:
    res = subprocess.run(
        ["gcloud", "storage", "ls", f"{gcs_prefix.rstrip('/')}/"],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        return set()
    out: set[str] = set()
    for ln in res.stdout.splitlines():
        ln = ln.strip()
        if ln and not ln.endswith("/"):
            out.add(os.path.basename(ln))
    return out


def fetch_exact_content_length(url: str) -> int | None:
    p = subprocess.run(
        ["curl", "-sI", "--connect-timeout", "15", "-A", "Mozilla/5.0", url],
        capture_output=True,
        text=True,
    )
    lines = p.stdout.splitlines()
    if lines and len(lines[0].split()) >= 2 and lines[0].split()[1] == "200":
        for ln in lines:
            if ln.lower().startswith("content-length:"):
                try:
                    return int(ln.split(":", 1)[1].strip())
                except ValueError:
                    return None
    return None


def download_all_days(
    days: list[dict[str, Any]],
    raw_dir: Path,
    extracted_dir: Path,
    gcs_raw_prefix: str | None,
    dl_concurrency: int,
    stagger_s: float,
    min_free_gib: float,
) -> list[str]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    gcs_existing = gcs_list_filenames(gcs_raw_prefix) if gcs_raw_prefix else set()
    if gcs_existing:
        print(f"[GCS] Found {len(gcs_existing)} raw .tgz files already mirrored in {gcs_raw_prefix}", flush=True)

    todo: list[dict[str, Any]] = []
    skipped_extracted = 0
    skipped_local = 0
    for dm in days:
        d = dm["date"]
        fn = dm["filename"]
        manifest_p = extracted_dir / d / "_day_manifest.json"
        if manifest_p.is_file():
            try:
                m = json.loads(manifest_p.read_text())
                if m.get("verified"):
                    skipped_extracted += 1
                    continue
            except Exception:
                pass
        tgz_p = raw_dir / fn
        min_ok = max(20_000_000, int(dm.get("approx_gib", 0.5) * 0.65 * (1024 ** 3)))
        if tgz_p.is_file() and tgz_p.stat().st_size >= min_ok:
            skipped_local += 1
            # Ensure mirrored to GCS if missing
            if gcs_raw_prefix and fn not in gcs_existing:
                subprocess.run(["gcloud", "storage", "cp", str(tgz_p), f"{gcs_raw_prefix.rstrip('/')}/{fn}"], check=False)
                gcs_existing.add(fn)
            continue
        todo.append(dm)

    print(
        f"[DOWNLOAD PLAN] total={len(days)} | verified_extracted={skipped_extracted} | "
        f"already_local_tgz={skipped_local} | to_download={len(todo)} | "
        f"approx_todo_gib={sum(x['approx_gib'] for x in todo):.1f} | free={free_gib(raw_dir):.1f} GiB",
        flush=True,
    )
    if not todo:
        return []

    upload_pool = ThreadPoolExecutor(max_workers=4) if gcs_raw_prefix else None
    upload_futures: list[Any] = []
    lock = threading.Lock()
    done_cnt = 0
    bytes_done = 0
    failed: list[str] = []
    t_start = time.perf_counter()

    def upload_to_gcs(local_p: Path, fn: str) -> None:
        assert gcs_raw_prefix is not None
        dst = f"{gcs_raw_prefix.rstrip('/')}/{fn}"
        res = subprocess.run(["gcloud", "storage", "cp", str(local_p), dst], capture_output=True, text=True)
        if res.returncode != 0:
            print(f"  [GCS WARN] failed uploading {fn}: {res.stderr.strip()[:200]}", flush=True)

    def download_one(idx_dm: tuple[int, dict[str, Any]]) -> None:
        nonlocal done_cnt, bytes_done
        idx, dm = idx_dm
        d = dm["date"]
        fn = dm["filename"]
        out_p = raw_dir / fn
        part_p = raw_dir / f"{fn}.part"
        min_ok = max(20_000_000, int(dm.get("approx_gib", 0.5) * 0.65 * (1024 ** 3)))

        if idx < dl_concurrency and stagger_s > 0:
            time.sleep(idx * stagger_s)

        if free_gib(raw_dir) < min_free_gib:
            with lock:
                failed.append(f"{d}:low_disk")
            return

        # Fast path: pull from same-region GCS mirror!
        if gcs_raw_prefix and fn in gcs_existing:
            t0 = time.perf_counter()
            res = subprocess.run(
                ["gcloud", "storage", "cp", f"{gcs_raw_prefix.rstrip('/')}/{fn}", str(part_p)],
                capture_output=True,
                text=True,
            )
            if res.returncode == 0 and part_p.is_file() and part_p.stat().st_size >= min_ok:
                sz = part_p.stat().st_size
                os.replace(part_p, out_p)
                dt = max(0.1, time.perf_counter() - t0)
                with lock:
                    done_cnt += 1
                    bytes_done += sz
                    dc = done_cnt
                print(f"[GCS OK {dc:03d}/{len(todo):03d}] {fn} ({sz/1e9:.2f} GB in {dt:.1f}s, {sz/1e6/dt:.1f} MB/s)", flush=True)
                return
            part_p.unlink(missing_ok=True)

        url = f"{BASE_URL}/{fn}"
        init_sz = part_p.stat().st_size if part_p.is_file() else 0
        t0 = time.perf_counter()
        ok = False
        for attempt in range(20):
            cmd = [
                "curl", "-fL", "-sS", "-C", "-",
                "--connect-timeout", "25",
                "--speed-time", "60",
                "--speed-limit", "8000",
                "-A", "Mozilla/5.0",
                "-w", "%{http_code}",
                "-o", str(part_p),
                url,
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            code = res.stdout.strip()
            if res.returncode == 0 and code in ("200", "206") and part_p.is_file():
                sz = part_p.stat().st_size
                if sz >= min_ok:
                    os.replace(part_p, out_p)
                    dt = max(0.1, time.perf_counter() - t0)
                    delta = max(0, sz - init_sz)
                    with lock:
                        done_cnt += 1
                        bytes_done += delta
                        dc = done_cnt
                    elapsed = max(1.0, time.perf_counter() - t_start)
                    print(
                        f"[DL OK {dc:03d}/{len(todo):03d}] {fn} ({sz/1e9:.2f} GB) in {dt:.1f}s "
                        f"| avg={bytes_done/1e6/elapsed:.1f} MB/s | free={free_gib(raw_dir):.1f} GiB",
                        flush=True,
                    )
                    if upload_pool is not None:
                        upload_futures.append(upload_pool.submit(upload_to_gcs, out_p, fn))
                    ok = True
                    break
                part_p.unlink(missing_ok=True)
                init_sz = 0
            elif code == "416" and part_p.is_file():
                cl = fetch_exact_content_length(url)
                cur_sz = part_p.stat().st_size
                if cl is not None and cur_sz == cl:
                    os.replace(part_p, out_p)
                    with lock:
                        done_cnt += 1
                    if upload_pool is not None:
                        upload_futures.append(upload_pool.submit(upload_to_gcs, out_p, fn))
                    print(f"[DL OK 416] {fn} ({cur_sz/1e9:.2f} GB verified)", flush=True)
                    ok = True
                    break
                part_p.unlink(missing_ok=True)
                init_sz = 0
                time.sleep(5)
                continue

            wait = min(120, 10 * (attempt + 1)) if code in ("429", "500", "502", "503", "504") else min(60, 6 * (attempt + 1))
            print(f"  [RETRY {attempt+1}/20] {fn} HTTP={code} rc={res.returncode} backoff={wait}s", flush=True)
            time.sleep(wait)

        if not ok:
            with lock:
                failed.append(d)

    with ThreadPoolExecutor(max_workers=dl_concurrency) as pool:
        list(pool.map(download_one, enumerate(todo)))

    if upload_pool is not None:
        print(f"[GCS] Waiting for {len(upload_futures)} background raw .tgz uploads...", flush=True)
        for fut in upload_futures:
            fut.result()
        upload_pool.shutdown(wait=True)

    return failed


def fast_npz_num_rows_from_bytes(npz_bytes: bytes) -> int | None:
    """Read row count from globalInputNC.npy header inside an in-memory .npz zip without full decompression."""
    try:
        with zipfile.ZipFile(io.BytesIO(npz_bytes), "r") as zf:
            with zf.open("globalInputNC.npy", "r") as fp:
                magic = fp.read(8)
                if magic[:6] != b"\x93NUMPY":
                    return None
                major = magic[6]
                if major == 1:
                    hlen = struct.unpack("<H", fp.read(2))[0]
                elif major in (2, 3):
                    hlen = struct.unpack("<I", fp.read(4))[0]
                else:
                    return None
                hdr = fp.read(hlen).decode("latin1")
                m = re.search(r"'shape'\s*:\s*\(\s*(\d+)\s*,", hdr)
                if not m:
                    return None
                return int(m.group(1))
    except Exception:
        return None


def extract_one_day_worker(args: tuple[str, str, str, str, bool]) -> dict[str, Any]:
    date_str, tgz_path_str, extracted_dir_str, teacher_substring, delete_tgz = args
    tgz_path = Path(tgz_path_str)
    day_dir = Path(extracted_dir_str) / date_str
    manifest_p = day_dir / "_day_manifest.json"
    if manifest_p.is_file():
        try:
            m = json.loads(manifest_p.read_text())
            if m.get("verified"):
                return m
        except Exception:
            pass

    if day_dir.exists():
        shutil.rmtree(day_dir)
    day_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    teacher_files: Counter[str] = Counter()
    teacher_rows: Counter[str] = Counter()
    skipped_non_tf3: Counter[str] = Counter()
    bad_files = 0
    summary_by_dir: dict[str, list[list[Any]]] = defaultdict(list)

    with tarfile.open(tgz_path, "r:gz") as tf:
        for member in tf:
            if not member.isfile() or not member.name.endswith(".npz"):
                continue
            parts = [p for p in member.name.split("/") if p and p != "."]
            teacher = None
            for p in parts:
                if "kata1-" in p:
                    teacher = p
                    break
            if teacher is None:
                teacher = parts[-2] if len(parts) >= 2 else "unknown"

            if teacher_substring and teacher_substring not in teacher:
                skipped_non_tf3[teacher] += 1
                continue

            fobj = tf.extractfile(member)
            if fobj is None:
                bad_files += 1
                continue
            data = fobj.read()
            num_rows = fast_npz_num_rows_from_bytes(data)
            if num_rows is None or num_rows <= 0:
                bad_files += 1
                continue

            out_subdir = day_dir / teacher
            out_subdir.mkdir(parents=True, exist_ok=True)
            base = os.path.basename(member.name)
            out_file = out_subdir / base
            # Guard against rare duplicate basename within same day/teacher
            if out_file.exists():
                stem, ext = os.path.splitext(base)
                out_file = out_subdir / f"{stem}_{teacher_files[teacher]}{ext}"
            out_file.write_bytes(data)
            mtime = float(member.mtime) if member.mtime else time.time()
            os.utime(out_file, (mtime, mtime))

            abs_dir = os.path.abspath(str(out_subdir))
            summary_by_dir[abs_dir].append([out_file.name, mtime, int(num_rows)])
            teacher_files[teacher] += 1
            teacher_rows[teacher] += int(num_rows)

    dt = round(time.perf_counter() - t0, 2)
    total_files = sum(teacher_files.values())
    total_rows = sum(teacher_rows.values())
    manifest = {
        "date": date_str,
        "verified": True,
        "total_tf3_files": total_files,
        "total_tf3_rows": total_rows,
        "bad_files": bad_files,
        "teacher_files": dict(teacher_files),
        "teacher_rows": dict(teacher_rows),
        "skipped_non_tf3_files": dict(skipped_non_tf3),
        "summary_by_dir": dict(summary_by_dir),
        "extract_sec": dt,
    }
    tmp_p = day_dir / "_day_manifest.json.tmp"
    tmp_p.write_text(json.dumps(manifest))
    os.replace(tmp_p, manifest_p)

    if delete_tgz and tgz_path.is_file():
        tgz_path.unlink()

    return manifest


def build_chronological_holdout(
    manifests: list[dict[str, Any]],
    eval_dir: Path,
    exclude_path: Path,
    holdout_files_count: int = 2500,
    dev_rows_target: int = 8192,
    holdout_rows_target: int = 16384,
) -> dict[str, Any]:
    """Hold out the newest N files from the newest tf3 day(s) for leak-free 19x19 eval."""
    import numpy as np

    eval_dir.mkdir(parents=True, exist_ok=True)
    non_empty = [m for m in manifests if m["total_tf3_files"] > 0]
    non_empty.sort(key=lambda m: m["date"])
    if not non_empty:
        raise RuntimeError("No tf3 files extracted!")

    # Gather files from newest day (and second-newest if needed) sorted by (mtime, path)
    cand_files: list[tuple[float, str, int]] = []
    used_dates: list[str] = []
    for m in reversed(non_empty):
        used_dates.append(m["date"])
        for abs_dir, rows_list in m["summary_by_dir"].items():
            for fn, mtime, nr in rows_list:
                cand_files.append((float(mtime), os.path.join(abs_dir, fn), int(nr)))
        if len(cand_files) >= holdout_files_count + 500:
            break

    cand_files.sort(key=lambda x: (x[0], x[1]))
    held_out = cand_files[-holdout_files_count:]
    dev_files = held_out[: int(holdout_files_count * 0.4)]
    test_files = held_out[int(holdout_files_count * 0.4) :]

    # Write exact full paths to exclude file for shuffle.py
    exclude_path.write_text("\n".join(p for _, p, _ in held_out) + "\n", encoding="utf8")

    def sample_19x19_split(file_entries: list[tuple[float, str, int]], target_n: int, seed: int) -> dict[str, np.ndarray]:
        rng = np.random.default_rng(seed)
        buckets: dict[str, list[np.ndarray]] = {k: [] for k in STANDARD_7_KEYS}
        total_19 = 0
        for _, fpath, _ in file_entries:
            with np.load(fpath) as z:
                packed = z["binaryInputNCHWPacked"]
                # Plane 0 is the on-board mask; 19x19 has exactly 361 on-board points.
                onboard = np.unpackbits(packed[:, 0, :], axis=1)[:, :361].sum(axis=1)
                mask = onboard == 361
                if not np.any(mask):
                    continue
                idx = np.nonzero(mask)[0]
                for k in STANDARD_7_KEYS:
                    if k in z.files:
                        arr = z[k][idx]
                    elif k == "qValueTargetsNCMove":
                        p_shape = z["policyTargetsNCMove"].shape
                        arr = np.zeros((len(idx), 3, p_shape[2]), dtype=np.int16)
                    else:
                        raise KeyError(f"Missing key {k} in {fpath}")
                    if k == "globalTargetsNC" and arr.shape[1] < 80:
                        pad = np.zeros((arr.shape[0], 80), dtype=arr.dtype)
                        pad[:, : arr.shape[1]] = arr
                        arr = pad
                    buckets[k].append(arr)
                total_19 += len(idx)

        if total_19 == 0:
            raise RuntimeError("No 19x19 rows found in held-out files!")
        cat = {k: np.concatenate(v, axis=0) for k, v in buckets.items()}
        n_avail = cat["globalInputNC"].shape[0]
        take = min(target_n, n_avail)
        sel = rng.choice(n_avail, size=take, replace=False)
        sel.sort()
        return {k: v[sel] for k, v in cat.items()}

    dev_npz = sample_19x19_split(dev_files, dev_rows_target, seed=20261218)
    hold_npz = sample_19x19_split(test_files, holdout_rows_target, seed=20261219)

    dev_path = eval_dir / "tf3_dev_8192.npz"
    hold_path = eval_dir / "tf3_holdout_16384.npz"
    np.savez_compressed(dev_path, **dev_npz)
    np.savez_compressed(hold_path, **hold_npz)

    info = {
        "source_dates": sorted(used_dates),
        "total_excluded_files": len(held_out),
        "total_excluded_rows": sum(nr for _, _, nr in held_out),
        "dev_files": len(dev_files),
        "dev_rows_19x19": int(dev_npz["globalInputNC"].shape[0]),
        "dev_path": str(dev_path),
        "holdout_files": len(test_files),
        "holdout_rows_19x19": int(hold_npz["globalInputNC"].shape[0]),
        "holdout_path": str(hold_path),
        "exclude_list_path": str(exclude_path),
    }
    (eval_dir / "holdout_manifest.json").write_text(json.dumps(info, indent=2) + "\n")
    print(
        f"[HOLDOUT] Excluded {info['total_excluded_files']} newest files ({info['total_excluded_rows']:,} rows) | "
        f"dev={info['dev_rows_19x19']} holdout={info['holdout_rows_19x19']}",
        flush=True,
    )
    return info


def write_consolidated_index(npz_dir: Path) -> tuple[int, int]:
    files_meta: list[dict[str, Any]] = []
    total_rows = 0
    for npz_p in sorted(npz_dir.glob("*.npz")):
        jp = npz_p.with_suffix(".json")
        if jp.is_file():
            nr = int(json.loads(jp.read_text())["num_rows"])
        else:
            nr = fast_npz_num_rows_from_bytes(npz_p.read_bytes()) or 0
        files_meta.append({"name": npz_p.name, "num_rows": nr})
        total_rows += nr
    (npz_dir / "index.json").write_text(json.dumps({"files": files_meta}), encoding="utf8")
    return len(files_meta), total_rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Download, filter, shuffle, and GCS-sync full KataGo tf3 dataset")
    ap.add_argument("--work-dir", type=Path, required=True, help="Fast local NVMe workspace (needs >=1.8 TB free)")
    ap.add_argument("--repo-dir", type=Path, default=Path(__file__).resolve().parent.parent, help="Path to KataGo repo")
    ap.add_argument("--gcs-bucket", type=str, default=None, help="GCS bucket name (e.g. katago-tf3-aerobic-gantry-as2)")
    ap.add_argument("--gcs-shuffled-subdir", type=str, default="shuffled_tf3_all", help="GCS subdir for final shuffled data")
    ap.add_argument("--start-date", type=str, default="2026-08-24", help="Earliest date to scan (filters strictly to kata1-tf3-)")
    ap.add_argument("--end-date", type=str, default=None, help="Optional inclusive end date YYYY-MM-DD")
    ap.add_argument("--teacher-filter", type=str, default="kata1-tf3-", help="Required substring in teacher directory name")
    ap.add_argument("--dl-concurrency", type=int, default=6)
    ap.add_argument("--stagger-s", type=float, default=2.0)
    ap.add_argument("--extract-workers", type=int, default=16)
    ap.add_argument("--shuffle-processes", type=int, default=16)
    ap.add_argument("--num-waves", type=int, default=6)
    ap.add_argument("--approx-rows-per-out-file", type=int, default=70000)
    ap.add_argument("--approx-rows-per-bucket", type=int, default=280000)
    ap.add_argument("--holdout-files", type=int, default=2500)
    ap.add_argument("--min-free-gib", type=float, default=80.0)
    ap.add_argument("--delete-local-tgz-after-extract", action="store_true")
    ap.add_argument("--download-only", action="store_true", help="Exit after Stage 2 download + GCS raw_tgz mirror")
    ap.add_argument("--skip-download", action="store_true")
    ap.add_argument("--skip-shuffle", action="store_true")
    ap.add_argument("--skip-gcs-upload", action="store_true")
    args = ap.parse_args()

    work_dir = args.work_dir.resolve()
    raw_dir = work_dir / "raw_tgz"
    extracted_dir = work_dir / "extracted_tf3"
    out_dir = work_dir / "shuffled_tf3_all"
    tmp_dir = work_dir / "shuffle_tmp"
    work_dir.mkdir(parents=True, exist_ok=True)

    gcs_raw_prefix = f"gs://{args.gcs_bucket}/raw_tgz" if args.gcs_bucket else None
    gcs_out_prefix = f"gs://{args.gcs_bucket}/{args.gcs_shuffled_subdir}" if args.gcs_bucket else None

    print(f"[INIT] work_dir={work_dir} | free={free_gib(work_dir):.1f} GiB | gcs_bucket={args.gcs_bucket}", flush=True)

    # Stage 1: Discover days
    days = discover_archive_days(args.start_date, args.end_date)
    plan_path = work_dir / "archive_plan.json"
    plan_path.write_text(json.dumps({"start_date": args.start_date, "days": days}, indent=2) + "\n")
    print(
        f"[PLAN] {len(days)} days ({days[0]['date']} .. {days[-1]['date']}), "
        f"total approx {sum(x['approx_gib'] for x in days):.1f} GiB compressed .tgz",
        flush=True,
    )

    # Stage 2: Download + GCS mirror raw .tgz
    if not args.skip_download:
        failed = download_all_days(
            days=days,
            raw_dir=raw_dir,
            extracted_dir=extracted_dir,
            gcs_raw_prefix=gcs_raw_prefix,
            dl_concurrency=args.dl_concurrency,
            stagger_s=args.stagger_s,
            min_free_gib=args.min_free_gib,
        )
        if failed:
            print(f"[ERROR] Failed downloading {len(failed)} days: {failed}", flush=True)
            sys.exit(1)
    if args.download_only:
        print("[DOWNLOAD ONLY DONE] All raw .tgz downloaded and mirrored to GCS.", flush=True)
        return

    # Stage 3: Parallel extract of strictly kata1-tf3-* npz files + summary.json
    extracted_dir.mkdir(parents=True, exist_ok=True)
    extract_jobs = [
        (
            dm["date"],
            str(raw_dir / dm["filename"]),
            str(extracted_dir),
            args.teacher_filter,
            args.delete_local_tgz_after_extract,
        )
        for dm in days
    ]
    manifests: list[dict[str, Any]] = []
    t_ext = time.perf_counter()
    print(f"[EXTRACT] Extracting strictly '{args.teacher_filter}' files with {args.extract_workers} workers...", flush=True)
    with ProcessPoolExecutor(max_workers=args.extract_workers) as pool:
        futs = {pool.submit(extract_one_day_worker, job): job[0] for job in extract_jobs}
        for i, fut in enumerate(as_completed(futs), 1):
            m = fut.result()
            manifests.append(m)
            if m["total_tf3_files"] > 0 or i <= 5 or i == len(extract_jobs):
                print(
                    f"  [EXT {i:03d}/{len(extract_jobs):03d}] {m['date']}: "
                    f"tf3_files={m['total_tf3_files']:,} tf3_rows={m['total_tf3_rows']:,} "
                    f"skipped_non_tf3={sum(m['skipped_non_tf3_files'].values()):,} ({m['extract_sec']}s)",
                    flush=True,
                )

    manifests.sort(key=lambda m: m["date"])
    tf3_days = [m for m in manifests if m["total_tf3_files"] > 0]
    total_files = sum(m["total_tf3_files"] for m in tf3_days)
    total_rows = sum(m["total_tf3_rows"] for m in tf3_days)
    teacher_rows_all: Counter[str] = Counter()
    teacher_files_all: Counter[str] = Counter()
    combined_summary: dict[str, dict[str, Any]] = {}
    for m in tf3_days:
        for t, r in m["teacher_rows"].items():
            teacher_rows_all[t] += r
        for t, f in m["teacher_files"].items():
            teacher_files_all[t] += f
        for abs_dir, rows_list in m["summary_by_dir"].items():
            combined_summary[abs_dir] = {"filename_mtime_num_rowss": rows_list}

    summary_file = work_dir / "tf3_summary.json"
    summary_file.write_text(json.dumps(combined_summary), encoding="utf8")

    audit = {
        "tf3_date_range": [tf3_days[0]["date"], tf3_days[-1]["date"]] if tf3_days else [],
        "num_tf3_days": len(tf3_days),
        "total_tf3_files": total_files,
        "total_tf3_rows": total_rows,
        "extract_wall_sec": round(time.perf_counter() - t_ext, 1),
        "teachers": [
            {
                "teacher": t,
                "rows": r,
                "pct_rows": round(100.0 * r / max(1, total_rows), 3),
                "files": teacher_files_all[t],
            }
            for t, r in teacher_rows_all.most_common()
        ],
    }
    print(
        f"[AUDIT] tf3 range={audit['tf3_date_range']} ({audit['num_tf3_days']} days) | "
        f"files={total_files:,} | rows={total_rows:,} | free={free_gib(work_dir):.1f} GiB",
        flush=True,
    )
    for t in audit["teachers"]:
        print(f"  teacher {t['teacher']}: {t['rows']:,} rows ({t['pct_rows']:.2f}%, {t['files']:,} files)", flush=True)

    # Stage 4: Build strict chronological 19x19 holdout/dev split + exclude list
    out_dir.mkdir(parents=True, exist_ok=True)
    exclude_path = work_dir / "holdout_exclude.txt"
    holdout_info = build_chronological_holdout(
        manifests=tf3_days,
        eval_dir=out_dir / "eval",
        exclude_path=exclude_path,
        holdout_files_count=args.holdout_files,
    )
    audit["holdout"] = holdout_info

    # Stage 5: Official python/shuffle.py for val/ (1%) and train/ (99%)
    if not args.skip_shuffle:
        shuffle_py = args.repo_dir / "python" / "shuffle.py"
        if not shuffle_py.is_file():
            raise FileNotFoundError(f"shuffle.py not found at {shuffle_py}")

        val_dir = out_dir / "val"
        train_dir = out_dir / "train"
        for d in (val_dir, train_dir, tmp_dir):
            if d.exists():
                shutil.rmtree(d)
        (tmp_dir / "val").mkdir(parents=True, exist_ok=True)
        (tmp_dir / "train").mkdir(parents=True, exist_ok=True)

        t_shuf = time.perf_counter()
        val_cmd = [
            sys.executable, str(shuffle_py),
            os.path.abspath(str(extracted_dir)),
            "-summary-file", str(summary_file),
            "-exclude", str(exclude_path),
            "-expand-window-per-row", "1.0",
            "-taper-window-exponent", "1.0",
            "-keep-target-rows", "all",
            "-out-dir", str(val_dir),
            "-out-tmp-dir", str(tmp_dir / "val"),
            "-approx-rows-per-out-file", str(args.approx_rows_per_out_file),
            "-num-processes", str(args.shuffle_processes),
            "-only-include-md5-path-prop-lbound", "0.99",
            "-only-include-md5-path-prop-ubound", "1.00",
        ]
        print("[SHUFFLE VAL]", " ".join(val_cmd), flush=True)
        subprocess.run(val_cmd, check=True)
        n_val_files, n_val_rows = write_consolidated_index(val_dir)
        print(f"[SHUFFLE VAL DONE] files={n_val_files} rows={n_val_rows:,}", flush=True)

        train_cmd = [
            sys.executable, str(shuffle_py),
            os.path.abspath(str(extracted_dir)),
            "-summary-file", str(summary_file),
            "-exclude", str(exclude_path),
            "-expand-window-per-row", "1.0",
            "-taper-window-exponent", "1.0",
            "-keep-target-rows", "all",
            "-out-dir", str(train_dir),
            "-out-tmp-dir", str(tmp_dir / "train"),
            "-approx-rows-per-out-file", str(args.approx_rows_per_out_file),
            "-approx-rows-per-bucket", str(args.approx_rows_per_bucket),
            "-num-waves", str(args.num_waves),
            "-num-processes", str(args.shuffle_processes),
            "-only-include-md5-path-prop-lbound", "0.00",
            "-only-include-md5-path-prop-ubound", "0.99",
        ]
        print("[SHUFFLE TRAIN]", " ".join(train_cmd), flush=True)
        subprocess.run(train_cmd, check=True)
        n_train_files, n_train_rows = write_consolidated_index(train_dir)
        shutil.rmtree(tmp_dir, ignore_errors=True)
        audit["shuffled"] = {
            "val_files": n_val_files,
            "val_rows": n_val_rows,
            "train_files": n_train_files,
            "train_rows": n_train_rows,
            "shuffle_wall_sec": round(time.perf_counter() - t_shuf, 1),
        }
        print(
            f"[SHUFFLE TRAIN DONE] files={n_train_files} rows={n_train_rows:,} | "
            f"total_shuffle_sec={audit['shuffled']['shuffle_wall_sec']}s",
            flush=True,
        )

    summary_out = out_dir / "dataset_summary.json"
    summary_out.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf8")
    print(f"[SUMMARY] Wrote {summary_out}", flush=True)

    # Stage 6: Upload final shuffled dataset + eval to GCS
    if gcs_out_prefix and not args.skip_gcs_upload:
        t_up = time.perf_counter()
        print(f"[GCS UPLOAD] Syncing {out_dir} -> {gcs_out_prefix} ...", flush=True)
        subprocess.run(
            ["gcloud", "storage", "rsync", "-r", str(out_dir), gcs_out_prefix],
            check=True,
        )
        print(f"[GCS UPLOAD DONE] Finished in {time.perf_counter() - t_up:.1f}s", flush=True)


if __name__ == "__main__":
    main()
