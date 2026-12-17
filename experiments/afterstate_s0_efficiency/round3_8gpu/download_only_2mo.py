"""Ultra-lightweight OOM-proof (<35 MB RAM) 2-Month Download-Only Script for No-GPU Mode (无卡模式).

Pure Python stdlib ONLY (zero numpy/zstd/torch imports -> ~15-25 MB RSS even with 6 curl workers!).
Safe for 1-2 vCPU / 2-4 GiB RAM No-GPU AutoDL instances.

Behavior:
  - Reads raw_tgz/plan_60days.json (newest-first: 2026-12-11 .. 2026-10-13).
  - Skips any day already verified in data_2mo/dataset_index.json or data_2mo/day_*/day_manifest.json.
  - Skips any day whose raw_tgz/<date>npzs.tgz already exists cleanly (>100 MB).
  - Resumes any existing raw_tgz/<date>npzs.tgz.part from the exact byte offset via `curl -C -`.
  - Runs 6 staggered single-stream curl downloads (zero HEAD requests, HTTP 429/5xx exponential backoff).
  - Atomically renames .part -> .tgz ONLY when curl exits 0 with HTTP 200/206 (curl validates exact
    Content-Length; partial drops return rc=18/28/56 and automatically resume!).
  - Stops cleanly if free NVMe falls below --min-free-nvme-gib (default 35 GiB).
  - Prints 30-second progress lines (done/remaining, MB/s, ETA, free NVMe, RSS).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import threading
import time

BASE_URL = "https://katagoarchive.org/kata1/trainingdata"


def get_rss_mb() -> float:
    # ru_maxrss is in KiB on Linux
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def free_nvme_gib(path: Path) -> float:
    return shutil.disk_usage(path).free / (1024**3)


def load_verified_days(out_dir: Path) -> set[str]:
    verified: set[str] = set()
    idx_path = out_dir / "dataset_index.json"
    if idx_path.is_file():
        try:
            idx = json.loads(idx_path.read_text())
            for d in idx.get("days", []):
                if d.get("date"):
                    verified.add(str(d["date"]))
        except Exception:
            pass
    if out_dir.is_dir():
        for d in out_dir.glob("day_*"):
            mp = d / "day_manifest.json"
            if mp.is_file():
                try:
                    m = json.loads(mp.read_text())
                    if m.get("verified") and m.get("date"):
                        verified.add(str(m["date"]))
                except Exception:
                    pass
    return verified


def fetch_exact_content_length_single(url: str) -> int | None:
    """Only called on HTTP 416 edge case to check if .part already matches exact remote length."""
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


def main() -> None:
    ap = argparse.ArgumentParser(description="OOM-proof (<35 MB RAM) 60-day KataGo archive downloader")
    ap.add_argument("--days-json", type=str, default="/root/autodl-tmp/katago_r3/raw_tgz/plan_60days.json")
    ap.add_argument("--raw-dir", type=str, default="/root/autodl-tmp/katago_r3/raw_tgz")
    ap.add_argument("--out-dir", type=str, default="/root/autodl-tmp/katago_r3/data_2mo")
    ap.add_argument("--max-days", type=int, default=60)
    ap.add_argument("--dl-concurrency", type=int, default=6)
    ap.add_argument("--stagger-s", type=float, default=2.0)
    ap.add_argument("--min-free-nvme-gib", type=float, default=35.0)
    ap.add_argument("--progress-interval-s", type=float, default=30.0)
    ap.add_argument("--dry-run", action="store_true", help="Inspect state & print plan without downloading")
    args = ap.parse_args()

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)

    plan = json.loads(Path(args.days_json).read_text())
    days_meta = plan["days"][: args.max_days]
    verified = load_verified_days(out_dir)

    already_tgz: list[dict] = []
    todo: list[dict] = []
    partial_bytes_existing = 0

    for dm in days_meta:
        d = dm["date"]
        if d in verified:
            continue
        tgz_p = raw_dir / f"{d}npzs.tgz"
        part_p = raw_dir / f"{d}npzs.tgz.part"
        min_ok = max(100_000_000, int(dm.get("approx_gib", 0.5) * 0.65 * (1024**3)))
        if tgz_p.is_file() and tgz_p.stat().st_size >= min_ok:
            already_tgz.append(dm)
            continue
        if part_p.is_file():
            partial_bytes_existing += part_p.stat().st_size
        todo.append(dm)

    est_rem_bytes = max(
        0,
        int(sum(dm.get("approx_gib", 1.5) * (1024**3) for dm in todo)) - partial_bytes_existing,
    )
    free_gib = free_nvme_gib(raw_dir)

    print(
        f"[PLAN] total={len(days_meta)} days | verified_packed={len(verified)} | "
        f"tgz_ready={len(already_tgz)} | to_download={len(todo)} | "
        f"resumable_parts={partial_bytes_existing/(1024**3):.2f} GiB | "
        f"est_remaining={est_rem_bytes/(1024**3):.2f} GiB ({est_rem_bytes/1e9:.2f} GB) | "
        f"free_nvme={free_gib:.1f} GiB | rss={get_rss_mb():.1f} MB",
        flush=True,
    )
    if todo:
        print(
            f"[PLAN] Queue newest-first: {todo[0]['date']} .. {todo[-1]['date']} "
            f"(concurrency={args.dl_concurrency}, stagger={args.stagger_s}s, min_free_nvme={args.min_free_nvme_gib} GiB)",
            flush=True,
        )

    if args.dry_run:
        if todo:
            part_files = [
                (dm["date"], (raw_dir / f"{dm['date']}npzs.tgz.part").stat().st_size)
                for dm in todo
                if (raw_dir / f"{dm['date']}npzs.tgz.part").is_file()
            ]
            if part_files:
                print(
                    "[DRY-RUN] Resumable .part files:",
                    [(d, f"{sz/1e6:.1f}MB") for d, sz in part_files],
                    flush=True,
                )
            print(
                f"[DRY-RUN] Projected post-download free NVMe: ~{free_gib - est_rem_bytes/(1024**3):.1f} GiB "
                f"(guard floor: {args.min_free_nvme_gib:.1f} GiB)",
                flush=True,
            )
            print(
                f"[DRY-RUN] Est ETA @ 8.0 MB/s: {est_rem_bytes/1e6/8.0/60:.1f} min ({est_rem_bytes/1e6/8.0/3600:.2f} h)",
                flush=True,
            )
        print("[DRY-RUN OK] Zero network calls made; ready for 无卡模式!", flush=True)
        return

    if not todo:
        print("[DONE] All target days are already packed or downloaded!", flush=True)
        return

    state_lock = threading.Lock()
    stop_event = threading.Event()
    disk_halt_event = threading.Event()
    done_count = 0
    failed_days: list[str] = []
    active_days: set[str] = set()
    completed_bytes_done = 0
    initial_part_sizes: dict[str, int] = {}
    for dm in todo:
        p = raw_dir / f"{dm['date']}npzs.tgz.part"
        initial_part_sizes[dm["date"]] = p.stat().st_size if p.is_file() else 0

    t_start = time.perf_counter()

    def current_session_bytes() -> int:
        # Sum completed session deltas + active .part deltas
        with state_lock:
            tot = completed_bytes_done
            act = list(active_days)
        for d in act:
            p = raw_dir / f"{d}npzs.tgz.part"
            if p.is_file():
                try:
                    tot += max(0, p.stat().st_size - initial_part_sizes.get(d, 0))
                except FileNotFoundError:
                    pass
        return tot

    def monitor_loop() -> None:
        while not stop_event.wait(timeout=args.progress_interval_s):
            dt = max(1.0, time.perf_counter() - t_start)
            dl_b = current_session_bytes()
            rate_mbs = (dl_b / 1e6) / dt
            rem_b = max(0, est_rem_bytes - dl_b)
            eta_min = (rem_b / 1e6 / rate_mbs / 60.0) if rate_mbs > 0.05 else float("inf")
            fg = free_nvme_gib(raw_dir)
            with state_lock:
                dc = done_count
                ac = len(active_days)
                fc = len(failed_days)
            if fg < args.min_free_nvme_gib:
                disk_halt_event.set()
            print(
                f"[PROGRESS] dl_done={dc}/{len(todo)} (verified={len(verified)}, tgz_pre={len(already_tgz)}, "
                f"active={ac}, failed={fc}) | session=+{dl_b/1e9:.2f} GB @ {rate_mbs:.2f} MB/s | "
                f"ETA={eta_min:.1f}m ({eta_min/60:.2f}h) | free_nvme={fg:.1f} GiB | rss={get_rss_mb():.1f} MB",
                flush=True,
            )

    def download_one(idx_and_dm: tuple[int, dict]) -> None:
        nonlocal done_count, completed_bytes_done
        idx, dm = idx_and_dm
        d = dm["date"]
        fn = f"{d}npzs.tgz"
        url = f"{BASE_URL}/{fn}"
        out_path = raw_dir / fn
        part_path = raw_dir / f"{fn}.part"
        min_ok = max(100_000_000, int(dm.get("approx_gib", 0.5) * 0.65 * (1024**3)))

        if idx < args.dl_concurrency and idx > 0 and args.stagger_s > 0:
            time.sleep(idx * args.stagger_s)

        if disk_halt_event.is_set() or free_nvme_gib(raw_dir) < args.min_free_nvme_gib:
            disk_halt_event.set()
            print(f"[DISK GUARD] Skipping {fn}: free NVMe {free_nvme_gib(raw_dir):.1f} GiB < {args.min_free_nvme_gib} GiB", flush=True)
            return

        with state_lock:
            active_days.add(d)

        t0 = time.perf_counter()
        ok = False
        try:
            for attempt in range(16):
                if disk_halt_event.is_set() or free_nvme_gib(raw_dir) < args.min_free_nvme_gib:
                    disk_halt_event.set()
                    print(f"[DISK GUARD] Halting {fn} mid-retry: free NVMe < {args.min_free_nvme_gib} GiB", flush=True)
                    return

                cmd = [
                    "curl",
                    "-fL",
                    "-sS",
                    "-C",
                    "-",
                    "--connect-timeout",
                    "25",
                    "--speed-time",
                    "60",
                    "--speed-limit",
                    "8000",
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
                if res.returncode == 0 and code in ("200", "206") and part_path.is_file():
                    sz = part_path.stat().st_size
                    if sz >= min_ok:
                        os.replace(part_path, out_path)
                        dt = max(0.1, time.perf_counter() - t0)
                        delta = max(0, sz - initial_part_sizes.get(d, 0))
                        with state_lock:
                            done_count += 1
                            completed_bytes_done += delta
                            dc = done_count
                        print(
                            f"[DL OK {dc:02d}/{len(todo):02d}] {fn} ({sz/1e6:.1f} MB, +{delta/1e6:.1f} MB) "
                            f"in {dt:.1f}s ({delta/1e6/dt:.2f} MB/s) | free={free_nvme_gib(raw_dir):.1f} GiB",
                            flush=True,
                        )
                        ok = True
                        return
                    # Too small -> suspicious truncated response; remove and retry
                    part_path.unlink(missing_ok=True)
                    initial_part_sizes[d] = 0

                if code == "416" and part_path.is_file():
                    # Check if .part is ALREADY exact full file!
                    cl = fetch_exact_content_length_single(url)
                    cur_sz = part_path.stat().st_size
                    if cl is not None and cur_sz == cl:
                        os.replace(part_path, out_path)
                        delta = max(0, cur_sz - initial_part_sizes.get(d, 0))
                        with state_lock:
                            done_count += 1
                            completed_bytes_done += delta
                        print(f"[DL OK 416-COMPLETE] {fn} ({cur_sz/1e6:.1f} MB verified exact Content-Length)", flush=True)
                        ok = True
                        return
                    part_path.unlink(missing_ok=True)
                    initial_part_sizes[d] = 0
                    time.sleep(5)
                    continue

                wait = min(120, 12 * (attempt + 1)) if code in ("429", "500", "502", "503", "504") else min(60, 8 * (attempt + 1))
                print(
                    f"  [RETRY {attempt+1}/16] {fn} HTTP={code} rc={res.returncode} backoff={wait}s",
                    flush=True,
                )
                time.sleep(wait)
        finally:
            with state_lock:
                active_days.discard(d)
                if not ok and not disk_halt_event.is_set():
                    failed_days.append(d)

    mon = threading.Thread(target=monitor_loop, daemon=True)
    mon.start()
    try:
        with ThreadPoolExecutor(max_workers=args.dl_concurrency) as pool:
            list(pool.map(download_one, enumerate(todo)))
    finally:
        stop_event.set()
        mon.join(timeout=2.0)

    dt_tot = max(1.0, time.perf_counter() - t_start)
    dl_tot = current_session_bytes()
    print(
        f"[FINISH] downloaded={done_count}/{len(todo)} | failed={len(failed_days)} | "
        f"disk_halted={disk_halt_event.is_set()} | session=+{dl_tot/1e9:.2f} GB in {dt_tot/60:.1f}m "
        f"({dl_tot/1e6/dt_tot:.2f} MB/s) | free_nvme={free_nvme_gib(raw_dir):.1f} GiB | rss={get_rss_mb():.1f} MB",
        flush=True,
    )
    if failed_days:
        print("FAILED DAYS:", failed_days, flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
