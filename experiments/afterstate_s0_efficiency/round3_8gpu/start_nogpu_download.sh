#!/usr/bin/env bash
set -e
ROOT=/root/autodl-tmp/katago_r3
mkdir -p "$ROOT/logs"
LOG="$ROOT/logs/download_only_2mo.log"
PIDFILE="$ROOT/logs/download_only_2mo.pid"
PY=/root/miniconda3/bin/python
[ -x "$PY" ] || PY=$(command -v python3)
nohup env PYTHONUNBUFFERED=1 "$PY" -u "$ROOT/pillar1_afterstate/round3_8gpu/download_only_2mo.py" \
    --days-json "$ROOT/raw_tgz/plan_60days.json" \
    --raw-dir "$ROOT/raw_tgz" \
    --out-dir "$ROOT/data_2mo" \
    --dl-concurrency 6 \
    --stagger-s 2.0 \
    --min-free-nvme-gib 35.0 \
    --progress-interval-s 30 \
    </dev/null >>"$LOG" 2>&1 &
PID=$!
echo "$PID" > "$PIDFILE"
echo "Launched download_only_2mo.py PID=$PID | log=$LOG"
sleep 1
ps -o pid,rss,vsz,cmd -p "$PID"
