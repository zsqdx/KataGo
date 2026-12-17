#!/usr/bin/env bash
set -e
ROOT=/root/autodl-tmp/katago_r3
mkdir -p "$ROOT/logs"
LOG="$ROOT/logs/pack_local_2mo.log"
PY=/root/miniconda3/bin/python
echo "Packing all local raw_tgz/*.tgz in parallel (16 day-workers x 4 zstd threads, ~10-14 min for 50 days)..."
env CUDA_VISIBLE_DEVICES="" PYTHONUNBUFFERED=1 "$PY" -u "$ROOT/pillar1_afterstate/round3_8gpu/stream_ingest_2mo.py" \
    --pack-local-only \
    --day-workers 16 \
    --compress-threads 4 \
    --days-json "$ROOT/raw_tgz/plan_60days.json" \
    --raw-dir "$ROOT/raw_tgz" \
    --out-dir "$ROOT/data_2mo" 2>&1 | tee "$LOG"
