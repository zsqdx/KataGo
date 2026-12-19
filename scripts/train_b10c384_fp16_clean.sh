#!/usr/bin/env bash
# Clean stock-FP16 official-aligned 8xGPU training runner for b10c384h6nbttflrs-fson-silu
# (switchable to b10c384h6nbttflrsqkn-fson-silu via MODEL_KIND).
#
# Key guarantees:
# - Pure stock FP16 AMP (-use-fp16 + GradScaler; NO -use-bf16, NO -use-tf32-matmul).
# - Official-aligned global batch 1024 (8x128; set BATCH_SIZE=64 for global 512).
# - Afterstate s0 disabled (-afterstate-s0-mode off).
# - Optional v17-compatible Color-Flip + Flag via COLOR_FLIP_MODE=plane8 (default: off).
# - Only FP16-safe verified env flags enabled; all unsafe/BF16-only flags explicitly disabled.
# - Optional Spot-safe GCS checkpoint/export sync when GCS_BUCKET is non-empty and gcloud is available.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NVME_ROOT="${NVME_ROOT:-/mnt/disks/local_nvme}"
GCS_BUCKET="${GCS_BUCKET:-}"
RUN_NAME="${RUN_NAME:-b10c384_fp16_clean}"
MODEL_KIND="${MODEL_KIND:-b10c384h6nbttflrs-fson-silu}"
MULTI_GPUS="${MULTI_GPUS:-0,1,2,3,4,5,6,7}"
BATCH_SIZE="${BATCH_SIZE:-128}"
SAMPLES_PER_EPOCH="${SAMPLES_PER_EPOCH:-15000000}"
MAX_TRAINING_SAMPLES="${MAX_TRAINING_SAMPLES:-3000000000}"
SWA_SCALE="${SWA_SCALE:-64}"
SWA_PERIOD_SAMPLES="${SWA_PERIOD_SAMPLES:-500000}"
DATA_PREFETCH_DEPTH="${DATA_PREFETCH_DEPTH:-3}"
NORMAL_WD_FACTOR="${NORMAL_WD_FACTOR:-1.0}"
NORMAL_ATTN_WD_FACTOR="${NORMAL_ATTN_WD_FACTOR:-1.0}"
COLOR_FLIP_MODE="${COLOR_FLIP_MODE:-off}"
COLOR_FLIP_POLICY_MODE="${COLOR_FLIP_POLICY_MODE:-disable}"
OPTIMIZER="${OPTIMIZER:-muon}" # muon | aurora | normuon
LR_SCHEDULE="${LR_SCHEDULE:-(0,12.0),(100M,9.0),(250M,6.0),(500M,4.0),(750M,3.0),(1.0B,2.0),(1.25B,1.5),(1.5B,1.0),(1.75B,0.7),(1.95B,0.5),(2.18B,0.35),(2.40B,0.20),(2.60B,0.10),(2.80B,0.05)}"

DATA_DIR="${DATA_DIR:-${NVME_ROOT}/shuffled_tf3_all}"
RUN_DIR="${RUN_DIR:-${NVME_ROOT}/runs/${RUN_NAME}}"
TRAIN_DIR="${RUN_DIR}/traindir"
EXPORT_DIR="${RUN_DIR}/exports"

mkdir -p "${TRAIN_DIR}" "${EXPORT_DIR}"

SYNC_PID=""
if [[ -n "${GCS_BUCKET}" ]] && command -v gcloud >/dev/null 2>&1; then
  GCS_RUN_PREFIX="gs://${GCS_BUCKET}/runs/${RUN_NAME}"
  echo "=== 1. Restore existing checkpoint from GCS if resuming ==="
  if [[ ! -f "${TRAIN_DIR}/checkpoint.ckpt" ]]; then
    if gcloud storage ls "${GCS_RUN_PREFIX}/traindir/checkpoint.ckpt" >/dev/null 2>&1; then
      echo "Found existing checkpoint in ${GCS_RUN_PREFIX}/traindir/ — restoring..."
      gcloud storage rsync -r "${GCS_RUN_PREFIX}/traindir" "${TRAIN_DIR}"
    else
      echo "No existing checkpoint in GCS; starting fresh run."
    fi
  fi

  sync_to_gcs() {
    gcloud storage rsync -r --exclude='.*\.tmp($|/)' "${TRAIN_DIR}" "${GCS_RUN_PREFIX}/traindir" >/dev/null 2>&1 || true
    gcloud storage rsync -r --exclude='.*\.tmp($|/)' "${EXPORT_DIR}" "${GCS_RUN_PREFIX}/exports" >/dev/null 2>&1 || true
  }
  (
    SLEEP_PID=""
    trap '[[ -n "${SLEEP_PID}" ]] && kill "${SLEEP_PID}" 2>/dev/null || true; exit 0' TERM INT
    while true; do
      sleep 300 &
      SLEEP_PID=$!
      wait "${SLEEP_PID}" || break
      SLEEP_PID=""
      sync_to_gcs
    done
  ) &
  SYNC_PID=$!

  cleanup() {
    trap - EXIT INT TERM
    echo "[CLEANUP] Stopping background syncer (PID=${SYNC_PID}) and performing final GCS flush..."
    kill "${SYNC_PID}" 2>/dev/null || true
    wait "${SYNC_PID}" 2>/dev/null || true
    sync_to_gcs
  }
  trap cleanup EXIT INT TERM
fi

# Ensure no external perf_config JSON can silently re-enable unsafe toggles
unset KATAGO_PERF_CONFIG

# Strictly disable all FP16-unsafe / unverified / BF16-only flags
export KATAGO_AMP_NORMMASK=0
export KATAGO_RMSNORM_CAST_WEIGHT=0
export KATAGO_ADDMM_RESIDUAL=0
export KATAGO_MUON_FUSED_AUX_ADAM=0
export KATAGO_MUON_NS_CUDAGRAPH=0
export KATAGO_PTX_FUSED_ROPE_ATTN=0
export KATAGO_PTX_SWIGLU=0
export KATAGO_PTX_KERNELS=0
export KATAGO_VARLEN_FA2=0
export KATAGO_FUSED_SWIGLU_PERSISTENT=0
export KATAGO_BOARD_ATTN_TMA_2PASS=0
export KATAGO_FUSED_ROPE_PACKED_PERSISTENT=0
export KATAGO_FUSED_RMSNORM=0
export KATAGO_DDP_BF16_GRAD_COMPRESSION=0
export KATAGO_DYNAMO_OPTIMIZE_DDP=0
export KATAGO_COMPILE_MODE=default
export KATAGO_MUON_NS_COMPILE_MODE=max-autotune-no-cudagraphs

# Verified FP16-safe performance & pipeline flags (strict stock FP16 defaults)
export KATAGO_PACKED_TOKENS="${KATAGO_PACKED_TOKENS:-1}"
export KATAGO_FUSED_QK_NORM="${KATAGO_FUSED_QK_NORM:-1}"
export KATAGO_FUSED_SWIGLU_KERNEL="${KATAGO_FUSED_SWIGLU_KERNEL:-1}"
export KATAGO_BOARD_ATTN_TMA_FWD="${KATAGO_BOARD_ATTN_TMA_FWD:-1}"
export KATAGO_FUSED_HEAD_CONV1="${KATAGO_FUSED_HEAD_CONV1:-1}"
export KATAGO_DDP_BUCKET_CAP_MB="${KATAGO_DDP_BUCKET_CAP_MB:-4}"
export KATAGO_DDP_ALIGN_CONV1X1_WEIGHT_STRIDES="${KATAGO_DDP_ALIGN_CONV1X1_WEIGHT_STRIDES:-1}"
export KATAGO_MUON_STACKED_WD="${KATAGO_MUON_STACKED_WD:-1}"
export KATAGO_LOOKAHEAD_FOREACH="${KATAGO_LOOKAHEAD_FOREACH:-1}"
export KATAGO_DEFER_METRICS_SYNC="${KATAGO_DEFER_METRICS_SYNC:-1}"
export KATAGO_DATA_PREFETCH_THREAD="${KATAGO_DATA_PREFETCH_THREAD:-1}"
export KATAGO_ASYNC_PREFETCH_STREAM="${KATAGO_ASYNC_PREFETCH_STREAM:-1}"
export KATAGO_FAST_ISAL_NPZ="${KATAGO_FAST_ISAL_NPZ:-1}"
export KATAGO_GPU_UNPACKBITS="${KATAGO_GPU_UNPACKBITS:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OMP_WAIT_POLICY="${OMP_WAIT_POLICY:-PASSIVE}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

OPT_ARGS=()
case "${OPTIMIZER}" in
  muon)
    OPT_ARGS=(-use-muon)
    ;;
  normuon)
    OPT_ARGS=(-use-normuon)
    ;;
  aurora)
    OPT_ARGS=(-use-aurora -aurora-pp-iterations 2 -aurora-pp-beta 0.5)
    ;;
  *)
    echo "Unsupported OPTIMIZER=${OPTIMIZER} (expected muon|normuon|aurora)" >&2
    exit 1
    ;;
esac

echo "=== Launching clean stock-FP16 training (${MODEL_KIND}, opt=${OPTIMIZER}, gpus=${MULTI_GPUS}, batch=${BATCH_SIZE}/gpu, color_flip=${COLOR_FLIP_MODE}/${COLOR_FLIP_POLICY_MODE}, swa_scale=${SWA_SCALE}, max=${MAX_TRAINING_SAMPLES}) ==="
cd "${ROOT_DIR}/python"
python3 -u train.py \
  -traindir "${TRAIN_DIR}" \
  -datadir "${DATA_DIR}" \
  -exportdir "${EXPORT_DIR}" \
  -exportprefix "${RUN_NAME}" \
  -pos-len 19 \
  -batch-size "${BATCH_SIZE}" \
  -model-kind "${MODEL_KIND}" \
  -multi-gpus "${MULTI_GPUS}" \
  -use-fp16 \
  -data-prefetch-depth "${DATA_PREFETCH_DEPTH}" \
  "${OPT_ARGS[@]}" \
  -wd-floor-frac 0.05 \
  -normal-wd-factor "${NORMAL_WD_FACTOR}" \
  -normal-attn-wd-factor "${NORMAL_ATTN_WD_FACTOR}" \
  -head-lr-factor 0.5 \
  -muon-adam-lr-factor 1.0 \
  -attn-logit-penalty-cap 250 \
  -attn-logit-penalty-coeff 2e-5 \
  -attn-logit-penalty-batch-frac 0.25 \
  -afterstate-s0-mode off \
  -color-flip-mode "${COLOR_FLIP_MODE}" \
  -color-flip-policy-mode "${COLOR_FLIP_POLICY_MODE}" \
  -lr-schedule "${LR_SCHEDULE}" \
  -samples-per-epoch "${SAMPLES_PER_EPOCH}" \
  -sub-epochs 1 \
  -max-val-samples 65536 \
  -swa-period-samples "${SWA_PERIOD_SAMPLES}" \
  -swa-scale "${SWA_SCALE}" \
  -epochs-per-export 10 \
  -max-training-samples "${MAX_TRAINING_SAMPLES}" \
  "$@" 2>&1 | tee -a "${TRAIN_DIR}/train_stdout.log"
