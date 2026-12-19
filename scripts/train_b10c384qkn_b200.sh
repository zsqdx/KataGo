#!/usr/bin/env bash
# Spot-safe 8xB200 training runner for b10c384h6nbttflrsqkn-fson-silu on full tf3 data.
# Syncs checkpoints & exports to GCS every 5 minutes and on SIGTERM/EXIT.
set -euo pipefail

if [[ "${ALLOW_LEGACY_BF16:-0}" != "1" ]]; then
  echo "ERROR: Legacy BF16 B=4096 script. Use train_b10c384_fp16_clean.sh or pass ALLOW_LEGACY_BF16=1" >&2
  exit 1
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NVME_ROOT="${NVME_ROOT:-/mnt/disks/local_nvme}"
GCS_BUCKET="${GCS_BUCKET:-katago-tf3-aerobic-gantry-as2}"
RUN_NAME="${RUN_NAME:-b10c384qkn_tf3_all}"
MODEL_KIND="${MODEL_KIND:-b10c384h6nbttflrsqkn-fson-silu}"
BATCH_SIZE="${BATCH_SIZE:-512}"
SAMPLES_PER_EPOCH="${SAMPLES_PER_EPOCH:-15000000}"
MAX_TRAINING_SAMPLES="${MAX_TRAINING_SAMPLES:-3000000000}"
AFTERSTATE_S0_MODE="${AFTERSTATE_S0_MODE:-off}"
COOLDOWN_SAMPLES="${COOLDOWN_SAMPLES:-2.70B}"
COLOR_FLIP_MODE="${COLOR_FLIP_MODE:-off}"
COLOR_FLIP_POLICY_MODE="${COLOR_FLIP_POLICY_MODE:-disable}"
LR_SCHEDULE="${LR_SCHEDULE:-(0,12.0),(100M,9.0),(300M,6.0),(600M,4.0),(900M,3.0),(1.2B,2.0),(1.5B,1.5),(1.8B,1.0),(2.1B,0.7),(2.35B,0.5),(2.55B,0.35),(2.70B,0.20),(2.82B,0.10),(2.92B,0.05)}"

DATA_DIR="${DATA_DIR:-${NVME_ROOT}/shuffled_tf3_all}"
RUN_DIR="${NVME_ROOT}/runs/${RUN_NAME}"
TRAIN_DIR="${RUN_DIR}/traindir"
EXPORT_DIR="${RUN_DIR}/exports"
GCS_RUN_PREFIX="gs://${GCS_BUCKET}/runs/${RUN_NAME}"
PERF_CONFIG="${KATAGO_PERF_CONFIG:-${NVME_ROOT}/b200_perf_pack2.json}"

mkdir -p "${TRAIN_DIR}" "${EXPORT_DIR}"

echo "=== 1. Restore existing checkpoint from GCS if resuming after Spot preemption ==="
if [[ ! -f "${TRAIN_DIR}/checkpoint.ckpt" ]]; then
  if gcloud storage ls "${GCS_RUN_PREFIX}/traindir/checkpoint.ckpt" >/dev/null 2>&1; then
    echo "Found existing checkpoint in ${GCS_RUN_PREFIX}/traindir/ — restoring..."
    gcloud storage rsync -r "${GCS_RUN_PREFIX}/traindir" "${TRAIN_DIR}"
  else
    echo "No existing checkpoint in GCS; starting fresh run."
  fi
fi

echo "=== 2. Start background GCS checkpoint/export syncer (Spot preemption protection) ==="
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

echo "=== 3. Export B200 performance & trainloop flags ==="
if [[ -f "${PERF_CONFIG}" ]]; then
  export KATAGO_PERF_CONFIG="${PERF_CONFIG}"
  echo "Using KATAGO_PERF_CONFIG=${KATAGO_PERF_CONFIG}"
fi
export KATAGO_PACKED_TOKENS="${KATAGO_PACKED_TOKENS:-1}"
export KATAGO_PTX_KERNELS="${KATAGO_PTX_KERNELS:-1}"
export KATAGO_PTX_SWIGLU="${KATAGO_PTX_SWIGLU:-0}"
export KATAGO_PTX_FUSED_ROPE_ATTN="${KATAGO_PTX_FUSED_ROPE_ATTN:-1}"
if [[ -d /usr/local/cuda-12.9/bin ]]; then
  export CUDA_HOME="/usr/local/cuda-12.9"
  export PATH="/usr/local/cuda-12.9/bin:${PATH}"
fi
export KATAGO_FUSED_QK_NORM="${KATAGO_FUSED_QK_NORM:-1}"
export KATAGO_FUSED_RMSNORM="${KATAGO_FUSED_RMSNORM:-1}"
export KATAGO_FUSED_SWIGLU_PERSISTENT="${KATAGO_FUSED_SWIGLU_PERSISTENT:-1}"
export KATAGO_FUSED_ROPE_PACKED_PERSISTENT="${KATAGO_FUSED_ROPE_PACKED_PERSISTENT:-0}"
export KATAGO_BOARD_ATTN_TMA_FWD="${KATAGO_BOARD_ATTN_TMA_FWD:-1}"
export KATAGO_BOARD_ATTN_TMA_2PASS="${KATAGO_BOARD_ATTN_TMA_2PASS:-0}"
export KATAGO_RMSNORM_CAST_WEIGHT="${KATAGO_RMSNORM_CAST_WEIGHT:-0}"
export KATAGO_AMP_NORMMASK="${KATAGO_AMP_NORMMASK:-0}"
export KATAGO_ADDMM_RESIDUAL=0
export KATAGO_FUSED_HEAD_CONV1="${KATAGO_FUSED_HEAD_CONV1:-1}"
export KATAGO_DDP_BUCKET_CAP_MB="${KATAGO_DDP_BUCKET_CAP_MB:-4}"
export KATAGO_DDP_ALIGN_CONV1X1_WEIGHT_STRIDES="${KATAGO_DDP_ALIGN_CONV1X1_WEIGHT_STRIDES:-1}"
export KATAGO_MUON_STACKED_WD="${KATAGO_MUON_STACKED_WD:-1}"
export KATAGO_MUON_FUSED_AUX_ADAM="${KATAGO_MUON_FUSED_AUX_ADAM:-0}"
export KATAGO_MUON_NS_CUDAGRAPH="${KATAGO_MUON_NS_CUDAGRAPH:-1}"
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

echo "=== 4. Pre-build PTX extension once & launch 8xB200 training (${MODEL_KIND}, batch=${BATCH_SIZE}/gpu, max=${MAX_TRAINING_SAMPLES}) ==="
cd "${ROOT_DIR}/python"
if [[ "${KATAGO_PTX_KERNELS}" == "1" ]]; then
  python3 -m katago.train.ptx_kernels.build_ptx_ext
fi
python3 -u train.py \
  -traindir "${TRAIN_DIR}" \
  -datadir "${DATA_DIR}" \
  -exportdir "${EXPORT_DIR}" \
  -exportprefix "${RUN_NAME}" \
  -pos-len 19 \
  -batch-size "${BATCH_SIZE}" \
  -model-kind "${MODEL_KIND}" \
  -multi-gpus 0,1,2,3,4,5,6,7 \
  -use-bf16 \
  -use-tf32-matmul \
  -data-prefetch-depth "${DATA_PREFETCH_DEPTH:-4}" \
  -use-aurora \
  -aurora-pp-iterations 2 \
  -aurora-pp-beta 0.5 \
  -wd-floor-frac 0.05 \
  -normal-wd-factor 0.75 \
  -normal-attn-wd-factor 0.75 \
  -head-lr-factor 0.5 \
  -muon-adam-lr-factor 1.0 \
  -attn-logit-penalty-cap 250 \
  -attn-logit-penalty-coeff 2e-5 \
  -attn-logit-penalty-batch-frac 0.25 \
  -afterstate-s0-mode "${AFTERSTATE_S0_MODE}" \
  -afterstate-s0-prob 1.0 \
  -afterstate-s0-weight 1.0 \
  -afterstate-s0-low-p0-weight 0.85 \
  -afterstate-s0-cooldown-samples "${COOLDOWN_SAMPLES}" \
  -color-flip-mode "${COLOR_FLIP_MODE}" \
  -color-flip-policy-mode "${COLOR_FLIP_POLICY_MODE}" \
  -lr-schedule "${LR_SCHEDULE}" \
  -samples-per-epoch "${SAMPLES_PER_EPOCH}" \
  -sub-epochs 1 \
  -max-val-samples 65536 \
  -swa-period-samples 500000 \
  -swa-scale 32 \
  -epochs-per-export 10 \
  -max-training-samples "${MAX_TRAINING_SAMPLES}" \
  "$@" 2>&1 | tee -a "${TRAIN_DIR}/train_stdout.log"
