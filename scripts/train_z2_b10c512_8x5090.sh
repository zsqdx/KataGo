#!/usr/bin/env bash
# Clean stock-FP16 8x RTX 5090 training runner for Z2-Twin-Stream (b10c512z2h4nbttflrsqkn-fson-silu).
#
# Key guarantees:
# - Pure stock FP16 AMP (-use-fp16 + GradScaler; NO -use-bf16, NO -use-tf32-matmul).
# - Official-aligned global batch 1024 (8 GPUs x 128/GPU).
# - Strictly bit-exact / FP16-numerically-exact Z2 fused kernels (KATAGO_FUSED_Z2_KERNELS=1)
#   with strict=True checkpoint compatibility.
# - Afterstate s0 and Color-Flip disabled (Z2 equivariance is built into the architecture).
# - All unsafe / BF16-only / approximate toggles explicitly disabled.
# - Resume-safe: re-running with the same RUN_NAME resumes from ${TRAIN_DIR}/checkpoint.ckpt.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -z "${PYTHON_BIN:-}" ]]; then
  if [[ -x "/workspace/venv/bin/python" ]]; then
    PYTHON_BIN="/workspace/venv/bin/python"
  else
    PYTHON_BIN="python3"
  fi
fi

DATA_DIR="${DATA_DIR:-/workspace/shuffled_tf3_all}"
RUN_NAME="${RUN_NAME:-z2_b10c512_8x5090_tf3}"
RUN_DIR="${RUN_DIR:-/workspace/runs/${RUN_NAME}}"
TRAIN_DIR="${RUN_DIR}/traindir"
EXPORT_DIR="${RUN_DIR}/exports"
CACHE_DIR="${CACHE_DIR:-/workspace/cache_z2_5090}"

MODEL_KIND="${MODEL_KIND:-b10c512z2h4nbttflrsqkn-fson-silu}"
MULTI_GPUS="${MULTI_GPUS:-0,1,2,3,4,5,6,7}"
BATCH_SIZE="${BATCH_SIZE:-128}"
SAMPLES_PER_EPOCH="${SAMPLES_PER_EPOCH:-15000000}"
MAX_TRAINING_SAMPLES="${MAX_TRAINING_SAMPLES:-3000000000}"
SWA_SCALE="${SWA_SCALE:-64}"
SWA_PERIOD_SAMPLES="${SWA_PERIOD_SAMPLES:-500000}"
DATA_PREFETCH_DEPTH="${DATA_PREFETCH_DEPTH:-3}"
NORMAL_WD_FACTOR="${NORMAL_WD_FACTOR:-1.0}"
NORMAL_ATTN_WD_FACTOR="${NORMAL_ATTN_WD_FACTOR:-1.0}"
OPTIMIZER="${OPTIMIZER:-aurora}" # aurora | muon | normuon

# Default: official-aligned 3B schedule (override LR_SCHEDULE / MAX_TRAINING_SAMPLES for 630M/1.5B runs).
# Example 630M 1-pass schedule:
#   LR_SCHEDULE="(0,12.0),(60M,9.0),(150M,6.0),(270M,4.0),(380M,2.5),(460M,1.5),(520M,0.8),(565M,0.4),(600M,0.18),(620M,0.08)"
LR_SCHEDULE="${LR_SCHEDULE:-(0,12.0),(100M,9.0),(250M,6.0),(500M,4.0),(750M,3.0),(1.0B,2.0),(1.25B,1.5),(1.5B,1.0),(1.75B,0.7),(1.95B,0.5),(2.18B,0.35),(2.40B,0.20),(2.60B,0.10),(2.80B,0.05)}"

mkdir -p "${TRAIN_DIR}" "${EXPORT_DIR}" "${CACHE_DIR}/inductor" "${CACHE_DIR}/triton"

# Ensure no external perf_config JSON can silently re-enable unsafe toggles.
unset KATAGO_PERF_CONFIG

# Strictly disable all FP16-unsafe / BF16-only / unverified toggles.
export KATAGO_AMP_NORMMASK=0
export KATAGO_RMSNORM_CAST_WEIGHT=0
export KATAGO_ADDMM_RESIDUAL=0
export KATAGO_MUON_FUSED_AUX_ADAM=0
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

# Verified bit-exact / FP16-safe performance flags (swept on RTX 5090 sm_120).
# On sm_120, non-TMA @triton_op board_attention is faster than TMA and avoids TensorDescriptor dispatch overhead.
export KATAGO_FUSED_Z2_KERNELS="${KATAGO_FUSED_Z2_KERNELS:-1}"
export KATAGO_PACKED_TOKENS="${KATAGO_PACKED_TOKENS:-1}"
export KATAGO_FUSED_QK_NORM="${KATAGO_FUSED_QK_NORM:-1}"
export KATAGO_FUSED_SWIGLU_KERNEL="${KATAGO_FUSED_SWIGLU_KERNEL:-1}"
export KATAGO_BOARD_ATTN_TMA_FWD="${KATAGO_BOARD_ATTN_TMA_FWD:-0}"
export KATAGO_FUSED_HEAD_CONV1="${KATAGO_FUSED_HEAD_CONV1:-1}"
export KATAGO_DDP_BUCKET_CAP_MB="${KATAGO_DDP_BUCKET_CAP_MB:-4}"
export KATAGO_DDP_BUCKET_DIV_HOOK="${KATAGO_DDP_BUCKET_DIV_HOOK:-1}"
export KATAGO_DDP_ALIGN_CONV1X1_WEIGHT_STRIDES="${KATAGO_DDP_ALIGN_CONV1X1_WEIGHT_STRIDES:-1}"
export KATAGO_MUON_NS_BATCH_SIZE="${KATAGO_MUON_NS_BATCH_SIZE:-128}"
export KATAGO_MUON_NS_CUDAGRAPH="${KATAGO_MUON_NS_CUDAGRAPH:-0}"
export KATAGO_MUON_NS_COMPILE_MODE="${KATAGO_MUON_NS_COMPILE_MODE:-default}"
export KATAGO_MUON_STACKED_WD="${KATAGO_MUON_STACKED_WD:-1}"
export KATAGO_LOOKAHEAD_FOREACH="${KATAGO_LOOKAHEAD_FOREACH:-1}"
export KATAGO_DEFER_METRICS_SYNC="${KATAGO_DEFER_METRICS_SYNC:-1}"
export KATAGO_DATA_PREFETCH_THREAD="${KATAGO_DATA_PREFETCH_THREAD:-1}"
export KATAGO_ASYNC_PREFETCH_STREAM="${KATAGO_ASYNC_PREFETCH_STREAM:-1}"
export KATAGO_FAST_ISAL_NPZ="${KATAGO_FAST_ISAL_NPZ:-1}"
export KATAGO_GPU_UNPACKBITS="${KATAGO_GPU_UNPACKBITS:-1}"

# Runtime / allocator / persistent compilation caches.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OMP_WAIT_POLICY="${OMP_WAIT_POLICY:-PASSIVE}"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-${CACHE_DIR}/inductor}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${CACHE_DIR}/triton}"

OPT_ARGS=()
case "${OPTIMIZER}" in
  aurora)
    OPT_ARGS=(-use-aurora -aurora-pp-iterations 2 -aurora-pp-beta 0.5)
    ;;
  muon)
    OPT_ARGS=(-use-muon)
    ;;
  normuon)
    OPT_ARGS=(-use-normuon)
    ;;
  *)
    echo "Unsupported OPTIMIZER=${OPTIMIZER} (expected aurora|muon|normuon)" >&2
    exit 1
    ;;
esac

echo "=== Launching Z2 stock-FP16 8x5090 training ==="
echo "  model=${MODEL_KIND} opt=${OPTIMIZER} gpus=${MULTI_GPUS} batch=${BATCH_SIZE}/gpu"
echo "  data=${DATA_DIR} traindir=${TRAIN_DIR} max_samples=${MAX_TRAINING_SAMPLES}"
cd "${ROOT_DIR}/python"
"${PYTHON_BIN}" -u train.py \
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
  -color-flip-mode off \
  -color-flip-policy-mode disable \
  -lr-schedule "${LR_SCHEDULE}" \
  -samples-per-epoch "${SAMPLES_PER_EPOCH}" \
  -sub-epochs 1 \
  -max-val-samples 65536 \
  -swa-period-samples "${SWA_PERIOD_SAMPLES}" \
  -swa-scale "${SWA_SCALE}" \
  -epochs-per-export 10 \
  -max-training-samples "${MAX_TRAINING_SAMPLES}" \
  "$@" 2>&1 | tee -a "${TRAIN_DIR}/train_stdout.log"
