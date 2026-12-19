#!/usr/bin/env bash
# 8x RTX 5090 / Vast.ai training runner for b10c384h6nbttflrsqkn-fson-silu on full tf3 data.
set -euo pipefail

if [[ "${ALLOW_LEGACY_BF16:-0}" != "1" ]]; then
  echo "ERROR: Legacy BF16 B=4096 script. Use train_b10c384_fp16_clean.sh or pass ALLOW_LEGACY_BF16=1" >&2
  exit 1
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="${DATA_DIR:-/workspace/tf3/shuffled_tf3_all}"
RUN_NAME="${RUN_NAME:-b10c384qkn_tf3_all}"
MODEL_KIND="${MODEL_KIND:-b10c384h6nbttflrsqkn-fson-silu}"
BATCH_SIZE="${BATCH_SIZE:-192}"
SAMPLES_PER_EPOCH="${SAMPLES_PER_EPOCH:-15000000}"
MAX_TRAINING_SAMPLES="${MAX_TRAINING_SAMPLES:-3000000000}"
AFTERSTATE_S0_MODE="${AFTERSTATE_S0_MODE:-off}"
COOLDOWN_SAMPLES="${COOLDOWN_SAMPLES:-2.70B}"
COLOR_FLIP_MODE="${COLOR_FLIP_MODE:-off}"
COLOR_FLIP_POLICY_MODE="${COLOR_FLIP_POLICY_MODE:-disable}"
LR_SCHEDULE="${LR_SCHEDULE:-(0,12.0),(100M,9.0),(300M,6.0),(600M,4.0),(900M,3.0),(1.2B,2.0),(1.5B,1.5),(1.8B,1.0),(2.1B,0.7),(2.35B,0.5),(2.55B,0.35),(2.70B,0.20),(2.82B,0.10),(2.92B,0.05)}"
DATA_PREFETCH_DEPTH="${DATA_PREFETCH_DEPTH:-3}"

RUN_DIR="${RUN_DIR:-/workspace/runs/${RUN_NAME}}"
TRAIN_DIR="${RUN_DIR}/traindir"
EXPORT_DIR="${RUN_DIR}/exports"
PERF_CONFIG="${KATAGO_PERF_CONFIG:-/workspace/rtx5090_8gpu_b10c384qkn_perf.json}"

mkdir -p "${TRAIN_DIR}" "${EXPORT_DIR}"

if [[ -f "${PERF_CONFIG}" ]]; then
  export KATAGO_PERF_CONFIG="${PERF_CONFIG}"
  echo "Using KATAGO_PERF_CONFIG=${KATAGO_PERF_CONFIG}"
fi

# NCCL & host threading defaults (override via env if P2P works on this host)
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
export OMP_WAIT_POLICY="${OMP_WAIT_POLICY:-PASSIVE}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

# Verified KataGo MFU Pack v1+v2 flags (check_training_paths.py verified)
export KATAGO_PTX_KERNELS="${KATAGO_PTX_KERNELS:-0}"
export KATAGO_PACKED_TOKENS="${KATAGO_PACKED_TOKENS:-1}"
export KATAGO_FUSED_QK_NORM="${KATAGO_FUSED_QK_NORM:-1}"
export KATAGO_FUSED_RMSNORM=0
export KATAGO_RMSNORM_CAST_WEIGHT="${KATAGO_RMSNORM_CAST_WEIGHT:-0}"
export KATAGO_AMP_NORMMASK="${KATAGO_AMP_NORMMASK:-0}"
export KATAGO_FUSED_HEAD_CONV1="${KATAGO_FUSED_HEAD_CONV1:-1}"
export KATAGO_VARLEN_FA2="${KATAGO_VARLEN_FA2:-0}"
export KATAGO_ADDMM_RESIDUAL="${KATAGO_ADDMM_RESIDUAL:-0}"
export KATAGO_MUON_STACKED_WD="${KATAGO_MUON_STACKED_WD:-1}"
export KATAGO_MUON_FUSED_AUX_ADAM="${KATAGO_MUON_FUSED_AUX_ADAM:-0}"
export KATAGO_MUON_NS_CUDAGRAPH=0
export KATAGO_LOOKAHEAD_FOREACH="${KATAGO_LOOKAHEAD_FOREACH:-1}"
export KATAGO_DEFER_METRICS_SYNC="${KATAGO_DEFER_METRICS_SYNC:-1}"
export KATAGO_DATA_PREFETCH_THREAD="${KATAGO_DATA_PREFETCH_THREAD:-1}"
export KATAGO_ASYNC_PREFETCH_STREAM="${KATAGO_ASYNC_PREFETCH_STREAM:-1}"
export KATAGO_FAST_ISAL_NPZ="${KATAGO_FAST_ISAL_NPZ:-1}"
export KATAGO_GPU_UNPACKBITS="${KATAGO_GPU_UNPACKBITS:-1}"

echo "=== Launching 8xGPU training (${MODEL_KIND}, batch=${BATCH_SIZE}/gpu, max=${MAX_TRAINING_SAMPLES}) ==="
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
  -data-prefetch-depth "${DATA_PREFETCH_DEPTH}" \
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
