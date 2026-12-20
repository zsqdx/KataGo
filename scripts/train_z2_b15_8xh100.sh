#!/usr/bin/env bash
# Production 8x H100 SXM5 (sm_90a) launch script for KataGo Z2-Twin-Stream b15c1024z2 / b15c1536z2
#
# Strict stock FP16 AMP + IEEE FP32 output heads + Aurora + Hopper sm_90a PTX kernels:
#   - FA3 Fwd + Custom sm_90a WGMMA Single-CTA-Per-Board-Head Deterministic Bwd V5 (THD layout)
#   - Persistent 3-WG TMA + WGMMA Fused Z2 SwiGLU + Fused Pack/Unpack + Adaptive Hopper dW
#   - 128-bit PTX Z2 RMSNorm/FixScale/Merge + Tensor-Scale 2-Graph Compile
#   - Zero-Spill Cody-Waite sm_90a RoPE-QKN (native THD) + 128-bit Hadamard Bridge
#   - Exact IEEE FP32 Hadamard-Factored Z2 Head SGEMM + Zero-Atomic PTX Unscale/Clip/MuonApply/AuxAdam
#
# Usage:
#   MODEL_KIND=b15c1024z2h4nbt3tflrsqkn-fson-silu \
#   TRAINDIR=/workspace/runs/b15c1024z2_s11g \
#   DATADIR=/workspace/data/shuffled \
#   MAX_TRAIN_SAMPLES=11000000000 \
#   bash scripts/train_z2_b15_8xh100.sh [extra train.py args...]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

NPROC="${NPROC:-8}"
MODEL_KIND="${MODEL_KIND:-b15c1024z2h4nbt3tflrsqkn-fson-silu}"
POS_LEN="${POS_LEN:-19}"
BATCH_SIZE="${BATCH_SIZE:-1024}"          # Global batch size (128/GPU across 8x H100 SXM5)
SAMPLES_PER_EPOCH="${SAMPLES_PER_EPOCH:-1000000}"
TRAINDIR="${TRAINDIR:?Set TRAINDIR=/path/to/run_dir}"
DATADIR="${DATADIR:?Set DATADIR=/path/to/shuffled_data}"
LR_SCALE="${LR_SCALE:-4.0}"

# ---- Hopper H100 SXM5 Optimal Environment (Strict Stock FP16 + IEEE FP32) ----
export KATAGO_FUSED_Z2_KERNELS=1
export KATAGO_PACKED_TOKENS=1
export KATAGO_FUSED_QK_NORM=1
export KATAGO_FUSED_SWIGLU_KERNEL=1
export KATAGO_HOPPER_Z2_ATTN=1
export KATAGO_HOPPER_Z2_SWIGLU=1
export KATAGO_HOPPER_Z2_HEAD_SGEMM=1
export KATAGO_FUSED_UNSCALE_CLIP=1
export KATAGO_MUON_APPLY_PTX=1
export KATAGO_AUX_ADAM_PTX=1

# Critical per-block & Inductor settings measured on H100 SXM5 (PyTorch 2.11 + Triton 3.6):
export KATAGO_COMPILE_PER_BLOCK=1          # pb=0 is 2.09x slower & +14 GiB VRAM!
export KATAGO_COMPILE_MODE=default         # Beats max-autotune-no-cudagraphs on H100
export KATAGO_COMPILE_TRAINING_LOSS=1      # Cuts loss 4.0ms -> 0.08ms (50x)
export KATAGO_BOARD_ATTN_TMA_FWD=0         # Fallback Triton attn config if non-Hopper
export KATAGO_FUSED_HEAD_CONV1=1
export KATAGO_DEFER_GNORM_SYNC=1
export KATAGO_DEFER_METRICS_SYNC=1
export KATAGO_DATA_PREFETCH_THREAD=1
export KATAGO_ASYNC_PREFETCH_STREAM=1
export KATAGO_DDP_STATIC_GRAPH=1
export KATAGO_DDP_BUCKET_DIV_HOOK=1

# Optimal Aurora/Muon settings on 8x H100 SXM5 NVLink:
export KATAGO_MUON_BATCHED_NS=1
export KATAGO_MUON_NS_BATCH_SIZE=256
export KATAGO_MUON_NS_COMPILE_MODE=default # Faster than max-autotune on H100!
export KATAGO_MUON_NS_CUDAGRAPH=1
export KATAGO_MUON_STACKED_WD=1
export KATAGO_MUON_GATHER_BF16_UPDATES=1

# Persistent Inductor & CUDA JIT caches (fast restarts across 8 ranks):
export TORCHINDUCTOR_FX_GRAPH_CACHE=1
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-/tmp/katago_inductor_cache}"
export KATAGO_CUDA_CACHE_DIR="${KATAGO_CUDA_CACHE_DIR:-/tmp/katago_cuda_cache}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-0}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

mkdir -p "${TRAINDIR}" "${TORCHINDUCTOR_CACHE_DIR}" "${KATAGO_CUDA_CACHE_DIR}"

# Pre-warm custom CUDA extensions on rank 0 BEFORE torchrun spawns 8 processes (zero lock contention)
python3 -c "
import sys; sys.path.insert(0, '${REPO_DIR}/python')
import torch
from katago.train import fused_z2_rmsnorm, fused_z2_rope, hopper_z2_attention, hopper_z2_sys, fused_z2_swiglu
if torch.cuda.is_available():
    fused_z2_rmsnorm._get_cuda_ext()
    fused_z2_rope._get_cuda_ext()
    hopper_z2_sys.get_hopper_sys_ext()
    if torch.cuda.get_device_capability() == (9, 0):
        hopper_z2_attention.get_hopper_attn_ext()
        fused_z2_swiglu._load_sm90_lib()
    print('All Hopper Z2 CUDA/PTX extensions pre-warmed cleanly.')
"

exec torchrun \
  --standalone \
  --nproc_per_node="${NPROC}" \
  "${REPO_DIR}/python/train.py" \
  -traindir "${TRAINDIR}" \
  -datadir "${DATADIR}" \
  -pos-len "${POS_LEN}" \
  -batch-size "${BATCH_SIZE}" \
  -model-kind "${MODEL_KIND}" \
  -samples-per-epoch "${SAMPLES_PER_EPOCH}" \
  -use-fp16 \
  -use-muon \
  -use-aurora \
  -lr-scale "${LR_SCALE}" \
  -attn-logit-penalty-cap 250 \
  -attn-logit-penalty-coeff 2e-5 \
  -attn-logit-penalty-batch-frac 0.25 \
  -swa-period-samples 500000 \
  "$@"
