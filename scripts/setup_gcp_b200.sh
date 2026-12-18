#!/usr/bin/env bash
# One-shot setup & preflight bootstrap for Google Cloud a4-highgpu-8g (8x NVIDIA B200, sm_100a)
# Recommended GCP image: Deep Learning VM with CUDA + PyTorch M132 (Ubuntu 24.04, CUDA 12.9, PyTorch 2.9, Python 3.12)
# Recommended boot disk: >= 150 GB Hyperdisk Balanced (plus included 12 TB NVMe Local SSD scratch)
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_KIND="${MODEL_KIND:-b10c384h6nbttflrsqkn-fson-silu}"
BATCH_SIZE="${BATCH_SIZE:-512}"
ATTN_CAP="${ATTN_CAP:-250}"
ATTN_FRAC="${ATTN_FRAC:-0.25}"
WD_FLOOR_FRAC="${WD_FLOOR_FRAC:-0.05}"
PRECISION="${PRECISION:-bf16}"
TUNE_TIER="${TUNE_TIER:-quick}"
NVME_MOUNT="${NVME_MOUNT:-/mnt/disks/local_nvme}"

echo "=== 1. GPU & System Check ==="
nvidia-smi --query-gpu=index,name,memory.total,compute_cap,driver_version --format=csv
python3 -c "import torch, triton; print('torch:', torch.__version__, 'cuda:', torch.version.cuda, 'triton:', triton.__version__, 'gpus:', torch.cuda.device_count())"

echo "=== 2. Optional 12TB Local NVMe RAID0 Mount (ephemeral scratch - sync checkpoints to GCS!) ==="
if ! mountpoint -q "${NVME_MOUNT}"; then
  NVME_DEVS=($(lsblk -dn -o NAME,TYPE | awk '$2=="disk" && $1 ~ /^nvme/ {print "/dev/"$1}' | grep -v "$(lsblk -no PKNAME "$(findmnt -no SOURCE /)" 2>/dev/null || echo NONE)"))
  if [[ ${#NVME_DEVS[@]} -gt 0 ]]; then
    echo "Found ${#NVME_DEVS[@]} local NVMe scratch devices. Creating XFS RAID0 at ${NVME_MOUNT}..."
    sudo apt-get update -qq && sudo apt-get install -y -qq mdadm xfsprogs zstd pigz build-essential cmake
    if [[ ! -e /dev/md0 ]]; then
      sudo mdadm --create /dev/md0 --level=0 --raid-devices=${#NVME_DEVS[@]} "${NVME_DEVS[@]}" --force --run
      sudo mkfs.xfs -f /dev/md0
    fi
    sudo mkdir -p "${NVME_MOUNT}"
    sudo mount -o discard,noatime /dev/md0 "${NVME_MOUNT}"
    sudo chmod a+w "${NVME_MOUNT}"
    df -h "${NVME_MOUNT}"
  else
    echo "No unmounted local NVMe scratch devices found; skipping RAID0."
  fi
else
  echo "${NVME_MOUNT} already mounted."
fi

echo "=== 3. Build & Self-Test Exact Multi-Board Afterstate C++ Library ==="
bash "${ROOT_DIR}/scripts/build_afterstate_lib.sh"
PYTHONPATH="${ROOT_DIR}/python" python3 "${ROOT_DIR}/python/katago/train/afterstate_s0.py"

CHECK_PREC_FLAG=()
TUNE_PREC_FLAG=()
if [[ "${PRECISION}" == "bf16" ]]; then
  CHECK_PREC_FLAG=(-use-bf16)
  TUNE_PREC_FLAG=(-use-bf16)
elif [[ "${PRECISION}" == "fp16" ]]; then
  TUNE_PREC_FLAG=(-use-amp)
fi

echo "=== 4. Run 8xB200 Preflight Numerical & DDP Parity Check ==="
cd "${ROOT_DIR}/python"
python3 check_training_paths.py \
  -model-kind "${MODEL_KIND}" \
  -batch-size "${BATCH_SIZE}" \
  -multi-gpus 0,1,2,3,4,5,6,7 \
  "${CHECK_PREC_FLAG[@]}" \
  -attn-logit-penalty-cap "${ATTN_CAP}" \
  -attn-logit-penalty-batch-frac "${ATTN_FRAC}"

echo "=== 5. Run Upstream GPU Auto-Tuner for 8xB200 ==="
PERF_OUT="${ROOT_DIR}/b200_8gpu_${MODEL_KIND}_b${BATCH_SIZE}_${PRECISION}_perf.json"
python3 tune_training_perf.py \
  -model-kind "${MODEL_KIND}" \
  -batch-size "${BATCH_SIZE}" \
  -multi-gpus 0,1,2,3,4,5,6,7 \
  -optimizer aurora \
  -wd-floor-frac "${WD_FLOOR_FRAC}" \
  "${TUNE_PREC_FLAG[@]}" \
  -attn-logit-penalty-cap "${ATTN_CAP}" \
  -attn-logit-penalty-batch-frac "${ATTN_FRAC}" \
  -tier "${TUNE_TIER}" \
  -output "${PERF_OUT}"

echo "=== DONE! Export KATAGO_PERF_CONFIG=${PERF_OUT} before launching python/train.py ==="
