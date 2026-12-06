#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-python}"
DATA_PATH="${DATA_PATH:-data/PEMS-BAY/traffic.npz}"
ADJ_PATH="${ADJ_PATH:-data/PEMS-BAY/adjacency.npy}"
OUTPUT_ROOT="${OUTPUT_ROOT:-runs/pems_bay_prior_hjepa}"
SEEDS="${SEEDS:-42 43 44}"
DEVICE="${DEVICE:-cuda}"
GPU_ID="${GPU_ID:-0}"
AMP="${AMP:-1}"
EPOCHS="${EPOCHS:-100}"
BATCH_SIZE="${BATCH_SIZE:-8}"
NUM_WORKERS="${NUM_WORKERS:-4}"
SKIP_COMPLETED="${SKIP_COMPLETED:-1}"

if [[ ! -f "${DATA_PATH}" ]]; then
  echo "missing data file: ${DATA_PATH}" >&2
  exit 2
fi
if [[ ! -f "${ADJ_PATH}" ]]; then
  echo "missing adjacency file: ${ADJ_PATH}" >&2
  exit 2
fi

if [[ "${DEVICE}" == cuda* ]]; then
  export CUDA_VISIBLE_DEVICES="${GPU_ID}"
  "${PYTHON_BIN}" -c \
    'import torch; assert torch.cuda.is_available(), "CUDA is unavailable"; print("GPU:", torch.cuda.get_device_name(0), "PyTorch CUDA:", torch.version.cuda)'
fi

mkdir -p "${OUTPUT_ROOT}"
read -r -a SEED_LIST <<< "${SEEDS}"
RUN_DIRS=()

for SEED in "${SEED_LIST[@]}"; do
  RUN_DIR="${OUTPUT_ROOT}/seed_${SEED}"
  RUN_DIRS+=("${RUN_DIR}")
  mkdir -p "${RUN_DIR}"

  if [[ "${SKIP_COMPLETED}" == "1" && -f "${RUN_DIR}/test_metrics.json" ]]; then
    echo "seed=${SEED}: completed metrics found; skipping"
    continue
  fi

  EXTRA_ARGS=(--seed "${SEED}")
  if [[ -f "${RUN_DIR}/last.pt" ]]; then
    EXTRA_ARGS+=(--resume auto)
    echo "seed=${SEED}: resuming from ${RUN_DIR}/last.pt"
  else
    echo "seed=${SEED}: starting a new prior-aware H-JEPA run"
  fi
  if [[ "${AMP}" == "1" ]]; then
    EXTRA_ARGS+=(--amp)
  fi

  "${PYTHON_BIN}" -u scripts/train.py \
    --architecture prior_hjepa \
    --data "${DATA_PATH}" \
    --adjacency "${ADJ_PATH}" \
    --input-channels 0 \
    --target-channel 0 \
    --null-value 0 \
    --calendar-features \
    --steps-per-day 288 \
    --start-time-index 0 \
    --start-day-of-week 6 \
    --history 12 \
    --horizon 12 \
    --latent-dims 64,96,128 \
    --hierarchy-strides 3,2 \
    --hierarchy-windows 3,2 \
    --encoder-depth 1 \
    --upper-depth 1 \
    --predictor-depth 1 \
    --transformer-heads 4 \
    --mtca-kernels 1,3,5,7,9 \
    --batch-size "${BATCH_SIZE}" \
    --num-workers "${NUM_WORKERS}" \
    --epochs "${EPOCHS}" \
    --patience 15 \
    --lr-patience 5 \
    --learning-rate 1e-3 \
    --future-latent-weight 0.25 \
    --device "${DEVICE}" \
    --output-dir "${RUN_DIR}" \
    "${EXTRA_ARGS[@]}" \
    2>&1 | tee -a "${RUN_DIR}/train.log"
done

"${PYTHON_BIN}" scripts/aggregate_pems_bay_results.py \
  --runs "${RUN_DIRS[@]}" \
  --output-dir "${OUTPUT_ROOT}/comparison" \
  --model-name "Prior-aware Traffic H-JEPA"

echo "prior-aware Traffic H-JEPA pipeline complete"
echo "report: ${OUTPUT_ROOT}/comparison/baseline_comparison.md"
