#!/usr/bin/env bash
# ==============================================================================
# run_new_train.sh — Launcher sederhana & bersih untuk pipeline new_train (Kaggle T4 x2 DDP)
#
# Dibuat mengikuti gaya scripts/run_kaggle.sh agar mudah dipakai di Kaggle Notebook
# (cukup 1-2 cell). Saat ini fokus pada Tahap 1:
#   1. Menyiapkan dataset COCO RSNA distribusi NATURAL (tanpa balancing) dengan
#      split 80/10/10 yang KONSTAN (disimpan di rsna_split_manifest.csv).
#   2. Menjalankan training RF-DETR Small baseline pada multi-GPU DDP (torchrun)
#      untuk memastikan bebas deadlock + logging ke Forge / Weights & Biases.
#
# Contoh pemakaian di Kaggle Notebook:
#   # Test 1: Smoke test cepat DDP 2 GPU (128 train, 64 valid, 2 epoch)
#   bash scripts/run_new_train.sh --smoke
#
#   # Test 2: Uji deadlock validasi penuh DDP 2 GPU (128 train, SEMUA 2.668 valid termasuk negatif)
#   bash scripts/run_new_train.sh --smoke-fullval
#
#   # Test 3: Training baseline pada fraksi tertentu (mis. 25%, 50%, 75%, 100%)
#   bash scripts/run_new_train.sh 0.25
#   bash scripts/run_new_train.sh 0.25 --epochs 5 --no-wandb
#   bash scripts/run_new_train.sh 1.0 --epochs 50
# ==============================================================================

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG_PATH="${REPO_ROOT}/configs/rfdetr_research.yaml"
MANIFEST_PATH="/kaggle/working/rsna_split_manifest.csv"
LOG_DIR="/kaggle/working/logs"

FRACTION="1.0"
SMOKE_MODE="none"        # none | mini | fullval
OVERRIDE_EPOCHS=""
OVERRIDE_BATCH_SIZE=""
OVERRIDE_GRAD_ACCUM=""
OVERRIDE_NUM_WORKERS=""
OVERRIDE_RESOLUTION=""
OVERRIDE_EVAL_INTERVAL=""
OVERRIDE_LR_SCHEDULER=""
OVERRIDE_RUN_NAME=""
RUN_SEED="${RUN_SEED:-42}"
DISABLE_WANDB=0
FORCE_SINGLE_GPU=0
FORCE_PREPARE=0

# Parse optional positional fraction first (e.g. 0.25, 0.5, 0.75, 1.0)
if [[ $# -gt 0 && ! "$1" =~ ^-- ]]; then
    FRACTION="$1"
    shift
fi

while [[ $# -gt 0 ]]; do
    case "$1" in
        --smoke)
            SMOKE_MODE="mini"
            ;;
        --smoke-fullval)
            SMOKE_MODE="fullval"
            ;;
        --config)
            shift
            CONFIG_PATH="$1"
            ;;
        --manifest)
            shift
            MANIFEST_PATH="$1"
            ;;
        --epochs)
            shift
            OVERRIDE_EPOCHS="$1"
            ;;
        --batch-size)
            shift
            OVERRIDE_BATCH_SIZE="$1"
            ;;
        --grad-accum-steps)
            shift
            OVERRIDE_GRAD_ACCUM="$1"
            ;;
        --num-workers)
            shift
            OVERRIDE_NUM_WORKERS="$1"
            ;;
        --resolution)
            shift
            OVERRIDE_RESOLUTION="$1"
            ;;
        --eval-interval)
            shift
            OVERRIDE_EVAL_INTERVAL="$1"
            ;;
        --lr-scheduler)
            shift
            OVERRIDE_LR_SCHEDULER="$1"
            ;;
        --seed)
            shift
            RUN_SEED="$1"
            ;;
        --run-name)
            shift
            OVERRIDE_RUN_NAME="$1"
            ;;
        --no-wandb)
            DISABLE_WANDB=1
            ;;
        --single-gpu)
            FORCE_SINGLE_GPU=1
            ;;
        --force-prepare)
            FORCE_PREPARE=1
            ;;
        -h|--help)
            sed -n '2,23p' "${BASH_SOURCE[0]}"
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            echo "Run 'bash scripts/run_new_train.sh --help' for usage." >&2
            exit 2
            ;;
    esac
    shift
done

if [[ ! -f "${CONFIG_PATH}" ]]; then
    echo "ERROR: Config file not found: ${CONFIG_PATH}" >&2
    exit 1
fi

FRAC_PCT=$(python3 -c "print(int(round(float('${FRACTION}') * 100)))")

# --- Environment Setup for Kaggle T4 x2 DDP ---
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export PYTHONHASHSEED="${RUN_SEED}"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

# Bersihkan env var torchrun sisa (mencegah konflik antar-run di notebook interaktif)
unset RANK LOCAL_RANK WORLD_SIZE MASTER_ADDR MASTER_PORT GROUP_RANK LOCAL_WORLD_SIZE

cd "${REPO_ROOT}"
mkdir -p "${LOG_DIR}"

# --- Dependency Check (hanya install jika belum terpasang; tidak menyentuh PyTorch/CUDA) ---
if ! python3 -c "import yaml, rfdetr.training, faster_coco_eval, wandb" >/dev/null 2>&1; then
    echo "=> Installing RF-DETR training & logger dependencies (rfdetr[train,loggers], pyyaml)..."
    pip install -q "rfdetr[train,loggers]" pyyaml
fi

# --- GPU Detection ---
TOTAL_GPUS=$(python3 -c "import torch; print(torch.cuda.device_count() if torch.cuda.is_available() else 0)")
USE_DDP=0
if [[ "${TOTAL_GPUS}" -ge 2 && "${FORCE_SINGLE_GPU}" -eq 0 ]]; then
    USE_DDP=1
fi

# --- Resolve Dataset Directory & Run Name ---
PREP_EXTRA_ARGS=()
if [[ "${SMOKE_MODE}" == "mini" ]]; then
    DATASET_DIR="/kaggle/working/dataset_coco_new_smoke_mini"
    RUN_NAME="${OVERRIDE_RUN_NAME:-rfdetr-smoke-mini-s${RUN_SEED}}"
    OVERRIDE_EPOCHS="${OVERRIDE_EPOCHS:-2}"
    OVERRIDE_BATCH_SIZE="${OVERRIDE_BATCH_SIZE:-2}"
    OVERRIDE_GRAD_ACCUM="${OVERRIDE_GRAD_ACCUM:-1}"
    OVERRIDE_LR_SCHEDULER="${OVERRIDE_LR_SCHEDULER:-step}"
    PREP_EXTRA_ARGS+=(--max-train-images 128 --max-valid-images 64 --max-test-images 64)
elif [[ "${SMOKE_MODE}" == "fullval" ]]; then
    DATASET_DIR="/kaggle/working/dataset_coco_new_smoke_fullval"
    RUN_NAME="${OVERRIDE_RUN_NAME:-rfdetr-smoke-fullval-s${RUN_SEED}}"
    OVERRIDE_EPOCHS="${OVERRIDE_EPOCHS:-2}"
    OVERRIDE_BATCH_SIZE="${OVERRIDE_BATCH_SIZE:-2}"
    OVERRIDE_GRAD_ACCUM="${OVERRIDE_GRAD_ACCUM:-1}"
    OVERRIDE_LR_SCHEDULER="${OVERRIDE_LR_SCHEDULER:-step}"
    PREP_EXTRA_ARGS+=(--max-train-images 128 --max-test-images 64)
else
    DATASET_DIR="/kaggle/working/dataset_coco_new_frac${FRAC_PCT}"
    RUN_NAME="${OVERRIDE_RUN_NAME:-rfdetr-new-frac${FRAC_PCT}-baseline-s${RUN_SEED}}"
fi

OUTPUT_DIR="/kaggle/working/checkpoints/new_train/${RUN_NAME}"
LOG_FILE="${LOG_DIR}/${RUN_NAME}.log"

echo "============================================================"
echo "new_train Pipeline — $(date)"
echo "  Mode         : baseline (smoke=${SMOKE_MODE})"
echo "  Fraction     : ${FRAC_PCT}% (natural distribution, NO balancing)"
echo "  Config       : ${CONFIG_PATH}"
echo "  Manifest     : ${MANIFEST_PATH}"
echo "  Dataset dir  : ${DATASET_DIR}"
echo "  Output dir   : ${OUTPUT_DIR}"
echo "  Log file     : ${LOG_FILE}"
echo "  Detected GPUs: ${TOTAL_GPUS} (DDP=${USE_DDP})"
echo "  Seed         : ${RUN_SEED}"
echo "============================================================"

# ==============================================================================
# PHASE 1: Prepare Fixed, Natural-Distribution RSNA COCO Dataset
# ==============================================================================
if [[ "${FORCE_PREPARE}" -eq 0 && -f "${DATASET_DIR}/train/_annotations.coco.json" && -f "${DATASET_DIR}/valid/_annotations.coco.json" && -f "${DATASET_DIR}/dataset_summary.json" ]]; then
    echo "=> [Phase 1] Dataset already prepared at ${DATASET_DIR} (reusing)."
else
    echo "=> [Phase 1] Preparing fixed RSNA COCO dataset at ${DATASET_DIR}..."
    python3 -u -m new_train.prepare_dataset \
        --config "${CONFIG_PATH}" \
        --output-dir "${DATASET_DIR}" \
        --manifest-path "${MANIFEST_PATH}" \
        --fraction "${FRACTION}" \
        --seed "${RUN_SEED}" \
        ${PREP_EXTRA_ARGS[@]+"${PREP_EXTRA_ARGS[@]}"} \
        2>&1 | tee "${LOG_FILE}"
fi

# ==============================================================================
# PHASE 2: RF-DETR Small Training (Multi-GPU DDP via torchrun)
# ==============================================================================
TRAIN_ARGS=(
    --config "${CONFIG_PATH}"
    --dataset-dir "${DATASET_DIR}"
    --output-dir "${OUTPUT_DIR}"
    --run-name "${RUN_NAME}"
    --seed "${RUN_SEED}"
)

if [[ -n "${OVERRIDE_EPOCHS}" ]]; then
    TRAIN_ARGS+=(--epochs "${OVERRIDE_EPOCHS}")
fi
if [[ -n "${OVERRIDE_BATCH_SIZE}" ]]; then
    TRAIN_ARGS+=(--batch-size "${OVERRIDE_BATCH_SIZE}")
fi
if [[ -n "${OVERRIDE_GRAD_ACCUM}" ]]; then
    TRAIN_ARGS+=(--grad-accum-steps "${OVERRIDE_GRAD_ACCUM}")
fi
if [[ -n "${OVERRIDE_NUM_WORKERS}" ]]; then
    TRAIN_ARGS+=(--num-workers "${OVERRIDE_NUM_WORKERS}")
fi
if [[ -n "${OVERRIDE_RESOLUTION}" ]]; then
    TRAIN_ARGS+=(--resolution "${OVERRIDE_RESOLUTION}")
fi
if [[ -n "${OVERRIDE_EVAL_INTERVAL}" ]]; then
    TRAIN_ARGS+=(--eval-interval "${OVERRIDE_EVAL_INTERVAL}")
fi
if [[ -n "${OVERRIDE_LR_SCHEDULER}" ]]; then
    TRAIN_ARGS+=(--lr-scheduler "${OVERRIDE_LR_SCHEDULER}")
fi
if [[ "${DISABLE_WANDB}" -eq 1 ]]; then
    TRAIN_ARGS+=(--no-wandb)
fi

echo ""
echo "=> [Phase 2] Starting RF-DETR Small training..."
if [[ "${USE_DDP}" -eq 1 ]]; then
    # Pre-cache pretrained weights on a single process before torchrun so rank 0 and rank 1
    # do not download to the same file simultaneously.
    python3 -c "from rfdetr import RFDETRSmall; RFDETRSmall(resolution=${OVERRIDE_RESOLUTION:-512})" >/dev/null 2>&1 || true
    echo "   Launching torchrun with ${TOTAL_GPUS} GPUs..."
    torchrun --standalone --nnodes=1 --nproc_per_node="${TOTAL_GPUS}" \
        -m new_train.train "${TRAIN_ARGS[@]}" \
        2>&1 | tee -a "${LOG_FILE}"
else
    echo "   Launching single-process training (GPUs=${TOTAL_GPUS})..."
    python3 -u -m new_train.train "${TRAIN_ARGS[@]}" \
        2>&1 | tee -a "${LOG_FILE}"
fi

echo ""
echo "============================================================"
echo "DONE: ${RUN_NAME} — $(date)"
echo "  Checkpoints : ${OUTPUT_DIR}"
echo "  Manifest    : ${MANIFEST_PATH}"
echo "  Log         : ${LOG_FILE}"
echo "============================================================"
