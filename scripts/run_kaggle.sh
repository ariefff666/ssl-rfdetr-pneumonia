#!/bin/bash
# ==============================================================================
# run_kaggle.sh — Run SSL + Baseline experiments for one data fraction
#
# Auto-resume: Jika file last.ckpt ditemukan di Kaggle input dataset,
# training akan dilanjutkan dari checkpoint tersebut.
# Jika tidak ditemukan, training dimulai dari awal.
#
# Usage:
#   bash scripts/run_kaggle.sh 0.1     # Run 10% fraction
#   bash scripts/run_kaggle.sh 0.25    # Run 25% fraction
#
# Background:
#   nohup bash scripts/run_kaggle.sh 0.1 > /kaggle/working/pipeline.log 2>&1 &
# ==============================================================================

set -e

# --- Parse fraction argument ---
FRACTION="${1:-0.1}"
FRAC_PCT=$(python3 -c "print(int(float('${FRACTION}') * 100))")
echo "============================================================"
echo "Pipeline: Fraction ${FRAC_PCT}% — $(date)"
echo "============================================================"

# --- NCCL Fix ---
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1

# --- Setup ---
pip install -q rfdetr albumentations wandb pycocotools scikit-learn tqdm pyyaml seaborn faster-coco-eval

cd /kaggle/working/ssl-rfdetr-pneumonia
export PYTHONPATH="/kaggle/working/ssl-rfdetr-pneumonia:$PYTHONPATH"

mkdir -p src/data src/models src/utils
touch src/__init__.py src/data/__init__.py src/models/__init__.py src/utils/__init__.py

# Hapus cache dinov2 agar tidak konflik
rm -rf /root/.cache/torch/hub/
python3 -c "import torch; torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14_reg')"

# --- GPU Detection ---
TOTAL_GPUS=$(python3 -c "import torch; print(torch.cuda.device_count())")

# Untuk dataset kecil (≤25%), single GPU LEBIH CEPAT daripada DDP
# karena overhead sinkronisasi gradient > keuntungan paralelisasi
if [ "$FRAC_PCT" -le 25 ]; then
    NUM_GPUS=1
    echo "Detected ${TOTAL_GPUS} GPU(s), tapi menggunakan 1 GPU (fraction kecil, DDP overhead > benefit)"
else
    NUM_GPUS=${TOTAL_GPUS}
    echo "Detected ${TOTAL_GPUS} GPU(s), menggunakan ${NUM_GPUS} GPU (fraction besar)"
fi

# ==============================================================================
# INPUT PATHS — Sesuaikan path ini dengan dataset Kaggle kamu
# ==============================================================================

# SSL Backbone (dari Phase 2 SSL pre-training)
BACKBONE_INPUT_PATH="/kaggle/input/datasets/arief666/rfdetr-final-backbonep16/backbone_epoch_50 (p16).pth"

# Resume checkpoints (dari Kaggle input datasets)
# Upload last.ckpt ke dataset terpisah di Kaggle, lalu isi path di sini.
# Jika tidak ada / belum di-upload, biarkan path ini — script akan auto-detect.
SSL_RESUME_CKPT="/kaggle/input/datasets/arief666/rfdetr-checkpoint-ssl-frac100/last(ssl_frac100).ckpt"
BASELINE_RESUME_CKPT="/kaggle/input/datasets/arief666/rfdetr-checkpoint-baseline-frac100/last(baseline_frac100).ckpt"

# ==============================================================================
# Verifikasi backbone
# ==============================================================================
if [ ! -f "$BACKBONE_INPUT_PATH" ]; then
    echo "ERROR: SSL Backbone not found at $BACKBONE_INPUT_PATH"
    exit 1
fi
FINAL_BACKBONE="$BACKBONE_INPUT_PATH"

# --- Output directories ---
SSL_RUN_NAME="rfdetr-frac${FRAC_PCT}"
BASELINE_RUN_NAME="rfdetr-frac${FRAC_PCT}"
SSL_DIR="/kaggle/working/checkpoints/rfdetr/${SSL_RUN_NAME}-ssl"
BASELINE_DIR="/kaggle/working/checkpoints/rfdetr/${BASELINE_RUN_NAME}-baseline"

# --- Dataset dir per fraction ---
if [ "$FRAC_PCT" -eq 100 ]; then
    DATASET_DIR="/kaggle/working/dataset_coco"
else
    DATASET_DIR="/kaggle/working/dataset_coco_frac${FRAC_PCT}"
fi

# --- Temp config ---
TEMP_CONFIG="/tmp/finetune_frac${FRAC_PCT}.yaml"

# ==============================================================================
# PHASE 1: Prepare COCO dataset (skip if already exists)
# ==============================================================================
echo ""
echo "============================================================"
echo "PHASE 1: Preparing COCO dataset (${FRAC_PCT}% fraction)"
echo "============================================================"

if [ -f "${DATASET_DIR}/train/_annotations.coco.json" ]; then
    echo "=> Dataset sudah ada di ${DATASET_DIR}, skip preparation."
else
    rm -rf "${DATASET_DIR}"

    python3 -c "
import yaml
with open('configs/finetune_rfdetr.yaml') as f:
    cfg = yaml.safe_load(f)
cfg['data']['data_fraction'] = ${FRACTION}
cfg['data']['dataset_dir'] = '${DATASET_DIR}'
with open('${TEMP_CONFIG}', 'w') as f:
    yaml.dump(cfg, f)
print('Config written to ${TEMP_CONFIG}')
print(f'  data_fraction: {cfg[\"data\"][\"data_fraction\"]}')
print(f'  dataset_dir: {cfg[\"data\"][\"dataset_dir\"]}')
"

    python3 src/data/prepare_coco.py --config "${TEMP_CONFIG}"
fi

# Pastikan config selalu ada
if [ ! -f "${TEMP_CONFIG}" ]; then
    python3 -c "
import yaml
with open('configs/finetune_rfdetr.yaml') as f:
    cfg = yaml.safe_load(f)
cfg['data']['data_fraction'] = ${FRACTION}
cfg['data']['dataset_dir'] = '${DATASET_DIR}'
with open('${TEMP_CONFIG}', 'w') as f:
    yaml.dump(cfg, f)
"
fi

# ==============================================================================
# PHASE 2A: RF-DETR Fine-tune — SSL backbone
# ==============================================================================
echo ""
echo "============================================================"
echo "PHASE 2A: RF-DETR Fine-tune — SSL backbone (${FRAC_PCT}%)"
echo "============================================================"

# Cek resume checkpoint untuk SSL
# if [ -f "${SSL_RESUME_CKPT}" ]; then
#     echo "=> RESUME: last.ckpt ditemukan di ${SSL_RESUME_CKPT}"
#     echo "=> Melanjutkan training SSL dari checkpoint..."

#     if [ "${NUM_GPUS}" -gt 1 ]; then
#         torchrun --nproc_per_node=${NUM_GPUS} --master_port=29500 \
#             src/train_rfdetr.py \
#             --config "${TEMP_CONFIG}" \
#             --ssl-backbone "${FINAL_BACKBONE}" \
#             --run-name "${SSL_RUN_NAME}" \
#             --resume "${SSL_RESUME_CKPT}"
#     else
#         python3 src/train_rfdetr.py \
#             --config "${TEMP_CONFIG}" \
#             --ssl-backbone "${FINAL_BACKBONE}" \
#             --run-name "${SSL_RUN_NAME}" \
#             --resume "${SSL_RESUME_CKPT}"
#     fi
# else
#     echo "=> Checkpoint SSL tidak ditemukan. Training dari AWAL dengan SSL backbone."

#     if [ "${NUM_GPUS}" -gt 1 ]; then
#         torchrun --nproc_per_node=${NUM_GPUS} --master_port=29500 \
#             src/train_rfdetr.py \
#             --config "${TEMP_CONFIG}" \
#             --ssl-backbone "${FINAL_BACKBONE}" \
#             --run-name "${SSL_RUN_NAME}"
#     else
#         python3 src/train_rfdetr.py \
#             --config "${TEMP_CONFIG}" \
#             --ssl-backbone "${FINAL_BACKBONE}" \
#             --run-name "${SSL_RUN_NAME}"
#     fi
# fi

mkdir -p /kaggle/working/checkpoints/rfdetr/rfdetr-frac100-ssl
cp /kaggle/input/datasets/arief666/rfdetr-frac100-ssl-ckpt/* \
  /kaggle/working/checkpoints/rfdetr/rfdetr-frac100-ssl/

# ==============================================================================
# PHASE 2B: RF-DETR Fine-tune — Baseline
# ==============================================================================
echo ""
echo "============================================================"
echo "PHASE 2B: RF-DETR Fine-tune — Baseline (${FRAC_PCT}%)"
echo "============================================================"

# Cek resume checkpoint untuk Baseline
if [ -f "${BASELINE_RESUME_CKPT}" ]; then
    echo "=> RESUME: last.ckpt ditemukan di ${BASELINE_RESUME_CKPT}"
    echo "=> Melanjutkan training Baseline dari checkpoint..."

    if [ "${NUM_GPUS}" -gt 1 ]; then
        torchrun --nproc_per_node=${NUM_GPUS} --master_port=29501 \
            src/train_rfdetr.py \
            --config "${TEMP_CONFIG}" \
            --run-name "${BASELINE_RUN_NAME}" \
            --resume "${BASELINE_RESUME_CKPT}"
    else
        python3 src/train_rfdetr.py \
            --config "${TEMP_CONFIG}" \
            --run-name "${BASELINE_RUN_NAME}" \
            --resume "${BASELINE_RESUME_CKPT}"
    fi
else
    echo "=> Checkpoint Baseline tidak ditemukan. Training dari AWAL (original DINOv2)."

    if [ "${NUM_GPUS}" -gt 1 ]; then
        torchrun --nproc_per_node=${NUM_GPUS} --master_port=29501 \
            src/train_rfdetr.py \
            --config "${TEMP_CONFIG}" \
            --run-name "${BASELINE_RUN_NAME}"
    else
        python3 src/train_rfdetr.py \
            --config "${TEMP_CONFIG}" \
            --run-name "${BASELINE_RUN_NAME}"
    fi
fi

# ==============================================================================
# PHASE 3: RSNA Official Evaluation
# ==============================================================================
echo ""
echo "============================================================"
echo "PHASE 3: RSNA Evaluation (${FRAC_PCT}%)"
echo "============================================================"

EVAL_DIR="/kaggle/working/evaluations/frac${FRAC_PCT}"
mkdir -p "${EVAL_DIR}"

# Find best checkpoint for each model
find_best_ckpt() {
    local dir="$1"
    for name in checkpoint_best_total.pth checkpoint_best_ema.pth checkpoint_best_regular.pth last.ckpt; do
        if [ -f "${dir}/${name}" ]; then
            echo "${dir}/${name}"
            return
        fi
    done
}

SSL_BEST=$(find_best_ckpt "${SSL_DIR}")
BASELINE_BEST=$(find_best_ckpt "${BASELINE_DIR}")

if [ -n "${SSL_BEST}" ]; then
    echo "=> Evaluating SSL: ${SSL_BEST}"
    python3 src/evaluate_rsna.py \
        --checkpoint "${SSL_BEST}" \
        --dataset-dir "${DATASET_DIR}" \
        --split valid \
        --model-name "SSL_frac${FRAC_PCT}" \
        --output "${EVAL_DIR}/rsna_ssl.json"
fi

if [ -n "${BASELINE_BEST}" ]; then
    echo "=> Evaluating Baseline: ${BASELINE_BEST}"
    python3 src/evaluate_rsna.py \
        --checkpoint "${BASELINE_BEST}" \
        --dataset-dir "${DATASET_DIR}" \
        --split valid \
        --model-name "Baseline_frac${FRAC_PCT}" \
        --output "${EVAL_DIR}/rsna_baseline.json"
fi

# ==============================================================================
# PHASE 4: Visualization & Comparison
# ==============================================================================
echo ""
echo "============================================================"
echo "PHASE 4: Generating Visualizations (${FRAC_PCT}%)"
echo "============================================================"

VIZ_DIR="/kaggle/working/visualizations/frac${FRAC_PCT}"

# Copy previous fraction metrics from repo (for cross-fraction tracker)
# These are committed JSON files from earlier runs
REPO_VIZ_DIR="/kaggle/working/ssl-rfdetr-pneumonia/visualizations"
if [ -d "${REPO_VIZ_DIR}" ]; then
    for prev_frac_dir in ${REPO_VIZ_DIR}/frac*/; do
        prev_frac_name=$(basename "${prev_frac_dir}")
        target="/kaggle/working/visualizations/${prev_frac_name}"
        if [ "${prev_frac_name}" != "frac${FRAC_PCT}" ] && [ ! -d "${target}" ]; then
            mkdir -p "${target}"
            cp -n "${prev_frac_dir}"metrics_frac*.json "${target}/" 2>/dev/null && \
                echo "  Copied ${prev_frac_name} metrics for cross-fraction comparison"
        fi
    done
fi

python3 src/visualize.py \
    --dataset-dir "${DATASET_DIR}" \
    --ssl-dir "${SSL_DIR}" \
    --baseline-dir "${BASELINE_DIR}" \
    --output-dir "${VIZ_DIR}" \
    --fraction ${FRAC_PCT}

echo ""
echo "============================================================"
echo "DONE: Fraction ${FRAC_PCT}% — $(date)"
echo "  SSL checkpoints:       ${SSL_DIR}"
echo "  Baseline checkpoints:  ${BASELINE_DIR}"
echo "  RSNA evaluation:       ${EVAL_DIR}"
echo "  Visualizations:        ${VIZ_DIR}"
echo "============================================================"

