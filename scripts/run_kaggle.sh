#!/bin/bash
# ==============================================================================
# run_kaggle.sh — Run SSL + Baseline + Supervised experiments for one data fraction
#
# Uses RF-DETR Custom Training API with RSNA eval callback.
# DDP handled internally by RF-DETR via devices="auto".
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

# --- NCCL Fix for Kaggle ---
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1

# --- Setup ---
pip install -q rfdetr albumentations wandb pycocotools scikit-learn tqdm pyyaml seaborn faster-coco-eval timm scipy

cd /kaggle/working/ssl-rfdetr-pneumonia
export PYTHONPATH="/kaggle/working/ssl-rfdetr-pneumonia:$PYTHONPATH"

mkdir -p src/data src/models src/utils src/callbacks
touch src/__init__.py src/data/__init__.py src/models/__init__.py src/utils/__init__.py src/callbacks/__init__.py

# --- GPU Detection ---
TOTAL_GPUS=$(python3 -c "import torch; print(torch.cuda.device_count())")
echo "Detected ${TOTAL_GPUS} GPU(s)"

# ==============================================================================
# INPUT PATHS
# ==============================================================================

# SSL Backbone (dari Phase 2 SSL pre-training — 100 epoch)
BACKBONE_INPUT_PATH="/kaggle/input/datasets/arief666/rfdetr-ssl-backbone-100ep/backbone_epoch_100.pth"

# Fallback: 50 epoch backbone
if [ ! -f "$BACKBONE_INPUT_PATH" ]; then
    BACKBONE_INPUT_PATH="/kaggle/input/datasets/arief666/rfdetr-final-backbonep16/backbone_epoch_50 (p16).pth"
fi

# ==============================================================================
# Verifikasi backbone
# ==============================================================================
if [ ! -f "$BACKBONE_INPUT_PATH" ]; then
    echo "WARNING: SSL Backbone not found. Skipping SSL experiments."
    SKIP_SSL=1
else
    SKIP_SSL=0
    echo "SSL Backbone: ${BACKBONE_INPUT_PATH}"
fi
FINAL_BACKBONE="$BACKBONE_INPUT_PATH"

# --- Output directories ---
RUN_NAME="rfdetr-frac${FRAC_PCT}"
SSL_DIR="/kaggle/working/checkpoints/rfdetr/${RUN_NAME}-ssl"
BASELINE_DIR="/kaggle/working/checkpoints/rfdetr/${RUN_NAME}-baseline"
SUPERVISED_DIR="/kaggle/working/checkpoints/rfdetr/${RUN_NAME}-supervised"

# --- Dataset dir per fraction ---
if [ "$FRAC_PCT" -eq 100 ]; then
    DATASET_DIR="/kaggle/working/dataset_coco"
else
    DATASET_DIR="/kaggle/working/dataset_coco_frac${FRAC_PCT}"
fi

# --- Temp config ---
TEMP_CONFIG="/tmp/finetune_frac${FRAC_PCT}.yaml"

# ==============================================================================
# PHASE 1: Prepare COCO dataset (1:1 balanced sampling)
# ==============================================================================
echo ""
echo "============================================================"
echo "PHASE 1: Preparing COCO dataset (${FRAC_PCT}% fraction, 1:1 balanced)"
echo "============================================================"

if [ -f "${DATASET_DIR}/train/_annotations.coco.json" ]; then
    echo "=> Dataset already exists at ${DATASET_DIR}, skipping preparation."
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

    python3 -m src.data.prepare_coco --config "${TEMP_CONFIG}"
fi

# Ensure config always exists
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
if [ "$SKIP_SSL" -eq 0 ]; then
    echo ""
    echo "============================================================"
    echo "PHASE 2A: RF-DETR Fine-tune — SSL backbone (${FRAC_PCT}%)"
    echo "============================================================"

    # DDP handled internally by RF-DETR via devices="auto" in train_rfdetr.py
    # torchrun only needed for spawning processes
    if [ "${TOTAL_GPUS}" -gt 1 ]; then
        torchrun --nproc_per_node=${TOTAL_GPUS} --master_port=29500 \
            -m src.train_rfdetr \
            --config "${TEMP_CONFIG}" \
            --ssl-backbone "${FINAL_BACKBONE}" \
            --run-name "${RUN_NAME}"
    else
        python3 -m src.train_rfdetr \
            --config "${TEMP_CONFIG}" \
            --ssl-backbone "${FINAL_BACKBONE}" \
            --run-name "${RUN_NAME}"
    fi
fi

# ==============================================================================
# PHASE 2B: RF-DETR Fine-tune — Baseline (original DINOv2)
# ==============================================================================
echo ""
echo "============================================================"
echo "PHASE 2B: RF-DETR Fine-tune — Baseline (${FRAC_PCT}%)"
echo "============================================================"

if [ "${TOTAL_GPUS}" -gt 1 ]; then
    torchrun --nproc_per_node=${TOTAL_GPUS} --master_port=29501 \
        -m src.train_rfdetr \
        --config "${TEMP_CONFIG}" \
        --run-name "${RUN_NAME}"
else
    python3 -m src.train_rfdetr \
        --config "${TEMP_CONFIG}" \
        --run-name "${RUN_NAME}"
fi

# ==============================================================================
# PHASE 2C: RF-DETR Fine-tune — ViT Supervised (ImageNet)
# ==============================================================================
echo ""
echo "============================================================"
echo "PHASE 2C: RF-DETR Fine-tune — ViT Supervised (${FRAC_PCT}%)"
echo "============================================================"

if [ "${TOTAL_GPUS}" -gt 1 ]; then
    torchrun --nproc_per_node=${TOTAL_GPUS} --master_port=29502 \
        -m src.train_rfdetr \
        --config "${TEMP_CONFIG}" \
        --supervised-backbone \
        --run-name "${RUN_NAME}"
else
    python3 -m src.train_rfdetr \
        --config "${TEMP_CONFIG}" \
        --supervised-backbone \
        --run-name "${RUN_NAME}"
fi

# ==============================================================================
# PHASE 3: RSNA Standalone Evaluation (valid + test splits)
# ==============================================================================
echo ""
echo "============================================================"
echo "PHASE 3: RSNA Standalone Evaluation (${FRAC_PCT}%)"
echo "============================================================"

EVAL_DIR="/kaggle/working/evaluations/frac${FRAC_PCT}"
mkdir -p "${EVAL_DIR}"

# Find best checkpoint
find_best_ckpt() {
    local dir="$1"
    for name in checkpoint_best_total.pth checkpoint_best_ema.pth checkpoint_best_regular.pth; do
        if [ -f "${dir}/${name}" ]; then
            echo "${dir}/${name}"
            return
        fi
    done
}

for SPLIT in valid test; do
    for MODE in ssl baseline supervised; do
        case $MODE in
            ssl)       CKPT_DIR="${SSL_DIR}" ;;
            baseline)  CKPT_DIR="${BASELINE_DIR}" ;;
            supervised) CKPT_DIR="${SUPERVISED_DIR}" ;;
        esac

        BEST=$(find_best_ckpt "${CKPT_DIR}")
        if [ -n "${BEST}" ]; then
            echo "=> Evaluating ${MODE} on ${SPLIT}: ${BEST}"
            python3 -m src.evaluate_rsna \
                --checkpoint "${BEST}" \
                --dataset-dir "${DATASET_DIR}" \
                --split "${SPLIT}" \
                --box-resize-factor 0.875 \
                --model-name "${MODE}_frac${FRAC_PCT}" \
                --output "${EVAL_DIR}/rsna_${MODE}_${SPLIT}.json"
        fi
    done
done

# ==============================================================================
# PHASE 4: Visualizations
# ==============================================================================
echo ""
echo "============================================================"
echo "PHASE 4: Generating Visualizations (${FRAC_PCT}%)"
echo "============================================================"

VIZ_DIR="/kaggle/working/visualizations/frac${FRAC_PCT}"

python3 -m src.visualize \
    --dataset-dir "${DATASET_DIR}" \
    --ssl-dir "${SSL_DIR}" \
    --baseline-dir "${BASELINE_DIR}" \
    --output-dir "${VIZ_DIR}" \
    --fraction ${FRAC_PCT} 2>/dev/null || echo "Visualization skipped (script may need update)"

echo ""
echo "============================================================"
echo "DONE: Fraction ${FRAC_PCT}% — $(date)"
echo "  SSL checkpoints:        ${SSL_DIR}"
echo "  Baseline checkpoints:   ${BASELINE_DIR}"
echo "  Supervised checkpoints: ${SUPERVISED_DIR}"
echo "  RSNA evaluation:        ${EVAL_DIR}"
echo "  Visualizations:         ${VIZ_DIR}"
echo "============================================================"
