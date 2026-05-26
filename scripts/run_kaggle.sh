#!/bin/bash
# ==============================================================================
# run_kaggle.sh — Full experiment pipeline for one data fraction
#
# Phases:
#   0. (Optional) SSL Pre-training — resume from checkpoint to 100 epochs
#   1. Prepare COCO dataset (1:1 balanced sampling)
#   2A. RF-DETR Fine-tune — SSL backbone
#   2B. RF-DETR Fine-tune — Baseline (original DINOv2)
#   2C. RF-DETR Fine-tune — ViT Supervised (ImageNet)
#   3. RSNA Standalone Evaluation (valid + test)
#   4. Visualizations
#
# IMPORTANT: RF-DETR fine-tuning defaults to stable single GPU via Custom PTL API.
#            Use --ddp only for controlled timing tests after the single-GPU baseline.
#
# Usage:
#   bash scripts/run_kaggle.sh 0.1                 # Fine-tune only (10%), single GPU
#   bash scripts/run_kaggle.sh 0.1 --ssl           # Include SSL pre-training
#   bash scripts/run_kaggle.sh 0.1 --mode ssl      # Run only one backbone mode: ssl, baseline, supervised, or all
#   bash scripts/run_kaggle.sh 0.1 --mode ssl --eval-all-modes  # Train ssl only, then compare all available modes
#   bash scripts/run_kaggle.sh 0.1 --mode none --eval-all-modes # Re-run eval + visualizations only
#   bash scripts/run_kaggle.sh 0.1 --ddp --epochs 2       # RF-DETR DDP timing smoke test, no Lightning val
#   bash scripts/run_kaggle.sh 0.1 --mode ssl --ddp --ddp-validate --epochs 2  # DDP + RF-DETR val per epoch
#   bash scripts/run_kaggle.sh 0.1 --mode ssl --ddp --ddp-validate --ddp-full-val --epochs 2  # DDP-safe val + standalone full RSNA
#   bash scripts/run_kaggle.sh 0.1 --mode ssl --ddp --ddp-val-with-negatives --epochs 2  # Experimental full Lightning val incl. negatives
#   bash scripts/run_kaggle.sh 0.1 --mode ssl --ddp --ddp-standalone-eval-interval 5  # Experimental rank-0 full eval every 5 epochs
#   ALLOW_DDP_ZERO_EMPTY_MAP=1 bash scripts/run_kaggle.sh 0.1 --mode ssl --ddp --ddp-zero-empty-map --epochs 2  # Known-unsafe deadlock experiment
#   bash scripts/run_kaggle.sh 0.1 --ddp --ddp-eval-after --epochs 2  # DDP train + standalone eval
#   bash scripts/run_kaggle.sh 0.1 --ssl --ddp --epochs 2 # SSL + RF-DETR DDP timing
#
# Background:
#   nohup bash scripts/run_kaggle.sh 0.1 > /kaggle/working/pipeline.log 2>&1 &
# ==============================================================================

set -e

# --- Parse arguments ---
FRACTION="${1:-0.1}"
if [ "$#" -gt 0 ]; then
    shift
fi
RUN_SSL_PRETRAIN=0
RUN_DDP=0
RUN_DDP_VALIDATE=0
RUN_DDP_FULL_VAL=0
RUN_DDP_VAL_WITH_NEGATIVES=0
RUN_DDP_ZERO_EMPTY_MAP=0
RUN_DDP_EVAL_AFTER=0
RUN_DDP_RSNA=0
DDP_VAL_FRACTION=""
DDP_STANDALONE_EVAL_INTERVAL="${DDP_STANDALONE_EVAL_INTERVAL:-0}"
DDP_STANDALONE_EVAL_SPLITS="${DDP_STANDALONE_EVAL_SPLITS:-valid}"
OVERRIDE_EPOCHS=""
RUN_MODE="all"
EVAL_ALL_MODES=0
RUN_SEED="${RUN_SEED:-42}"
while [ "$#" -gt 0 ]; do
    case "$1" in
        --ssl)
            RUN_SSL_PRETRAIN=1
            ;;
        --ddp)
            RUN_DDP=1
            ;;
        --ddp-validate)
            RUN_DDP_VALIDATE=1
            ;;
        --ddp-full-val)
            RUN_DDP_VALIDATE=1
            RUN_DDP_FULL_VAL=1
            RUN_DDP_RSNA=1
            RUN_DDP_EVAL_AFTER=1
            ;;
        --ddp-val-with-negatives)
            RUN_DDP_VALIDATE=1
            RUN_DDP_VAL_WITH_NEGATIVES=1
            RUN_DDP_EVAL_AFTER=1
            ;;
        --ddp-zero-empty-map)
            RUN_DDP_VALIDATE=1
            RUN_DDP_VAL_WITH_NEGATIVES=1
            RUN_DDP_ZERO_EMPTY_MAP=1
            RUN_DDP_EVAL_AFTER=1
            ;;
        --ddp-standalone-eval-interval)
            shift
            if [ "$#" -eq 0 ]; then
                echo "Missing value for --ddp-standalone-eval-interval"
                exit 1
            fi
            DDP_STANDALONE_EVAL_INTERVAL="$1"
            RUN_DDP_EVAL_AFTER=1
            ;;
        --ddp-standalone-eval-splits)
            shift
            if [ "$#" -eq 0 ]; then
                echo "Missing value for --ddp-standalone-eval-splits"
                exit 1
            fi
            DDP_STANDALONE_EVAL_SPLITS="$1"
            ;;
        --ddp-eval-after)
            RUN_DDP_EVAL_AFTER=1
            ;;
        --ddp-rsna)
            RUN_DDP_RSNA=1
            ;;
        --val-fraction)
            shift
            if [ "$#" -eq 0 ]; then
                echo "Missing value for --val-fraction"
                exit 1
            fi
            DDP_VAL_FRACTION="$1"
            ;;
        --epochs)
            shift
            if [ "$#" -eq 0 ]; then
                echo "Missing value for --epochs"
                exit 1
            fi
            OVERRIDE_EPOCHS="$1"
            ;;
        --mode)
            shift
            if [ "$#" -eq 0 ]; then
                echo "Missing value for --mode"
                exit 1
            fi
            RUN_MODE="$1"
            case "$RUN_MODE" in
                all|none|ssl|baseline|supervised) ;;
                *)
                    echo "Invalid --mode: ${RUN_MODE}. Use all, none, ssl, baseline, or supervised."
                    exit 1
                    ;;
            esac
            ;;
        --eval-all-modes)
            EVAL_ALL_MODES=1
            ;;
        --seed)
            shift
            if [ "$#" -eq 0 ]; then
                echo "Missing value for --seed"
                exit 1
            fi
            RUN_SEED="$1"
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
    shift
done

if ! [[ "${DDP_STANDALONE_EVAL_INTERVAL}" =~ ^[0-9]+$ ]]; then
    echo "Invalid --ddp-standalone-eval-interval: ${DDP_STANDALONE_EVAL_INTERVAL}. Use a non-negative integer."
    exit 1
fi
if ! [[ "${RUN_SEED}" =~ ^[0-9]+$ ]]; then
    echo "Invalid --seed: ${RUN_SEED}. Use a non-negative integer."
    exit 1
fi
if [ "$RUN_DDP_ZERO_EMPTY_MAP" -eq 1 ] && [ "${ALLOW_DDP_ZERO_EMPTY_MAP:-0}" -ne 1 ]; then
    echo "ERROR: --ddp-zero-empty-map is currently a known-unsafe experiment and still deadlocks on Kaggle DDP."
    echo "Use --ddp-full-val for stable runs. To reproduce the failed experiment anyway, set ALLOW_DDP_ZERO_EMPTY_MAP=1."
    exit 1
fi
if [ "$RUN_MODE" = "none" ] && [ "$EVAL_ALL_MODES" -ne 1 ]; then
    echo "ERROR: --mode none skips all training modes. Add --eval-all-modes to run evaluation/visualization from existing checkpoints."
    exit 1
fi

FRAC_PCT=$(python3 -c "print(int(float('${FRACTION}') * 100))")
echo "============================================================"
echo "Pipeline: Fraction ${FRAC_PCT}% - $(date)"
echo "============================================================"

# --- NCCL Fix for Kaggle ---
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
export NCCL_ASYNC_ERROR_HANDLING=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export PYTHONHASHSEED="${RUN_SEED}"
export EXPERIMENT_SEED="${RUN_SEED}"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"

# --- Clean up stale torchrun env vars to prevent conflicts ---
unset RANK LOCAL_RANK WORLD_SIZE MASTER_ADDR MASTER_PORT GROUP_RANK LOCAL_WORLD_SIZE

# --- Setup ---
pip install -q rfdetr albumentations wandb pycocotools scikit-learn tqdm pyyaml seaborn faster-coco-eval timm scipy

cd /kaggle/working/ssl-rfdetr-pneumonia
export PYTHONPATH="/kaggle/working/ssl-rfdetr-pneumonia:$PYTHONPATH"

mkdir -p src/data src/models src/utils src/callbacks
touch src/__init__.py src/data/__init__.py src/models/__init__.py src/utils/__init__.py src/callbacks/__init__.py

# --- GPU Detection ---
TOTAL_GPUS=$(python3 -c "import torch; print(torch.cuda.device_count())")
echo "Detected ${TOTAL_GPUS} GPU(s)"
if [ "$RUN_DDP" -eq 1 ] && [ "${TOTAL_GPUS}" -le 1 ]; then
    echo "WARNING: --ddp requested but only ${TOTAL_GPUS} GPU found; falling back to single GPU."
    RUN_DDP=0
fi

TRAIN_LAUNCH=(python3 -m src.train_rfdetr)
TRAIN_EXTRA_ARGS=()
if [ "$RUN_DDP" -eq 1 ]; then
    export OMP_NUM_THREADS=1
    TRAIN_LAUNCH=(torchrun --nproc_per_node="${TOTAL_GPUS}" --master_port=29501 -m src.train_rfdetr)
    TRAIN_EXTRA_ARGS=(
        --ddp
        --devices auto
        --strategy ddp_find_unused_parameters_true
        --grad-accum-steps 1
        --num-workers 2
        --checkpoint-interval "${DDP_CHECKPOINT_INTERVAL:-50}"
        --num-sanity-val-steps 0
    )
    if [ "$RUN_DDP_VALIDATE" -eq 1 ]; then
        TRAIN_EXTRA_ARGS+=(--eval-interval 1)
        if [ "$RUN_DDP_VAL_WITH_NEGATIVES" -eq 1 ]; then
            TRAIN_EXTRA_ARGS+=(--ddp-val-with-negatives --rsna-eval-interval 0)
            if [ "$RUN_DDP_ZERO_EMPTY_MAP" -eq 1 ]; then
                TRAIN_EXTRA_ARGS+=(--ddp-map-zero-update)
            fi
        elif [ "$RUN_DDP_FULL_VAL" -eq 1 ]; then
            TRAIN_EXTRA_ARGS+=(--ddp-full-val --rsna-eval-interval 0)
        elif [ "$RUN_DDP_RSNA" -eq 0 ]; then
            TRAIN_EXTRA_ARGS+=(--rsna-eval-interval 0)
        fi
        if [ -n "$DDP_VAL_FRACTION" ]; then
            TRAIN_EXTRA_ARGS+=(--limit-val-batches "${DDP_VAL_FRACTION}")
        fi
        if [ "$RUN_DDP_ZERO_EMPTY_MAP" -eq 1 ]; then
            echo "RF-DETR fine-tuning: DDP EXPERIMENT + full Lightning validation with zero-empty MAP patch (${TOTAL_GPUS} GPUs)"
            echo "DDP validation experiment: valid/test include negative no-annotation images; RF-DETR COCO callback is monkey-patched to emit zero-length MAP entries while keeping torchmetrics sync enabled."
        elif [ "$RUN_DDP_VAL_WITH_NEGATIVES" -eq 1 ]; then
            echo "RF-DETR fine-tuning: DDP EXPERIMENT + full Lightning validation (${TOTAL_GPUS} GPUs, valid/test include negative no-annotation images)"
            echo "DDP validation experiment: sync_on_compute is patched off for MAP metrics; RSNA per-epoch callback is disabled to isolate RF-DETR validation."
        elif [ "$RUN_DDP_FULL_VAL" -eq 1 ]; then
            echo "RF-DETR fine-tuning: DDP + safe Lightning validation (${TOTAL_GPUS} GPUs, positive-only val for RF-DETR tables, grad_accum_steps=1, workers/rank=2)"
            echo "DDP full validation: full no-annotation validation is unsafe inside Lightning DDP; use standalone Phase 3 for full RSNA + COCO-style metrics."
        else
            echo "RF-DETR fine-tuning: DDP + Lightning validation (${TOTAL_GPUS} GPUs, COCO val per epoch, grad_accum_steps=1, workers/rank=2)"
            echo "DDP validation safety: RF-DETR Lightning val/test annotations will exclude empty images; standalone RSNA eval still uses the full split."
            if [ "$RUN_DDP_RSNA" -eq 1 ]; then
                echo "DDP RSNA callback: enabled (experimental)"
            else
                echo "DDP RSNA callback: disabled; use standalone RSNA eval for the key metric"
            fi
        fi
    else
        TRAIN_EXTRA_ARGS+=(
            --rsna-eval-interval 0
            --limit-val-batches 0
        )
        echo "RF-DETR fine-tuning: DDP train-only mode (${TOTAL_GPUS} GPUs, find_unused_parameters=true, Lightning validation disabled, grad_accum_steps=1, workers/rank=2)"
    fi
    if [ "$RUN_DDP_EVAL_AFTER" -eq 1 ]; then
        echo "DDP post-training standalone evaluation: enabled"
    else
        echo "DDP post-training standalone evaluation: disabled"
    fi
else
    echo "RF-DETR fine-tuning: single GPU; SSL pre-training can use torchrun"
fi
TRAIN_EXTRA_ARGS+=(--seed "${RUN_SEED}")
if [ "${DDP_STANDALONE_EVAL_INTERVAL}" -gt 0 ]; then
    TRAIN_EXTRA_ARGS+=(
        --standalone-eval-interval "${DDP_STANDALONE_EVAL_INTERVAL}"
        --standalone-eval-splits "${DDP_STANDALONE_EVAL_SPLITS}"
    )
    echo "Standalone full RSNA/COCO-style eval during training: every ${DDP_STANDALONE_EVAL_INTERVAL} epoch(s), splits=${DDP_STANDALONE_EVAL_SPLITS}"
fi
if [ -n "$OVERRIDE_EPOCHS" ]; then
    TRAIN_EXTRA_ARGS+=(--epochs "${OVERRIDE_EPOCHS}")
    echo "RF-DETR epoch override: ${OVERRIDE_EPOCHS}"
fi
echo "RF-DETR run mode: ${RUN_MODE}"
echo "RF-DETR eval all modes: ${EVAL_ALL_MODES}"
echo "Experiment seed: ${RUN_SEED}"

# ==============================================================================
# INPUT PATHS
# ==============================================================================

# SSL Backbone checkpoint (for resume or fine-tuning)
SSL_CKPT_RESUME="/kaggle/input/datasets/arief666/rfdetr-ssl-checkpoint/ssl_checkpoint.pth"
BACKBONE_100EP="/kaggle/input/datasets/arief666/rfdetr-final-backbonep16/backbone_epoch_100.pth"
BACKBONE_100EP_LEGACY="/kaggle/input/datasets/arief666/rfdetr-ssl-backbone-100ep/backbone_epoch_100.pth"
BACKBONE_50EP="/kaggle/input/datasets/arief666/rfdetr-final-backbonep16/backbone_epoch_50 (p16).pth"

# Determine best available backbone
if [ -f "$BACKBONE_100EP" ]; then
    FINAL_BACKBONE="$BACKBONE_100EP"
    echo "SSL Backbone: ${FINAL_BACKBONE} (100 epoch)"
elif [ -f "$BACKBONE_100EP_LEGACY" ]; then
    FINAL_BACKBONE="$BACKBONE_100EP_LEGACY"
    echo "SSL Backbone: ${FINAL_BACKBONE} (100 epoch legacy path)"
elif [ -f "$BACKBONE_50EP" ]; then
    FINAL_BACKBONE="$BACKBONE_50EP"
    echo "SSL Backbone: ${FINAL_BACKBONE} (50 epoch - will resume to 100 if --ssl flag set)"
else
    FINAL_BACKBONE=""
    echo "WARNING: No SSL backbone found. SSL experiments will be skipped."
fi

SKIP_SSL=0
if [ -z "$FINAL_BACKBONE" ]; then
    SKIP_SSL=1
fi

mode_enabled() {
    local mode="$1"
    if [ "$RUN_MODE" = "none" ]; then
        return 1
    fi
    if [ "$mode" = "ssl" ] && [ "$SKIP_SSL" -ne 0 ]; then
        return 1
    fi
    [ "$RUN_MODE" = "all" ] || [ "$RUN_MODE" = "$mode" ]
}

eval_mode_enabled() {
    local mode="$1"
    if [ "$mode" = "ssl" ] && [ "$SKIP_SSL" -ne 0 ]; then
        return 1
    fi
    if [ "$EVAL_ALL_MODES" -eq 1 ]; then
        return 0
    fi
    mode_enabled "$mode"
}

# --- Output directories ---
RUN_SUFFIX=""
if [ "$RUN_DDP" -eq 1 ]; then
    RUN_SUFFIX="-ddp"
fi

RUN_NAME="rfdetr-frac${FRAC_PCT}${RUN_SUFFIX}"
SSL_DIR="/kaggle/working/checkpoints/rfdetr/${RUN_NAME}-ssl"
BASELINE_DIR="/kaggle/working/checkpoints/rfdetr/${RUN_NAME}-baseline"
SUPERVISED_DIR="/kaggle/working/checkpoints/rfdetr/${RUN_NAME}-supervised"

print_disk_usage() {
    echo "Disk usage:"
    df -h /kaggle/working /tmp || true
}

cleanup_transient_checkpoints() {
    local dir="$1"
    [ -d "$dir" ] || return 0

    local removed=0
    shopt -s nullglob
    for f in "$dir"/checkpoint_*.ckpt "$dir"/last.ckpt "$dir"/*.tmp; do
        rm -f "$f" && removed=$((removed + 1))
    done
    shopt -u nullglob

    if [ "$removed" -gt 0 ]; then
        echo "Cleaned ${removed} transient Lightning checkpoint(s) from ${dir}"
    fi
}

cleanup_all_transient_checkpoints() {
    cleanup_transient_checkpoints "${SSL_DIR}"
    cleanup_transient_checkpoints "${BASELINE_DIR}"
    cleanup_transient_checkpoints "${SUPERVISED_DIR}"
}

ensure_free_space() {
    local min_gb="${KAGGLE_MIN_FREE_GB:-${MIN_FREE_GB:-4}}"
    local avail_kb
    avail_kb=$(df -Pk /kaggle/working | awk 'NR==2 {print $4}')
    local min_kb=$((min_gb * 1024 * 1024))

    if [ "${avail_kb:-0}" -lt "$min_kb" ]; then
        echo "WARNING: Low /kaggle/working free space. Cleaning transient checkpoints..."
        cleanup_all_transient_checkpoints
        print_disk_usage
        avail_kb=$(df -Pk /kaggle/working | awk 'NR==2 {print $4}')
    fi

    if [ "${avail_kb:-0}" -lt "$min_kb" ]; then
        echo "ERROR: /kaggle/working has less than ${min_gb}GB free. Stop before training to avoid corrupted checkpoint writes."
        exit 1
    fi
}

cleanup_all_transient_checkpoints
trap cleanup_all_transient_checkpoints EXIT
ensure_free_space

# --- Dataset dir per fraction ---
if [ "$FRAC_PCT" -eq 100 ]; then
    DATASET_DIR="/kaggle/working/dataset_coco"
else
    DATASET_DIR="/kaggle/working/dataset_coco_frac${FRAC_PCT}"
fi

# --- Temp config ---
TEMP_CONFIG="/tmp/finetune_frac${FRAC_PCT}.yaml"

# ==============================================================================
# PHASE 0 (Optional): SSL Pre-training — Resume to 100 epochs
# ==============================================================================
if [ "$RUN_SSL_PRETRAIN" -eq 1 ] && { [ "$RUN_MODE" = "all" ] || [ "$RUN_MODE" = "ssl" ]; }; then
    echo ""
    echo "============================================================"
    echo "PHASE 0: SSL Pre-training (DINOv2 continual, target: 100 epochs)"
    echo "============================================================"

    SSL_RESUME_ARG=""
    if [ -f "$SSL_CKPT_RESUME" ]; then
        echo "=> Resuming from: ${SSL_CKPT_RESUME}"
        SSL_RESUME_ARG="--resume ${SSL_CKPT_RESUME}"
    else
        echo "=> Starting from scratch (no resume checkpoint found)"
    fi

    # SSL pre-training uses ALL images (no fraction), DDP via torchrun
    # (SSL training uses custom DDP, not Lightning)
    if [ "${TOTAL_GPUS}" -gt 1 ]; then
        torchrun --nproc_per_node=${TOTAL_GPUS} --master_port=29500 \
            -m src.train_ssl \
            --config configs/ssl_pretrain.yaml \
            ${SSL_RESUME_ARG}
    else
        python3 -m src.train_ssl \
            --config configs/ssl_pretrain.yaml \
            ${SSL_RESUME_ARG}
    fi

    # Update backbone path to the newly trained one
    NEW_BACKBONE="/kaggle/working/checkpoints/ssl/backbone_epoch_100.pth"
    if [ -f "$NEW_BACKBONE" ]; then
        FINAL_BACKBONE="$NEW_BACKBONE"
        SKIP_SSL=0
        echo "=> SSL pre-training complete. Backbone: ${FINAL_BACKBONE}"
    else
        echo "=> WARNING: Expected backbone not found at ${NEW_BACKBONE}"
        echo "=> Using available backbone: ${FINAL_BACKBONE}"
    fi
fi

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
cfg.setdefault('training', {})['seed'] = int('${RUN_SEED}')
with open('${TEMP_CONFIG}', 'w') as f:
    yaml.dump(cfg, f)
print('Config written to ${TEMP_CONFIG}')
print(f'  data_fraction: {cfg[\"data\"][\"data_fraction\"]}')
print(f'  dataset_dir: {cfg[\"data\"][\"dataset_dir\"]}')
print(f'  seed: {cfg[\"training\"][\"seed\"]}')
"

    python3 -m src.data.prepare_coco --config "${TEMP_CONFIG}"
fi

# Always refresh the temp config so --mode none / re-eval runs cannot reuse a stale fraction path or seed.
python3 -c "
import yaml
with open('configs/finetune_rfdetr.yaml') as f:
    cfg = yaml.safe_load(f)
cfg['data']['data_fraction'] = ${FRACTION}
cfg['data']['dataset_dir'] = '${DATASET_DIR}'
cfg.setdefault('training', {})['seed'] = int('${RUN_SEED}')
with open('${TEMP_CONFIG}', 'w') as f:
    yaml.dump(cfg, f)
print('Config refreshed at ${TEMP_CONFIG}')
print(f'  data_fraction: {cfg[\"data\"][\"data_fraction\"]}')
print(f'  dataset_dir: {cfg[\"data\"][\"dataset_dir\"]}')
print(f'  seed: {cfg[\"training\"][\"seed\"]}')
"

# ==============================================================================
# PHASE 2A: RF-DETR Fine-tune — SSL backbone
# ==============================================================================
if mode_enabled ssl; then
    echo ""
    echo "============================================================"
    echo "PHASE 2A: RF-DETR Fine-tune - SSL backbone (${FRAC_PCT}%)"
    echo "============================================================"

    ensure_free_space

    "${TRAIN_LAUNCH[@]}" \
        --config "${TEMP_CONFIG}" \
        --ssl-backbone "${FINAL_BACKBONE}" \
        --run-name "${RUN_NAME}" \
        "${TRAIN_EXTRA_ARGS[@]}"
    cleanup_transient_checkpoints "${SSL_DIR}"
    ensure_free_space
fi

# ==============================================================================
# PHASE 2B: RF-DETR Fine-tune — Baseline (original DINOv2)
# ==============================================================================
if mode_enabled baseline; then
    echo ""
    echo "============================================================"
    echo "PHASE 2B: RF-DETR Fine-tune - Baseline (${FRAC_PCT}%)"
    echo "============================================================"

    ensure_free_space

    "${TRAIN_LAUNCH[@]}" \
        --config "${TEMP_CONFIG}" \
        --run-name "${RUN_NAME}" \
        "${TRAIN_EXTRA_ARGS[@]}"
    cleanup_transient_checkpoints "${BASELINE_DIR}"
    ensure_free_space
fi

# ==============================================================================
# PHASE 2C: RF-DETR Fine-tune — ViT Supervised (ImageNet)
# ==============================================================================
if mode_enabled supervised; then
    echo ""
    echo "============================================================"
    echo "PHASE 2C: RF-DETR Fine-tune - ViT Supervised (${FRAC_PCT}%)"
    echo "============================================================"

    ensure_free_space

    "${TRAIN_LAUNCH[@]}" \
        --config "${TEMP_CONFIG}" \
        --supervised-backbone \
        --run-name "${RUN_NAME}" \
        "${TRAIN_EXTRA_ARGS[@]}"
    cleanup_transient_checkpoints "${SUPERVISED_DIR}"
    ensure_free_space
fi

if [ "$RUN_DDP" -eq 1 ] && [ "$RUN_DDP_VALIDATE" -eq 0 ] && [ "$RUN_DDP_EVAL_AFTER" -eq 0 ] && [ "$EVAL_ALL_MODES" -eq 0 ]; then
    echo ""
    echo "============================================================"
    echo "DONE: DDP timing run (${FRAC_PCT}%) - validation/evaluation skipped by design"
    echo "  SSL checkpoints:        ${SSL_DIR}"
    echo "  Baseline checkpoints:   ${BASELINE_DIR}"
    echo "  Supervised checkpoints: ${SUPERVISED_DIR}"
    echo "============================================================"
    exit 0
fi

if [ "$RUN_DDP" -eq 1 ]; then
    echo ""
    echo "============================================================"
    echo "DDP training complete (${FRAC_PCT}%) - running standalone RSNA evaluation"
    echo "============================================================"
fi

# ==============================================================================
# PHASE 3: RSNA Standalone Evaluation (valid + test splits)
# ==============================================================================
echo ""
echo "============================================================"
echo "PHASE 3: RSNA Standalone Evaluation (${FRAC_PCT}%)"
echo "============================================================"

EVAL_DIR="/kaggle/working/evaluations/frac${FRAC_PCT}${RUN_SUFFIX}"
mkdir -p "${EVAL_DIR}"

# Find best checkpoint
find_best_ckpt() {
    local dir="$1"
    for name in checkpoint_best_total.pth checkpoint_best_ema.pth checkpoint_best_regular.pth checkpoint_final.pth checkpoint.pth last.ckpt; do
        if [ -f "${dir}/${name}" ]; then
            echo "${dir}/${name}"
            return
        fi
    done

    local latest
    latest=$(ls -1t "${dir}"/checkpoint_*.pth 2>/dev/null | head -n 1 || true)
    if [ -z "${latest}" ]; then
        latest=$(ls -1t "${dir}"/checkpoint_*.ckpt 2>/dev/null | head -n 1 || true)
    fi
    if [ -n "${latest}" ]; then
        echo "${latest}"
    fi
}

for SPLIT in valid test; do
    for MODE in ssl baseline supervised; do
        if ! eval_mode_enabled "$MODE"; then
            continue
        fi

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
                --model-name "${MODE}_frac${FRAC_PCT}${RUN_SUFFIX}" \
                --output "${EVAL_DIR}/rsna_${MODE}_${SPLIT}.json"
        else
            echo "[Skip] No RF-DETR inference checkpoint found for ${MODE} on ${SPLIT}: ${CKPT_DIR}"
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

VIZ_ROOT="${VIZ_ROOT:-/kaggle/working/visualizations/exp2}"
VIZ_DIR="${VIZ_ROOT}/frac${FRAC_PCT}${RUN_SUFFIX}"

python3 -m src.visualize \
    --dataset-dir "${DATASET_DIR}" \
    --ssl-dir "${SSL_DIR}" \
    --baseline-dir "${BASELINE_DIR}" \
    --supervised-dir "${SUPERVISED_DIR}" \
    --eval-dir "${EVAL_DIR}" \
    --output-dir "${VIZ_DIR}" \
    --fraction ${FRAC_PCT} 2>/dev/null || echo "Visualization skipped (script may need update)"

echo ""
echo "============================================================"
echo "DONE: Fraction ${FRAC_PCT}% - $(date)"
echo "  SSL checkpoints:        ${SSL_DIR}"
echo "  Baseline checkpoints:   ${BASELINE_DIR}"
echo "  Supervised checkpoints: ${SUPERVISED_DIR}"
echo "  RSNA evaluation:        ${EVAL_DIR}"
echo "  Visualizations:         ${VIZ_DIR}"
echo "============================================================"
