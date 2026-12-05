#!/usr/bin/env bash
# ==============================================================================
# run_new_train.sh — Launcher modular & fleksibel untuk pipeline new_train (Kaggle)
#
# ALUR 4 FASE OTOMATIS (jika tidak memakai --eval-only / --viz-only / --skip-*):
#   Phase 0 (opsional) : --restore-from menyalin manifest/checkpoint/eval dari Output Kaggle lama
#   Phase 1 (Data)     : Menyiapkan RSNA COCO 80/10/10 konstan (default: distribusi NATURAL)
#   Phase 2 (Train)    : Training RF-DETR Small + evaluasi COCO & RSNA resmi setiap epoch
#   Phase 3 (Eval)     : Evaluasi standalone RSNA resmi + COCO di `valid` (+ `test` jika --run-test)
#   Phase 4 (Viz)      : Grafik training, perbandingan mode, kurva per-IoU, error profile,
#                        deteksi TP/FP/FN, uji statistik (Wilcoxon/McNemar/Bootstrap), tabel CSV/MD
#
# ==============================================================================
# DAFTAR LENGKAP FLAG & FUNGSINYA
# ==============================================================================
#
# [A] FRAKSI DATA & MODE EKSPERIMEN
#   <FRACTION> (argumen pertama, default: 1.0)
#       Fraksi data train bertingkat: 0.25 | 0.5 | 0.75 | 1.0 (valid & test selalu 100% tetap).
#   --mode <baseline|ssl|supervised|all|none>
#       Pilih backbone yang dilatih:
#         baseline   = RF-DETR Small bawaan (DINOv2 natural)
#         ssl        = Continual SSL backbone CXR Patch-16 (backbone_epoch_100.pth)
#         supervised = ViT-S/16 supervised ImageNet (timm)
#         all        = Jalankan baseline -> ssl -> supervised berurutan
#         none       = Tidak melatih mode apa pun (dipakai otomatis saat --viz-only)
#       Alias cepat: --baseline-only | --ssl-only | --supervised-only | --all-modes
#   --smoke / --smoke-fullval
#       Uji cepat 2 epoch (128 train; --smoke pakai 64 valid, --smoke-fullval pakai semua 2.668 valid).
#   --balanced
#       Opsional: seimbangkan split TRAIN 1:1 pos:neg (valid & test tetap natural).
#       Disimpan di folder terpisah (`_bal`) agar tidak menimpa eksperimen natural.
#   --ssl-backbone PATH
#       Override file bobot SSL (mis. uji ablasi `backbone_epoch_50 (p16).pth`).
#   --supervised-backbone PATH / --supervised-model-id ID
#       Override bobot lokal atau nama model timm untuk mode supervised.
#
# [B] GPU, HYPERPARAMETER & LOGGING
#   --single-gpu
#       Paksa training 1 GPU (`CUDA_VISIBLE_DEVICES=0`, tanpa DDP/NCCL -> 100% bebas deadlock).
#       Otomatis menyetel `grad_accum_steps=2` agar effective batch size tetap 16 (setara DDP 2 GPU).
#   --gpu-id <0|1>
#       Pilih GPU spesifik (otomatis mengaktifkan --single-gpu).
#   --epochs N / --batch-size N / --grad-accum-steps N / --num-workers N
#       Override hyperparameter dari configs/rfdetr_research.yaml.
#   --resolution N / --eval-interval N / --lr-scheduler <cosine|step> / --seed N
#       Override resolusi (default 512), interval validasi, scheduler LR, dan seed (default 42).
#   --early-stopping / --no-early-stopping / --patience N
#       Aktifkan (default YAML: ON, patience=12) atau matikan early stopping untuk menghemat kuota GPU.
#   --run-name NAME       : Override nama folder checkpoint & nama run Forge/W&B (mode tunggal).
#   --config PATH         : Path file YAML config alternatif.
#   --manifest PATH       : Path file rsna_split_manifest.csv kustom.
#   --force-prepare       : Paksa rebuild dataset COCO meski folder sudah ada.
#   --no-wandb            : Matikan Forge / Weights & Biases (pakai CSVLogger lokal saja).
#
# [C] EVALUASI RESMI RSNA (PER-EPOCH & STANDALONE)
#   --rsna-eval / --no-rsna-eval
#       Nyalakan (default) atau matikan tabel metrik RSNA resmi per-epoch di bawah `Val (ema)`.
#   --rsna-eval-interval N
#       Hitung metrik RSNA per-epoch setiap N epoch (default: 1).
#   --box-resize-factor F
#       Skala ulang bounding box prediksi saat evaluasi RSNA (default: 1.0; mis. 0.875 untuk eksperimen).
#   --eval-only
#       Lewati Phase 2 (training) & Phase 4 (viz); HANYA jalankan Phase 3 (evaluasi standalone).
#   --eval-all-modes
#       Saat Phase 3, evaluasi semua mode (baseline, ssl, supervised) yang folder checkpoint-nya ada.
#   --skip-eval
#       Lewati Phase 3 (evaluasi standalone) setelah training selesai.
#   --run-test
#       Aktifkan evaluasi pada split `test` menggunakan confidence threshold yang DIBEKUKAN dari `valid`
#       (serta membuat tabel/visualisasi split `test` di Phase 4). Tanpa flag ini, hanya `valid` yang dievaluasi.
#
# [D] VISUALISASI & PERBANDINGAN AKHIR
#   --viz-only
#       Lewati Phase 2 (train) & Phase 3 (eval); HANYA jalankan Phase 4 (grafik, tabel, uji statistik).
#   --skip-viz
#       Lewati Phase 4 (visualisasi & perbandingan).
#   --skip-qualitative
#       Lewati render gambar contoh deteksi X-ray (TP/FP/FN & side-by-side) agar Phase 4 selesai < 5 detik.
#
# [E] PROTEKSI SESI 12 JAM KAGGLE, RESUME & RESTORE LINTAS AKUN / SAVE VERSION
#   --max-session-minutes N
#       Berhenti bersih setelah N menit (default YAML: 600 menit = 10 jam) & simpan `last.ckpt`
#       + `run_status.json` sebelum batas 12 jam Kaggle.
#   --max-session-epochs N
#       Berhenti bersih setelah N epoch pada sesi ini (mis. 25 atau 30 epoch untuk sesi 1 fraksi 100%).
#   --resume [PATH] / --resume-ckpt PATH
#       Lanjutkan training dari `output_dir/last.ckpt` (jika tanpa PATH) atau dari file .ckpt tertentu.
#       Riwayat `metrics.csv` dan grafik Forge/W&B otomatis tersambung pada run yang sama.
#   --restore-from PATH
#       Impor `rsna_split_manifest.csv`, checkpoint, eval JSON, dan visualisasi dari Output Kaggle
#       sebelumnya (`/kaggle/input/<nama-output>`). Boleh dipakai BERKALI-KALI dalam satu command!
#   --keep-all-checkpoints
#       Jangan hapus `checkpoint_{epoch}.ckpt` periodik (hati-hati batas disk 19.5 GiB Kaggle).
#
# ==============================================================================
# CONTOH KOMBINASI PALING SERING DIPAKAI
# ==============================================================================
#   1) Train 1 mode + eval valid & test + visualisasi lengkap (paling aman di Kaggle):
#      bash scripts/run_new_train.sh 0.25 --mode baseline --single-gpu --run-test
#
#   2) Fraksi 100% dibagi 2 sesi Kaggle (Sesi 1 stop aman di 10 jam, Sesi 2 resume + eval test):
#      # Sesi 1:
#      bash scripts/run_new_train.sh 1.0 --mode ssl --single-gpu --max-session-minutes 600 --skip-eval --skip-viz
#      # Sesi 2 (attach output Sesi 1 lewat "+ Add Input"):
#      bash scripts/run_new_train.sh 1.0 --mode ssl --single-gpu --restore-from /kaggle/input/<out-s1> --resume --run-test
#
#   3) Gabungkan hasil 3 mode (dari 3 Save Version / lintas akun) untuk evaluasi test + perbandingan akhir:
#      bash scripts/run_new_train.sh 0.25 --eval-only --eval-all-modes --run-test \
#          --restore-from /kaggle/input/<out-base> \
#          --restore-from /kaggle/input/<out-ssl> \
#          --restore-from /kaggle/input/<out-sup>
#      bash scripts/run_new_train.sh 0.25 --viz-only --run-test
# ==============================================================================

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG_PATH="${REPO_ROOT}/configs/rfdetr_research.yaml"
MANIFEST_PATH="/kaggle/working/rsna_split_manifest.csv"
CKPT_ROOT="/kaggle/working/checkpoints/new_train"
EVAL_ROOT="/kaggle/working/eval_new"
VIZ_ROOT="/kaggle/working/visualizations_new"
LOG_DIR="/kaggle/working/logs"

FRACTION="1.0"
MODE=""                    # baseline | ssl | supervised | all | none (auto-resolved below)
SMOKE_MODE="none"          # none | mini | fullval
RUN_SEED="${RUN_SEED:-42}"
BALANCED_TRAIN=0

# Training overrides
OVERRIDE_EPOCHS=""
OVERRIDE_BATCH_SIZE=""
OVERRIDE_GRAD_ACCUM=""
OVERRIDE_NUM_WORKERS=""
OVERRIDE_RESOLUTION=""
OVERRIDE_EVAL_INTERVAL=""
OVERRIDE_LR_SCHEDULER=""
OVERRIDE_RUN_NAME=""
EARLY_STOPPING_FLAG="auto" # auto (follows YAML=true) | on | off
OVERRIDE_PATIENCE=""
SSL_BACKBONE_PATH=""
SUPERVISED_BACKBONE_PATH=""
SUPERVISED_MODEL_ID=""

# RSNA per-epoch callback toggles
RSNA_EVAL_FLAG="auto"      # auto (follows YAML=true) | on | off
RSNA_EVAL_INTERVAL=""
BOX_RESIZE_FACTOR=""

# Session / Resume / Restore options
RESUME_ARG=""              # "" | auto | /path/to/last.ckpt
MAX_SESSION_MINUTES=""
MAX_SESSION_EPOCHS=""
KEEP_ALL_CHECKPOINTS=0
RESTORE_FROM_PATHS=()

# Phase control flags
EVAL_ONLY=0
EVAL_ALL_MODES=0
SKIP_EVAL=0
RUN_TEST_SPLIT=0
VIZ_ONLY=0
SKIP_VIZ=0
SKIP_QUALITATIVE=0
DISABLE_WANDB=0
FORCE_SINGLE_GPU=0
SINGLE_GPU_ID="0"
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
        --mode)
            shift
            MODE="$1"
            ;;
        --baseline-only)
            MODE="baseline"
            ;;
        --ssl-only)
            MODE="ssl"
            ;;
        --supervised-only)
            MODE="supervised"
            ;;
        --all-modes)
            MODE="all"
            ;;
        --config)
            shift
            CONFIG_PATH="$1"
            ;;
        --manifest)
            shift
            MANIFEST_PATH="$1"
            ;;
        --ssl-backbone)
            shift
            SSL_BACKBONE_PATH="$1"
            ;;
        --supervised-backbone)
            shift
            SUPERVISED_BACKBONE_PATH="$1"
            ;;
        --supervised-model-id)
            shift
            SUPERVISED_MODEL_ID="$1"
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
        --early-stopping)
            EARLY_STOPPING_FLAG="on"
            ;;
        --no-early-stopping)
            EARLY_STOPPING_FLAG="off"
            ;;
        --patience)
            shift
            OVERRIDE_PATIENCE="$1"
            ;;
        --seed)
            shift
            RUN_SEED="$1"
            ;;
        --run-name)
            shift
            OVERRIDE_RUN_NAME="$1"
            ;;
        --balanced)
            BALANCED_TRAIN=1
            ;;
        --rsna-eval)
            RSNA_EVAL_FLAG="on"
            ;;
        --no-rsna-eval)
            RSNA_EVAL_FLAG="off"
            ;;
        --rsna-eval-interval)
            shift
            RSNA_EVAL_INTERVAL="$1"
            ;;
        --box-resize-factor)
            shift
            BOX_RESIZE_FACTOR="$1"
            ;;
        --resume)
            if [[ $# -ge 2 && ! "$2" =~ ^-- ]]; then
                shift
                RESUME_ARG="$1"
            else
                RESUME_ARG="auto"
            fi
            ;;
        --resume-ckpt)
            shift
            RESUME_ARG="$1"
            ;;
        --max-session-minutes)
            shift
            MAX_SESSION_MINUTES="$1"
            ;;
        --max-session-epochs)
            shift
            MAX_SESSION_EPOCHS="$1"
            ;;
        --keep-all-checkpoints)
            KEEP_ALL_CHECKPOINTS=1
            ;;
        --restore-from)
            shift
            RESTORE_FROM_PATHS+=("$1")
            ;;
        --eval-only)
            EVAL_ONLY=1
            ;;
        --eval-all-modes)
            EVAL_ALL_MODES=1
            ;;
        --skip-eval)
            SKIP_EVAL=1
            ;;
        --run-test)
            RUN_TEST_SPLIT=1
            ;;
        --viz-only)
            VIZ_ONLY=1
            ;;
        --skip-viz)
            SKIP_VIZ=1
            ;;
        --skip-qualitative)
            SKIP_QUALITATIVE=1
            ;;
        --no-wandb)
            DISABLE_WANDB=1
            ;;
        --single-gpu)
            FORCE_SINGLE_GPU=1
            ;;
        --gpu-id)
            shift
            SINGLE_GPU_ID="$1"
            FORCE_SINGLE_GPU=1
            ;;
        --force-prepare)
            FORCE_PREPARE=1
            ;;
        -h|--help)
            sed -n '2,114p' "${BASH_SOURCE[0]}"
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

# Default mode resolution
if [[ -z "${MODE}" ]]; then
    if [[ "${VIZ_ONLY}" -eq 1 ]]; then
        MODE="none"
    elif [[ "${EVAL_ONLY}" -eq 1 ]]; then
        MODE="all"
    elif [[ "${SMOKE_MODE}" != "none" ]]; then
        MODE="baseline"
    else
        MODE="all"
    fi
fi

case "${MODE}" in
    baseline|ssl|supervised|all|none) ;;
    *)
        echo "ERROR: Invalid --mode '${MODE}'. Use: baseline | ssl | supervised | all | none" >&2
        exit 2
        ;;
esac

FRAC_PCT=$(python3 -c "print(int(round(float('${FRACTION}') * 100)))")
DIST_SUFFIX=""
DIST_LABEL="natural (NO balancing)"
if [[ "${BALANCED_TRAIN}" -eq 1 ]]; then
    DIST_SUFFIX="_bal"
    DIST_LABEL="BALANCED 1:1 train (valid/test tetap natural)"
fi

# --- Environment Setup for Kaggle T4 x2 DDP ---
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export PYTHONHASHSEED="${RUN_SEED}"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
unset RANK LOCAL_RANK WORLD_SIZE MASTER_ADDR MASTER_PORT GROUP_RANK LOCAL_WORLD_SIZE

cd "${REPO_ROOT}"
mkdir -p "${LOG_DIR}" "${CKPT_ROOT}" "${EVAL_ROOT}" "${VIZ_ROOT}"

# ==============================================================================
# PHASE 0 (Optional): Restore checkpoints / manifest / evals from prior Save Version(s)
# ==============================================================================
if [[ "${#RESTORE_FROM_PATHS[@]}" -gt 0 ]]; then
    echo "=> [Restore] Importing artifacts from previous Kaggle Notebook Output(s)..."
    for src_root in "${RESTORE_FROM_PATHS[@]}"; do
        if [[ ! -d "${src_root}" ]]; then
            echo "   [WARN] --restore-from path not found: ${src_root}" >&2
            continue
        fi
        echo "   <- Scanning: ${src_root}"
        if [[ -f "${src_root}/rsna_split_manifest.csv" && ! -f "${MANIFEST_PATH}" ]]; then
            cp -f "${src_root}/rsna_split_manifest.csv" "${MANIFEST_PATH}"
            echo "      Restored split manifest -> ${MANIFEST_PATH}"
        fi
        if [[ -d "${src_root}/checkpoints/new_train" ]]; then
            cp -rn "${src_root}/checkpoints/new_train/." "${CKPT_ROOT}/" 2>/dev/null || cp -r "${src_root}/checkpoints/new_train/." "${CKPT_ROOT}/"
            echo "      Restored checkpoints -> ${CKPT_ROOT}"
        fi
        if [[ -d "${src_root}/eval_new" ]]; then
            cp -r "${src_root}/eval_new/." "${EVAL_ROOT}/"
            echo "      Restored eval JSONs -> ${EVAL_ROOT}"
        fi
        if [[ -d "${src_root}/visualizations_new" ]]; then
            cp -r "${src_root}/visualizations_new/." "${VIZ_ROOT}/"
            echo "      Restored previous visualizations -> ${VIZ_ROOT}"
        fi
    done
fi

# --- Dependency Check ---
NEED_DEPS=0
if ! python3 -c "import yaml, rfdetr.training, faster_coco_eval, wandb, matplotlib" >/dev/null 2>&1; then
    NEED_DEPS=1
fi
if [[ "${MODE}" == "supervised" || "${MODE}" == "all" ]]; then
    if ! python3 -c "import timm" >/dev/null 2>&1; then
        NEED_DEPS=1
    fi
fi
if [[ "${NEED_DEPS}" -eq 1 ]]; then
    echo "=> Installing RF-DETR training, logger, timm & plotting dependencies..."
    pip install -q "rfdetr[train,loggers]" pyyaml timm matplotlib scipy
fi

# --- GPU Detection & Single-GPU Isolation ---
if [[ "${FORCE_SINGLE_GPU}" -eq 1 ]]; then
    # Isolate exactly 1 GPU so PyTorch/Lightning/NCCL never initializes distributed collectives.
    export CUDA_VISIBLE_DEVICES="${SINGLE_GPU_ID}"
fi
TOTAL_GPUS=$(python3 -c "import torch; print(torch.cuda.device_count() if torch.cuda.is_available() else 0)")
USE_DDP=0
if [[ "${TOTAL_GPUS}" -ge 2 && "${FORCE_SINGLE_GPU}" -eq 0 ]]; then
    USE_DDP=1
fi
# Keep effective batch size consistent (= 16: batch_size 8 x grad_accum 2) on single GPU
# unless user explicitly passed --grad-accum-steps or is running a smoke test.
if [[ "${FORCE_SINGLE_GPU}" -eq 1 && "${SMOKE_MODE}" == "none" && -z "${OVERRIDE_GRAD_ACCUM}" ]]; then
    OVERRIDE_GRAD_ACCUM="2"
fi

# --- Resolve Dataset Directory, Run Naming & Mode List ---
PREP_EXTRA_ARGS=()
if [[ "${BALANCED_TRAIN}" -eq 1 ]]; then
    PREP_EXTRA_ARGS+=(--balanced)
fi

if [[ "${SMOKE_MODE}" == "mini" ]]; then
    DATASET_DIR="/kaggle/working/dataset_coco_new_smoke_mini${DIST_SUFFIX}"
    FRAC_TAG="smoke_mini${DIST_SUFFIX}"
    OVERRIDE_EPOCHS="${OVERRIDE_EPOCHS:-2}"
    OVERRIDE_BATCH_SIZE="${OVERRIDE_BATCH_SIZE:-2}"
    OVERRIDE_GRAD_ACCUM="${OVERRIDE_GRAD_ACCUM:-1}"
    OVERRIDE_LR_SCHEDULER="${OVERRIDE_LR_SCHEDULER:-step}"
    PREP_EXTRA_ARGS+=(--max-train-images 128 --max-valid-images 64 --max-test-images 64)
elif [[ "${SMOKE_MODE}" == "fullval" ]]; then
    DATASET_DIR="/kaggle/working/dataset_coco_new_smoke_fullval${DIST_SUFFIX}"
    FRAC_TAG="smoke_fullval${DIST_SUFFIX}"
    OVERRIDE_EPOCHS="${OVERRIDE_EPOCHS:-2}"
    OVERRIDE_BATCH_SIZE="${OVERRIDE_BATCH_SIZE:-2}"
    OVERRIDE_GRAD_ACCUM="${OVERRIDE_GRAD_ACCUM:-1}"
    OVERRIDE_LR_SCHEDULER="${OVERRIDE_LR_SCHEDULER:-step}"
    PREP_EXTRA_ARGS+=(--max-train-images 128 --max-test-images 64)
else
    DATASET_DIR="/kaggle/working/dataset_coco_new_frac${FRAC_PCT}${DIST_SUFFIX}"
    FRAC_TAG="frac${FRAC_PCT}${DIST_SUFFIX}"
fi

EVAL_DIR="${EVAL_ROOT}/${FRAC_TAG}"
VIZ_DIR="${VIZ_ROOT}/${FRAC_TAG}"
mkdir -p "${EVAL_DIR}" "${VIZ_DIR}"

run_name_for_mode() {
    local m="$1"
    if [[ -n "${OVERRIDE_RUN_NAME}" && "${MODE}" != "all" ]]; then
        echo "${OVERRIDE_RUN_NAME}"
    elif [[ "${SMOKE_MODE}" != "none" ]]; then
        echo "rfdetr-smoke-${SMOKE_MODE}${DIST_SUFFIX}-${m}-s${RUN_SEED}"
    else
        echo "rfdetr-new-frac${FRAC_PCT}${DIST_SUFFIX}-${m}-s${RUN_SEED}"
    fi
}

MODES_TO_RUN=()
if [[ "${MODE}" == "all" ]]; then
    MODES_TO_RUN=(baseline ssl supervised)
elif [[ "${MODE}" != "none" ]]; then
    MODES_TO_RUN=("${MODE}")
fi

LOG_FILE="${LOG_DIR}/pipeline_${FRAC_TAG}_${MODE}_s${RUN_SEED}.log"

echo "============================================================"
echo "new_train Research Pipeline — $(date)"
echo "  Mode(s)      : ${MODE} (smoke=${SMOKE_MODE})"
echo "  Fraction     : ${FRAC_PCT}% — ${DIST_LABEL}"
echo "  Config       : ${CONFIG_PATH}"
echo "  Manifest     : ${MANIFEST_PATH}"
echo "  Dataset dir  : ${DATASET_DIR}"
echo "  Eval dir     : ${EVAL_DIR}"
echo "  Viz dir      : ${VIZ_DIR}"
echo "  Detected GPUs: ${TOTAL_GPUS} (DDP=${USE_DDP})"
echo "  Flags        : rsna_eval=${RSNA_EVAL_FLAG} eval_only=${EVAL_ONLY} viz_only=${VIZ_ONLY} run_test=${RUN_TEST_SPLIT} resume=${RESUME_ARG:-off}"
echo "  Seed         : ${RUN_SEED}"
echo "============================================================"

# ==============================================================================
# PHASE 1: Prepare Fixed RSNA COCO Dataset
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
# PHASE 2: Training (Skipped when --eval-only or --viz-only)
# ==============================================================================
ANY_PAUSED=0

if [[ "${EVAL_ONLY}" -eq 0 && "${VIZ_ONLY}" -eq 0 && "${#MODES_TO_RUN[@]}" -gt 0 ]]; then
    # Pre-cache weights on a single process before torchrun so DDP ranks never race to download.
    if [[ "${USE_DDP}" -eq 1 ]]; then
        echo "=> [Phase 2] Pre-caching RF-DETR Small pretrained weights before DDP launch..."
        python3 -c "from rfdetr import RFDETRSmall; RFDETRSmall(resolution=${OVERRIDE_RESOLUTION:-512}, device='cpu')" >/dev/null 2>&1 || true
        if [[ "${MODE}" == "supervised" || "${MODE}" == "all" ]]; then
            if [[ -z "${SUPERVISED_BACKBONE_PATH}" ]]; then
                echo "=> [Phase 2] Pre-caching timm supervised ViT-S/16 weights before DDP launch..."
                python3 -c "import timm; timm.create_model('${SUPERVISED_MODEL_ID:-vit_small_patch16_224.augreg_in21k_ft_in1k}', pretrained=True, num_classes=0)" >/dev/null 2>&1 || true
            fi
        fi
    fi

    for cur_mode in "${MODES_TO_RUN[@]}"; do
        CUR_RUN_NAME="$(run_name_for_mode "${cur_mode}")"
        CUR_OUT_DIR="${CKPT_ROOT}/${CUR_RUN_NAME}"
        CUR_LOG="${LOG_DIR}/${CUR_RUN_NAME}.log"

        TRAIN_ARGS=(
            --config "${CONFIG_PATH}"
            --mode "${cur_mode}"
            --dataset-dir "${DATASET_DIR}"
            --output-dir "${CUR_OUT_DIR}"
            --run-name "${CUR_RUN_NAME}"
            --seed "${RUN_SEED}"
        )

        if [[ -n "${OVERRIDE_EPOCHS}" ]]; then TRAIN_ARGS+=(--epochs "${OVERRIDE_EPOCHS}"); fi
        if [[ -n "${OVERRIDE_BATCH_SIZE}" ]]; then TRAIN_ARGS+=(--batch-size "${OVERRIDE_BATCH_SIZE}"); fi
        if [[ -n "${OVERRIDE_GRAD_ACCUM}" ]]; then TRAIN_ARGS+=(--grad-accum-steps "${OVERRIDE_GRAD_ACCUM}"); fi
        if [[ -n "${OVERRIDE_NUM_WORKERS}" ]]; then TRAIN_ARGS+=(--num-workers "${OVERRIDE_NUM_WORKERS}"); fi
        if [[ -n "${OVERRIDE_RESOLUTION}" ]]; then TRAIN_ARGS+=(--resolution "${OVERRIDE_RESOLUTION}"); fi
        if [[ -n "${OVERRIDE_EVAL_INTERVAL}" ]]; then TRAIN_ARGS+=(--eval-interval "${OVERRIDE_EVAL_INTERVAL}"); fi
        if [[ -n "${OVERRIDE_LR_SCHEDULER}" ]]; then TRAIN_ARGS+=(--lr-scheduler "${OVERRIDE_LR_SCHEDULER}"); fi
        if [[ "${EARLY_STOPPING_FLAG}" == "on" ]]; then TRAIN_ARGS+=(--early-stopping); fi
        if [[ "${EARLY_STOPPING_FLAG}" == "off" ]]; then TRAIN_ARGS+=(--no-early-stopping); fi
        if [[ -n "${OVERRIDE_PATIENCE}" ]]; then TRAIN_ARGS+=(--patience "${OVERRIDE_PATIENCE}"); fi
        if [[ -n "${SSL_BACKBONE_PATH}" && "${cur_mode}" == "ssl" ]]; then TRAIN_ARGS+=(--ssl-backbone "${SSL_BACKBONE_PATH}"); fi
        if [[ -n "${SUPERVISED_BACKBONE_PATH}" && "${cur_mode}" == "supervised" ]]; then TRAIN_ARGS+=(--supervised-backbone "${SUPERVISED_BACKBONE_PATH}"); fi
        if [[ -n "${SUPERVISED_MODEL_ID}" && "${cur_mode}" == "supervised" ]]; then TRAIN_ARGS+=(--supervised-model-id "${SUPERVISED_MODEL_ID}"); fi
        if [[ "${RSNA_EVAL_FLAG}" == "on" ]]; then TRAIN_ARGS+=(--rsna-eval); fi
        if [[ "${RSNA_EVAL_FLAG}" == "off" ]]; then TRAIN_ARGS+=(--no-rsna-eval); fi
        if [[ -n "${RSNA_EVAL_INTERVAL}" ]]; then TRAIN_ARGS+=(--rsna-eval-interval "${RSNA_EVAL_INTERVAL}"); fi
        if [[ -n "${BOX_RESIZE_FACTOR}" ]]; then TRAIN_ARGS+=(--box-resize-factor "${BOX_RESIZE_FACTOR}"); fi
        if [[ -n "${RESUME_ARG}" ]]; then TRAIN_ARGS+=(--resume "${RESUME_ARG}"); fi
        if [[ -n "${MAX_SESSION_MINUTES}" ]]; then TRAIN_ARGS+=(--max-session-minutes "${MAX_SESSION_MINUTES}"); fi
        if [[ -n "${MAX_SESSION_EPOCHS}" ]]; then TRAIN_ARGS+=(--max-session-epochs "${MAX_SESSION_EPOCHS}"); fi
        if [[ "${KEEP_ALL_CHECKPOINTS}" -eq 1 ]]; then TRAIN_ARGS+=(--keep-all-checkpoints); fi
        if [[ "${DISABLE_WANDB}" -eq 1 ]]; then TRAIN_ARGS+=(--no-wandb); fi

        echo ""
        echo "=> [Phase 2] Training mode='${cur_mode}' -> ${CUR_OUT_DIR}"
        if [[ "${USE_DDP}" -eq 1 ]]; then
            echo "   Launching torchrun with ${TOTAL_GPUS} GPUs..."
            torchrun --standalone --nnodes=1 --nproc_per_node="${TOTAL_GPUS}" \
                -m new_train.train "${TRAIN_ARGS[@]}" \
                2>&1 | tee -a "${CUR_LOG}"
        else
            echo "   Launching single-process training (GPUs=${TOTAL_GPUS})..."
            python3 -u -m new_train.train "${TRAIN_ARGS[@]}" \
                2>&1 | tee -a "${CUR_LOG}"
        fi

        # Check if session guard paused this run early (e.g. approaching 12h Kaggle limit)
        if [[ -f "${CUR_OUT_DIR}/run_status.json" ]]; then
            RUN_STATUS=$(python3 -c "import json; print(json.load(open('${CUR_OUT_DIR}/run_status.json')).get('status', 'completed'))")
            if [[ "${RUN_STATUS}" == "paused_for_resume" ]]; then
                ANY_PAUSED=1
                echo "=> [SessionGuard] Mode '${cur_mode}' paused cleanly for next Kaggle session."
                break
            fi
        fi
    done
fi

# ==============================================================================
# PHASE 3: Standalone Official RSNA + COCO Evaluation
# ==============================================================================
if [[ "${VIZ_ONLY}" -eq 0 && "${SKIP_EVAL}" -eq 0 && "${ANY_PAUSED}" -eq 0 ]]; then
    EVAL_MODES=()
    if [[ "${EVAL_ALL_MODES}" -eq 1 ]]; then
        EVAL_MODES=(baseline ssl supervised)
    elif [[ "${#MODES_TO_RUN[@]}" -gt 0 ]]; then
        EVAL_MODES=("${MODES_TO_RUN[@]}")
    fi

    for cur_mode in "${EVAL_MODES[@]}"; do
        CUR_RUN_NAME="$(run_name_for_mode "${cur_mode}")"
        CUR_OUT_DIR="${CKPT_ROOT}/${CUR_RUN_NAME}"
        if [[ ! -d "${CUR_OUT_DIR}" ]]; then
            echo "=> [Phase 3] Skipping eval for '${cur_mode}' (dir not found: ${CUR_OUT_DIR})"
            continue
        fi

        VALID_JSON="${EVAL_DIR}/rsna_${cur_mode}_valid.json"
        EVAL_EXTRA=()
        if [[ -n "${OVERRIDE_RESOLUTION}" ]]; then EVAL_EXTRA+=(--resolution "${OVERRIDE_RESOLUTION}"); fi
        if [[ -n "${BOX_RESIZE_FACTOR}" ]]; then EVAL_EXTRA+=(--box-resize-factor "${BOX_RESIZE_FACTOR}"); fi

        echo ""
        echo "=> [Phase 3] Standalone RSNA + COCO Evaluation (VALID) for '${cur_mode}'..."
        python3 -u -m new_train.evaluate \
            --model-dir "${CUR_OUT_DIR}" \
            --dataset-dir "${DATASET_DIR}" \
            --split valid \
            --mode "${cur_mode}" \
            --output "${VALID_JSON}" \
            --save-predictions \
            ${EVAL_EXTRA[@]+"${EVAL_EXTRA[@]}"} \
            2>&1 | tee -a "${LOG_FILE}"

        if [[ "${RUN_TEST_SPLIT}" -eq 1 && -f "${VALID_JSON}" ]]; then
            TEST_JSON="${EVAL_DIR}/rsna_${cur_mode}_test.json"
            echo "=> [Phase 3] Standalone RSNA + COCO Evaluation (TEST, frozen valid conf) for '${cur_mode}'..."
            python3 -u -m new_train.evaluate \
                --model-dir "${CUR_OUT_DIR}" \
                --dataset-dir "${DATASET_DIR}" \
                --split test \
                --mode "${cur_mode}" \
                --from-valid-json "${VALID_JSON}" \
                --output "${TEST_JSON}" \
                --save-predictions \
                ${EVAL_EXTRA[@]+"${EVAL_EXTRA[@]}"} \
                2>&1 | tee -a "${LOG_FILE}"
        fi
    done
fi

# ==============================================================================
# PHASE 4: Comparison Tables, Statistical Tests & Visualizations
# ==============================================================================
if [[ "${EVAL_ONLY}" -eq 0 && "${SKIP_VIZ}" -eq 0 && "${ANY_PAUSED}" -eq 0 ]]; then
    BASE_DIR="${CKPT_ROOT}/$(run_name_for_mode baseline)"
    SSL_DIR="${CKPT_ROOT}/$(run_name_for_mode ssl)"
    SUP_DIR="${CKPT_ROOT}/$(run_name_for_mode supervised)"

    VIZ_ARGS=(
        --dataset-dir "${DATASET_DIR}"
        --eval-dir "${EVAL_DIR}"
        --fraction "${FRAC_PCT}"
        --output-dir "${VIZ_DIR}"
    )
    if [[ -d "${BASE_DIR}" ]]; then VIZ_ARGS+=(--baseline-dir "${BASE_DIR}"); fi
    if [[ -d "${SSL_DIR}" ]]; then VIZ_ARGS+=(--ssl-dir "${SSL_DIR}"); fi
    if [[ -d "${SUP_DIR}" ]]; then VIZ_ARGS+=(--supervised-dir "${SUP_DIR}"); fi
    if [[ "${SKIP_QUALITATIVE}" -eq 1 ]]; then VIZ_ARGS+=(--skip-qualitative); fi

    echo ""
    echo "=> [Phase 4] Generating comparison tables, statistical tests & visualizations (VALID)..."
    python3 -u -m new_train.visualize --split valid "${VIZ_ARGS[@]}" 2>&1 | tee -a "${LOG_FILE}"

    if [[ "${RUN_TEST_SPLIT}" -eq 1 ]]; then
        echo "=> [Phase 4] Generating comparison tables, statistical tests & visualizations (TEST)..."
        python3 -u -m new_train.visualize --split test "${VIZ_ARGS[@]}" 2>&1 | tee -a "${LOG_FILE}"
    fi
fi

echo ""
echo "============================================================"
if [[ "${ANY_PAUSED}" -eq 1 ]]; then
    echo "PAUSED CLEANLY FOR NEXT SESSION — $(date)"
    echo "  Save Version ini sekarang, lalu lampirkan sebagai Input di sesi berikutnya dengan:"
    echo "  bash scripts/run_new_train.sh ${FRACTION} --mode ${MODE} --restore-from /kaggle/input/<nama-output-ini> --resume"
else
    echo "DONE (${FRAC_TAG} | mode=${MODE}) — $(date)"
fi
echo "  Checkpoints    : ${CKPT_ROOT}"
echo "  Eval Reports   : ${EVAL_DIR}"
echo "  Visualizations : ${VIZ_DIR}"
echo "  Manifest       : ${MANIFEST_PATH}"
echo "============================================================"
