#!/usr/bin/env bash
# Launch one new_train mode/fraction while keeping settings in root configs/.

set -euo pipefail

if [[ $# -lt 3 ]]; then
  echo "Usage: bash scripts/run_new_train.sh <baseline|ssl|supervised> <fraction> <dataset-dir> [runner options]" >&2
  echo "Example: bash scripts/run_new_train.sh baseline 0.25 /kaggle/working/rsna_coco/frac025" >&2
  exit 2
fi

MODE="$1"
FRACTION="$2"
DATASET_DIR="$3"
shift 3

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG="${NEW_TRAIN_CONFIG:-$REPO_ROOT/configs/rfdetr_research.yaml}"
OUTPUT_ROOT="${NEW_TRAIN_OUTPUT_ROOT:-/kaggle/working/research/runs}"
LOG_DIR="${NEW_TRAIN_LOG_DIR:-/kaggle/working/research/logs}"

if [[ ! -d "$DATASET_DIR" ]]; then
  echo "Dataset directory does not exist: $DATASET_DIR" >&2
  exit 2
fi

export PYTHONUNBUFFERED=1
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"

exec python3 -u "$REPO_ROOT/new_train/run_notebook.py" \
  --config "$CONFIG" \
  --mode "$MODE" \
  --fraction "$FRACTION" \
  --dataset-dir "$DATASET_DIR" \
  --output-root "$OUTPUT_ROOT" \
  --log-dir "$LOG_DIR" \
  "$@"
