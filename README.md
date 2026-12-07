# RF-DETR Pneumonia Detection — Continual Self-Supervised Pre-Training Benchmark

Empirical benchmark evaluating **domain-adaptive continual self-supervised pre-training (DINOv2 CXR Patch-16)** on **Roboflow RF-DETR Small** (`512×512`) for pulmonary opacity (`Lung Opacity`) detection on the **RSNA Pneumonia Detection Challenge 2018 (Stage 2 PNG)** dataset.

Across **12 controlled experiments** (**3 backbone initializations × 4 nested natural-distribution data fractions**), this repository provides reproducible data splitting, multi-GPU Kaggle T4 DDP training with automatic session resume, official RSNA (`mAP@[0.40:0.75]`) and COCO evaluation, statistical significance testing, and cross-fraction analysis.

---

## Key Highlights & Empirical Findings (`TEST` Split, `N = 2,668`)

All 12 experiments share a single deterministic stratified **80 / 10 / 10** split manifest (`SHA-256: 46a78f128e39d99a...`, `seed = 42`), preserving the natural RSNA class ratio (~22.5% positive, ~77.5% negative), with confidence thresholds frozen strictly on `valid` (`0.30–0.35`).

| Train Fraction (`n_train`) | Mode | Conf | RSNA Official `[0.40:0.75]` | Δ vs Baseline (95% Boot CI, *p*) | COCO `mAP@50:95` | `mAP@50` | `mAR@500` | `F1@50` | Neg FP Rate |
| :---: | :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **25%** (`5,336`) | `baseline` | 0.35 | **0.1870** | ref | **0.1281** | **0.3511** | **0.5612** | **0.3960** | **9.29%** |
| 25% (`5,336`) | `ssl` | 0.30 | 0.1577 | `-0.0293` `[-0.0464, -0.0123]` (`p=0.0008 ***`) | 0.1042 | 0.2805 | 0.5517 | 0.3549 | 9.82% |
| 25% (`5,336`) | `supervised` | 0.30 | 0.1631 | `-0.0239` `[-0.0407, -0.0074]` (`p=0.0052 **`) | 0.1071 | 0.3065 | 0.5298 | 0.3689 | 13.55% |
| **50%\*** (`10,674`) | `baseline` | 0.30 | **0.1742** | ref | **0.1359** | **0.3390** | **0.5895** | **0.3904** | 9.29% |
| 50%\* (`10,674`) | `ssl` | 0.30 | 0.1529 | `-0.0213` `[-0.0376, -0.0051]` (`p=0.0106 *`) | 0.1139 | 0.2968 | 0.5604 | 0.3585 | 9.39% |
| 50%\* (`10,674`) | `supervised` | 0.35 | 0.1628 | `-0.0114` `[-0.0288, +0.0054]` (`p=0.1840 ns`) | 0.1196 | 0.3195 | 0.5480 | 0.3554 | **5.90%** |
| **75%** (`16,010`) | `baseline` | 0.35 | **0.1859** | ref | 0.1163 | 0.3109 | **0.5334** | 0.3727 | **10.06%** |
| 75% (`16,010`) | `ssl` | 0.30 | 0.1701 | `-0.0158` `[-0.0335, +0.0023]` (`p=0.0890 ns`) | 0.1147 | 0.3112 | 0.5270 | 0.3772 | 11.13% |
| 75% (`16,010`) | `supervised` | 0.30 | 0.1848 | `-0.0012` `[-0.0184, +0.0170]` (`p=0.9111 ns`) | **0.1171** | **0.3274** | 0.5150 | **0.3939** | 14.85% |
| **100%** (`21,348`) | `baseline` | 0.30 | **0.1827** | ref | **0.1353** | **0.3430** | 0.5601 | 0.3880 | 11.18% |
| 100% (`21,348`) | `ssl` | 0.30 | 0.1749 | `-0.0078` `[-0.0269, +0.0114]` (`p=0.4244 ns`) | 0.1222 | 0.3078 | **0.5640** | 0.3738 | **9.29%** |
| 100% (`21,348`) | `supervised` | 0.30 | 0.1826 | `-0.0001` `[-0.0158, +0.0158]` (`p=1.0000 ns`) | 0.1272 | 0.3273 | 0.5450 | **0.3961** | 12.05% |

> **\*Methodological note on `50%`:** Fraction `50%` is currently an interim result evaluated on `checkpoint_best_total.pth` (EMA at best COCO epoch; `patience=12, min_delta=0.002`), whereas `25%`, `75%`, and `100%` were evaluated on `checkpoint_best_rsna.pth` (EMA at best RSNA epoch; `patience=15, min_delta=0.001`). Paired bootstrap uses `B = 10,000` ratio-estimator resamples on `RSNA Official`.

**Core Empirical Takeaways:**
- **Shrinking gap with scale:** While COCO-pretrained `baseline` leads strongly in the low-data 25% regime (preserving intact encoder–projector–decoder detection alignment), its advantage narrows steadily as labeled CXR data grows (`-0.0293 *** → -0.0213 * → -0.0158 ns → -0.0078 ns` for SSL; `-0.0239 ** → -0.0114 ns → -0.0012 ns → -0.0001 ns` for Supervised).
- **Intra-mode scaling (`25% → 100%`):** `baseline` saturates early (`-0.0042`, `p = 0.6123 ns`), whereas both swapped backbones improve significantly (`ssl`: **`+0.0172`**, `p = 0.0362 *`; `supervised`: **`+0.0195`**, `p = 0.0154 *`).
- **Clinical calibration at 100%:** `ssl` achieves the lowest negative false-positive rate (**`9.29%`**, `192/2,067` vs `231` Baseline and `249` Supervised), highest specificity (**`90.71%`**), highest `mAR@500` (**`0.5640`**), and minimal validation-to-test generalization drop (`-0.0039` vs `+0.0402` for Baseline).

---

## Repository Structure

```text
├── configs/
│   ├── rfdetr_research.yaml       # Primary fine-tuning config (RFDETRSmall, 512x512, DDP)
│   ├── ssl_pretrain.yaml          # DINOv2 continual SSL pre-training config (100 epochs)
│   └── finetune_rfdetr.yaml       # Legacy pipeline configuration
├── new_train/                     # Active research pipeline (modular, tested)
│   ├── prepare_dataset.py         # Deterministic stratified 80/10/10 split & COCO export
│   ├── backbones.py               # Audited backbone injection (baseline, ssl, supervised)
│   ├── rsna_metrics.py            # Official RSNA mAP@[0.40:0.75] & Lightning EMA callback
│   ├── train.py                   # DDP-safe training, 600-min session guard & clean resume
│   ├── evaluate.py                # Standalone RSNA + COCO evaluation (__background__-filtered)
│   ├── visualize.py               # Per-fraction plots, statistical tests & tables
│   ├── cross_fraction_analysis.py # Local 25%->100% bootstrap analysis & 300-DPI figures
│   ├── README.md                  # Detailed Kaggle & flag documentation
│   └── tests/                     # 24 unit tests covering split, config, metrics & viz
├── scripts/
│   ├── run_new_train.sh           # Primary end-to-end Kaggle/CLI launcher
│   └── run_kaggle.sh              # Legacy v1 launcher (preserved)
├── src/                           # Legacy v1 pipeline & continual SSL trainer (train_ssl.py)
├── sample_data/                   # Sample subset (40 raw + 20 annotated PNGs + RSNA CSVs)
├── outputs/
│   └── new_train/
│       ├── cross_fraction/        # Aggregated 300-DPI figures, CSV/MD tables & unified JSON
│       └── frac{25,50,75,100}/    # Per-fraction metrics.csv, configs, manifests & summary tables
├── pyproject.toml
└── README.md
```

---

## Dataset & Split Protocol

Source dataset: [RSNA Pneumonia Detection Challenge (Stage 2 PNG)](https://www.kaggle.com/datasets/stevezeyuzhang/rsna-pneumonia-detection-challenge) (`26,684` unique chest X-rays, `6,012` *Lung Opacity* [22.53%] with `9,555` bounding boxes, `8,851` *Normal* [33.17%], `11,821` *No Lung Opacity / Not Normal* [44.30%]).

> `sample_data/` contains only a lightweight preview subset plus full CSV annotations (not the full 26,684 PNGs).

| Split / Subset | Positive Images | Negative Images | Total Images | Bounding Boxes | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Train `25%` | 1,202 | 4,134 | 5,336 | 1,904 | Nested subset (`25% ⊂ 50% ⊂ 75% ⊂ 100%`) |
| Train `50%` | 2,405 | 8,269 | 10,674 | 3,819 | Natural class distribution preserved |
| Train `75%` | 3,607 | 12,403 | 16,010 | 5,716 | Natural class distribution preserved |
| Train `100%` | 4,810 | 16,538 | 21,348 | 7,641 | Full training split (80%) |
| **Valid** (fixed) | **601** | **2,067** | **2,668** | **955** | Used for EMA checkpointing & `conf` sweep |
| **Test** (fixed) | **601** | **2,067** | **2,668** | **959** | Held-out local evaluation with frozen `conf` |

---

## Quick Start

### 1. Run Training & Evaluation on Kaggle (`2× Tesla T4`)

See [`new_train/README.md`](new_train/README.md) for the full 2-cell Kaggle Notebook guide and `--restore-from` / `--resume` workflows.

```bash
# Quick 2-GPU DDP smoke test
bash scripts/run_new_train.sh --smoke

# Single fraction & mode with frozen test evaluation
bash scripts/run_new_train.sh 0.25 --mode baseline --run-test
bash scripts/run_new_train.sh 0.25 --mode ssl --run-test
bash scripts/run_new_train.sh 0.25 --mode supervised --run-test

# Compare all 3 modes & generate statistics/visualizations
bash scripts/run_new_train.sh 0.25 --viz-only --run-test
```

### 2. Re-run Cross-Fraction Statistical Analysis Locally (CPU-only, ~1 min)

```bash
python -m new_train.cross_fraction_analysis
```

### 3. Run Unit Tests Locally

```bash
python -m unittest discover -s new_train/tests -q
```

---

## Configuration & Stack

| Component | Specification (`configs/rfdetr_research.yaml` & `configs/ssl_pretrain.yaml`) |
| :--- | :--- |
| **Detector** | Roboflow `RFDETRSmall` (`rfdetr==1.13.0`, `512×512`, `num_classes=1`) |
| **Backbones** | Default COCO DINOv2 ViT-S/16 (`baseline`), Continual-SSL CXR P16 (`backbone_epoch_100.pth`, 100 epochs on 26,684 unlabeled CXRs), `timm/vit_small_patch16_224.augreg_in21k_ft_in1k` (`supervised`) |
| **Fine-Tuning** | 50 max epochs, `early_stopping` (`patience=15`, `min_delta=0.001` on EMA), AdamW (`lr=1e-4`, `lr_encoder=5e-5`, `wd=1e-4`), cosine LR + 2-epoch warmup, effective batch size `16` (`8 × 1 × 2 T4`), `seed=42` |
| **SSL Pre-Training** | DINOv2 self-distillation (`teacher EMA=0.996`), 100 epochs, AdamW (`lr=5e-4`, `wd=0.04`), global `224×224` + 4 local `96×96` crops, manual DDP (`2× T4`, bs `32`) |
| **Framework & Eval** | Python `3.13`, PyTorch `2.11+cu130`, PyTorch Lightning `2.6.6`, `faster-coco-eval`, `scipy.stats`, `wandb` (Forge), total compute `59.2h` wall / `118.3` T4 GPU-hours |

## License

MIT
