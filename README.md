# Pengaruh Continual Self-Supervised Pre-Training pada Backbone RF-DETR untuk Deteksi Opasitas Paru (RSNA)

Repositori resmi eksperimen dan antarmuka web interaktif untuk mengevaluasi pengaruh ***continual self-supervised pre-training* (DINOv2 CXR Patch-16)** pada *backbone Vision Transformer* **Roboflow RF-DETR Small** (`512 × 512`) untuk lokalisasi opasitas paru (*Lung Opacity*) pada dataset **RSNA Pneumonia Detection Challenge 2018 (Stage 2 PNG)**.

Melalui **12 skenario eksperimen terkontrol yang seragam** (**3 inisialisasi *backbone* × 4 fraksi data latih tersarang pada distribusi kelas natural**), repositori ini menyediakan:
- Pembagian dataset stratifikasi deterministik `80 / 10 / 10` terverifikasi SHA-256 (`seed = 42`).
- Pelatihan terdistribusi multi-GPU (`2 × Tesla T4` DDP) di Kaggle dengan *early stopping* seragam (`patience = 15`, `min_delta = 0,001`) dan fitur *resume* otomatis lintas sesi.
- Evaluasi metrik resmi **RSNA Official `mAP@[0,40:0,75]`** dan **COCO**, pengujian signifikansi statistik berpasangan (*paired ratio bootstrap* `B = 10.000`, *Wilcoxon*, *McNemar*), serta analisis penskalaan lintas fraksi `25% → 100%`.
- **Antarmuka web interaktif (`app/`)** yang mendukung citra standar (`PNG`, `JPG`, `JPEG`, `WEBP`, `TIFF`) sekaligus berkas radiologi rumah sakit **DICOM (`.dcm`)**, komparasi 3 model secara berdampingan, evaluasi *ground truth* interaktif, dasbor 12 eksperimen, serta inferensi langsung pada GPU lokal.

---

## Ringkasan Hasil Empiris Utama (`Split Test`, `N = 2.668`)

Seluruh 12 eksperimen memakai satu manifes pembagian data tetap (`SHA-256: 46a78f128e39d99a...`, `seed = 42`) yang mempertahankan rasio kelas natural RSNA (`≈ 22,53%` positif, `≈ 77,47%` negatif). Seluruh bobot dievaluasi menggunakan `checkpoint_best_rsna.pth` (EMA) dengan ambang *confidence* optimal (`0,30–0,35`) yang dibekukan secara ketat dari *split* validasi.

| Fraksi Latih (`n_train`) | Mode | Conf | RSNA Official `[0,40:0,75]` | Δ vs Baseline (95% Boot CI, *p*) | COCO `mAP@50:95` | `mAP@50` | `mAR@500` | `F1@50` | Neg FP Rate |
| :---: | :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **25%** (`5.336`) | `baseline` | 0,35 | **0,1870** | acuan | **0,1281** | **0,3511** | **0,5612** | **0,3960** | **9,29%** |
| 25% (`5.336`) | `ssl` | 0,30 | 0,1577 | `-0,0293` `[-0,0464; -0,0123]` (`p = 0,0008 ***`) | 0,1042 | 0,2805 | 0,5517 | 0,3549 | 9,82% |
| 25% (`5.336`) | `supervised` | 0,30 | 0,1631 | `-0,0239` `[-0,0407; -0,0074]` (`p = 0,0052 **`) | 0,1071 | 0,3065 | 0,5298 | 0,3689 | 13,55% |
| **50%** (`10.674`) | `baseline` | 0,35 | **0,1854** | acuan | **0,1215** | **0,3282** | **0,5569** | 0,3834 | 9,00% |
| 50% (`10.674`) | `ssl` | 0,30 | 0,1477 | `-0,0377` `[-0,0552; -0,0202]` (`p = 0,0002 ***`) | 0,1006 | 0,2716 | 0,5502 | 0,3444 | 12,39% |
| 50% (`10.674`) | `supervised` | 0,35 | 0,1757 | `-0,0096` `[-0,0271; +0,0077]` (`p = 0,2760 ns`) | 0,1167 | 0,3207 | 0,5392 | **0,3851** | **8,61%** |
| **75%** (`16.010`) | `baseline` | 0,35 | **0,1859** | acuan | 0,1163 | 0,3109 | **0,5334** | 0,3727 | **10,06%** |
| 75% (`16.010`) | `ssl` | 0,30 | 0,1701 | `-0,0158` `[-0,0335; +0,0023]` (`p = 0,0890 ns`) | 0,1147 | 0,3112 | 0,5270 | 0,3772 | 11,13% |
| 75% (`16.010`) | `supervised` | 0,30 | 0,1848 | `-0,0012` `[-0,0184; +0,0170]` (`p = 0,9111 ns`) | **0,1171** | **0,3274** | 0,5150 | **0,3939** | 14,85% |
| **100%** (`21.348`) | `baseline` | 0,30 | **0,1827** | acuan | **0,1353** | **0,3430** | 0,5601 | 0,3880 | 11,18% |
| 100% (`21.348`) | `ssl` | 0,30 | 0,1749 | `-0,0078` `[-0,0269; +0,0114]` (`p = 0,4244 ns`) | 0,1222 | 0,3078 | **0,5640** | 0,3738 | **9,29%** |
| 100% (`21.348`) | `supervised` | 0,30 | 0,1826 | `-0,0001` `[-0,0158; +0,0158]` (`p = 1,0000 ns`) | 0,1272 | 0,3273 | 0,5450 | **0,3961** | 12,05% |

**Temuan Utama:**
- **Penyempitan kesenjangan lintas skala data:** Pada rezim data rendah (`25%`) dan menengah (`50%`), *baseline* bawaan COCO unggul signifikan atas `ssl` karena keselarasan awal *encoder–projector–decoder* COCO tetap utuh (sedangkan penggantian *backbone* memicu ketidakselarasan antarmuka 26 tensor proyektor dan pergeseran representasi). Memasuki fraksi `75%` (`p = 0,0890`) hingga `100%` (`p = 0,4244`), `ssl` mencapai **kesetaraan statistik** dengan *baseline*; sementara `supervised` sudah setara secara statistik sejak fraksi `50%` (`p = 0,2760`) hingga `100%` (`p = 1,0000`).
- **Penskalaan intra-mode (`25% → 100%`):** Mode `baseline` mengalami kejenuhan dini (`-0,0042`, `p = 0,6123 ns`), sedangkan kedua *backbone* yang disuntikkan mencatat peningkatan signifikan seiring bertambahnya data latih (`ssl`: **`+0,0172`**, `p = 0,0362 *`; `supervised`: **`+0,0195`**, `p = 0,0154 *`).
- **Kalibrasi klinis terbaik pada data penuh (`100%`):** Mode `ssl` meraih tingkat *false positive* negatif terendah (**`9,29%`** atau `192/2.067` dibanding `231` pada *baseline* dan `249` pada *supervised*), spesifisitas tertinggi (**`90,71%`**), `mAR@500` tertinggi (**`0,5640`**), serta kestabilan generalisasi validasi ke uji terbaik (`-0,0039` vs `+0,0402` pada *baseline*).

---

## Struktur Repositori

```text
├── app/                           # Antarmuka web interaktif Flask (PNG/JPG/DICOM, GT Eval, Dasbor)
│   ├── server.py                  # REST API Flask (/api/predict, /api/evaluate, /api/export_png, /api/experiments)
│   ├── inference.py               # Mesin inferensi RF-DETR (Live GPU/CPU + cache terverifikasi RSNA)
│   ├── dicom_utils.py             # Pembaca DICOM rumah sakit (MONOCHROME1, windowing, metadata)
│   ├── download_checkpoints.py    # Pengunduh selektif 12 bobot checkpoint_best_rsna.pth via Kaggle API
│   ├── verify_live_models.py      # Uji paritas inferensi GPU lokal terhadap laporan evaluasi Kaggle
│   ├── test_app.py                # 7 pengujian otomatis antarmuka, DICOM, dan evaluasi RSNA
│   ├── templates/ & static/       # Antarmuka responsif 3 tab (Deteksi, Evaluasi GT, Dasbor 12 Eksperimen)
│   └── README.md                  # Panduan instalasi GPU lokal & penggunaan antarmuka web
├── configs/
│   ├── rfdetr_research.yaml       # Konfigurasi utama fine-tuning (RFDETRSmall, 512×512, DDP)
│   ├── ssl_pretrain.yaml          # Konfigurasi continual SSL DINOv2 (100 epoch, 26.684 citra CXR)
│   └── finetune_rfdetr.yaml       # Konfigurasi pipeline generasi awal
├── new_train/                     # Pipeline riset aktif (modular & teruji unit)
│   ├── prepare_dataset.py         # Pembagian stratifikasi deterministik 80/10/10 & ekspor COCO
│   ├── backbones.py               # Injeksi backbone teraudit (baseline, ssl, supervised)
│   ├── rsna_metrics.py            # Metrik resmi RSNA mAP@[0,40:0,75] & callback EMA Lightning
│   ├── train.py                   # Pelatihan DDP aman, penjaga sesi 600 menit, & resume bersih
│   ├── evaluate.py                # Evaluasi mandiri RSNA + COCO (filter kelas __background__)
│   ├── visualize.py               # Grafik per fraksi, uji statistik berpasangan, & tabel ringkasan
│   ├── cross_fraction_analysis.py # Analisis bootstrap lintas fraksi 25%–100% & grafik 300 DPI
│   ├── README.md                  # Dokumentasi flag dan eksekusi Kaggle Notebook
│   └── tests/                     # 24 unit test (splitting, konfigurasi, metrik, & visualisasi)
├── scripts/
│   ├── run_new_train.sh           # Skrip peluncur end-to-end utama (Kaggle / CLI)
│   └── run_kaggle.sh              # Skrip peluncur v1 (arsip)
├── src/                           # Pipeline v1 & skrip continual SSL pre-training (train_ssl.py)
├── sample_data/                   # Sampel citra CXR ringan + anotasi CSV lengkap RSNA Stage 2
├── outputs/
│   └── new_train/
│       ├── cross_fraction/        # Grafik 300 DPI, tabel CSV/MD, & laporan terpadu JSON
│       └── frac{25,50_new,75,100}/# Log pelatihan, evaluasi RSNA/COCO, & visualisasi per fraksi
├── pyproject.toml
└── README.md
```

---

## Dataset & Protokol Pembagian Data

Sumber data utama: [RSNA Pneumonia Detection Challenge (Stage 2 PNG — Kaggle)](https://www.kaggle.com/datasets/stevezeyuzhang/rsna-pneumonia-detection-challenge) dan [Kompetisi Resmi RSNA (Sumber DICOM — Kaggle)](https://www.kaggle.com/competitions/rsna-pneumonia-detection-challenge) dengan `26.684` citra radiografi dada unik (`6.012` *Lung Opacity* [22,53%] dengan `9.555` kotak anotasi, `8.851` *Normal* [33,17%], dan `11.821` *No Lung Opacity / Not Normal* [44,30%]). Bobot *backbone* hasil *continual* SSL 100 *epoch* tersedia di [Dataset Backbone DINOv2-CXR Patch-16 (Kaggle)](https://www.kaggle.com/datasets/arief666/rfdetr-final-backbonep16).

> Folder `sample_data/` hanya memuat subset sampel ringan beserta berkas CSV anotasi RSNA lengkap (bukan seluruh 26.684 citra PNG).

| Split / Subset | Citra Positif | Citra Negatif | Total Citra | Kotak Anotasi | Keterangan |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Train `25%` | 1.202 | 4.134 | 5.336 | 1.904 | Subset tersarang (`25% ⊂ 50% ⊂ 75% ⊂ 100%`) |
| Train `50%` | 2.405 | 8.269 | 10.674 | 3.819 | Distribusi kelas natural dipertahankan |
| Train `75%` | 3.607 | 12.403 | 16.010 | 5.716 | Distribusi kelas natural dipertahankan |
| Train `100%` | 4.810 | 16.538 | 21.348 | 7.641 | Seluruh *split* latih (`80%`) |
| **Valid** (tetap) | **601** | **2.067** | **2.668** | **955** | Seleksi bobot EMA & sapuan ambang `conf` |
| **Test** (tetap) | **601** | **2.067** | **2.668** | **959** | Evaluasi akhir lokal dengan ambang `conf` beku |

---

## Panduan Cepat Penggunaan

### 1. Menjalankan Antarmuka Web Interaktif (PNG / JPG / DICOM)

**Mode cepat (Demo RSNA + DICOM tanpa perlu GPU):**
```powershell
python -m app.server
```
Buka `http://127.0.0.1:5000` di peramban untuk mencoba komparasi 3 model, uji berkas DICOM, evaluasi *ground truth* interaktif, serta dasbor 12 eksperimen.

**Mode Inferensi Langsung (Live GPU / CPU) untuk citra rontgen baru atau berkas `.dcm` rumah sakit:**
1. Pasang PyTorch CUDA, `rfdetr`, `pydicom`, dan pustaka aplikasi (lihat panduan lengkap di [`app/README.md`](app/README.md)).
2. Unduh bobot terlatih `checkpoint_best_rsna.pth` secara selektif ke folder `models/`:
   ```powershell
   # Unduh Fraksi 100% saja (3 berkas, ~366 MB) atau semua fraksi 25,50,75,100 (12 berkas, ~1,46 GB)
   python -m app.download_checkpoints --fractions 100
   ```
3. Verifikasi paritas model lokal terhadap laporan Kaggle lalu jalankan server:
   ```powershell
   python -m app.verify_live_models --fraction 100
   python -m app.server
   ```

### 2. Pelatihan & Evaluasi pada Kaggle (`2 × Tesla T4`)

Notebook pelatihan utama: [Kaggle Notebook `arief666/ssl-rfdetr-pneumonia-rev2`](https://www.kaggle.com/code/arief666/ssl-rfdetr-pneumonia-rev2/). Dokumentasi lengkap tersedia di [`new_train/README.md`](new_train/README.md).

```bash
# Uji asap cepat DDP 2 GPU
bash scripts/run_new_train.sh --smoke

# Latih & evaluasi satu fraksi per mode (dengan uji test beku)
bash scripts/run_new_train.sh 0.25 --mode baseline --run-test
bash scripts/run_new_train.sh 0.25 --mode ssl --run-test
bash scripts/run_new_train.sh 0.25 --mode supervised --run-test

# Jalankan perbandingan 3 mode, uji statistik, dan visualisasi
bash scripts/run_new_train.sh 0.25 --viz-only --run-test
```

### 3. Replikasi Analisis Lintas Fraksi & Pengujian Otomatis di Lokal

```bash
# Replikasi analisis statistik lintas fraksi 25%-100% (CPU, ~1 menit)
python -m new_train.cross_fraction_analysis

# Jalankan seluruh 24 unit test pipeline & 7 pengujian antarmuka web
python -m unittest discover -s new_train/tests -q
python -m app.test_app
```

---

## Ringkasan Konfigurasi & Lingkungan Komputasi

| Komponen | Spesifikasi (`configs/rfdetr_research.yaml` & `configs/ssl_pretrain.yaml`) |
| :--- | :--- |
| **Detektor** | Roboflow `RFDETRSmall` (`rfdetr == 1.13.0`, `512 × 512`, `num_classes = 1`) |
| **Inisialisasi Backbone** | DINOv2 ViT-S/16 bawaan COCO (`baseline`), *Continual SSL* CXR Patch-16 (`backbone_epoch_100.pth`, 100 *epoch* pada 26.684 CXR tanpa label), dan `timm/vit_small_patch16_224.augreg_in21k_ft_in1k` (`supervised`) |
| **Pelatihan Deteksi** | Maks. 50 *epoch*, *early stopping* seragam (`patience = 15`, `min_delta = 0,001` pada EMA), AdamW (`lr = 1e-4`, `lr_encoder = 5e-5`, `wd = 1e-4`), jadwal *cosine* + 2 *epoch warmup*, *effective batch size* `16` (`8 × 1 × 2 T4`), `seed = 42` |
| **Continual SSL** | Distilasi mandiri DINOv2 (`teacher EMA = 0,996 → 1,0`), 100 *epoch*, AdamW (`lr = 5e-4`, `wd = 0,04`), 2 *crop* global `224²` + 4 *crop* lokal `96²`, DDP manual (`2 × T4`, *batch* `32`) |
| **Kerangka & Evaluasi** | Python `3.11–3.13`, PyTorch + PyTorch Lightning, `faster-coco-eval`, `scipy.stats`, Flask, `pydicom`, dan pencatatan Weights & Biases (Forge) |

## Lisensi

MIT
