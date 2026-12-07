# `new_train` — Pipeline Penelitian RF-DETR Small (Kaggle T4 x2 DDP)

Pipeline training, evaluasi resmi RSNA, uji statistik, dan visualisasi untuk deteksi pneumonia (*Lung Opacity*) pada dataset **RSNA Pneumonia Detection Challenge 2018 (Stage 2 PNG)** menggunakan **Roboflow RF-DETR Small**.

## Struktur File
- `new_train/prepare_dataset.py` — Split 80/10/10 konstan via `rsna_split_manifest.csv` (default: distribusi **natural** tanpa balancing; opsi `--balanced` tersedia).
- `new_train/backbones.py` — Injeksi backbone untuk 3 mode eksperimen (`baseline`, `ssl` CXR P16, `supervised` ImageNet ViT-S/16 dengan QKV split + bicubic pos-embed).
- `new_train/rsna_metrics.py` — Metrik resmi RSNA Pneumonia Challenge (`IoU 0.40:0.05:0.75`, empty GT + prediksi = `0.0` masuk rata-rata, empty GT + 0 prediksi dikecualikan) + `RSNAEvalCallback` DDP-safe yang tampil setiap epoch tepat di bawah tabel `Val (ema) — Overall Metrics`.
- `new_train/train.py` — Trainer multi-GPU DDP + proteksi sesi 12 jam Kaggle (`SessionGuardCallback`) + auto-cleanup disk + resume mulus (CSV & Forge/W&B run ID tetap menyambung).
- `new_train/evaluate.py` — Evaluasi standalone RSNA resmi + COCO (`mAP@50:95`, `mAP@50`, `mAP@75`, `mAR@100`, `mAR@500`) + per-image predictions. Threshold dikalibrasi **hanya di `valid`**, lalu dibekukan untuk `test`.
- `new_train/visualize.py` — Kurva training, bar chart perbandingan + delta vs baseline, kurva RSNA per-IoU (`0.40 -> 0.75`), error profile, deteksi TP/FP/FN + side-by-side, uji statistik (Wilcoxon, McNemar, Bootstrap 95% CI), tabel `.csv`/`.md`, dan kurva cross-fraction (`25% -> 100%`).
- `new_train/cross_fraction_analysis.py` — Agregasi mandiri lintas fraksi (`25% -> 100%`) di CPU lokal: *ratio-estimator paired bootstrap* (`B=10,000`) langsung pada `RSNA Official`, uji penskalaan intra-mode, grafik publikasi 300 DPI, dan tabel CSV/Markdown/JSON.
- `configs/rfdetr_research.yaml` — Konfigurasi utama penelitian.
- `scripts/run_new_train.sh` — Launcher fleksibel untuk Kaggle Notebook.

> **Catatan:** Folder lama `src/`, `scripts/run_kaggle.sh`, `configs/finetune_rfdetr.yaml`, dan `configs/ssl_pretrain.yaml` tidak diubah sama sekali.

---

## Cara Pakai di Kaggle Notebook (2 Cell)

### Cell 1 — Clone Repo & Set Forge / W&B Secret
```python
import os
from kaggle_secrets import UserSecretsClient

try:
    os.environ["WANDB_API_KEY"] = UserSecretsClient().get_secret("WANDB_API_KEY")
    print("Forge / W&B secret loaded.")
except Exception as e:
    print("WANDB_API_KEY belum diset (akan pakai CSVLogger lokal):", e)

!rm -rf /kaggle/working/ssl-rfdetr-pneumonia
!git clone https://github.com/<USERNAME>/<REPO_NAME>.git /kaggle/working/ssl-rfdetr-pneumonia
```

### Cell 2 — Jalankan Eksperimen

**1) Smoke test cepat (verifikasi DDP + callback RSNA per-epoch + evaluasi + visualisasi):**
```bash
%cd /kaggle/working/ssl-rfdetr-pneumonia
!bash scripts/run_new_train.sh --smoke
```

**2) Training per mode (disarankan untuk Save Version Kaggle 12 jam):**
```bash
%cd /kaggle/working/ssl-rfdetr-pneumonia

# Fraksi 25% — masing-masing mode (bisa juga --mode all untuk 25% jika <= 12 jam)
!bash scripts/run_new_train.sh 0.25 --mode baseline
!bash scripts/run_new_train.sh 0.25 --mode ssl
!bash scripts/run_new_train.sh 0.25 --mode supervised

# Evaluasi + visualisasi gabungan setelah 3 mode selesai (jika beda sesi/akun, gunakan --restore-from)
!bash scripts/run_new_train.sh 0.25 --eval-only --eval-all-modes --run-test \
    --restore-from /kaggle/input/<output-baseline> \
    --restore-from /kaggle/input/<output-ssl> \
    --restore-from /kaggle/input/<output-supervised>
!bash scripts/run_new_train.sh 0.25 --viz-only --run-test
```

**3) Fraksi 100% (melebihi 12 jam — otomatis bagi 2 Save Version dengan `--resume`):**
```bash
# Sesi 1 (berhenti aman di 10 jam / 600 menit, atau atur --max-session-epochs 30)
!bash scripts/run_new_train.sh 1.0 --mode ssl --max-session-minutes 600

# Sesi 2 (tambahkan output Sesi 1 di menu "+ Add Input" Kaggle)
!bash scripts/run_new_train.sh 1.0 --mode ssl \
    --restore-from /kaggle/input/<nama-output-sesi-1> \
    --resume --run-test
```

---

## Ringkasan Flag Penting (`scripts/run_new_train.sh`)

| Flag | Fungsi |
|---|---|
| `0.25` / `0.5` / `0.75` / `1.0` | Fraksi data train bertingkat (posisi pertama). |
| `--mode baseline\|ssl\|supervised\|all\|none` | Pilih mode backbone (alias: `--baseline-only`, `--ssl-only`, `--supervised-only`, `--all-modes`). |
| `--rsna-eval` / `--no-rsna-eval` | Nyalakan/matikan evaluasi RSNA resmi per-epoch di bawah tabel `Val (ema)`. |
| `--rsna-eval-interval N` | Hitung metrik RSNA setiap N epoch (default: 1). |
| `--eval-only` / `--eval-all-modes` / `--skip-eval` | Jalankan evaluasi standalone saja (atau lewati evaluasi). |
| `--run-test` | Evaluasi split `test` menggunakan threshold yang **dibekukan dari `valid`**. |
| `--viz-only` / `--skip-viz` / `--skip-qualitative` | Jalankan visualisasi & uji statistik saja (tanpa training ulang). |
| `--resume` / `--resume-ckpt PATH` | Lanjutkan training dari `last.ckpt` (CSV & W&B run ID tetap menyambung). |
| `--max-session-minutes N` / `--max-session-epochs N` | Batas aman per sesi Kaggle (default 600 menit = 10 jam). |
| `--restore-from PATH` | Impor manifest, checkpoint, dan eval JSON dari Kaggle Output sebelumnya (bisa diulang beberapa kali). |
| `--balanced` | Opsional: balance data train 1:1 (default tetap **natural**; disimpan di folder terpisah `_bal`). |
| `--ssl-backbone PATH` | Override path bobot SSL (mis. uji ablasi `backbone_epoch_50 (p16).pth`). |
| `--single-gpu` / `--gpu-id N` | Paksa training 1 GPU (`CUDA_VISIBLE_DEVICES=0`, tanpa DDP/NCCL; otomatis `grad_accum_steps=2` agar effective batch size tetap 16). |
| `--no-wandb` | Matikan Forge / W&B dan gunakan CSVLogger lokal saja. |

---

## Rekomendasi Penamaan Kaggle Save Version (Multi-Akun)

Format terstruktur agar mudah dikenali saat melampirkan Output lintas akun Kaggle:
```text
rfdetr_f<FRAC>_<DIST>_<MODE>_s<SEED>_<PART>
```
Contoh konkret:
- `rfdetr_f25_nat_base_s42_p1` — Fraksi 25%, natural, baseline, seed 42, selesai dalam 1 part
- `rfdetr_f25_nat_ssl100_s42_p1` — Fraksi 25%, natural, SSL epoch 100, seed 42
- `rfdetr_f25_nat_sup_s42_p1` — Fraksi 25%, natural, supervised ViT-S/16, seed 42
- `rfdetr_f25_nat_compare_s42` — Sesi gabungan evaluasi `test` + visualisasi + uji statistik fraksi 25%
- `rfdetr_f100_nat_ssl100_s42_p1of2` — Fraksi 100% SSL sesi 1 (mis. epoch 1–32)
- `rfdetr_f100_nat_ssl100_s42_p2of2` — Fraksi 100% SSL sesi 2 (resume epoch 33–50 + eval)
- `rfdetr_f25_bal_ssl100_s42_p1` — Jika menjalankan eksperimen pembanding `--balanced`
