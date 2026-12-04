# Pipeline `new_train` — Tahap 1: Uji Multi-GPU DDP & Split Konstan (RF-DETR Small)

Folder `new_train/` ini adalah rombakan bersih dari awal (sejajar dengan `src/` lama).
Pipeline lama (`src/`, `scripts/run_kaggle.sh`, `configs/finetune_rfdetr.yaml`, `configs/ssl_pretrain.yaml`) **tidak disentuh sama sekali**.

## Apa yang Sudah Disiapkan di Tahap 1

1. **Split Konstan & Distribusi Natural (`new_train/prepare_dataset.py`)**
   - Membagi RSNA Stage 2 secara stratified **80% train / 10% valid / 10% test** tanpa balanced sampling 1:1 (proporsi positif vs negatif dibiarkan natural, dan citra negatif tetap masuk ke COCO JSON tanpa box).
   - Urutan `patientId` di-sort sebelum shuffle dengan `seed=42` dan disimpan ke `/kaggle/working/rsna_split_manifest.csv`, sehingga hasil split **selalu 100% sama** di setiap run Kaggle.
   - Mendukung fraksi train bertingkat (`0.25 ⊂ 0.50 ⊂ 0.75 ⊂ 1.0`) dengan `valid` dan `test` yang selalu identik.
   - Cepat di Kaggle: memakai symlink (tidak menyalin 16 GB PNG) dan hanya membaca dimensi header PNG sampel (bukan membuka 26.684 file satu per satu).

2. **Training Sederhana Multi-GPU DDP (`new_train/train.py`)**
   - Menggunakan API resmi RF-DETR (`RFDETRSmall(resolution=512)` + `model.train(...)`), jadi **tidak akan error** `Unknown parameter(s): 'resolution'` di `TrainConfig`.
   - Otomatis mengecek field yang didukung oleh versi `rfdetr` yang terpasang di Kaggle, sambil tetap memastikan `devices="auto"` selalu aktif saat diluncurkan oleh `torchrun`.
   - Terintegrasi dengan **CoreWeave Forge / Weights & Biases** (tetap memakai SDK `wandb` dan Kaggle Secret `WANDB_API_KEY`). Jika secret belum dipasang, training otomatis fallback ke CSV lokal tanpa crash.

3. **Config & Launcher Familiar**
   - Config: `configs/rfdetr_research.yaml` (struktur disamakan dengan `configs/finetune_rfdetr.yaml`).
   - Launcher: `scripts/run_new_train.sh` (cukup **2 cell** di Kaggle Notebook!).

---

## Cara Menjalankan di Kaggle Notebook (T4 x2)

Pastikan di Kaggle Notebook Anda:
- Accelerator: **GPU T4 x2**
- Internet: **ON** (untuk install `rfdetr[train,loggers]` & download bobot awal RF-DETR Small)
- Input terpasang:
  1. `RSNA Pneumonia Detection Challenge` (`stevezeyuzhang/rsna-pneumonia-detection-challenge`)
  2. `rfdetr-final-backbone(p16)` (dipakai di tahap SSL berikutnya)
- Opsional untuk logging Forge/W&B: tambahkan Kaggle Secret bernama `WANDB_API_KEY` (menu *Add-ons → Secrets*).

### Cell 1 — Clone Repo & Muat Secret Forge/W&B

```python
import os
import subprocess

REPO_DIR = "/kaggle/working/ssl-rfdetr-pneumonia"
if not os.path.exists(REPO_DIR):
    subprocess.run(
        ["git", "clone", "https://github.com/ariefff666/ssl-rfdetr-pneumonia.git", REPO_DIR],
        check=True,
    )
else:
    subprocess.run(["git", "-C", REPO_DIR, "pull"], check=True)

# Aktifkan logging CoreWeave Forge / W&B jika secret tersedia
try:
    from kaggle_secrets import UserSecretsClient
    os.environ["WANDB_API_KEY"] = UserSecretsClient().get_secret("WANDB_API_KEY")
    print("Forge / W&B API key loaded.")
except Exception:
    print("WANDB_API_KEY tidak ditemukan — akan jalan dengan CSV log lokal saja.")
```

### Cell 2 — Uji Multi-GPU DDP (Bertahap)

#### Uji A: Smoke Test Cepat (~1 menit, 128 train / 64 valid, 2 epoch, 2 GPU)
Untuk cek instalasi, 2 GPU T4 aktif di NCCL, progress bar, dan logging Forge/W&B:

```bash
%%bash
cd /kaggle/working/ssl-rfdetr-pneumonia
bash scripts/run_new_train.sh --smoke
```

#### Uji B: Uji Deadlock Validasi Penuh (~3 menit, 128 train / SEMUA 2.668 valid termasuk 2.067 negatif, 2 epoch, 2 GPU)
Ini **uji terpenting** untuk memastikan validasi penuh (yang dulu sering menyebabkan deadlock di DDP karena banyak gambar negatif) sekarang benar-benar lolos:

```bash
%%bash
cd /kaggle/working/ssl-rfdetr-pneumonia
bash scripts/run_new_train.sh --smoke-fullval
```

#### Uji C: Training Baseline Nyata (jika Uji A & B lolos tanpa deadlock)
Contoh menjalankan baseline pada fraksi **25%** (atau ganti `0.25` menjadi `0.5`, `0.75`, `1.0`):

```bash
%%bash
cd /kaggle/working/ssl-rfdetr-pneumonia
bash scripts/run_new_train.sh 0.25
```

Flag opsional yang sering dipakai langsung di notebook tanpa edit YAML:
- `--epochs 5` — ganti jumlah epoch
- `--batch-size 4 --grad-accum-steps 2` — jika ingin mengecilkan batch per GPU
- `--seed 42` — ganti seed
- `--no-wandb` — matikan logging Forge/W&B sementara
- `--single-gpu` — paksa 1 GPU untuk pembanding kecepatan

---

## Output yang Dihasilkan

- Split manifest tetap: `/kaggle/working/rsna_split_manifest.csv` *(simpan/bawa file ini ke sesi berikutnya agar split tetap 100% sama)*
- Dataset COCO (symlink): `/kaggle/working/dataset_coco_new_*`
- Checkpoint & `run_config.json` & `metrics.csv`: `/kaggle/working/checkpoints/new_train/<run_name>/`
- Log terminal lengkap: `/kaggle/working/logs/<run_name>.log`

---

## Tes Lokal

```bash
python -m unittest discover -s new_train/tests -v
python -m compileall -q new_train
```
