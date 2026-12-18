# Antarmuka Web Deteksi Opasitas Paru RF-DETR (PNG / JPG / DICOM)

Aplikasi web interaktif dan responsif untuk mendemonstrasikan hasil penelitian **Pengaruh Continual Self-Supervised Pre-training pada Backbone RF-DETR untuk Deteksi Opasitas Paru pada Berbagai Fraksi Data RSNA** secara langsung saat sidang skripsi.

## Fitur Utama
1. **Dukungan Format Medis & Standar**: Membaca citra raster (`PNG`, `JPG`, `JPEG`, `BMP`, `WEBP`, `TIFF`) sekaligus berkas radiologi rumah sakit **DICOM (`.dcm`, `.dicom`)** lengkap dengan pembacaan metadata (Modalitas, Posisi Proyeksi, Umur/Jenis Kelamin, Dimensi, *Window Center/Width*, dan inversi otomatis `MONOCHROME1`).
2. **Tab 1 — Deteksi & Komparasi 3 Model**: Membandingkan deteksi **Baseline (DINOv2 COCO)**, **Continual SSL (DINOv2-CXR)**, dan **Supervised (ImageNet ViT-S/16)** secara berdampingan pada fraksi `25%`, `50%`, `75%`, atau `100%`, dilengkapi *slider* ambang *confidence*, tombol peningkatan kontras radiologi, *modal zoom*, serta ekspor **PNG perbandingan** dan **JSON**.
3. **Tab 2 — Evaluasi Ground Truth (RSNA Official)**: Memasukkan kotak anotasi *ground truth* (format `x,y,w,h` RSNA, JSON COCO, atau gambar langsung di atas kanvas rontgen) untuk menghitung skor resmi `RSNA AP@[0.40:0.75]`, per-IoU (`0.40–0.75`), `TP/FP/FN@50`, *Precision*, *Recall*, dan `F1@50`.
4. **Tab 3 — Dasbor 12 Eksperimen**: Menampilkan tabel lengkap dan grafik penskalaan fraksi `25%–100%` langsung dari `outputs/new_train/cross_fraction/cross_fraction_report.json`.

## Menjalankan Secara Cepat (Mode Demo RSNA + DICOM)
```powershell
C:\Python313\python.exe -m app.server
```
Lalu buka browser ke `http://127.0.0.1:5000`.

## Mengaktifkan Inferensi Langsung (Live GPU RTX 3050) untuk Citra Rontgen Rumah Sakit / Eksternal
Agar aplikasi dapat menjalankan inferensi *real-time* memakai bobot terlatih asli pada citra rontgen baru (misalnya `sample_data` mana pun, dataset eksternal, atau rontgen keluarga `.dcm`/`.jpg`):

1. **Buat *virtual environment* Python 3.11 khusus inferensi GPU** (stabil untuk `torch` CUDA + `rfdetr`):
   ```powershell
   C:\Users\User\AppData\Local\Python\pythoncore-3.11-64\python.exe -m venv .venv_app
   .\.venv_app\Scripts\python.exe -m pip install -U pip
   .\.venv_app\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
   .\.venv_app\Scripts\python.exe -m pip install flask pillow numpy pydicom pylibjpeg pylibjpeg-libjpeg rfdetr
   ```
2. **Unduh bobot terlatih `checkpoint_best_rsna.pth`** (~122 MB per model) langsung ke folder `models/` menggunakan skrip pengunduh selektif (`models/` sudah di-gitignore):
   ```powershell
   # Unduh semua 12 bobot lintas 4 fraksi (~1,46 GB) — atau pakai --fractions 100 untuk 3 bobot saja (~366 MB)
   python -m app.download_checkpoints --fractions 25,50,75,100
   ```
   Struktur hasil unduhan otomatis:
   ```text
   models/
   └── frac{25,50,75,100}/
       ├── baseline/checkpoint_best_rsna.pth
       ├── ssl/checkpoint_best_rsna.pth
       └── supervised/checkpoint_best_rsna.pth
   ```
   (Aplikasi juga otomatis membersihkan VRAM GPU 4 GB RTX 3050 saat berpindah fraksi.)
3. **Verifikasi kesamaan (*parity*) bobot lokal terhadap hasil Kaggle:**
   ```powershell
   .\.venv_app\Scripts\python.exe -m app.verify_live_models --fraction 100
   ```
4. **Jalankan server dengan `.venv_app`:**
   ```powershell
   .\.venv_app\Scripts\python.exe -m app.server
   ```
   Lencana status di kanan atas akan otomatis berubah menjadi hijau **Live GPU · NVIDIA GeForce RTX 3050 Laptop GPU**.
