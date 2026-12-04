# Pipeline RF-DETR RSNA

Panduan ini menjelaskan pipeline eksperimen di `new_train/`. Pipeline membandingkan tiga inisialisasi backbone RF-DETR Small pada fraksi data train 25%, 50%, 75%, dan 100%. Satu konfigurasi dijalankan per perintah, sehingga 12 eksperimen dapat dibagi ke beberapa Kaggle Save Version dan tetap dilanjutkan dari checkpoint.

## 1. Rancangan Eksperimen

| Mode | Inisialisasi backbone | Peran dalam penelitian |
|---|---|---|
| `baseline` | Bobot bawaan RF-DETR Small | Pembanding utama yang tidak diadaptasi ke CXR |
| `ssl` | Backbone RF-DETR yang diinisialisasi dari checkpoint continual-SSL CXR | Metode yang diuji; checkpoint harus hanya melihat gambar train yang diizinkan protokol |
| `supervised` | Bobot supervised ImageNet dari `timm/vit_small_patch16_224.augreg_in21k_ft_in1k`, dipetakan ke backbone RF-DETR | Pembanding tambahan, bukan kontrol sempurna karena asal checkpoint dan pemetaan bobot berbeda |

RF-DETR Small memakai backbone keluarga DINOv2/ViT kecil dengan patch 16. Model pembanding supervised **bukan Swin Transformer**: itu Vision Transformer (ViT-S/16) global-attention dari `timm`, dengan pretraining ImageNet-21k lalu fine-tuning ImageNet-1k. Kode memetakan tensor checkpoint tersebut ke struktur encoder RF-DETR; karena itu laporkan sebagai pembanding inisialisasi supervised, bukan sebagai eksperimen yang hanya mengubah label SSL menjadi label supervised tanpa perubahan lain. Detail sumber model ada di [kartu model timm](https://huggingface.co/timm/vit_small_patch16_224.augreg_in21k_ft_in1k).

Perbandingan paling terkontrol adalah `baseline` versus `ssl`, dengan arsitektur RF-DETR dan prosedur fine-tuning yang sama. Pertahankan `supervised` sebagai konteks pembanding tambahan. Jangan menjanjikan bahwa SSL pasti menang; tujuan eksperimen adalah mengukur dampaknya.

### Fraksi dan pembagian

- Semua gambar berlabel yang tersedia dari CSV Stage 2 dibagi sekali menjadi train/valid/test lokal dengan rasio 80/10/10.
- `valid` dan `test` berisi gambar positif dan negatif, dan tidak di-downsample.
- Gambar train untuk fraksi-fraksi dibuat bertingkat: train-25 adalah bagian dari train-50, train-50 bagian dari train-75, dan train-75 bagian dari train-100.
- Gunakan file manifest yang sama pada seluruh mode dan fraksi. Seed membuat pembagian awal deterministik; manifest yang disimpan menjadi catatan final identitas gambar.
- `patientId` pada berkas RSNA adalah identifier gambar/pemeriksaan. Jangan menyebut split ini patient-level kecuali tersedia dan digunakan pemetaan pasien yang dapat diverifikasi.
- Test lokal diambil dari data berlabel yang tersedia. Itu bukan hidden test resmi kompetisi RSNA.

Fraksi 25/50/75/100 dipilih agar kenaikan data berjarak sama dan jumlah konfigurasi tetap dapat dikelola. Ini pilihan desain, bukan standar universal. Literatur deteksi medis di RSNA juga memakai skema fraksi lain, misalnya 1/10/100%; jadi jelaskan alasan desain, jangan menyebut pola tertentu sebagai ketentuan literatur. Contoh: [MLIP, CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/papers/Li_MLIP_Enhancing_Medical_Visual_Representation_with_Divergence_Encoder_and_Knowledge-guided_CVPR_2024_paper.pdf).

## 2. Input Kaggle

Siapkan notebook Kaggle dengan accelerator **GPU T4 x2** (atau dua GPU lain yang tersedia), lalu lampirkan:

1. Dataset gambar PNG RSNA dan `stage_2_train_labels.csv` yang cocok satu sama lain.
2. Dataset checkpoint `backbone_epoch_100.pth` untuk mode SSL, apabila run epoch 100 berakhir bersih dan checkpoint itu hanya dilatih dengan gambar train yang diizinkan. Jika asal data checkpoint tidak dapat dipastikan, jangan gunakan sebagai hasil konfirmatori; latih ulang backbone dengan split tetap atau laporkan sebagai eksperimen eksploratif. `backbone_epoch_50 (p16).pth` adalah alternatif untuk audit/ablation, bukan input yang harus dilampirkan bersamaan.
3. Kode `new_train/` dari satu commit Git yang tetap. Jangan clone branch yang terus berubah untuk run yang akan dibandingkan.

Mode `baseline` tidak memerlukan checkpoint backbone tambahan. Mode `supervised` mengunduh checkpoint timm dari Hugging Face bila Internet Kaggle aktif. Sebagai alternatif, unduh/siapkan checkpoint itu sebagai input Kaggle dan berikan `--supervised-checkpoint`.

Tambahkan key `WANDB_API_KEY` pada Kaggle Secrets bila ingin log ke W&B yang kini tersedia melalui Forge. SDK Python dan logger yang digunakan tetap `wandb`/`WandbLogger`; perubahan nama produk tidak mengubah nama paket Python. Opsional, tambahkan `WANDB_ENTITY` sebagai environment variable. Keterangan produk: [Weights & Biases di Forge](https://coreweave.com/companies/weights-and-biases).

### Sel notebook yang disarankan

Jalankan sel berikut berurutan. Simpan notebook, kemudian gunakan **Save Version → Save & Run All** untuk menjalankan tanpa membiarkan browser tetap terbuka. Log perintah juga disimpan di `/kaggle/working/research/logs/` dan ikut menjadi output versi notebook jika proses berakhir normal. Kaggle membatasi lama satu sesi notebook; perintah training di bawah meminta berhenti dengan rapi jauh sebelum batas sesi dan menyimpan checkpoint. Rujuk [dokumentasi Kaggle Notebooks](https://www.kaggle.com/docs/notebooks) untuk batas dan perilaku output terkini.

### Sel 1: Periksa GPU, input, dan kode

```bash
%%bash
set -euo pipefail
nvidia-smi
find /kaggle/input -name stage_2_train_labels.csv -print
find /kaggle/input -type f \( -name 'backbone_epoch_100.pth' -o -name 'backbone_epoch_50 (p16).pth' \) -print
find /kaggle/input -type d -print | head -80
```

Pastikan dua GPU terlihat. Catat path yang ditemukan. Untuk repository publik, checkout commit tertentu, bukan branch bergerak:

```bash
%%bash
set -euo pipefail
git clone https://github.com/ariefff666/ssl-rfdetr-pneumonia.git /kaggle/working/ssl-rfdetr-pneumonia
cd /kaggle/working/ssl-rfdetr-pneumonia
COMMIT_SHA="GANTI_DENGAN_COMMIT_SHA"
git checkout "$COMMIT_SHA"
```

Jika repository privat, jangan menaruh token di notebook yang dapat dipublikasikan. Unggah snapshot kode kecil sebagai input notebook, lalu salin `new_train/` ke `/kaggle/working/`.

### Sel 2: Periksa dependency

```python
import torch
print("PyTorch:", torch.__version__)
print("CUDA aktif:", torch.cuda.is_available())
print("GPU terlihat:", torch.cuda.device_count())
```

```bash
!python -c "import importlib.metadata as m; print('RF-DETR:', m.version('rfdetr')); import rfdetr.training; import faster_coco_eval; print('Dependensi train siap')"
```

Jangan memasang ulang dependency jika pemeriksaan lolos. Bila paket training memang hilang, cocokkan versi RF-DETR dengan versi yang sudah terpasang lalu pasang extra yang sesuai, tanpa meng-upgrade PyTorch/CUDA secara terpisah:

```bash
!python -m pip install "rfdetr[train,loggers]==VERSI_RFDTR_YANG_TERCATAT"
```

Setelah instalasi, restart session bila notebook meminta, lalu ulangi pemeriksaan. Dokumen upstream: [RF-DETR training](https://github.com/roboflow/rf-detr/blob/develop/docs/learn/train/index.md).

### Sel 3: Siapkan secret Forge/W&B dan folder output

```python
import os
from kaggle_secrets import UserSecretsClient

os.environ["WANDB_API_KEY"] = UserSecretsClient().get_secret("WANDB_API_KEY")
# Opsional: isi entity/team akun W&B Anda.
# os.environ["WANDB_ENTITY"] = "nama-entity"
```

```bash
%%bash
mkdir -p /kaggle/working/research/{runs,evaluations,visualizations,logs,manifests}
```

Untuk run tanpa Forge, tambahkan `--no-wandb` pada perintah train. File CSV lokal tetap ditulis.

### Sel 4: Pulihkan hasil run sebelumnya, jika melanjutkan

Save Version berjalan di session terpisah. Agar eksperimen dapat resume, tambahkan output notebook versi sebelumnya melalui **Add Input → Notebook Output**. Cari file yang dibutuhkan:

```bash
!find /kaggle/input -name last.ckpt -o -name progress.json -o -name run_config.json
```

Temukan root output terdahulu yang berisi folder `research/`, kemudian salin ke lokasi kerja yang sama. Ganti `PATH_OUTPUT_NOTEBOOK_SEBELUMNYA` dengan path yang benar dari hasil pencarian:

```bash
%%bash
set -euo pipefail
PREVIOUS="/kaggle/input/PATH_OUTPUT_NOTEBOOK_SEBELUMNYA"
mkdir -p /kaggle/working/research
cp -a "$PREVIOUS/research/." /kaggle/working/research/
```

Jangan salin hanya `last.ckpt`: `run_config.json` dan `progress.json` harus ikut. Pertahankan path output, mode, fraksi, seed, batch size, jumlah epoch, split manifest, dan commit kode. `train.py` akan menolak resume jika sidik jari kode/data atau konfigurasi penting berbeda.

Jika belum pernah menjalankan eksperimen, lewati sel ini. Jangan menghapus folder hasil yang sudah dipulihkan.

### Sel 5: Buat split tetap dan ekspor empat fraksi

Isi dua path berikut berdasarkan Sel 1. Pertama kali skrip berjalan, ia membuat manifest split. Simpan file kecil itu bersama output. Pada versi berikutnya pulihkan manifest tersebut dari output sebelumnya; jangan membuat split baru.

```bash
%%bash
set -euo pipefail
REPO=/kaggle/working/ssl-rfdetr-pneumonia
LABELS=/kaggle/input/NAMA_DATASET/stage_2_train_labels.csv
IMAGES=/kaggle/input/NAMA_DATASET/stage_2_train_images_png
MANIFEST=/kaggle/working/research/manifests/rsna_split_manifest.csv

for FRACTION in 0.25 0.50 0.75 1.00; do
  PCT=$(python -c "print(int(float('$FRACTION') * 100))")
  python "$REPO/new_train/prepare_dataset.py" \
    --labels-csv "$LABELS" \
    --images-dir "$IMAGES" \
    --output-dir "/kaggle/working/rsna_coco/frac${PCT}" \
    --manifest-path "$MANIFEST" \
    --seed 42 \
    --train-fraction "$FRACTION" \
    --splits train valid test
done
```

Periksa `dataset_summary.json` pada setiap folder. Jumlah gambar valid/test harus tetap sama untuk semua fraksi; yang berubah hanya jumlah gambar train. Ekspor memakai symlink bila filesystem mengizinkan, sehingga gambar tidak diduplikasi di working directory.

#### Smoke test DDP (opsional, hasil bukan hasil penelitian)

Sebelum run utama, uji pipeline dengan jumlah kecil pada ketiga split. Gunakan manifest dan folder output terpisah agar subset smoke tidak tertukar dengan data eksperimen:

```bash
%%bash
set -euo pipefail
REPO=/kaggle/working/ssl-rfdetr-pneumonia
LABELS=/kaggle/input/NAMA_DATASET/stage_2_train_labels.csv
IMAGES=/kaggle/input/NAMA_DATASET/stage_2_train_images_png
SMOKE_DATA=/kaggle/working/rsna_coco_smoke

python "$REPO/new_train/prepare_dataset.py" \
  --labels-csv "$LABELS" --images-dir "$IMAGES" \
  --output-dir "$SMOKE_DATA" \
  --manifest-path /kaggle/working/research/manifests/smoke_manifest.csv \
  --seed 42 --train-fraction 1.0 --splits train valid test \
  --max-train-images 128 --max-valid-images 64 --max-test-images 64

PYTHONUNBUFFERED=1 torchrun --standalone --nnodes=1 --nproc_per_node=2 \
  "$REPO/new_train/train.py" \
  --mode baseline --dataset-dir "$SMOKE_DATA" \
  --output-dir /kaggle/working/research/runs/smoke/ddp2-seed42 \
  --fraction 1.0 --epochs 2 --session-epochs 2 --session-minutes 60 \
  --batch-size 2 --grad-accum-steps 1 --resolution 512 \
  --num-workers 2 --seed 42 --no-wandb \
  2>&1 | tee /kaggle/working/research/logs/smoke-ddp2-seed42.log
```

Jalankan split smoke hanya untuk memeriksa import, forward/backward, validasi, checkpoint, dan penyelesaian dua rank. Jangan gunakan metrik atau checkpoint smoke sebagai hasil; lanjutkan ke eksperimen memakai empat folder fraksi penuh di atas.

### Sel 6: Jalankan satu eksperimen training

Ganti `MODE` dan `FRACTION` untuk setiap eksperimen. Mulailah dari satu fraksi kecil yang sudah diekspor. Contoh baseline 25%:

```bash
%%bash
set -euo pipefail
REPO=/kaggle/working/ssl-rfdetr-pneumonia
MODE=baseline
FRACTION=0.25
PCT=25
SEED=42
DATA="/kaggle/working/rsna_coco/frac${PCT}"
OUT="/kaggle/working/research/runs/frac${PCT}/${MODE}/seed${SEED}"
LOG="/kaggle/working/research/logs/frac${PCT}_${MODE}_seed${SEED}.log"
mkdir -p "$(dirname "$OUT")" "$(dirname "$LOG")"

PYTHONUNBUFFERED=1 torchrun --standalone --nnodes=1 --nproc_per_node=2 \
  "$REPO/new_train/train.py" \
  --mode "$MODE" \
  --dataset-dir "$DATA" \
  --output-dir "$OUT" \
  --fraction "$FRACTION" \
  --epochs 100 \
  --session-epochs 40 \
  --session-minutes 600 \
  --batch-size 2 \
  --grad-accum-steps 4 \
  --resolution 512 \
  --num-workers 2 \
  --seed "$SEED" \
  --wandb-project rfdetr-rsna-research \
  2>&1 | tee -a "$LOG"
```

`set -o pipefail` memastikan error `torchrun` tidak tersembunyi oleh `tee`. Log terminal terlihat saat cell berjalan sekaligus tersimpan ke file. Dashboard Forge/W&B melanjutkan run yang sama saat resume karena identitas run dibuat stabil dari konfigurasi/output.

Mode SSL menambahkan argumen ini pada perintah yang sama:

```text
--ssl-checkpoint "/kaggle/input/NAMA_DATASET_SSL/backbone_epoch_100.pth"
```

Mode supervised boleh memakai bobot default kode (unduh dari timm) atau menambahkan:

```text
--supervised-checkpoint "/kaggle/input/NAMA_CHECKPOINT_SUPERVISED/checkpoint.pth"
```

Training meminta berhenti bersih pada boundary checkpoint setiap dua epoch, paling lama 40 epoch atau 600 menit per sesi. `last.ckpt` menyimpan state resume; `progress.json` mencatat epoch terakhir; `run_status.json` menunjukkan apakah 100 epoch sudah selesai. Setelah sebuah run selesai, `last.ckpt` besar dihapus, sedangkan checkpoint model terbaik, CSV metric, konfigurasi, dan log tetap disimpan. Jika Kaggle menghentikan proses tidak normal, pulihkan output terakhir yang berhasil disimpan dan lanjutkan dengan perintah identik.

Output notebook tidak boleh dianggap tersimpan sebelum Save Version selesai sukses. Setelah proses selesai, pastikan versi notebook menampilkan log dan file `research/` pada Output. Lampirkan output versi terbaru sebagai input sebelum sesi resume berikutnya.

### Sel 7: Ulangi untuk semua mode dan fraksi

Jalankan 12 kombinasi, satu per satu. Ubah nilai `MODE`, `FRACTION`, dan `PCT` pada Sel 6:

```text
baseline:   25, 50, 75, 100
ssl:        25, 50, 75, 100
supervised: 25, 50, 75, 100
```

Untuk mengulang seed, buat `SEED=43` (atau seed lain) dan output baru `.../seed43`; jangan menimpa run sebelumnya. Jika satu sesi tidak cukup untuk konfigurasi tertentu, pulihkan output notebook yang sesuai dan gunakan kembali path run yang sama. Jangan mengganti output path ketika resume.

### Sel 8: Evaluasi validation, lalu test

Pilih `checkpoint_best_total.pth` dari run yang selesai. Jalankan validation lebih dahulu; confidence threshold dipilih hanya dari validation:

```bash
%%bash
set -euo pipefail
REPO=/kaggle/working/ssl-rfdetr-pneumonia
PCT=25
MODE=baseline
SEED=42
DATA="/kaggle/working/rsna_coco/frac${PCT}"
RUN="/kaggle/working/research/runs/frac${PCT}/${MODE}/seed${SEED}"
CKPT="$RUN/checkpoint_best_total.pth"
VALID_JSON="/kaggle/working/research/evaluations/frac${PCT}/${MODE}/seed${SEED}/valid.json"

python "$REPO/new_train/evaluate.py" \
  --dataset-dir "$DATA" --checkpoint "$CKPT" --split valid \
  --output "$VALID_JSON" --mode "$MODE" \
  --fraction "$(python -c "print($PCT / 100)")" \
  --wandb --wandb-run-id "$(python -c "import json; print(json.load(open('$RUN/run_config.json'))['wandb_run_id'])")" \
  --wandb-project rfdetr-rsna-research
```

Setelah semua keputusan model/checkpoint dikunci, jalankan test dengan threshold validation yang sama:

```bash
%%bash
set -euo pipefail
REPO=/kaggle/working/ssl-rfdetr-pneumonia
PCT=25
MODE=baseline
SEED=42
DATA="/kaggle/working/rsna_coco/frac${PCT}"
RUN="/kaggle/working/research/runs/frac${PCT}/${MODE}/seed${SEED}"
VALID_JSON="/kaggle/working/research/evaluations/frac${PCT}/${MODE}/seed${SEED}/valid.json"
TEST_JSON="/kaggle/working/research/evaluations/frac${PCT}/${MODE}/seed${SEED}/test.json"
THRESHOLD=$(python -c "import json; print(json.load(open('$VALID_JSON'))['confidence_threshold'])")

python "$REPO/new_train/evaluate.py" \
  --dataset-dir "$DATA" --checkpoint "$RUN/checkpoint_best_total.pth" --split test \
  --output "$TEST_JSON" --mode "$MODE" \
  --fraction "$(python -c "print($PCT / 100)")" --conf-threshold "$THRESHOLD" \
  --wandb --wandb-run-id "$(python -c "import json; print(json.load(open('$RUN/run_config.json'))['wandb_run_id'])")" \
  --wandb-project rfdetr-rsna-research
```

Evaluator menyimpan JSON metric dan prediksi per gambar. Skor utama `rsna_competition_map_40_75` mengikuti rumus challenge pada IoU 0,40--0,75 dan menghitung seluruh citra; citra tanpa ground truth mendapat skor nol dan tetap masuk rata-rata. Confidence hanya mengurutkan kotak ketika pencocokan dilakukan. Ambang confidence untuk metrik operasional dipilih pada validation berdasarkan F1@IoU 0,50; skor RSNA setelah ambang dan F1/precision/recall adalah metrik tambahan, bukan skor challenge utama. Evaluator juga mencatat false-positive rate dan FP per citra negatif. COCO mAP@[0,50:0,95] memakai batas 100 deteksi/citra; mAR@500 dihitung terpisah dengan batas 500. Jangan memilih threshold, checkpoint, atau post-processing dari test. Definisi resmi: [RSNA challenge evaluation](https://www.kaggle.com/competitions/rsna-pneumonia-detection-challenge/overview/evaluation).

## 3. Visualisasi Perbandingan

Setelah folder evaluasi beberapa mode tersedia, gabungkan hasil tanpa melatih ulang model:

```bash
%%bash
REPO=/kaggle/working/ssl-rfdetr-pneumonia
python "$REPO/new_train/visualize.py" \
  --runs-root /kaggle/working/research/runs \
  --evaluations-root /kaggle/working/research/evaluations \
  --dataset-dir /kaggle/working/rsna_coco/frac25 \
  --output-dir /kaggle/working/research/visualizations
```

Satu mode saja tetap dapat dievaluasi dan dilatih kurvanya. Untuk comparison lintas mode/fraksi, semua JSON dan `metrics.csv` dari run sebelumnya harus tersedia di bawah `runs-root` dan `evaluations-root`; pulihkan output notebook terdahulu sebelum membuat grafik. `visualize.py` membuat tabel CSV, kurva validasi, kurva skor test terhadap fraksi (bila tersedia), dan contoh kasus TP/FP/FN dari validation.

## 4. Forge/W&B dan Metrik

`WandbLogger` menerima metric dari trainer RF-DETR, termasuk metric loss/train, learning rate, dan metric validation yang diekspor oleh versi RF-DETR terpasang. Perintah standalone di atas melanjutkan run yang sama berdasarkan `wandb_run_id` pada `run_config.json`, lalu mencatat RSNA challenge mAP, skor RSNA setelah ambang, COCO mAP/mAR, threshold, precision/recall/F1, serta false-positive rate pada citra negatif. Bila mengetahui global step checkpoint terbaik, tambahkan `--wandb-global-step ANGKA` agar titik evaluasi membawa field `trainer/global_step`; tanpa opsi itu, metrik tetap tercatat tetapi sumbu step mengikuti pencatatan W&B. Evaluasi validasi dan test memakai nama metric terpisah. Periksa hasilnya pada smoke run sebelum eksperimen panjang.

Variasi angka antar-run masih mungkin terjadi meskipun seed ditetapkan, karena operasi GPU dan perbedaan versi library. Simpan commit kode, manifest/hash data, versi paket, seed, konfigurasi, dan checkpoint. Untuk klaim statistik, jalankan beberapa seed independen bila kuota memungkinkan; jangan memperlakukan gambar-gambar test sebagai replikasi training independen. Kajian reprodusibilitas MIDL membahas variasi akibat pengulangan training pada medical imaging: [Bosma et al., MIDL 2023](https://proceedings.mlr.press/v227/bosma24a.html).

## 5. Checklist Sebelum Tidur / Save Version

- Notebook menjalankan **Save & Run All**, bukan hanya menjalankan cell training interaktif.
- Input dataset, path CSV, path gambar, dan checkpoint SSL benar.
- Dua GPU terlihat, dependency training berhasil di-import, dan Forge secret tersedia atau `--no-wandb` diberikan.
- Manifest tetap dipakai dan tidak dibuat ulang.
- Training cell menulis ke `/kaggle/working/research/`; log masuk ke file melalui `tee`.
- `session-minutes` disetel di bawah hard timeout Kaggle; checkpoint interval tetap 2 epoch.
- Setelah versi selesai, cek `run_status.json`, `progress.json`, `last.ckpt` bila run belum selesai, `metrics.csv`, `run_config.json`, dan checkpoint terbaik.
- Untuk resume, lampirkan output versi sebelumnya dan pulihkan seluruh folder `research/` sebelum cell training.
- Jangan memulai evaluation test sebelum threshold validation dan checkpoint final ditetapkan.

## 6. Pengujian Kode Lokal

```bash
python -m unittest discover -s new_train/tests -v
python -m compileall -q new_train
```

Jika dependency `Pillow` atau `numpy` tidak tersedia di lokal, jangan instalasi otomatis; smoke test yang memerlukan RF-DETR tetap dilakukan di Kaggle.
