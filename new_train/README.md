# Pipeline RF-DETR untuk RSNA Pneumonia

Dokumen ini khusus untuk pipeline baru. Pipeline lama di `src/`, `configs/`, dan `scripts/` tetap dipertahankan. Kode sumber penelitian berada langsung di `new_train/`, konfigurasi di `configs/rfdetr_research.yaml`, dan launcher Kaggle di `scripts/run_new_train.sh`. Helper Python `new_train/run_notebook.py` menangani progress interaktif dan log.

## 1. Rancangan Penelitian

Pipeline membandingkan tiga cara menginisialisasi backbone dari arsitektur deteksi yang sama, RF-DETR Small:

| Mode | Inisialisasi backbone | Kegunaan |
|---|---|---|
| `baseline` | Bobot pretrained bawaan RF-DETR Small | Baseline utama |
| `ssl` | Backbone RF-DETR Small diisi dari checkpoint continual-SSL P16 | Metode yang diuji |
| `supervised` | Bobot ImageNet supervised dari `timm/vit_small_patch16_224.augreg_in21k_ft_in1k`, dipetakan ke backbone RF-DETR | Pembanding tambahan |

RF-DETR menggunakan keluarga Vision Transformer DINOv2 yang diadaptasi untuk deteksi; bukan Swin. Mode supervised juga bukan Swin: sumber bobotnya adalah ViT-S/16 dari timm, dengan pretraining ImageNet-21k dan fine-tuning ImageNet-1k. Pipeline memetakan bobot sumber ke backbone RF-DETR, sehingga jelaskan ini sebagai perbandingan inisialisasi backbone, bukan tiga arsitektur detektor yang berbeda. Tidak ada classifier pneumonia terpisah yang ditambahkan.

Perbandingan paling terkendali adalah `baseline` lawan `ssl`: model detektor, data, split, dan prosedur fine-tuning sama; yang berubah adalah inisialisasi backbone. Hasil tidak dijamin membuat SSL menang. Skor yang lebih rendah tetap hasil yang sah dan bisa dibahas sebagai temuan.

### Rasio kelas dan fraksi

- Data train **tidak diseimbangkan menjadi 50:50**. Tidak ada custom `WeightedRandomSampler`, oversampling, atau pengurangan kelas mayoritas.
- Pemilihan fraksi dilakukan secara stratified: pada fraksi 25%, misalnya, skrip memilih kira-kira seperempat citra positif dan seperempat citra negatif dari train. Jadi prevalensi kelas asal dipertahankan, bukan dibuat sama.
- Pembagian data berlabel dilakukan sekali dengan rasio 80/10/10. `valid` dan `test` memuat citra positif serta negatif.
- Subset train dibuat bertingkat dan deterministik: train-25 adalah bagian train-50, dan seterusnya. Semua mode dan fraksi wajib memakai `rsna_split_manifest.csv` yang sama.
- Tanpa file pemetaan pasien eksternal, pembagian ini berada pada tingkat `patientId` RSNA (identitas citra/pemeriksaan), bukan klaim pemisahan pasien klinis. Test adalah holdout lokal dari data berlabel yang tersedia, bukan hidden test kompetisi.

Fraksi 25/50/75/100 merupakan rancangan eksperimen yang mudah dibaca: peningkatan data berjarak sama. Itu pilihan desain penelitian, bukan standar wajib universal. Jelaskan rasionalnya dan jangan mengklaimnya sebagai ketentuan literatur. Satu kombinasi mode-fraksi-seed adalah satu eksperimen; 3 mode x 4 fraksi = 12 konfigurasi untuk satu seed.

## 2. Input Kaggle

Gunakan notebook dengan dua GPU bila tersedia dan tambahkan input berikut:

1. Dataset gambar PNG RSNA Pneumonia Detection Challenge beserta `stage_2_train_labels.csv` yang sesuai versinya.
2. Dataset checkpoint SSL berisi `backbone_epoch_100.pth` dan/atau `backbone_epoch_50 (p16).pth`. Utamakan epoch 100 hanya jika training berakhir bersih dan asal data pretraining sesuai protokol penelitian. Epoch 50 dapat menjadi ablation, bukan checkpoint yang harus dipasang bersamaan.
3. Snapshot kode `new_train/` dari satu commit yang tetap.
4. Untuk mode `supervised`, tidak wajib input checkpoint tambahan jika Kaggle Internet aktif; timm mengunduh bobot yang didefinisikan di kode. Jika Internet tidak tersedia, lampirkan bobot ViT-S/16 tersebut dan berikan path lewat `--supervised-checkpoint`.

`baseline` tidak membutuhkan checkpoint input tambahan. Checkpoint SSL tetap perlu dipasang untuk **training mode SSL**, termasuk ketika melanjutkan sesi yang sebelumnya terhenti. Evaluasi checkpoint detektor yang sudah selesai tidak memerlukan checkpoint backbone asal.

SDK/logger Forge tetap menggunakan paket Python `wandb` dan `WandbLogger`. Tambahkan Kaggle Secret bernama `WANDB_API_KEY`. Entity opsional dapat diisi di config. Tidak ada instalasi dependency lokal yang dilakukan oleh perubahan ini.

## 3. Urutan Sel Notebook Kaggle

Pilih **Save Version → Save & Run All** setelah sel dan input benar. Untuk menghindari satu sesi menyelesaikan banyak pekerjaan yang tidak terkait, praktik yang disarankan adalah satu konfigurasi training per Save Version; sesi berikutnya melanjutkan run yang sama atau memulai konfigurasi berikutnya. Semua output penting ditulis ke `/kaggle/working/` agar ikut tersimpan sebagai Notebook Output jika versi selesai normal.

### Sel 1: Periksa GPU dan cari input

```bash
!nvidia-smi
!find /kaggle/input -name stage_2_train_labels.csv -print
!find /kaggle/input -type f \( -name 'backbone_epoch_100.pth' -o -name 'backbone_epoch_50 (p16).pth' \) -print
```

Catat path sebenarnya dari output. Jangan menganggap nama folder Kaggle sama dengan contoh README.

Jika kode belum ada di `/kaggle/working/ssl-rfdetr-pneumonia`, clone repository lalu checkout commit yang akan dipakai. Ganti placeholder dengan commit yang sudah Anda uji:

```bash
%%bash
set -euo pipefail
git clone https://github.com/ariefff666/ssl-rfdetr-pneumonia.git /kaggle/working/ssl-rfdetr-pneumonia
git -C /kaggle/working/ssl-rfdetr-pneumonia checkout COMMIT_SHA_YANG_DIPAKAI
```

Untuk repository privat, gunakan snapshot kode yang diunggah sebagai input Kaggle; jangan menaruh token Git di notebook.

### Sel 2: Pastikan dependency tersedia

```python
import torch
print("PyTorch:", torch.__version__)
print("CUDA aktif:", torch.cuda.is_available())
print("GPU terlihat:", torch.cuda.device_count())
```

```bash
!python -c "import importlib.metadata as m; print('RF-DETR:', m.version('rfdetr')); import rfdetr.training; import faster_coco_eval; print('Dependensi train siap')"
```

Jika pemeriksaan gagal, cocokkan dulu versi RF-DETR dengan environment notebook dan dokumentasi yang dipakai. Jangan meng-upgrade PyTorch/CUDA secara terpisah. Kode ini tidak menginstal dependency otomatis.

### Sel 3: Forge dan direktori kerja

Jalankan jika logging Forge diaktifkan (`logging.wandb: true`) pada `configs/rfdetr_research.yaml`:

```python
import os
from kaggle_secrets import UserSecretsClient

os.environ["WANDB_API_KEY"] = UserSecretsClient().get_secret("WANDB_API_KEY")
```

```bash
!mkdir -p /kaggle/working/research/runs /kaggle/working/research/evaluations /kaggle/working/research/visualizations /kaggle/working/research/logs /kaggle/working/research/manifests /kaggle/working/rsna_coco
```

Jika tidak memakai Forge, ubah `logging.wandb` menjadi `false` pada YAML atau tambahkan `--no-wandb` ke launcher.

### Sel 4: Pulihkan output dari Save Version sebelumnya

Untuk Save Version pertama pada eksperimen/notebook yang benar-benar baru, lewati sel ini jika belum ada output lama yang dibutuhkan. Jalankan sel ini pada Save Version berikutnya untuk melanjutkan run, memakai manifest yang sama, atau membawa checkpoint dan hasil sebelumnya.

Kaggle memulai Save Version baru dalam session terpisah. Dalam rangkaian penelitian, praktik terbaik adalah memulihkan output terakhir yang kumulatif setiap kali membuat Save Version berikutnya, termasuk ketika beralih dari baseline ke SSL/supervised atau ke fraksi baru. Ini membawa manifest, checkpoint, evaluasi, dan log lama ke sesi baru. Jika Anda tidak memulihkannya, sesi baru tidak otomatis memiliki artefak dari Save Version sebelumnya.

Lampirkan output notebook versi sebelumnya lewat **Add Input → Notebook Output**. Cari file dan direktori hasilnya:

```bash
!find /kaggle/input -name last.ckpt -o -name progress.json -o -name rsna_split_manifest.csv
!find /kaggle/input -type d -name research -o -type d -name rsna_coco
```

Ganti path di bawah dengan root output versi sebelumnya. Pulihkan hasil run, manifest, evaluasi, log, dan dataset COCO bila tersedia:

```bash
%%bash
set -euo pipefail
PREVIOUS="/kaggle/input/PATH_NOTEBOOK_OUTPUT_SEBELUMNYA"
mkdir -p /kaggle/working/research /kaggle/working/rsna_coco
if [ -d "$PREVIOUS/research" ]; then cp -a "$PREVIOUS/research/." /kaggle/working/research/; fi
if [ -d "$PREVIOUS/rsna_coco" ]; then cp -a "$PREVIOUS/rsna_coco/." /kaggle/working/rsna_coco/; fi
```

Jangan pulihkan hanya `last.ckpt`: file `progress.json`, `run_config.json`, checkpoint model, manifest, dan log terkait membantu resume serta audit. Jika file gambar symlink tidak ikut terbawa ke output versi, jalankan ulang preparation di Sel 5 dengan manifest lama; skrip akan menggunakan split yang sama.

### Sel 5: Siapkan satu fraksi dataset

Pilih fraksi sebelum menjalankan sel ini. **Jangan loop empat fraksi** kecuali memang ingin menyiapkan semuanya sekarang. Loop lama memulai empat proses penuh: setiap proses membaca CSV dan direktori gambar lagi, lalu memproses ulang validasi/test. Untuk mulai, lebih cepat dan lebih mudah diaudit menyiapkan hanya fraksi eksperimen pertama, misalnya 25%.

Jalankan sebagai sel Python notebook (bukan `%%bash`), lalu ganti path label/gambar sesuai Sel 1:

```python
from pathlib import Path
import subprocess
import sys

REPO = Path("/kaggle/working/ssl-rfdetr-pneumonia")
LABELS = Path("/kaggle/input/NAMA_DATASET/stage_2_train_labels.csv")
IMAGES = Path("/kaggle/input/NAMA_DATASET/stage_2_train_images_png")
FRACTION = 0.25
PCT = int(FRACTION * 100)
DATA_OUT = Path(f"/kaggle/working/rsna_coco/frac{PCT:03d}")
MANIFEST = Path("/kaggle/working/research/manifests/rsna_split_manifest.csv")

command = [
    sys.executable, "-u", str(REPO / "new_train/prepare_dataset.py"),
    "--labels-csv", str(LABELS), "--images-dir", str(IMAGES),
    "--output-dir", str(DATA_OUT), "--manifest-path", str(MANIFEST),
    "--seed", "42", "--train-fraction", str(FRACTION),
    "--splits", "train", "valid", "test", "--progress-every", "500",
]
subprocess.run(command, check=True)
```

Output akan menunjukkan jumlah baris label, file yang diindeks, dan kemajuan ekspor tiap 500 citra. Gambar dibuat sebagai symlink agar tidak menggandakan ukuran dataset. Jika filesystem menolak symlink, tambahkan `--copy-images`; pastikan ruang disk cukup.

Skrip membaca CSV dan mengindeks gambar satu kali per proses. Per-fraksi mengekspor train sesuai ukuran yang dipilih serta valid/test tetap. Untuk menyiapkan fraksi lain, ubah `FRACTION` dan `DATA_OUT` (misalnya `frac050`) lalu jalankan sekali lagi dengan `MANIFEST` yang persis sama. Jangan mengganti manifest, input dataset, atau seed di antara fraksi. `--max-train-images` dan `--max-valid-images` hanya untuk smoke test; jangan gunakan pada hasil penelitian.

Jika sel terhenti, penyebab pastinya tidak bisa disimpulkan tanpa traceback/log Kaggle: bisa proses dihentikan, browser terputus, disk penuh, atau kesalahan data. Dengan versi baru, output progress per tahap membantu menunjukkan bagian terakhir yang selesai. Persiapan dapat dijalankan ulang pada direktori yang sama jika symlink/file yang ada memang berasal dari input dan cocok; jika muncul konflik file, pakai direktori output baru dan manifest tetap yang sama. Jangan hapus direktori hasil tanpa memeriksa isinya.

### Sel 6: Smoke test DDP (opsional)

Smoke test memeriksa import, forward/backward, validasi, checkpoint, dan dua rank. Hasilnya bukan hasil penelitian. Gunakan dataset/manifest smoke yang terpisah. Tiap smoke test baru harus memakai `--output-dir` dan file log baru; jangan menggunakan ulang direktori yang pernah menyimpan run dengan config atau source code berbeda. Contoh ini membuat suffix unik otomatis:

```bash
%%bash
set -euo pipefail
REPO=/kaggle/working/ssl-rfdetr-pneumonia
LABELS=/kaggle/input/NAMA_DATASET/stage_2_train_labels.csv
IMAGES=/kaggle/input/NAMA_DATASET/stage_2_train_images_png
SMOKE_DATA=/kaggle/working/rsna_coco_smoke
SMOKE_ID=$(date -u +%Y%m%dT%H%M%S)
SMOKE_RUN="/kaggle/working/research/runs/smoke/ddp2-seed42-$SMOKE_ID"
SMOKE_LOG="/kaggle/working/research/logs/smoke-ddp2-seed42-$SMOKE_ID.log"
cd "$REPO"

python -u "$REPO/new_train/prepare_dataset.py" \
  --labels-csv "$LABELS" --images-dir "$IMAGES" \
  --output-dir "$SMOKE_DATA" \
  --manifest-path /kaggle/working/research/manifests/smoke_manifest.csv \
  --seed 42 --train-fraction 1.0 --splits train valid test \
  --max-train-images 128 --max-valid-images 64 --max-test-images 64

PYTHONUNBUFFERED=1 torchrun --standalone --nnodes=1 --nproc_per_node=2 \
  --module new_train.train \
  --mode baseline --dataset-dir "$SMOKE_DATA" \
  --output-dir "$SMOKE_RUN" \
  --fraction 1.0 --epochs 2 --session-epochs 2 --session-minutes 60 \
  --batch-size 2 --grad-accum-steps 1 --resolution 512 \
  --num-workers 2 --seed 42 --no-wandb \
  2>&1 | tee "$SMOKE_LOG"
```

Perintah langsung di atas menjalankan modul training yang sama dengan launcher riset. Untuk training riset, gunakan launcher di Sel 7 supaya progres dapat dipantau dan pengaturan berulang tidak perlu diketik ulang. Untuk melanjutkan smoke yang sama, pulihkan output lengkap dan gunakan semua argumen serta commit kode yang sama. Untuk mengulangnya dari awal, gunakan suffix baru; tidak perlu menghapus folder lama.

### Sel 7: Training satu mode dan satu fraksi

Pengaturan yang sering diubah (epoch, batch size, accumulation, resolusi, workers, seed, jumlah proses, W&B) berada di `configs/rfdetr_research.yaml`. `MODE` dan `FRACTION` tetap diberikan saat menjalankan script. Path dataset dan checkpoint juga diisi saat run.

Contoh baseline 25% di sel notebook `%%bash`:

```bash
%%bash
set -euo pipefail
REPO=/kaggle/working/ssl-rfdetr-pneumonia
cd "$REPO"
MODE=baseline                  # baseline | ssl | supervised
FRACTION=0.25                  # 0.25 | 0.50 | 0.75 | 1.00
PCT=$(python3 -c "print(int(float('$FRACTION') * 100))")
DATA="/kaggle/working/rsna_coco/frac$(printf '%03d' "$PCT")"
EXTRA_ARGS=()

if [[ "$MODE" == "ssl" ]]; then
  EXTRA_ARGS+=(--ssl-checkpoint "/kaggle/input/NAMA_DATASET_SSL/backbone_epoch_100.pth")
fi
# Bila bobot timm tidak dapat diunduh, untuk mode supervised tambahkan:
# EXTRA_ARGS+=(--supervised-checkpoint "/kaggle/input/NAMA_DATASET/model.pth")

bash scripts/run_new_train.sh "$MODE" "$FRACTION" "$DATA" "${EXTRA_ARGS[@]}"
```

Launcher membaca konfigurasi YAML, menjalankan helper progress, meneruskan progress bar ke output sel, dan menyimpan log. `MODE` serta `FRACTION` cukup diubah di sel. Hasil run berada di:

```text
/kaggle/working/research/runs/frac025/baseline/seed42/
```

Jalur output berubah otomatis berdasarkan mode, fraksi, dan seed. Run yang sama harus memakai output path, config, input, manifest, dan commit kode yang sama saat resume.

#### Perintah untuk setiap mode

Semua mode memakai sel runner yang sama. Yang berubah hanya `MODE` dan opsi checkpoint:

| Eksperimen | Isi notebook | Opsi checkpoint |
|---|---|---|
| Baseline | `MODE = "baseline"` | Tidak ada |
| Continual SSL | `MODE = "ssl"` | Tambahkan `--ssl-checkpoint /kaggle/input/.../backbone_epoch_100.pth` |
| Full supervised | `MODE = "supervised"` | Opsional `--supervised-checkpoint /kaggle/input/.../checkpoint.pth`; tanpa ini, kode memakai bobot pretrained timm dan perlu akses Internet saat unduh pertama |

Flag SSL hanya dipakai saat **training** mode SSL. Runner saat resume tetap meminta path checkpoint itu agar konfigurasi awal konsisten, walaupun state `last.ckpt` sudah memuat model/optimizer dan backbone tidak diinjeksi ulang. Flag tersebut tidak digunakan pada `evaluate.py` untuk checkpoint RF-DETR hasil fine-tuning.

Nilai default sesi ada di YAML: total 100 epoch, paling banyak 40 epoch per sesi, batas lunak 600 menit, batch 2 per GPU, accumulation 4, resolusi 512, workers 2. Training meminta berhenti rapi pada boundary checkpoint tiap 2 epoch. Jika batas sesi tercapai, pulihkan output versi terakhir dan jalankan sel yang sama lagi. Jangan ubah seed atau path output saat melanjutkan.

`last.ckpt` adalah state untuk resume; checkpoint `checkpoint_best_total.pth` dipakai evaluasi sesudah eksperimen selesai. `progress.json`, `run_status.json`, `run_config.json`, `metrics.csv`, dan log disimpan untuk audit. Waktu Kaggle per sesi terbatas, jadi 100 epoch dapat membutuhkan beberapa Save Version.

### Sel 8: Cara membagi 12 eksperimen ke Save Version

Tiga mode x empat fraksi = 12 konfigurasi untuk satu seed, tetapi **jumlah Save Version tidak selalu 12**:

- Jika satu konfigurasi butuh beberapa sesi, setiap sesi lanjutan memerlukan Save Version baru dan pemulihan output terakhir.
- Bila satu sesi masih punya waktu dan Anda sengaja menjalankan konfigurasi lain sesudahnya, itu bisa dilakukan, tetapi kurang praktis untuk resume dan audit. Rekomendasi: satu konfigurasi mode-fraksi per run utama.
- Setelah satu konfigurasi selesai, mulai konfigurasi berikutnya dengan `MODE` atau `FRACTION` baru. Output disimpan ke folder terpisah otomatis.
- Untuk setiap fraksi, pastikan baseline, SSL, dan supervised memakai folder dataset fraksi yang sama. Setelah tiga model selesai, jalankan evaluasi validation untuk ketiganya dan kemudian test untuk ketiganya.
- Tidak perlu melatih ulang model untuk membuat comparison. Pulihkan checkpoint/JSON/CSV hasil sebelumnya ke folder `research/`, lalu jalankan evaluasi atau visualisasi yang masih kurang.

Untuk seed tambahan, ubah `training.seed` pada YAML, pulihkan dataset yang dibuat dengan manifest tetap, dan gunakan path output baru. Jangan menimpa seed sebelumnya. Untuk hasil statistik, rencanakan beberapa seed dan laporkan variasi antar-run; satu seed belum mengukur ketidakpastian training.

**Penting untuk Save & Run All:** sel notebook setelah sel training juga ikut berjalan. Notebook training sebaiknya berakhir di sel runner; jangan taruh evaluasi test di belakangnya. Satu sesi yang berhenti rapi di epoch 40 belum menyelesaikan model 100 epoch. Jalankan standalone validation dan visualisasi dalam notebook analisis terpisah setelah model-model yang dibandingkan selesai. Jalankan test hanya pada tahap final, setelah keputusan model/checkpoint dikunci. Cara ini mencegah evaluasi tanpa sengaja memakai checkpoint sementara atau hasil test memengaruhi pilihan model.

### Sel 9: Evaluasi validation

Jalankan setelah satu mode selesai. Ganti `MODE`, `PCT`, dan `SEED` dengan run yang ingin dievaluasi. Validation memilih threshold operasional berdasarkan F1 pada IoU 0,50:

```bash
%%bash
set -euo pipefail
REPO=/kaggle/working/ssl-rfdetr-pneumonia
PCT=25
MODE=ssl
SEED=42
DATA="/kaggle/working/rsna_coco/frac$(printf '%03d' "$PCT")"
RUN="/kaggle/working/research/runs/frac$(printf '%03d' "$PCT")/$MODE/seed$SEED"
OUT="/kaggle/working/research/evaluations/frac$(printf '%03d' "$PCT")/$MODE/seed$SEED"
RUN_ID=$(python -c "import json; print(json.load(open('$RUN/run_config.json'))['wandb_run_id'])")

python -u "$REPO/new_train/evaluate.py" \
  --dataset-dir "$DATA" --checkpoint "$RUN/checkpoint_best_total.pth" \
  --split valid --output "$OUT/valid.json" \
  --mode "$MODE" --fraction "$(python -c "print($PCT / 100)")" \
  --wandb --wandb-run-id "$RUN_ID" \
  --wandb-project rfdetr-rsna-research
```

Untuk mematikan Forge pada evaluator, hilangkan opsi `--wandb`, `--wandb-run-id`, dan `--wandb-project`. Evaluator tetap menghasilkan JSON dan prediksi per gambar.

### Sel 10: Evaluasi test dengan threshold validation

Test hanya dilakukan setelah pilihan checkpoint dan protokol dikunci. Ambil threshold dari `valid.json`; jangan memilih threshold, checkpoint, atau post-processing berdasarkan skor test:

```bash
%%bash
set -euo pipefail
REPO=/kaggle/working/ssl-rfdetr-pneumonia
PCT=25
MODE=ssl
SEED=42
DATA="/kaggle/working/rsna_coco/frac$(printf '%03d' "$PCT")"
RUN="/kaggle/working/research/runs/frac$(printf '%03d' "$PCT")/$MODE/seed$SEED"
OUT="/kaggle/working/research/evaluations/frac$(printf '%03d' "$PCT")/$MODE/seed$SEED"
VALID_JSON="$OUT/valid.json"
THRESHOLD=$(python -c "import json; print(json.load(open('$VALID_JSON'))['confidence_threshold'])")
RUN_ID=$(python -c "import json; print(json.load(open('$RUN/run_config.json'))['wandb_run_id'])")

python -u "$REPO/new_train/evaluate.py" \
  --dataset-dir "$DATA" --checkpoint "$RUN/checkpoint_best_total.pth" \
  --split test --output "$OUT/test.json" \
  --mode "$MODE" --fraction "$(python -c "print($PCT / 100)")" \
  --conf-threshold "$THRESHOLD" \
  --wandb --wandb-run-id "$RUN_ID" \
  --wandb-project rfdetr-rsna-research
```

Ulangi sel evaluasi dengan mode dan path checkpoint yang lain. Protokol sama untuk baseline, SSL, dan supervised; tidak ada flag backbone pada standalone evaluation.

Evaluator mencatat RSNA challenge score di IoU 0,40--0,75 untuk seluruh citra (termasuk negatif), COCO mAP@[0,50:0,95], mAP@0,50, mAP@0,75, mAR@500, dan precision/recall/F1 pada titik operasional. Confidence threshold memengaruhi metrik operasional, bukan skor RSNA challenge utama. Lihat definisi kompetisi: [RSNA Pneumonia Detection Challenge evaluation](https://www.kaggle.com/competitions/rsna-pneumonia-detection-challenge/overview/evaluation).

### Sel 11: Visualisasi dan tabel comparison

Jalankan setelah hasil evaluasi mode yang tersedia sudah dipulihkan. Satu mode saja tetap menghasilkan kurva training dan evaluasinya; comparison antar-mode menjadi lengkap setelah JSON/CSV semua mode tersedia.

```bash
%%bash
set -euo pipefail
REPO=/kaggle/working/ssl-rfdetr-pneumonia
PCT=25
python -u "$REPO/new_train/visualize.py" \
  --runs-root /kaggle/working/research/runs \
  --evaluations-root /kaggle/working/research/evaluations \
  --dataset-dir "/kaggle/working/rsna_coco/frac$(printf '%03d' "$PCT")" \
  --output-dir /kaggle/working/research/visualizations
```

Per-fraksi comparison baru lengkap jika hasil tiga mode untuk fraksi itu tersedia. Kurva lintas-fraksi dari test baru bermakna jika seluruh fraksi/mode sudah dievaluasi dengan protokol yang sama. Visualisasi tidak perlu menunggu 12 model jika Anda hanya ingin memeriksa satu mode, tetapi jangan menyebut plot parsial sebagai perbandingan lengkap.

## 4. Reprodusibilitas dan Kegagalan Sel

- Gunakan input Kaggle dataset/version yang sama, simpan manifest, dan jangan membuat ulang manifest di tengah eksperimen.
- `seed` default 42 berada di `configs/rfdetr_research.yaml`; Python, PyTorch, dan cudnn di-seed/dikonfigurasi deterministic best-effort. Operasi GPU, versi library, driver, atau tipe GPU masih dapat menyebabkan selisih kecil.
- Simpan output `run_config.json`, versi RF-DETR/PyTorch, split hash, checkpoint awal, log, dan commit Git. Untuk publikasi, laporkan beberapa seed jika kuota memungkinkan.
- Jika sel preparation tidak bergerak, lihat output progress terakhir. Jika proses benar-benar berhenti/error, simpan traceback dan 20--30 baris output terakhir; dari tidak adanya output saja penyebabnya tidak dapat dipastikan. Versi baru menulis progress per tahap dan melakukan flush supaya cell tidak tampak diam terlalu lama.
- Sebelum meninggalkan Save Version, pastikan run berakhir dengan exit code 0 atau berhenti rapi di batas sesi, dan output yang dibutuhkan terlihat pada tab Output notebook. Status draft/interaktif saja tidak sama dengan output Save Version yang berhasil tersimpan.
- Jika Anda ingin saya memeriksa notebook Kaggle atau log Forge melalui browser, konfirmasikan dulu akun Kaggle/notebook yang benar karena Anda memakai beberapa akun. Jangan kirim token/secret di chat.

## 5. Tes Lokal

Tes di bawah tidak memerlukan RF-DETR training dependency. Jika paket Python lokal tidak tersedia, jangan instal tanpa persetujuan; jalankan smoke test pada Kaggle.

```bash
python -m unittest discover -s new_train/tests -v
python -m compileall -q new_train
```
