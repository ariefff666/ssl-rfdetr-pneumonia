# Prototipe RF-DETR RSNA dengan Multi-GPU

Folder ini adalah tahap awal perombakan pipeline dan berdiri sendiri. Anda tidak perlu memasang Python, PyTorch, atau mengunduh gambar RSNA ke laptop untuk menjalankan uji ini. Jalankan persiapan data dan training di Kaggle, tempat dataset dilampirkan sebagai input.

**Penting:** kode saat ini hanya untuk menguji bahwa RF-DETR dapat mulai training dan melewati validasi dengan dua GPU. Training contoh dibatasi dua epoch. Ini belum merupakan training eksperimen skripsi penuh, belum menjalankan tiga mode (baseline, SSL, supervised), dan belum membuat subset final 10/25/50/100% yang bertingkat. Jangan gunakan skor dari uji ini sebagai hasil penelitian.

## Isi Folder

- `prepare_dataset.py`: membaca CSV label RSNA dan folder gambar PNG/JPG, membuat pembagian data tetap, lalu mengeluarkan data dalam format COCO.
- `train.py`: melatih `RFDETRSmall` dengan `torchrun`. Program sengaja berhenti jika tidak dijalankan dengan sedikitnya dua proses dan dua GPU yang terlihat.
- `tests/test_prepare_dataset.py`: tes kecil untuk memeriksa pembagian data dan gambar negatif.

> Perintah satu baris di bawah memakai tanda `!` agar dijalankan sebagai perintah terminal dari cell Kaggle. Untuk perintah beberapa baris, gunakan cell baru yang baris pertamanya `%%bash`; perintah di dalam cell itu tidak memakai tanda `!`. Kalau menjalankan dari terminal Linux biasa, hapus tanda `!` dan `%%bash`.

## Memahami Split Data

Anggap setiap gambar seperti soal ujian yang harus dimasukkan ke satu dari tiga map. Map itu tidak boleh berubah-ubah setiap kali model dilatih.

- **Train**: gambar untuk model belajar.
- **Validation (valid)**: gambar untuk memilih checkpoint, memeriksa perkembangan, dan menentukan parameter seperti confidence threshold.
- **Test**: gambar yang disimpan untuk pemeriksaan terakhir. Jangan memilih checkpoint atau threshold berdasarkan test.

### Rekomendasi Untuk RSNA

Dataset test asli kompetisi RSNA tidak menyediakan label publik. Karena itu, ambil gambar berlabel yang tersedia pada CSV Stage 2, lalu bagi sendiri. Untuk prototipe ini rekomendasinya adalah:

- 80% untuk train,
- 10% untuk validation,
- 10% untuk test lokal.

Contoh mudah: kalau ada 1.000 gambar unik, kira-kira 800 masuk train, 100 validation, dan 100 test. Jumlah sebenarnya dihitung dari gambar unik di CSV, bukan jumlah baris CSV.

> Pembagian 80/10/10 bukan satu-satunya angka yang benar. Yang paling penting adalah menetapkannya sebelum eksperimen, menyimpan daftar pembagiannya, menggunakan daftar yang sama untuk semua mode, dan menjelaskan bahwa test lokal bukan Kaggle hidden test.

Skrip membagi berdasarkan `Target` agar perbandingan gambar positif (ada opacity/bounding box) dan negatif (tidak ada box) kurang lebih terjaga pada tiap split. Satu gambar positif dapat memiliki beberapa baris di CSV karena punya beberapa bounding box. Skrip menggabungkan baris-baris tersebut menjadi satu gambar beserta semua box-nya sebelum membuat split. Jangan membagi CSV per baris; itu dapat membuat box dari gambar yang sama tersebar ke split berbeda.

RSNA `patientId` pada CSV adalah ID pemeriksaan/gambar, bukan jaminan ID pasien sebenarnya. Jika Anda mempunyai mapping pasien yang benar-benar bisa diverifikasi, berikan mapping itu ke `--group-map-csv` agar semua pemeriksaan dari pasien yang sama masuk ke satu split. Jangan membuat group ID perkiraan. Jika mapping yang dapat dipercaya tidak ada, gunakan split per gambar seperti default, lalu sebutkan potensi kebocoran antar-pemeriksaan sebagai keterbatasan penelitian.

### Apa Maksud “Split Manual” Yang Disarankan?

Tidak perlu memindahkan ribuan gambar satu per satu secara manual. Cara yang lebih aman adalah membuat satu **manifest**, yaitu tabel kecil yang mencatat `image_id`, label, dan nama split untuk setiap gambar. Skrip membuat file `rsna_split_manifest.csv` dengan seed awal 42. Simpan file ini dan pakai kembali di semua run. Seed membantu membuat pembagian pertama yang deterministik; manifest adalah catatan final yang memastikan pembagian tidak berubah.

Saat eksperimen fraksi data dimulai, semua fraksi harus memakai gambar validation dan test yang sama. Subset train juga sebaiknya **bertingkat/nested**:

- train 10% merupakan bagian dari train 25%,
- train 25% merupakan bagian dari train 50%,
- train 50% merupakan bagian dari train 100%.

Bayangkan daftar 100 gambar yang sama: fraksi 10% memakai 10 gambar pertama, fraksi 25% memakai 25 gambar pertama, fraksi 50% memakai 50 gambar pertama, dan fraksi 100% memakai semuanya. Pada eksperimen nyata urutannya diacak secara deterministik dan positif/negatif dijaga proporsinya. Dengan cara ini perbedaan hasil lebih mudah dikaitkan dengan jumlah data, bukan karena setiap fraksi kebetulan mendapat gambar yang berbeda-beda. **Pembuatan fraksi bertingkat belum tersedia di prototipe ini.**

Untuk SSL, gunakan hanya gambar dari bagian train yang diizinkan protokol penelitian. Jangan menggunakan gambar validation/test untuk melatih backbone atau memilih checkpoint SSL. Kalau memang ingin menguji SSL transduktif dengan semua gambar tanpa label, itu eksperimen berbeda dan harus disebutkan secara terbuka.

## Persiapan Di Kaggle

1. Buat atau buka Kaggle Notebook. Pilih accelerator yang menyediakan minimal dua GPU. Kuota/jenis GPU yang tersedia dapat berbeda antar akun dan waktu.
2. Tambahkan dataset RSNA PNG yang sudah Anda gunakan sebagai **Notebook Input**. Dataset tidak perlu diunduh ke laptop. Skrip ini mengharapkan CSV `stage_2_train_labels.csv` dan folder gambar PNG/JPG, bukan file DICOM mentah.
3. Sediakan folder `new_train` di notebook. Pilih salah satu cara berikut:

   - **Clone repository setelah kode di-push:** jalankan `!git clone --depth 1 https://github.com/ariefff666/ssl-rfdetr-pneumonia.git /kaggle/working/ssl-rfdetr-pneumonia`, lalu pada cell berikutnya jalankan `%cd /kaggle/working/ssl-rfdetr-pneumonia`. Cara ini perlu akses ke repository dari Kaggle. Jika repository privat, gunakan cara upload kode atau siapkan akses privat dengan aman; jangan menaruh token GitHub di notebook publik.
   - **Upload kode saja:** buat/upload dataset Kaggle kecil yang berisi folder `new_train`, lalu salin folder itu dari `/kaggle/input/...` ke `/kaggle/working/` sebelum menjalankan perintah. Yang dipindahkan hanya kode dan dokumentasi, bukan ribuan gambar.

   Pastikan working directory notebook adalah root repository, yaitu folder yang memiliki `new_train/` dan `docs/`. Jangan mengunggah ulang semua gambar hanya untuk menjalankan kode.
4. Cek lokasi data dan GPU:

   ```bash
   !find /kaggle/input -name stage_2_train_labels.csv
   !find /kaggle/input -type d -name stage_2_train_images_png
   !nvidia-smi
   ```

   Skrip memiliki path default ke dataset yang pernah dipakai proyek ini. Kalau hasil `find` menunjukkan lokasi berbeda, masukkan lokasi tersebut lewat `--labels-csv` dan `--images-dir` pada perintah `prepare_dataset.py`.

5. Cek Python Notebook melihat GPU dan versi paket RF-DETR:

   ```python
   import torch
   print("PyTorch:", torch.__version__)
   print("CUDA aktif:", torch.cuda.is_available())
   print("Jumlah GPU terlihat:", torch.cuda.device_count())
   ```

   ```bash
   !python -c "import importlib.metadata as m; print('RF-DETR:', m.version('rfdetr'))"
   !python -c "import rfdetr.training; import faster_coco_eval; print('Dependensi training RF-DETR siap')"
   ```

   Penting: `import rfdetr` saja belum membuktikan dependensi training tersedia. Instalasi dasar `pip install rfdetr` dapat berhasil, tetapi training membutuhkan extra `train`. Jika pemeriksaan kedua gagal, terutama dengan `No module named 'faster_coco_eval'`, lihat versi yang tercetak di perintah pertama, lalu jalankan di cell terpisah (ganti `VERSI_RFDTR` dengan nomor versi itu):

   ```bash
   !python -m pip install "rfdetr[train,loggers]==VERSI_RFDTR"
   ```

   Pemakaian extra training mengikuti [dokumentasi training RF-DETR](https://github.com/roboflow/rf-detr/blob/develop/docs/learn/train/index.md); perintah di atas juga menyertakan extra `loggers` sesuai pesan error dari versi paket yang sedang digunakan. Setelah instalasi, ulangi pemeriksaan kedua. Jangan jalankan `torchrun` sebelum pemeriksaan itu berhasil. Jangan menjalankan `pip install -U torch` atau mengganti CUDA secara sembarang karena versi PyTorch/CUDA harus cocok dengan runtime Kaggle. Catat versi paket (`pip show rfdetr torch`) untuk hasil yang bisa diulang. Instalasi di laptop lokal tidak diperlukan.

## Tahap 1: Smoke Test

Tujuannya hanya memastikan skrip, data COCO, dua proses, dan validasi dasar bisa berjalan. Skrip tetap membuat manifest untuk seluruh gambar, tetapi mengekspor maksimal 128 gambar train dan 64 validation agar uji cepat. Gambar aslinya disymlink dari input Kaggle sehingga tidak disalin berkali-kali. Training memakai progress bar `tqdm`; cell yang menjalankan `torchrun` tetap berstatus berjalan sampai semua epoch dan validasi selesai.

Jalankan dari root repository:

```bash
%%bash
python new_train/prepare_dataset.py \
  --output-dir /kaggle/working/rsna_coco_smoke \
  --manifest-path /kaggle/working/rsna_split_manifest.csv \
  --splits train valid \
  --max-train-images 128 \
  --max-valid-images 64
```

Kalau path data berbeda dari default, tambahkan misalnya:

```text
--labels-csv "/kaggle/input/NAMA_DATASET/stage_2_train_labels.csv"
--images-dir "/kaggle/input/NAMA_DATASET/stage_2_train_images_png"
```

Periksa file `/kaggle/working/rsna_coco_smoke/dataset_summary.json`. Pastikan jumlah positive dan negative bukan nol. Setelah itu jalankan training dua GPU:

```bash
%%bash
PYTHONUNBUFFERED=1 torchrun --standalone --nnodes=1 --nproc_per_node=2 \
  new_train/train.py \
  --dataset-dir /kaggle/working/rsna_coco_smoke \
  --output-dir /kaggle/working/runs/ddp-smoke \
  --epochs 2 \
  --batch-size 2 \
  --seed 42
```

Di awal log harus ada dua pesan `[DDP preflight]`, satu untuk rank `0/2` dan satu untuk `1/2`, dengan GPU yang sesuai. `--batch-size 2` berarti dua gambar per GPU; dengan dua GPU, effective batch size nominalnya 4. Kalau Kaggle hanya menampilkan satu GPU, jangan menghapus pemeriksaan di skrip: ubah accelerator/session agar dua GPU tersedia.

## Tahap 2: Uji Validasi Penuh Untuk Deadlock

Smoke test dengan 64 gambar validation mungkin tidak memunculkan masalah lama. Tahap ini tetap melatih hanya 128 gambar, tetapi memakai semua gambar validation, termasuk yang tidak punya bounding box. Gunakan manifest yang sama:

```bash
%%bash
python new_train/prepare_dataset.py \
  --output-dir /kaggle/working/rsna_coco_ddp_fullval \
  --manifest-path /kaggle/working/rsna_split_manifest.csv \
  --splits train valid \
  --max-train-images 128
```

Perintah ini sengaja tidak memiliki `--max-valid-images`, jadi validation tidak dipotong. Periksa `dataset_summary.json`: bagian `valid` harus menunjukkan jumlah gambar validation penuh. Lalu jalankan dengan folder output baru:

```bash
%%bash
PYTHONUNBUFFERED=1 torchrun --standalone --nnodes=1 --nproc_per_node=2 \
  new_train/train.py \
  --dataset-dir /kaggle/working/rsna_coco_ddp_fullval \
  --output-dir /kaggle/working/runs/ddp-fullval-2ep \
  --epochs 2 \
  --batch-size 2 \
  --seed 42
```

Perhatikan apakah validation selesai dan epoch berikutnya dimulai. Kalau dua epoch lolos, artinya deadlock belum terulang pada konfigurasi sederhana ini; itu belum membuktikan semua callback, ukuran batch, checkpoint, dan training panjang bebas deadlock.

## Menjaga Hasil Tetap Bisa Diulang

1. Saat pertama kali membuat split, simpan `rsna_split_manifest.csv`. File ini kecil. Simpan sebagai output Notebook atau unduh file manifest saja lalu lampirkan kembali sebagai Kaggle Input di sesi berikutnya. Tidak perlu menyimpan/download gambar untuk mempertahankan split.
2. Setiap menjalankan ulang `prepare_dataset.py`, teruskan path manifest yang sama. Jika file manifest sudah ada, skrip akan memakainya dan memeriksa ID/label. Jangan membuat manifest baru untuk mode SSL, baseline, atau supervised.
3. Jangan mengubah validation/test setelah melihat skor. Jangan memilih threshold dari test.
4. Simpan `run_config.json`, hash/versi kode, versi PyTorch/RF-DETR, seed, manifest, dan checkpoint yang dipakai.
5. Folder gambar hasil ekspor hanya berisi symlink. Pertahankan folder input Kaggle sebagai sumber; jangan menganggap symlink sebagai salinan arsip yang bisa berdiri sendiri.

## Batasan Tahap Ini Dan Rencana Tiga Mode

Prototipe sekarang hanya menguji baseline `RFDETRSmall`. Sesudah uji DDP berhasil, barulah pipeline dilengkapi secara terpisah untuk tiga perbandingan:

1. **Baseline RF-DETR:** inisialisasi bawaan RF-DETR yang versinya dipatok.
2. **Continual SSL:** backbone keluarga DINOv2 yang sudah dilanjutkan pretraining pada CXR, termasuk `backbone_epoch_100.pth`. Untuk klaim yang bersih, batasi gambar SSL ke bagian train split.
3. **Backbone supervised:** kode lama memakai `timm.create_model("vit_small_patch16_224", pretrained=True)` dan memetakan bobotnya ke encoder RF-DETR. Arsitekturnya ViT-S/16: patch 16×16, embedding 384, 12 blok, 6 attention heads. `pretrained=True` tidak cukup untuk mengidentifikasi checkpoint; catat versi `timm`, tag bobot yang benar-benar terpilih, hash checkpoint, serta tensor yang gagal dimuat.

Log lama menunjukkan potensi beda patch size/positional encoding antara backbone RF-DETR dan ViT-S/16. Karena itu, mode ketiga jangan langsung dianggap hanya berbeda pada “supervised vs SSL”. Audit dulu model config dan bobot yang berhasil dimuat. Untuk efek continual SSL yang paling terkontrol, perbandingan utama sebaiknya backbone RF-DETR/DINOv2 original versus versi DINOv2 yang sama setelah continual SSL; supervised ViT bisa menjadi pembanding tambahan.

## Evaluasi Dan Hasil Lama

Jadikan skor official RSNA sebagai metrik utama, dengan IoU 0,40 sampai 0,75 bertahap 0,05. COCO mAP@[0,50:0,95] dapat dilaporkan sebagai metrik tambahan, tetapi jangan menyebutnya skor official RSNA. Pilih checkpoint dan threshold memakai validation, lalu bekukan keputusan itu sebelum test dibuka. Simpan prediksi mentah supaya evaluasi bisa diperiksa.

Jangan langsung memakai angka all-image RSNA dari kode lama. Di `src/evaluate_rsna.py`, citra tanpa ground truth dan tanpa prediksi diberi nilai 1,0 dan ikut dirata-ratakan. Host kompetisi RSNA menjelaskan kasus kosong-kosong seharusnya dikeluarkan dari rata-rata; sedangkan citra tanpa ground truth yang mendapat false positive bernilai 0 dan tetap dihitung. Karena citra negatif mendominasi, perlakuan lama dapat menggelembungkan skor. Evaluator resmi harus diperbaiki dan diuji sebelum angka lama digunakan dalam skripsi.

> Log evaluasi test lama juga mencari `Best conf` pada split test. Angka test yang dipilih menggunakan threshold terbaik dari test bukan evaluasi holdout yang jujur. Threshold harus dipilih di validation dan dipakai apa adanya pada test.

Untuk hasil akhir, jalankan beberapa seed jika waktu/kuota memungkinkan dan laporkan hasil tiap seed serta ketidakpastiannya. Jangan menganggap empat fraksi data sebagai empat pengulangan independen. Bootstrap berpasangan pada gambar test yang sama lebih sesuai untuk ketidakpastian skor lokalisasi; McNemar hanya untuk outcome klasifikasi biner pada threshold tetap. GPU dapat memberi hasil berbeda walau seed sama, jadi simpan semua versi kode, konfigurasi dan checkpoint.

## Catatan Penelitian

Penelusuran ini adalah peta literatur awal, bukan tinjauan sistematis. Angka antar-paper tidak boleh disusun sebagai satu leaderboard jika split, perlakuan gambar negatif, scorer, atau rentang IoU berbeda.

| Penelitian | Ringkasan yang dilaporkan | Catatan perbandingan |
|---|---|---|
| Pemenang RSNA 2018; Pan dkk., *AJR* 2019 | Solusi pemenang merupakan ensemble yang dievaluasi pada test kompetisi. | Berguna sebagai konteks kompetisi, bukan baseline same-split untuk eksperimen lokal. |
| Yao dkk., *Computational and Mathematical Methods in Medicine* 2021 | Faster R-CNN, DeepConv-DilatedNet, FPN, anchor K-means++, Soft-NMS; laporan menyebut citra tanpa box dibuang saat preprocessing. | Melaporkan 39,23% mAP, tetapi tidak sebanding langsung dengan evaluasi yang mempertahankan citra negatif. |
| Wu dkk., *Scientific Reports* 2024 | Detector anchor-free dengan ResNet-50, feature pyramid, two-branch head dan focal loss; paper menyebut satu RTX 2080 Ti dan batch size 1. | Melaporkan AP 51,5 dalam protokol mereka. Split dan definisi AP perlu dicocokkan sebelum dibandingkan. |
| Wu dkk., CGF-DETR, preprint arXiv 2025 | RT-DETR-L dengan modul XFA, SPGA, GCFC3; 1024 piksel, 72 epoch, RTX 4090. | Melaporkan AP@0,50 82,2 dan COCO AP@0,50:0,95 50,4. Rentang IoU bukan metrik RSNA dan ID split tidak dijelaskan rinci; anggap petunjuk, bukan bukti SOTA apple-to-apple. |

Paper MaCo 2024, misalnya, melaporkan partition deteksi 3.584/1.210/1.218 kasus; paper lain memakai semua gambar namun membuang kasus tanpa box. Variasi ini menunjukkan mengapa split dan scorer harus dijelaskan. Dalam penelusuran awal ini belum ditemukan hasil Swin di RSNA yang split dan scorernya cukup rinci untuk dimasukkan sebagai angka pembanding; ini bukan klaim bahwa paper seperti itu tidak ada.

## Saran Untuk Skripsi

- Jangan langsung mengganti topik hanya karena SSL belum mengungguli baseline. Perbaiki scorer, pastikan checkpoint benar-benar termuat, tetapkan split, lalu ulangi perbandingan yang terkontrol.
- Judul yang netral lebih aman daripada judul yang menjanjikan SSL pasti meningkatkan skor. Contoh: **“Evaluasi Dampak Continual Self-Supervised Pretraining pada RF-DETR untuk Deteksi Opasitas Paru pada Berbagai Fraksi Data RSNA.”** Bicarakan perubahan judul dengan kedua dosen pembimbing.
- Sebelum memodifikasi arsitektur, audit resize/normalisasi gambar, konversi box `x,y,width,height` ke COCO `xywh`, penanganan citra negatif, dan daftar bobot yang dimuat.
- Setelah hasil baseline dapat dipercaya, uji satu ide per eksperimen: misalnya resolusi lebih tinggi dengan anggaran komputasi yang sama, augmentasi yang sesuai CXR, atau objective tambahan klasifikasi pneumonia. Jangan mengubah banyak komponen sekaligus karena penyebab skor berubah menjadi tidak jelas.
- Hasil negatif tetap bisa menjawab pertanyaan penelitian. Tidak ada kode atau metode yang dapat menjamin publikasi Q1; kontribusinya harus ditopang desain eksperimen, evaluasi, dan analisis yang kuat.

## Referensi

- [Dokumentasi RF-DETR: multi-GPU](../docs/rf-detr/learn/train/advanced.md)
- [Dokumentasi RF-DETR: format dataset COCO](../docs/rf-detr/learn/train/dataset-formats.md)
- [Dokumentasi instalasi RF-DETR](../docs/rf-detr/learn/install.md)
- [Definisi metrik kompetisi RSNA](https://www.kaggle.com/c/rsna-pneumonia-detection-challenge/overview)
- [Klarifikasi host RSNA untuk citra tanpa ground truth](https://www.kaggle.com/competitions/rsna-pneumonia-detection-challenge/discussion/64341)
- [Kartu data RSNA](https://atlas.rsna.org/cards/74777c92-9b0b-4f06-a788-71a8a12c4e93)
- [Pan dkk., “Tackling the Radiological Society of North America Pneumonia Detection Challenge,” *AJR*, 2019, DOI 10.2214/AJR.19.21512](https://doi.org/10.2214/AJR.19.21512)
- [Kode solusi peringkat pertama Pan dan Cadrin](https://github.com/i-pan/kaggle-rsna18)
- [Yao dkk., “Pneumonia Detection Using an Improved Algorithm Based on Faster R-CNN,” 2021, DOI 10.1155/2021/8854892](https://doi.org/10.1155/2021/8854892)
- [Wu dkk., “Pneumonia detection based on RSNA dataset and anchor-free deep learning detector,” *Scientific Reports*, 2024, DOI 10.1038/s41598-024-52156-7](https://doi.org/10.1038/s41598-024-52156-7)
- [Wu dkk., “CGF-DETR: Cross-Gated Fusion DETR for Enhanced Pneumonia Detection in Chest X-rays,” arXiv:2511.01730, 2025](https://arxiv.org/abs/2511.01730)
- [MaCo, *Nature Communications*, 2024, DOI 10.1038/s41467-024-51749-0](https://www.nature.com/articles/s41467-024-51749-0)
