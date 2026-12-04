# Evaluasi Dampak Continual Self-Supervised Pretraining pada RF-DETR untuk Deteksi Opasitas Paru pada Berbagai Fraksi Data RSNA

**Oleh:**  
Muhammad Arief Pratama

---

## ABSTRACT

Pneumonia is an important cause of illness and death, and chest X-ray (CXR) is widely used to assess pulmonary findings. Training object detectors requires bounding-box annotations, which take specialist time and resources to produce. This study evaluates whether continual self-supervised pretraining on CXR images changes RF-DETR performance when labeled training data are limited. It compares the default RF-DETR initialization, an RF-DETR backbone initialized from a CXR continual-SSL checkpoint, and a supervised ImageNet ViT-S/16 initialization mapped into the RF-DETR backbone. The three configurations are evaluated with fixed, nested training fractions of 25%, 50%, 75%, and 100% from one reproducible RSNA Stage 2 split. The primary metric is the RSNA challenge score at IoU thresholds 0.40--0.75; COCO-style metrics are reported as complementary measures. Validation data are used for checkpoint and confidence-threshold selection, while the held-out local test split is used only for final evaluation. Results are reported across repeated seeds when computational resources permit. The study does not assume that continual SSL will outperform the baseline; it measures the direction and size of its effect.

**Key Word:** self-supervised learning, domain adaptation, continual pre-training, vision transformer, RF-DETR, pneumonia detection, chest X-ray

---

## ABSTRAK

Pneumonia merupakan masalah kesehatan penting, sedangkan citra rontgen dada (CXR) banyak digunakan untuk menilai kelainan paru. Pelatihan detektor objek memerlukan anotasi kotak pembatas yang membutuhkan waktu dan sumber daya tenaga ahli. Penelitian ini mengevaluasi apakah continual self-supervised pretraining pada CXR mengubah performa RF-DETR ketika jumlah data berlabel terbatas. Tiga inisialisasi dibandingkan: bobot bawaan RF-DETR, backbone RF-DETR yang diinisialisasi dari checkpoint continual-SSL CXR, dan inisialisasi ViT-S/16 supervised ImageNet yang dipetakan ke backbone RF-DETR. Ketiganya dievaluasi pada fraksi train bertingkat 25%, 50%, 75%, dan 100% dari satu pembagian RSNA Stage 2 yang tetap dan dapat direproduksi. Metrik utama adalah skor kompetisi RSNA pada IoU 0,40--0,75, dengan metrik COCO sebagai pelengkap. Data validasi digunakan untuk memilih checkpoint dan ambang confidence, sedangkan test lokal hanya digunakan pada evaluasi akhir. Hasil dilaporkan pada beberapa seed jika sumber daya komputasi memungkinkan. Penelitian ini tidak mengasumsikan continual SSL pasti mengungguli baseline, tetapi mengukur arah dan besarnya pengaruh.

**Kata kunci:** self-supervised learning, adaptasi domain, continual pre-training, vision transformer, RF-DETR, deteksi pneumonia, chest X-ray

---

# BAB I PENDAHULUAN

## 1.1. Pendahuluan

Bab ini menguraikan latar belakang permasalahan yang mendasari penelitian, rumusan masalah beserta pertanyaan penelitian, hipotesis yang diajukan, tujuan dan manfaat penelitian, batasan masalah, sistematika penulisan, serta kesimpulan dari bab pendahuluan.

## 1.2. Latar Belakang Masalah

Pneumonia merupakan infeksi yang dapat mengganggu pertukaran oksigen di paru-paru. World Health Organization melaporkan pneumonia sebagai salah satu penyebab utama kematian pada anak di bawah lima tahun (World Health Organization, 2022). Penilaian yang cepat dan tepat penting, tetapi sistem berbasis komputer dalam penelitian ini diposisikan sebagai alat bantu analisis, bukan pengganti diagnosis klinis.

CXR adalah citra proyeksi dua dimensi struktur toraks. Pada citra ini, opasitas dapat menjadi temuan yang berkaitan dengan pneumonia, tetapi tidak secara tunggal memastikan penyebab klinisnya. Karena objek yang dianotasi berupa area temuan, deteksi objek dapat menghasilkan kelas dan lokasi kotak pembatas. Pembuatan anotasi lokasi oleh tenaga ahli membutuhkan sumber daya; penelitian tentang biaya anotasi CAD pada radiografi dada menunjukkan bahwa jumlah, kualitas, dan tingkat detail label merupakan pilihan yang berdampak pada biaya dan hasil model (Kim et al., 2022). Karena itu, mengukur kinerja pada fraksi label yang berbeda relevan bagi efisiensi anotasi, tanpa menganggap bahwa pengurangan data otomatis mempertahankan akurasi.

Pembelajaran mendalam membuka peluang untuk mengembangkan sistem computer-aided detection (CAD). Deteksi objek berbeda dari klasifikasi citra: selain kelas, sistem memprediksi lokasi temuan dalam bounding box. Ketersediaan label lokasi tetap menjadi kebutuhan utama pada supervisi detektor, sedangkan pendekatan self-supervised dapat memanfaatkan citra tanpa label untuk membentuk representasi awal. Survei pembelajaran hemat-label pada pencitraan medis merangkum SSL dan pendekatan lain sebagai strategi untuk mengurangi ketergantungan pada anotasi (Jin et al., 2023). Namun, dampak strategi tersebut perlu diuji pada tugas dan protokol tertentu.

Detection Transformer (DETR) memformulasikan deteksi sebagai prediksi himpunan objek; penelitian berikutnya mengembangkan mekanisme attention, query, dan efisiensi inferensinya (Shehzadi et al., 2023). RT-DETRv2 adalah salah satu pengembangan detektor transformer real-time (Lv et al., 2024). RF-DETR merupakan detector yang digunakan dalam penelitian ini; publikasi model melaporkan desain dan hasil benchmark COCO-nya sendiri (Robinson et al., 2026). Nilai benchmark dari dataset dan protokol berbeda tidak dapat diperlakukan sebagai estimasi performa pada RSNA.

DINOv2 mempelajari representasi dari kumpulan citra skala besar yang didominasi citra natural (Oquab et al., 2024). Perbedaan domain tersebut memberi alasan untuk menguji, bukan mengasumsikan, apakah tambahan pretraining pada CXR membantu deteksi opasitas. Studi domain-adaptive pretraining pada endoskopi menunjukkan bahwa adaptasi berbasis self-supervision telah diteliti pada modalitas medis lain, tetapi hasilnya tidak langsung membuktikan peningkatan pada deteksi CXR (Roth et al., 2024). Continual SSL karena itu menjadi hipotesis empiris dalam penelitian ini, bukan klaim hasil yang sudah pasti.

Penelitian ini membandingkan RF-DETR bawaan dengan RF-DETR yang diinisialisasi dari checkpoint continual-SSL CXR. Perbandingan tersebut menguji perubahan performa setelah adaptasi, dengan split, fraksi, dan prosedur fine-tuning yang sama. Inisialisasi ViT supervised ImageNet ditambahkan sebagai pembanding pendukung. Karena checkpoint tersebut berasal dari model timm dan sebagian tensor dipetakan ke struktur RF-DETR, perbandingan ini tidak mengisolasi pretraining saja dengan ketat.

Berdasarkan uraian tersebut, penelitian ini mengevaluasi dampak continual self-supervised pretraining CXR pada backbone RF-DETR untuk mendeteksi Lung Opacity. Eksperimen menggunakan tiga inisialisasi dan empat fraksi train. Semua mode memakai manifest split yang sama; data validasi dan test lokal mencakup gambar positif dan negatif. Kontribusi penelitian adalah perbandingan terukur pada protokol yang ditetapkan, bukan klaim bahwa metode tertentu pasti meningkatkan skor.

## 1.3. Rumusan Masalah

Permasalahan penelitian ini adalah belum diketahui apakah continual SSL CXR memberi perubahan yang konsisten pada performa RF-DETR untuk deteksi Lung Opacity, terutama ketika jumlah anotasi train dibatasi. Perbandingan juga perlu memisahkan efek fraksi data dari perubahan komposisi sampel, serta melaporkan variasi antar-seed. Baseline RF-DETR dan SSL menjadi perbandingan utama; inisialisasi supervised menjadi pembanding tambahan dengan batasan pemetaan checkpoint yang dijelaskan.

Berdasarkan rumusan masalah tersebut, pertanyaan penelitian yang diajukan adalah sebagai berikut:

1. Seberapa besar perubahan skor deteksi RF-DETR setelah backbone menjalani continual SSL pada CXR dibandingkan inisialisasi bawaan RF-DETR?
2. Bagaimana hasil inisialisasi continual-SSL dibandingkan dengan inisialisasi ViT supervised ImageNet yang dipetakan ke RF-DETR?
3. Bagaimana perubahan fraksi data train ($25\%$, $50\%$, $75\%$, dan $100\%$) berhubungan dengan performa pada setiap inisialisasi?
4. Seberapa besar variasi skor antar-seed pada perbandingan tersebut?

## 1.4. Hipotesis Penelitian

Hipotesis diarahkan pada adanya perbedaan, bukan pada asumsi bahwa continual SSL harus menghasilkan skor lebih tinggi:

- **Hipotesis utama:** Rata-rata skor RSNA mAP RF-DETR dengan continual-SSL berbeda dari baseline RF-DETR pada fraksi data yang sama. Hipotesis nol menyatakan tidak ada perbedaan rata-rata.

- **Analisis pendukung:** Perbedaan antara continual-SSL dan inisialisasi supervised ImageNet dilaporkan secara deskriptif, dengan mempertimbangkan keterbatasan pemetaan bobot.

- **Hipotesis interaksi:** Hubungan antara fraksi data train dan skor RSNA mAP dapat berbeda menurut inisialisasi backbone. Arah interaksi akan ditentukan dari hasil, tidak ditetapkan sebagai keunggulan SSL sejak awal.

## 1.5. Tujuan Penelitian

Tujuan penelitian ini adalah sebagai berikut:

1. Mengukur perubahan performa RF-DETR setelah continual self-supervised pretraining pada CXR dibandingkan inisialisasi bawaan.
2. Menyusun perbandingan pendukung dengan inisialisasi ViT supervised ImageNet yang dipetakan ke backbone RF-DETR.
3. Menggambarkan hubungan antara jumlah data train 25%, 50%, 75%, 100% dan metrik deteksi pada setiap mode.
4. Mengukur variasi hasil melalui pengulangan seed dan melaporkan ketidakpastian secara transparan.

## 1.6. Manfaat Penelitian

Hasil penelitian ini diharapkan dapat memberikan manfaat sebagai berikut:

1. **Kontribusi Ilmiah.** Memberikan bukti empiris mengenai efektivitas continual pre-training SSL domain-spesifik pada arsitektur ViT untuk tugas deteksi objek pada citra medis, yang masih terbatas dalam literatur, terutama pada kerangka kerja Detection Transformer.
2. **Kontribusi Praktis.** Menghasilkan pipeline yang dapat direplikasi dan diadaptasi untuk pengembangan sistem CAD pada domain pencitraan medis lainnya, seperti deteksi tuberkulosis, nodul paru, atau kelainan jantung pada CXR.
3. **Kontribusi Metodologis.** Menyediakan split, manifest, dan subset train bertingkat yang sama untuk membandingkan baseline dengan continual-SSL secara konsisten. Mode supervised ditafsirkan sebagai pembanding tambahan karena proses pemetaan checkpoint-nya berbeda.

## 1.7. Batasan Masalah

Batasan masalah dari penelitian ini adalah sebagai berikut:

1. Dataset yang digunakan adalah dataset RSNA Pneumonia Detection Challenge yang terdiri dari $26.684$ citra CXR dalam format DICOM, yang dikonversi ke format PNG untuk pemrosesan.
2. Model deteksi objek yang digunakan adalah RF-DETR Small dengan backbone ViT berukuran Small (ViT-S, patch size $16$).
3. Self-supervised learning dilakukan menggunakan pendekatan self-distillation DINOv2 (teacher-student framework) pada data CXR dari dataset RSNA.
4. Backbone ViT supervised menggunakan bobot ViT-S yang dilatih secara supervised pada dataset ImageNet-1K, yang tersedia melalui library `timm` (PyTorch Image Models).
5. Evaluasi performa deteksi menggunakan metrik RSNA official (mAP pada Intersection over Union/IoU $0,4$ hingga $0,75$) dan metrik COCO standar (mAP pada IoU $0,50:0,05:0,95$).
6. Seluruh eksperimen dijalankan pada lingkungan Kaggle dengan GPU NVIDIA T4 ($16$ GB VRAM).
7. Penelitian ini berfokus pada deteksi pneumonia (single-class detection) dan tidak mencakup klasifikasi subtipe pneumonia maupun segmentasi area paru.

## 1.8. Sistematika Penulisan

Sistematika penulisan proposal skripsi ini disusun dalam tiga bab sebagai berikut:

- **BAB I. PENDAHULUAN**  
  Bab ini menguraikan latar belakang masalah yang mendasari penelitian, rumusan masalah dan pertanyaan penelitian, hipotesis yang diajukan, tujuan dan manfaat penelitian, batasan masalah, sistematika penulisan, serta kesimpulan bab pendahuluan.
- **BAB II. KAJIAN LITERATUR**  
  Bab ini membahas landasan teori yang berkaitan dengan penelitian, meliputi konsep pneumonia dan diagnosis radiografi, evolusi arsitektur deteksi objek dari CNN hingga Detection Transformer, arsitektur RF-DETR dan DINOv2, Vision Transformer, self-supervised learning dan continual pre-training, transfer learning, metrik evaluasi deteksi objek, serta uji signifikansi statistik. Selain itu, disajikan penelitian-penelitian terdahulu yang relevan beserta justifikasi pemilihan metode.
- **BAB III. METODOLOGI PENELITIAN**  
  Bab ini menjelaskan metodologi penelitian yang digunakan, mencakup pengumpulan dan persiapan data, tahapan penelitian yang meliputi SSL pre-training, fine-tuning RF-DETR, dan evaluasi, desain eksperimen dengan $12$ konfigurasi, prosedur uji signifikansi statistik, perangkat dan lingkungan penelitian, serta manajemen proyek penelitian.

## 1.9. Kesimpulan

Kebutuhan sistem bantu untuk membaca CXR dan besarnya upaya anotasi bounding box menjadi alasan untuk menilai performa detektor pada jumlah data berlabel yang berbeda. Penelitian ini mengukur dampak continual SSL CXR pada RF-DETR tanpa mengasumsikan peningkatan, memakai split tetap, fraksi train bertingkat, dan evaluasi yang memisahkan validasi dari test lokal.

---

# BAB II KAJIAN LITERATUR

## 2.1. Pendahuluan

Bab ini menyajikan landasan teori yang mendasari penelitian, meliputi konsep pneumonia dan diagnosis radiografi, evolusi arsitektur deteksi objek, arsitektur RF-DETR dan komponen-komponennya, Vision Transformer dan DINOv2, self-supervised learning beserta continual pre-training, transfer learning, metrik evaluasi deteksi objek, serta uji signifikansi statistik. Pada bagian akhir bab, disajikan penelitian-penelitian terdahulu yang relevan dan kesimpulan berupa justifikasi pemilihan metode yang digunakan dalam penelitian ini.

## 2.2. Landasan Teori

### 2.2.1. Citra Medis, CXR, dan Pneumonia

Citra medis adalah representasi visual yang diperoleh melalui modalitas pencitraan untuk membantu tenaga kesehatan menilai anatomi atau temuan klinis. Citra rontgen dada (chest X-ray/CXR) merupakan citra proyeksi dua dimensi; struktur anatomi saling bertumpang-tindih sehingga interpretasi perlu mempertimbangkan konteks klinis dan temuan lain. Pada dataset penelitian ini, target deteksi bernama *Lung Opacity*. Opasitas pada CXR merupakan temuan radiologis dan tidak dengan sendirinya memastikan diagnosis atau penyebab pneumonia.

Pneumonia adalah infeksi yang menyebabkan peradangan pada kantung udara (alveoli) di salah satu atau kedua paru-paru. Alveoli dapat terisi cairan atau nanah, mengganggu pernapasan; pneumonia tetap menjadi masalah kesehatan penting (World Health Organization, 2022). Sistem pada penelitian ini hanya memprediksi lokasi *Lung Opacity* pada CXR dan tidak menetapkan diagnosis klinis.

CXR dapat memperlihatkan area opasitas atau konsolidasi, tetapi interpretasi dipengaruhi oleh kualitas citra, variasi temuan, dan tumpang tindih anatomi. Dataset RSNA menyediakan label dan bounding box untuk tugas deteksi; bounding box tersebut menandai area opasitas, bukan kepastian etiologi. Pada penelitian ini, citra negatif tanpa bounding box tetap dipertahankan agar evaluasi mencakup false positive.

Kebutuhan akan anotasi lokasi merupakan beban tersendiri: penentuan kotak pembatas membutuhkan waktu dan tenaga ahli. Studi biaya anotasi untuk CAD pada radiografi dada menguraikan bahwa kuantitas, mutu, dan tingkat detail label memengaruhi biaya serta hasil model (Kim et al., 2022). Oleh sebab itu, eksperimen fraksi data berlabel dapat memberi bukti tentang hubungan antara jumlah anotasi yang digunakan dan performa, tetapi tidak otomatis membuktikan penghematan biaya atau mempertahankan akurasi. Gambar II-1 menunjukkan contoh citra CXR dalam dataset.

> **[Deskripsi Gambar]:** Gambar menampilkan dua buah citra rontgen dada (Chest X-ray/CXR) secara berdampingan. Citra di sebelah kiri menunjukkan kondisi paru-paru normal yang bersih dengan keterangan di bawahnya _"Tidak ditemukan opasitas pada parenkim paru"_. Citra di sebelah kanan menunjukkan kondisi paru-paru yang mengalami pneumonia dengan keterangan _"Area opasitas ditandai dengan bounding box merah"_, di mana terdapat kotak pembatas (bounding box) berwarna merah bertuliskan label _"Lung Opacity"_ pada area paru-paru sebelah kanan pasien (terlihat di sisi kiri gambar).  
> **Gambar II-1. Contoh Citra CXR Normal (kiri) dan CXR dengan Temuan Pneumonia Berupa Opasitas/Konsolidasi (kanan).**

### 2.2.2. Object Detection dalam Computer Vision

Deteksi objek mengidentifikasi kelas sekaligus lokasi objek pada citra, umumnya melalui label kelas dan bounding box. Ini berbeda dari klasifikasi citra yang hanya memberi label pada keseluruhan citra. Detektor dapat dikelompokkan secara umum menjadi metode dua tahap, satu tahap, dan berbasis transformer; karakteristik dan trade-off-nya dibahas dalam tinjauan deteksi objek transformer (Shehzadi et al., 2023).

Evolusi arsitektur deteksi objek dapat dikelompokkan ke dalam tiga generasi utama:

#### A. Detektor Dua Tahap (Two-Stage Detectors)

Detektor dua tahap memisahkan pembentukan proposal wilayah dan klasifikasi/perbaikan lokasi proposal. Detektor satu tahap memprediksi kelas dan lokasi dalam satu rangkaian prediksi. Perbedaan ini merupakan kategori desain, bukan jaminan bahwa seluruh model dalam satu kategori memiliki akurasi atau kecepatan tertentu (Shehzadi et al., 2023).

#### B. Detektor Satu Tahap (One-Stage Detectors)

Detektor satu tahap menghindari tahap proposal terpisah dan memprediksi kelas/lokasi secara langsung. Detektor transformer menggunakan attention dan query untuk memodelkan hubungan fitur dan prediksi objek. Tabel II-1 menyajikan perbandingan konseptual, bukan perbandingan hasil benchmark.

#### C. Detektor Berbasis Transformer

Generasi terbaru memperkenalkan arsitektur transformer ke dalam deteksi objek, yang akan dibahas secara detail pada sub-bab berikutnya. Pendekatan ini menghilangkan kebutuhan akan komponen-komponen yang dirancang manual seperti anchor boxes dan NMS. Tabel II-1 menyajikan perbandingan karakteristik ketiga generasi arsitektur deteksi objek.

**Tabel II-1. Perbandingan Karakteristik Generasi Arsitektur Deteksi Objek**

| Karakteristik         | Dua Tahap (Faster R-CNN) | Satu Tahap (YOLO)     | Transformer (DETR)      |
| :-------------------- | :----------------------- | :-------------------- | :---------------------- |
| Proses deteksi        | Proposal + Klasifikasi   | Langsung (end-to-end) | Set prediction          |
| Anchor boxes          | Ya                       | Ya                    | Tidak                   |
| NMS                   | Ya                       | Ya                    | Tidak                   |
| Long-range dependency | Terbatas                 | Terbatas              | Global (self-attention) |
| Kecepatan inferensi   | Lambat                   | Cepat                 | Bervariasi              |

### 2.2.3. Detection Transformer (DETR)

Detection Transformer (DETR) memformulasikan deteksi sebagai prediksi himpunan objek. Model menghasilkan sejumlah prediksi melalui transformer dan mencocokkannya dengan anotasi menggunakan pencocokan bipartit; pendekatan set-prediction ini menjadi salah satu keluarga desain yang dirangkum oleh Shehzadi et al. (2023).

Arsitektur DETR terdiri dari tiga komponen utama:

1. **CNN Backbone.** Mengekstraksi feature maps dari citra input. Pada DETR original, digunakan ResNet-50 yang menghasilkan feature map berdimensi lebih rendah dari resolusi input.
2. **Transformer Encoder-Decoder.** Encoder menerima feature map yang telah di-flatten dan diperkaya dengan positional encoding, kemudian memproses fitur melalui multi-head self-attention untuk menangkap relasi spasial global. Decoder menerima sejumlah object queries (vektor yang dapat dipelajari) dan menghasilkan prediksi melalui cross-attention terhadap fitur yang telah di-encode.
3. **Bipartite Matching Loss.** Fungsi loss berbasis Hungarian algorithm yang mencocokkan prediksi dengan ground truth secara satu-satu (one-to-one matching), mengeliminasi kebutuhan NMS.

Perkembangan setelah DETR mengeksplorasi perhatian multi-skala dan sampling fitur yang lebih efisien untuk menangani biaya komputasi serta variasi ukuran objek (Shehzadi et al., 2023). Karena gambar arsitektur yang akan dipakai di proposal harus berlisensi dan sesuai implementasi, Gambar II-2 sebaiknya dibuat ulang sebagai diagram konseptual sendiri, bukan disalin dari paper yang tidak lagi digunakan.

> **[Deskripsi Gambar]:** Gambar menampilkan diagram blok alur arsitektur DETR dari kiri ke kanan. Dimulai dari citra input (gambar dua ekor burung di atas dahan) yang masuk ke blok _CNN_ untuk mengekstraksi _set of image features_. Fitur-fitur ini kemudian diproses oleh blok _transformer encoder-decoder_ untuk menghasilkan _set of box predictions_ (termasuk prediksi objek burung maupun _no object ($\varnothing$)_). Pada bagian paling kanan, hasil prediksi kotak pembatas tersebut dicocokkan secara satu-satu dengan _ground truth_ menggunakan blok _bipartite matching loss_.  
> **Gambar II-2. Diagram konseptual prediksi himpunan pada detektor transformer. Sumber: disusun peneliti berdasarkan Shehzadi et al. (2023).**

### 2.2.4. RF-DETR

RF-DETR (Roboflow Detection Transformer) (Robinson et al., 2026) merupakan arsitektur deteksi objek real-time terbaru yang membangun di atas fondasi keluarga DETR dengan sejumlah inovasi arsitektural. RF-DETR menjadi detektor real-time pertama yang melampaui $60$ AP pada benchmark COCO, dengan model terbesar (RF-DETR $2\times$Large) mencapai $60,1$ $\text{AP}_{50:95}$. Model terkecil (RF-DETR Nano) mencapai $48,0$ AP, mengungguli D-FINE Nano sebesar $5,3$ AP pada latensi serupa (Robinson et al., 2026).

Arsitektur RF-DETR terdiri dari tiga komponen utama:

#### A. Backbone: DINOv2 ViT

RF-DETR menggunakan DINOv2 (Oquab et al., 2024) sebagai backbone, yang merupakan model ViT yang dilatih secara self-supervised. Berbeda dari detektor DETR sebelumnya yang umumnya menggunakan backbone CNN (ResNet), penggunaan ViT memungkinkan RF-DETR menangkap dependensi spasial global sejak tahap ekstraksi fitur awal. ViT membagi citra input menjadi patch berukuran $16 \times 16$ piksel, yang masing-masing diproyeksikan ke dalam embedding berdimensi tetap dan diproses melalui lapisan-lapisan self-attention.

#### B. Neck: Deformable Attention

RF-DETR menggabungkan backbone transformer, pemrosesan fitur multi-skala/deformable attention, dan detection head berbasis query. Detail blok dan jumlah parameter bergantung pada varian serta versi library; dokumentasi dan konfigurasi versi eksperimen harus menjadi rujukan implementasi, bukan angka benchmark lintas dataset.

#### C. Head: Query-Based Detection

Detection head menggunakan object queries yang dapat dipelajari untuk memprediksi bounding box dan skor kelas secara langsung, tanpa memerlukan anchor boxes atau NMS. Proses training menggunakan bipartite matching loss yang menjamin korespondensi satu-satu antara prediksi dan ground truth.

#### D. Neural Architecture Search (NAS)

Inovasi utama RF-DETR adalah penggunaan weight-sharing NAS yang memungkinkan eksplorasi ribuan konfigurasi jaringan dengan trade-off akurasi-latensi yang berbeda tanpa perlu melatih ulang model. Pendekatan ini menghasilkan kurva Pareto akurasi-latensi yang optimal untuk setiap dataset target (Robinson et al., 2026).

RF-DETR tersedia dalam beberapa varian ukuran, mulai dari Nano hingga $2\times$Large. Pada penelitian ini digunakan varian RF-DETR Small yang menggunakan ViT-S sebagai backbone dengan pertimbangan keseimbangan antara performa dan kebutuhan komputasi pada lingkungan GPU terbatas. Gambar II-3 merupakan ilustrasi Arsitektur RF-DETR mulai dari DINOv2 ViT backbone, Deformable Attention neck, dan Query-based detection head.

> **[Deskripsi Gambar]:** Gambar menampilkan skema arsitektur detail RF-DETR. Di sebelah kiri, _Image Patches_ (dari gambar seekor kucing) digabungkan dengan _Positional Embeddings_ lalu dimasukkan ke dalam _ViT Backbone_ yang terdiri dari _Block 1_ hingga _Block 4_ (mencakup _Windowed Encoder Layer_ dan _Non-Windowed Encoder Layer_). Keluaran fitur dari blok-blok tersebut diproyeksikan oleh _Projector_ (dengan _Bilinear Interpolation_ dan _Query Selection_ bersama _Query Embeddings_) menuju beberapa grup _Decoder_ (_Decoder Group 1_ hingga _13_, yang masing-masing berisi lapisan _Self-Attention_, _Deformable Cross-Attention_, dan _Feed-Forward_). Keluaran dari decoder diteruskan ke _Detection Head_ (_Class Head_ dan _Box Head_) untuk menghasilkan deteksi bounding box pada gambar kucing, serta ke _Segmentation Head_ (melalui lapisan _FFN_ dan _Depthwise Conv_) untuk menghasilkan mask segmentasi.  
> **Gambar II-3. Diagram konseptual pipeline RF-DETR. Sumber: disusun peneliti berdasarkan dokumentasi RF-DETR dan Robinson et al. (2026).**

Tabel II-2 menyajikan perbandingan performa varian RF-DETR pada benchmark COCO.

**Tabel II-2. Perbandingan Performa RF-DETR pada Benchmark COCO**

| Varian                 | Backbone | $\text{AP}_{50:95}$ (COCO) | Latensi (ms) | Parameter          |
| :--------------------- | :------- | :------------------------- | :----------- | :----------------- |
| RF-DETR Nano           | ViT-S    | $48,0$                     | $2,5$        | $\sim 10\text{M}$  |
| RF-DETR Small          | ViT-S    | $51,9$                     | $4,2$        | $\sim 25\text{M}$  |
| RF-DETR Base           | ViT-B    | $54,6$                     | $6,1$        | $\sim 86\text{M}$  |
| RF-DETR Large          | ViT-L    | $57,9$                     | $11,8$       | $\sim 300\text{M}$ |
| RF-DETR $2\times$Large | ViT-L    | $60,1$                     | $18,4$       | $\sim 300\text{M}$ |

### 2.2.5. Vision Transformer (ViT)

Vision Transformer (ViT) merepresentasikan citra sebagai sekuens patch yang diproyeksikan menjadi token dan diproses dengan self-attention. Model `vit_small_patch16_224.augreg_in21k_ft_in1k` yang dipakai sebagai inisialisasi pembanding adalah ViT-S/16 dari timm, bukan Swin Transformer; model sumber mempunyai 22,1 juta parameter, dilatih pada ImageNet-21k lalu fine-tuned pada ImageNet-1k (timm model card).

Proses kerja ViT dapat diuraikan sebagai berikut:

#### A. Patch Embedding

Citra input berukuran $H \times W$ piksel dibagi menjadi patch berukuran $P \times P$. Setiap patch kemudian di-flatten menjadi vektor satu dimensi dan diproyeksikan ke dalam ruang embedding berdimensi $D$ melalui transformasi linear. Untuk citra $512 \times 512$ dengan patch size $16$, dihasilkan $(512/16)^2 = 1.024$ token patch.

#### B. Class Token dan Positional Embedding

Sebuah token khusus bernama `[CLS]` ditambahkan di awal sekuens untuk merepresentasikan fitur global citra. Positional embedding yang dapat dipelajari ditambahkan ke setiap token untuk menyandikan informasi posisi spasial, karena mekanisme self-attention sendiri bersifat permutation-invariant.

#### C. Transformer Encoder

Sekuens token diproses melalui $L$ lapisan transformer encoder, yang masing-masing terdiri dari Multi-Head Self-Attention (MHSA) dan Feed-Forward Network (FFN) dengan koneksi residual dan Layer Normalization. MHSA menghitung relasi antar setiap pasangan token, memungkinkan model menangkap dependensi spasial global sejak lapisan pertama.

ViT tersedia dalam beberapa varian ukuran. Penelitian ini menggunakan ViT-S (Small) dengan spesifikasi: embedding dimension $D = 384$, jumlah head $= 6$, kedalaman (depth) $= 12$ lapisan, dan patch size $= 16$. Gambar II-4 merupakan ilustrasi Arsitektur Vision Transformer mulai dari citra dipecah menjadi patch, diproyeksikan ke embedding, ditambah positional encoding, lalu diproses oleh transformer encoder.

> **[Deskripsi Gambar]:** Gambar mengilustrasikan arsitektur Vision Transformer (ViT) yang terbagi menjadi dua bagian. Di sebelah kiri, sebuah citra dibagi menjadi sembilan potongan (patches), diratakan dan diproses melalui _Linear Projection of Flattened Patches_, kemudian ditambahkan _Patch + Position Embedding_ (termasuk ekstra token `[class]` embedding bertanda `*` bernomor $0$ hingga $9$). Sekuens ini masuk ke blok _Transformer Encoder_, dan keluaran dari token kelas diteruskan ke _MLP Head_ untuk memprediksi _Class_ (Bird, Ball, Car, ...). Di sebelah kanan, ditampilkan detail struktur internal _Transformer Encoder_ sebanyak $L\times$ lapisan yang terdiri dari urutan _Embedded Patches_, _Norm_, _Multi-Head Attention_ (dengan koneksi residual $+$), _Norm_, dan _MLP_ (dengan koneksi residual $+$).  
> **Gambar II-4. Diagram konseptual ViT. Sumber: disusun peneliti berdasarkan kartu model timm dan dokumentasi arsitektur.**

### 2.2.6. DINOv2 dan Self-Supervised Learning

#### A. Self-Supervised Learning

SSL adalah paradigma pelatihan di mana model belajar representasi fitur dari data tanpa memerlukan anotasi manual (label). Sinyal supervisi dihasilkan secara otomatis dari struktur data itu sendiri, misalnya dengan memprediksi bagian citra yang disembunyikan, atau dengan memaksimalkan kemiripan antar representasi dari dua augmentasi berbeda pada citra yang sama. SSL menjadi sangat relevan dalam domain medis, di mana data berlabel sangat mahal dan membutuhkan keahlian spesialis untuk dihasilkan.

Metode SSL pada computer vision dapat dikategorikan ke dalam tiga kelompok utama, sebagaimana digambarkan pada Tabel II-3.

**Tabel II-3. Metode SSL pada Computer Vision**

| Kategori                    | Mekanisme                                                                                 | Contoh Metode                                          |
| :-------------------------- | :---------------------------------------------------------------------------------------- | :----------------------------------------------------- |
| Contrastive Learning        | Membentuk representasi dari pasangan augmentasi/citra melalui objektif kontras            | Berbagai metode kontrasif pada citra medis (Jin et al., 2023) |
| Self-Distillation           | Teacher network menghasilkan target untuk student network; tanpa sampel negatif eksplisit | DINOv2 (Oquab et al., 2024) |
| Masked Image Modeling (MIM) | Merekonstruksi patch citra yang disembunyikan (masked)                                    | Tinjauan metode MIM pada citra medis (Jin et al., 2023) |

#### B. DINO dan DINOv2

DINOv2 menggunakan pembelajaran self-supervised berbasis teacher-student dan menghasilkan backbone ViT yang dapat digunakan pada beragam tugas visual (Oquab et al., 2024). Dalam penelitian ini, continual SSL berarti melanjutkan pretraining dari bobot backbone DINOv2 pada citra CXR tanpa menggunakan label bounding box. Implementasi checkpoint harus diaudit agar hanya memakai citra dari bagian train yang diizinkan; validasi/test tidak boleh menjadi data pretraining untuk eksperimen konfirmatori.

DINOv2 (Oquab et al., 2024) merupakan evolusi dari DINO yang menerapkan beberapa penyempurnaan kunci:

- **Skala data.** DINOv2 dilatih pada dataset LVD-142M yang dikurasi secara otomatis, berisi $142$ juta citra dari sumber beragam, jauh lebih besar dari ImageNet-1K ($1,28$ juta citra).
- **Skala model.** DINOv2 melatih ViT berukuran hingga $1$ miliar parameter (ViT-g), kemudian mendistilasikannya ke model yang lebih kecil (ViT-S, ViT-B, ViT-L).
- **Stabilisasi pelatihan.** Berbagai teknik diterapkan untuk menstabilkan pelatihan pada skala besar, termasuk regularisasi KoLeo dan Sinkhorn-Knopp centering.

DINOv2 menghasilkan fitur visual all-purpose yang bekerja lintas distribusi citra dan tugas tanpa memerlukan fine-tuning, melampaui performa OpenCLIP pada mayoritas benchmark (Oquab et al., 2024). Dalam konteks RF-DETR, DINOv2 berfungsi sebagai backbone yang menyediakan representasi fitur kuat dari citra input. Gambar II-5 merupakan ilustrasi Framework teacher-student pada DINO/DINOv2, dimulai dari dua augmentasi citra, student dan teacher (EMA), dan self-distillation loss.

> **[Deskripsi Gambar]:** Gambar menampilkan diagram alir mekanisme teacher-student pada DINO/DINOv2. Dari sebuah input citra $x$ di bagian bawah, dihasilkan dua augmentasi berbeda yaitu $x_1$ dan $x_2$. Augmentasi $x_1$ masuk ke jaringan _student $g_{\theta_s}$_ lalu melewati fungsi _softmax_ untuk menghasilkan probabilitas $p_1$. Sementara itu, augmentasi $x_2$ masuk ke jaringan _teacher $g_{\theta_t}$_ (yang bobotnya diperbarui dari student melalui panah _ema_), kemudian melewati proses _centering_ dan _softmax_ dengan operasi stop-gradient (_sg_) untuk menghasilkan probabilitas $p_2$. Di bagian atas, dihitung nilai fungsi kerugian (_loss_): $-p_2 \log p_1$.  
> **Gambar II-5. Framework teacher-student pada DINO/DINOv2. Direproduksi dari Ebouky et al. (2025), Lisensi CC BY 4.0**

### 2.2.7. Continual Pre-Training untuk Adaptasi Domain

Continual pre-training adalah strategi di mana model yang telah di-pre-train pada dataset umum (upstream) menjalani tahap pelatihan tambahan pada data domain spesifik (downstream) menggunakan objective yang sama atau serupa, sebelum dilakukan fine-tuning pada tugas akhir (Ebouky et al., 2025). Pendekatan ini berbeda dari fine-tuning langsung, karena tahap pelatihan tambahan dilakukan secara self-supervised tanpa memerlukan label, sehingga memanfaatkan seluruh data domain yang tersedia, termasuk data tanpa anotasi.

Dalam konteks penelitian ini, continual pre-training dilakukan berdasarkan Gambar II-6.

> **[Deskripsi Gambar]:** Gambar menampilkan diagram alir vertikal proses Continual Pre-Training pada penelitian ini yang terdiri dari empat blok berurutan dari atas ke bawah: (1) Blok **DINOv2** _(pre-trained pada 142M citra natural)_, dilanjutkan dengan tanda panah bertuliskan _Continual pre-training SSL pada data CXR (tanpa label)_ menuju (2) Blok **DINOv2-CXR** _(backbone teradaptasi domain medis)_, dilanjutkan dengan tanda panah bertuliskan _Fine-tuning RF-DETR (dengan label bounding box)_ menuju (3) Blok **RF-DETR** _(fine-tuned dengan label bounding box)_, dan terakhir mengarah ke (4) Blok **Model deteksi pneumonia**.  
> **Gambar II-6. Alur Continual Pre-Training pada Penelitian.**

Motivasi utama continual pre-training adalah mengatasi domain gap antara distribusi data pre-training dan data target. Ebouky et al. mendemonstrasikan bahwa continual self-supervised pre-training pada domain target secara konsisten meningkatkan performa segmentasi semantik, bahkan pada kondisi data yang terbatas (Ebouky et al., 2025). Luo et al. mengusulkan InvCoSS, sebuah framework continual SSL untuk pre-training multi-modal pada pencitraan medis yang efektif mengurangi catastrophic forgetting (Luo et al., 2025). Temuan-temuan ini mendukung hipotesis bahwa continual pre-training SSL pada data CXR dapat meningkatkan kualitas representasi fitur DINOv2 untuk tugas deteksi pneumonia.

### 2.2.8. Transfer Learning dan Fine-Tuning

Transfer learning memanfaatkan representasi yang dipelajari dari data/tugas sumber sebagai inisialisasi untuk tugas target. Pada penelitian ini bobot backbone dipindahkan ke RF-DETR, lalu detektor dilatih menggunakan anotasi bounding box RSNA. Literatur pembelajaran hemat-label di pencitraan medis membahas transfer dan pretraining sebagai strategi untuk mengurangi ketergantungan pada label target (Jin et al., 2023).

Terdapat beberapa strategi fine-tuning yang umum digunakan:

- **Full fine-tuning.** Seluruh parameter model diperbarui selama pelatihan pada data target. Pendekatan ini memberikan fleksibilitas penuh tetapi berisiko overfitting pada data target yang kecil.
- **Partial fine-tuning / Layer freezing.** Sebagian lapisan model (biasanya lapisan awal) dibekukan (frozen), sehingga hanya lapisan akhir yang diperbarui. Strategi ini cocok ketika data target terbatas.
- **Layer-wise learning rate decay.** Lapisan yang lebih dekat ke input diberikan learning rate yang lebih kecil dibandingkan lapisan akhir, sehingga fitur umum (low-level) dipertahankan sedangkan fitur spesifik tugas (high-level) diadaptasi lebih agresif.

Pada penelitian ini, fine-tuning RF-DETR dilakukan dengan strategi full fine-tuning menggunakan layer-wise learning rate, di mana backbone (encoder) diberikan learning rate yang berbeda dari detection head untuk menyeimbangkan preservasi fitur pre-trained dan adaptasi terhadap tugas deteksi pneumonia.

### 2.2.9. Metrik Evaluasi Deteksi Objek

#### A. Intersection over Union (IoU)

IoU mengukur tingkat tumpang tindih antara bounding box prediksi ($B_{pred}$) dan bounding box ground truth ($B_{gt}$):

$$IoU = \frac{Area(B_{pred} \cap B_{gt})}{Area(B_{pred} \cup B_{gt})}$$

Nilai IoU berkisar antara $0$ (tidak ada tumpang tindih) hingga $1$ (tumpang tindih sempurna). Sebuah prediksi dianggap True Positive (TP) jika $\text{IoU} \ge$ ambang batas tertentu.

#### B. Precision, Recall, dan F1-Score

- $\text{Precision} = \frac{TP}{TP + FP}$: proporsi prediksi positif yang benar.
- $\text{Recall} = \frac{TP}{TP + FN}$: proporsi objek ground truth yang berhasil terdeteksi.
- $\text{F1-Score} = \frac{2 \times (\text{Precision} \times \text{Recall})}{\text{Precision} + \text{Recall}}$: rata-rata harmonik antara precision dan recall.

#### C. Mean Average Precision (mAP)

mAP merupakan metrik standar untuk evaluasi deteksi objek. Average Precision (AP) dihitung sebagai area di bawah kurva precision-recall untuk setiap kelas, dan mAP adalah rata-rata AP di seluruh kelas. Pada COCO benchmark, mAP dihitung pada $10$ ambang IoU dari $0,50$ hingga $0,95$ dengan interval $0,05$ (dinotasikan $\text{mAP@[0.50:0.95]}$ atau $\text{AP}_{50:95}$).

#### D. Metrik RSNA

Skor resmi RSNA Pneumonia Detection Challenge menghitung skor per citra pada IoU $0,40$ sampai $0,75$ dengan interval $0,05$, kemudian merata-ratakan skor seluruh citra sesuai aturan kompetisi (RSNA Pneumonia Detection Challenge, Kaggle). Confidence mengurutkan kotak prediksi untuk proses pencocokan; threshold global bukan bagian dari skor utama. Perhitungan per citra mengikuti formula:

$$Precision_{per-image}(t) = \frac{TP(t)}{TP(t) + FP(t) + FN(t)}$$

Di mana $t$ adalah ambang IoU. Citra tanpa ground truth memperoleh skor nol dan tetap masuk ke rata-rata, baik terdapat prediksi maupun tidak. Oleh karena itu, jumlah citra negatif dan false positive perlu dilaporkan secara terpisah bersama skor utama.

### 2.2.10. Uji Signifikansi Statistik

#### A. Wilcoxon Signed-Rank Test

Uji Wilcoxon signed-rank dapat digunakan sebagai analisis tambahan pada skor berpasangan per citra, tetapi inferensi tersebut hanya menggambarkan variasi sampel evaluasi dan tidak menggantikan replikasi training dengan seed berbeda. Reproduksibilitas pelatihan model medis dapat bervariasi antar-run; karena itu hasil multi-seed dan pelaporan keterbatasan lebih penting daripada hanya menguji ribuan citra sebagai replikasi independen (Bosma et al., 2024).

- **Input:** Skor RSNA AP per-citra dari dua model pada dataset validasi yang sama ($N = 2.668$ observasi berpasangan).
- **Hipotesis:** $H_0$: Median selisih skor $= 0$; $H_1$: Median selisih skor $\neq 0$.
- **Level signifikansi:** $\alpha = 0,05$.

#### B. McNemar's Test

Uji McNemar dapat dipakai secara eksploratif untuk membandingkan keberhasilan deteksi biner berpasangan, setelah definisi keberhasilan dan ambang ditetapkan hanya menggunakan validation. Hasilnya tidak boleh ditafsirkan sebagai pengganti variasi antar-seed.

- **Konstruksi:** Per-citra, tentukan apakah deteksi dianggap "berhasil" (skor RSNA AP $>$ ambang tertentu) atau "gagal". Untuk setiap pasangan model, hitung: $b =$ jumlah citra di mana Model A berhasil tetapi Model B gagal, dan $c =$ sebaliknya.
- **Statistik uji:** $\chi^2 = \frac{(|b - c| - 1)^2}{b + c}$ dengan koreksi Yates.

#### C. Bootstrap Confidence Interval

Bootstrap berpasangan pada citra dapat digunakan untuk memperkirakan ketidakpastian sampel evaluasi, dengan menyatakan secara eksplisit bahwa ia tidak menangkap variasi antar-seed pelatihan (Bosma et al., 2024).

- **Prosedur:** Dataset validasi di-resample $1.000$ kali dengan penggantian (with replacement). Pada setiap iterasi, hitung $\Delta\text{mAP} = \text{mAP\_A} - \text{mAP\_B}$.
- **Hasil:** Confidence interval $95\%$ dari distribusi $\Delta\text{mAP}$. Jika interval tidak mengandung $0$, maka perbedaan dianggap signifikan.

## 2.3. Penelitian Lain yang Relevan

Bagian ini menyajikan penelitian-penelitian terdahulu yang berkaitan erat dengan topik penelitian ini, meliputi penerapan SSL pada citra medis, adaptasi domain melalui continual pre-training, serta deteksi objek berbasis transformer pada CXR. Ringkasan penelitian disajikan pada Tabel II-4.

**Tabel II-4. Ringkasan Penelitian yang Relevan**

| No  | Penulis (Tahun)          | Judul                                                                                              | Metode                                                                                                                                                |
| :-- | :----------------------- | :------------------------------------------------------------------------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1   | Kim et al. (2022)        | Did You Get What You Paid For? Rethinking Annotation Cost of Deep Learning Based Computer Aided Detection in Chest Radiographs | Eksperimen biaya, kuantitas, kualitas, dan granularitas anotasi radiografi dada |
| 2   | Jin et al. (2023)         | Label-Efficient Deep Learning in Medical Image Analysis: Challenges and Future Directions | Tinjauan SSL, transfer learning, dan strategi efisiensi label pada pencitraan medis |
| 3   | Shehzadi et al. (2023)    | Object Detection with Transformers: A Review | Tinjauan desain deteksi transformer dan perkembangannya |
| 4   | Bosma et al. (2024)       | Reproducibility of Training Deep Learning Models for Medical Image Analysis | Analisis variasi hasil akibat pengulangan pelatihan model medis |
| 5   | Li et al. (2024)          | MLIP: Enhancing Medical Visual Representation with Divergence Encoder and Knowledge-guided Contrastive Learning | Evaluasi deteksi RSNA dengan ResNet-50-YOLOv3 pada fraksi data 1%, 10%, dan 100%; protokol dan model berbeda sehingga skornya bukan pembanding langsung RF-DETR |
| 6   | Oquab et al. (2024)       | DINOv2: Learning Robust Visual Features without Supervision | Self-supervised ViT dan backbone visual umum |
| 7   | Roth et al. (2024)        | Domain-Adaptive Pre-training of Self-Supervised Foundation Models for Medical Image Classification | Adaptasi self-supervised pada citra endoskopi; bukan bukti langsung untuk CXR |
| 8   | Ebouky et al. (2025)      | Enhancing Semantic Segmentation with Continual Self-Supervised Pre-training | Continual SSL untuk segmentasi; tugas berbeda dari RSNA detection |
| 9   | Feng et al. (2026)        | Efficient Chest X-ray Representation Learning via Semantic-Partitioned Contrastive Learning | Pembelajaran representasi kontrasif pada CXR |
| 10  | Robinson et al. (2026)    | RF-DETR: Neural Architecture Search for Real-Time Detection Transformers | Arsitektur dan pencarian konfigurasi RF-DETR; hasil benchmark bukan RSNA |

Berdasarkan tinjauan literatur di atas, dapat diidentifikasi beberapa temuan penting:

1. **Anotasi berbiaya dan terbatas.** Kim et al. (2022) menempatkan jumlah, kualitas, dan granularitas anotasi sebagai faktor biaya; Jin et al. (2023) merangkum pendekatan efisiensi label.
2. **Fraksi data bukan standar universal.** Li et al. (2024) mengevaluasi beberapa fraksi RSNA termasuk 1%, 10%, dan 100% pada setup mereka. Ini mendukung analisis learning curve, tetapi tidak menjadikan 25/50/75/100 atau fraksi lain sebagai aturan baku; angka benchmark lintas split tidak apple-to-apple.
3. **Adaptasi SSL harus diuji per-tugas.** Roth et al. (2024) dan Ebouky et al. (2025) mengkaji tugas/modalitas lain. Keduanya memotivasi eksperimen, tetapi tidak membuktikan continual SSL pasti meningkatkan deteksi CXR.
4. **Reproduksibilitas memerlukan pengulangan.** Bosma et al. (2024) menunjukkan pentingnya memperhitungkan variasi training; satu seed tidak cukup untuk klaim keunggulan yang kuat.

## 2.4. Kesimpulan

Berdasarkan landasan teori dan kajian penelitian relevan yang telah dipaparkan, dapat disimpulkan justifikasi pemilihan metode dalam penelitian ini:

1. RF-DETR dipilih sebagai detektor transformer yang akan diuji pada RSNA; performa benchmark pada dataset lain tidak diasumsikan berlaku pada tugas ini.
2. Continual SSL diperlakukan sebagai hipotesis adaptasi domain, bukan jaminan peningkatan.
3. Baseline bawaan RF-DETR versus SSL adalah perbandingan utama. ViT-S supervised ImageNet merupakan pembanding tambahan karena checkpoint sumber dan pemetaan tensor ke backbone RF-DETR berbeda.
4. Fraksi 25/50/75/100 dipilih untuk kurva berjarak sama dan jumlah eksperimen yang terkelola; literatur memakai fraksi berbeda, sehingga pilihan ini adalah rancangan studi, bukan standar baku.
5. Analisis variasi antar-seed dan interval ketidakpastian dilaporkan dengan batasan yang jelas; signifikansi tidak disimpulkan hanya dari jumlah gambar evaluasi.

---

# BAB III METODOLOGI PENELITIAN

## 3.1. Pendahuluan

Bab ini menjelaskan metodologi yang digunakan dalam penelitian, meliputi proses pengumpulan dan persiapan data, tahapan penelitian dari pre-processing hingga evaluasi, desain eksperimen terkontrol, prosedur uji signifikansi statistik, perangkat dan lingkungan penelitian, serta manajemen proyek penelitian.

## 3.2. Pengumpulan Data

### 3.2.1. Sumber Data

Penelitian menggunakan bagian berlabel dari RSNA Pneumonia Detection Challenge yang tersedia melalui Kaggle. Dataset memuat citra CXR dan file `stage_2_train_labels.csv`; versi PNG harus cocok dengan CSV tersebut. Target deteksi adalah *Lung Opacity*. Citra tanpa bounding box tetap dipertahankan sebagai sampel negatif. Label test tersembunyi kompetisi tidak tersedia, sehingga test penelitian ini adalah holdout lokal dari data berlabel, bukan test resmi kompetisi.

Jumlah positif, negatif, dan kotak pembatas yang benar-benar digunakan akan dilaporkan dari hasil validasi manifest dan `dataset_summary.json` untuk split final.

Satu citra positif dapat memiliki satu atau lebih bounding box. Citra negatif tetap terdaftar sebagai gambar tanpa anotasi dalam COCO JSON, sehingga turut dinilai untuk false positive.

### 3.2.2. Persiapan Data

Meskipun citra telah tersedia dalam format PNG, beberapa langkah persiapan tetap diperlukan untuk menghasilkan dataset yang kompatibel dengan API pelatihan RF-DETR. Langkah-langkah persiapan data diilustrasikan pada Gambar III-1.

> **[Deskripsi Gambar]:** Gambar menampilkan alur `stage_2_train_labels.csv` dan PNG → validasi pasangan → split tetap 80/10/10 → fraksi train bertingkat 25/50/75/100 → ekspor COCO dengan gambar negatif dipertahankan. Setiap split memuat file `_annotations.coco.json` dan citra terkait.  
> **Gambar III-1. Diagram Alur Persiapan Data**

#### A. Pembagian Data

Dataset dibagi menjadi tiga subset menggunakan stratified sampling berdasarkan kelas (Lung Opacity vs non-Lung Opacity) untuk mempertahankan distribusi kelas yang proporsional. Proporsi pembagian ditunjukkan pada Tabel III-1.

**Tabel III-1. Pembagian Dataset**

| Subset     | Proporsi | Estimasi Jumlah | Fungsi                                                   |
| :--------- | :------- | :-------------- | :------------------------------------------------------- |
| Training   | $80\%$   | $\sim 21.347$   | Pelatihan model                                          |
| Validation | $10\%$   | $\sim 2.668$    | Evaluasi selama pelatihan dan seleksi checkpoint terbaik |
| Test       | $10\%$   | $\sim 2.669$    | Evaluasi akhir performa model                            |

Pembagian dilakukan dengan seed tetap 42 dan manifest CSV yang diarsipkan. Split bersifat image-level kecuali peneliti memiliki peta group/pasien yang tervalidasi. Validation dan test harus memakai manifest yang sama untuk semua mode/fraksi. Ukuran aktual ditulis dari ringkasan dataset yang tersimpan.

#### B. Citra Negatif

Tidak dilakukan balanced sampling atau penghapusan citra negatif. Seluruh citra pada setiap split dipertahankan. Dengan demikian, rasio kelas yang diamati mencerminkan komposisi split dari data berlabel dan metrik evaluasi mencakup dampak false positive pada gambar tanpa anotasi.

#### C. Fraksionasi Data Training

Training set dibagi menjadi empat fraksi bertingkat: $25\%$, $50\%$, $75\%$, dan $100\%$. Fraksi lebih besar mencakup fraksi lebih kecil, dan pemilihan dilakukan secara stratified berdasarkan target positif/negatif agar komposisi target terjaga sedekat mungkin dengan split train penuh. Validation dan test tetap utuh. Fraksi ini dipilih untuk kenaikan berjarak sama dan jumlah eksperimen yang dapat dikelola, bukan karena merupakan standar universal. Li et al. (2024), misalnya, menggunakan fraksi RSNA yang berbeda pada protokol mereka.

**Tabel III-2. Estimasi Jumlah Citra per Fraksi Data Training**

| Fraksi  | Banyak gambar train |
| :------ | :------------------ |
| $25\%$  | Dilaporkan dari manifest/summary |
| $50\%$  | Dilaporkan dari manifest/summary |
| $75\%$  | Dilaporkan dari manifest/summary |
| $100\%$ | Semua gambar pada split train |

#### D. Konversi ke Format COCO JSON

Anotasi CSV dikonversi menjadi COCO JSON berisi `images`, `annotations`, dan `categories`. Citra negatif tetap tercantum di `images` tanpa objek anotasi. Skrip `new_train/prepare_dataset.py` mengekspor file `_annotations.coco.json` pada setiap split dengan berkas gambar terkait:

```text
rsna_coco/
├── train/
│   ├── <gambar PNG>
│   └── _annotations.coco.json
├── valid/
│   ├── <gambar PNG>
│   └── _annotations.coco.json
└── test/
    ├── <gambar PNG>
    └── _annotations.coco.json
```

Path COCO final, manifest, hash CSV, dan hash split disimpan agar eksperimen dapat dilanjutkan tanpa membuat pembagian baru.

## 3.3. Tahapan Penelitian

Tahapan penelitian dalam studi ini terdiri dari lima tahap utama yang saling berurutan, sebagaimana diilustrasikan pada Gambar III-2.

> **[Deskripsi Gambar]:** Gambar menampilkan lima tahap: (1) persiapan dan split data tetap, (2) audit checkpoint continual-SSL, (3) fine-tuning tiga inisialisasi RF-DETR pada empat fraksi, (4) evaluasi RSNA/COCO, serta (5) analisis dan visualisasi. Multi-seed dan analisis ketidakpastian dilakukan sesuai sumber daya.
> **Gambar III-2. Diagram Alur Tahapan Penelitian**

Penjelasan masing-masing tahapan adalah sebagai berikut:

### 3.3.1. Tahap 1: Persiapan Data

Tahap pertama meliputi seluruh proses yang telah diuraikan pada sub-bab 3.2, mulai dari pembagian data, fraksionasi, hingga konversi ke format COCO JSON.

### 3.3.2. Tahap 2: SSL Pre-Training Domain-Spesifik

Checkpoint continual-SSL CXR yang telah tersedia digunakan sebagai sumber inisialisasi backbone, bukan dilatih ulang di dalam setiap eksperimen fine-tuning. Sebelum checkpoint dipakai untuk hasil konfirmatori, audit harus memastikan bahwa citra validasi dan test tidak termasuk dalam korpus SSL. Tidak memakai label bounding box saja belum cukup untuk mencegah kebocoran gambar.

Checkpoint berasal dari continual pretraining berbasis self-supervision dengan backbone P16. Untuk replikasi mendatang, simpan log pretraining, split yang dipakai, konfigurasi, dan hash checkpoint. Tahap fine-tuning menggunakan student backbone; projection head SSL tidak menjadi head deteksi.

> **[Deskripsi Gambar]:** Gambar menampilkan skema mekanisme Self-Distillation DINOv2 pada citra CXR. Dari satu _Input CXR_ di sebelah kiri, dibuat dua cabang augmentasi yaitu _Global crop 1 (augmentasi acak)_ di bagian atas dan _Global crop 2 (augmentasi acak)_ di bagian bawah. Cabang atas masuk ke _Student ViT-S (dengan projection head)_ dan menghasilkan grafik _Output distribusi (Student)_ berupa probabilitas kelas. Cabang bawah masuk ke _Teacher ViT-S (dengan projection head)_ dan menghasilkan grafik _Output distribusi (Teacher)_. Terdapat panah putus-putus vertikal dari Student ke Teacher bertuliskan _EMA update (tanpa gradien)_ serta keterangan di bawah Teacher bahwa _Teacher tidak menerima gradien (stop gradient)_. Kedua output distribusi probabilitas tersebut kemudian dibandingkan di bagian paling kanan menggunakan _Cross-entropy loss_.  
> **Gambar III-3. Mekanisme Self-Distillation DINOv2**

Objective checkpoint mengikuti implementasi dan konfigurasi training SSL yang tercatat pada artefaknya. Detail hyperparameter harus diambil dari log sumber yang dapat diverifikasi, bukan diasumsikan dari dokumentasi DINOv2.

Kandidat utama checkpoint adalah `backbone_epoch_100.pth`; `backbone_epoch_50 (p16).pth` dapat menjadi ablation terpisah. Catat SHA-256, epoch, patch size, parameter coverage hasil injection, serta tensor yang berhasil dimuat.

Tabel III-3 merangkum audit artefak yang perlu disertakan pada eksperimen.

**Tabel III-3. Audit Artefak Continual-SSL**

| Item | Catatan |
| :--- | :------ |
| Checkpoint utama | `backbone_epoch_100.pth`; epoch 50 hanya untuk ablation |
| Arsitektur | Backbone P16; verifikasi dimensi dan struktur state dictionary |
| Data SSL | Hanya split train untuk analisis konfirmatori |
| Provenance | Hash file, log, konfigurasi, epoch, dan kode sumber |
| Transfer | Catat jumlah tensor dan cakupan parameter yang diinjeksikan |

Jika provenance data validasi/test tidak dapat dipastikan, hasil SSL dari checkpoint tersebut harus ditandai eksploratif atau checkpoint dilatih ulang hanya pada citra train.

### 3.3.3. Tahap 3: Fine-Tuning RF-DETR

Tahap ketiga melatih RF-DETR Small dengan tiga sumber inisialisasi backbone pada empat fraksi data, sehingga terdapat 12 konfigurasi per seed.

#### A. Prosedur Injeksi Backbone

Proses penggantian backbone RF-DETR dilakukan melalui loading state dictionary secara selektif. Prosedur injeksi untuk masing-masing konfigurasi berbeda:

- **Baseline RF-DETR:** Menggunakan inisialisasi default RF-DETR Small tanpa injeksi checkpoint tambahan.
- **Continual-SSL:** Tensor backbone yang cocok dari `backbone_epoch_100.pth` P16 dipetakan ke backbone RF-DETR. Kode mencatat parameter coverage; checkpoint yang tidak memenuhi ambang validasi pemetaan ditolak.
- **Supervised:** Sumbernya adalah `timm/vit_small_patch16_224.augreg_in21k_ft_in1k`, yaitu ViT-S/16 22,1 juta parameter, ImageNet-21k pretraining lalu ImageNet-1k fine-tuning. Ini bukan Swin Transformer. Kode memetakan tensor sumber ke backbone RF-DETR dan menginterpolasi positional embedding bicubic. Karena sumber bobot berbeda dan sebagian mapping dapat tidak identik, mode ini adalah pembanding tambahan, bukan kontrol yang mengisolasi objective pretraining saja.

#### B. Konfigurasi Hyperparameter Fine-Tuning

Seluruh konfigurasi memakai setelan training yang sama. Learning rate, optimizer, augmentasi, dan nilai default lain mengikuti versi RF-DETR yang dipasang; simpan versi paket dan `run_config.json` agar angka yang tidak ditetapkan eksplisit tidak dikira sebagai konfigurasi kustom.

**Tabel III-4. Konfigurasi Hyperparameter Fine-Tuning RF-DETR**

| Parameter | Nilai pada konfigurasi penelitian |
| :-------- | :-------------------------------- |
| Model | RF-DETR Small, satu kelas `Lung Opacity` |
| Total epoch | 100 per konfigurasi |
| Batch | 2 per GPU, gradient accumulation 4 |
| Effective batch | 16 pada 2 GPU (2 × 4 × 2); hitung ulang jika jumlah GPU berbeda |
| Input resolution | 512 × 512 |
| DataLoader workers | 2 per proses |
| Seed | 42 sebagai seed awal; run seed tambahan memakai output dan ID terpisah |
| Validation | Setiap epoch; early stopping dimatikan |
| Checkpoint interval | Setiap 2 epoch, ditambah checkpoint terbaik RF-DETR |
| Batas satu sesi | Maksimum 40 epoch atau 600 menit, berhenti di batas checkpoint untuk resume |
| Resume | `last.ckpt` untuk model, optimizer, scheduler, dan epoch; konfigurasi/manifest harus tetap sama |

#### C. Augmentasi Data

Pipeline baru tidak menambahkan rangkaian augmentasi khusus pada script penelitian; augmentasi mengikuti default versi RF-DETR yang digunakan. Untuk menjaga perbandingan, jangan mengubah augmentasi antarmode, dan catat konfigurasi library yang benar-benar aktif.

Seluruh konfigurasi harus memakai versi augmentasi yang sama. Perubahan augmentasi yang akan dijadikan kontribusi perlu diuji sebagai ablation terpisah dan dicatat pada protokol, bukan diasumsikan sebagai bagian dari konfigurasi sekarang.

### 3.3.4. Tahap 4: Evaluasi dan Uji Statistik

Setelah sebuah konfigurasi selesai, hasil dievaluasi menggunakan metrik selama training dan evaluator standalone.

#### A. Evaluasi COCO Standar

RF-DETR mencatat metrik validasi per epoch dan menyimpan checkpoint terbaik sesuai callback/konfigurasi versi library yang dipakai. Early stopping dimatikan. Evaluator standalone juga menghitung COCO mAP@[0.50:0.95] dengan max detections 100 per gambar, mAP@50, mAP@75, dan mAR@500 secara terpisah.

#### B. Evaluasi RSNA Official

Evaluasi RSNA dilakukan menggunakan `new_train/evaluate.py` pada seluruh citra split yang diminta, termasuk gambar tanpa anotasi. Prosedurnya:

- **Langkah 1: Inferensi.** Muat checkpoint terbaik dan prediksi semua gambar validasi atau test.
- **Langkah 2: Kalibrasi validation.** Pilih confidence threshold yang memaksimalkan F1 pada IoU 0,50 menggunakan validation. Threshold yang sama diterapkan ke test; tidak ada kalibrasi dari test.
- **Langkah 3: Metrik.** Skor challenge RSNA utama menggunakan seluruh prediksi dan seluruh citra, dengan IoU 0,40--0,75. Skor setelah penerapan threshold, precision/recall/F1 pada IoU 0,50, serta false-positive rate citra negatif menjadi metrik operasional tambahan. Box tidak di-resize atau di-shrink secara manual.
- **Langkah 4: Artefak.** Simpan JSON metrik dan prediksi per gambar, termasuk threshold validation dan jumlah/proporsi citra negatif yang memiliki false positive.

#### C. Uji Signifikansi Statistik

Analisis utama membandingkan baseline RF-DETR dan continual-SSL pada fraksi sama, split sama, dan seed berpasangan. Hasil ViT supervised dilaporkan sebagai pembanding tambahan. Training dengan satu seed hanya mendukung kesimpulan deskriptif. Jika sumber daya memungkinkan, ulangi run dengan beberapa seed, laporkan rerata dan simpangan/interval antar-run; bootstrap citra hanya mengukur ketidakpastian sampel evaluasi, bukan variasi training. Studi reproduksibilitas pada medical imaging menunjukkan bahwa variasi antar-run perlu diperhitungkan (Bosma et al., 2024). Kode pipeline saat ini menyimpan metrik tetapi belum otomatis menjalankan uji signifikansi multi-seed.

### 3.3.5. Tahap 5: Analisis dan Visualisasi

Tahap akhir meliputi analisis komprehensif dan visualisasi hasil eksperimen, mencakup:

1. **Kurva training/validation.** Tampilkan loss dan metrik validasi per epoch yang tersedia pada metrics CSV.
2. **Tabel perbandingan.** Gabungkan hasil JSON standalone untuk RSNA/COCO dan ketiga mode/fraksi.
3. **Kurva data-efficiency.** Plot test RSNA mAP terhadap fraksi setelah pemilihan checkpoint/threshold hanya dengan validation.
4. **Contoh deteksi dan kesalahan.** Visualisasikan TP, FP, FN, dan citra negatif pada split validation/test yang sesuai.
5. **Ketidakpastian.** Sajikan variasi antar-seed apabila replikasi telah dijalankan; jangan melabeli hasil single-seed sebagai signifikan secara statistik.

## 3.4. Desain Eksperimen

Eksperimen dirancang agar baseline dan continual-SSL memakai split, fraksi, arsitektur detektor, dan setelan fine-tuning yang sama. Hubungan variabel ditunjukkan pada Gambar III-4. Supervised ViT diperlakukan sebagai pembanding tambahan karena pemetaan checkpoint sumbernya berbeda.

> **[Deskripsi Gambar]:** Gambar menampilkan sumber inisialisasi (baseline, continual-SSL, supervised ViT) dan fraksi data train 25%, 50%, 75%, 100% sebagai variabel eksperimen. Metrik RSNA mAP menjadi keluaran utama; COCO mAP, precision, recall, dan F1 menjadi keluaran tambahan. Split, konfigurasi fine-tuning, serta seed dicatat/dikendalikan.
> **Gambar III-4. Diagram hubungan variabel eksperimen**

Definisi variabel dalam eksperimen ini adalah sebagai berikut:

- **Variabel independen:** Konfigurasi backbone (SSL domain-spesifik, DINOv2 original, ViT supervised).
- **Variabel moderator:** Volume data pelatihan (fraksi $25\%$, $50\%$, $75\%$, $100\%$).
- **Variabel dependen:** Performa deteksi yang diukur melalui RSNA mAP, COCO mAP, precision, recall, dan F1-score.
- **Variabel terkontrol:** Arsitektur detektor (RF-DETR Small), arsitektur backbone (ViT-S), seluruh hyperparameter pelatihan, pembagian data, augmentasi, dan random seed.

Kombinasi tiga inisialisasi dan empat fraksi menghasilkan 12 konfigurasi per seed, dirincikan pada Tabel III-5.

**Tabel III-5. Rincian 12 Konfigurasi Eksperimen**

| No  | ID Eksperimen | Konfigurasi Backbone         | Strategi Pre-Training           | Fraksi Data |
| :-- | :------------ | :--------------------------- | :------------------------------ | :---------- |
| 1   | baseline-25   | RF-DETR default              | Inisialisasi bawaan              | $25\%$      |
| 2   | baseline-50   | RF-DETR default              | Inisialisasi bawaan              | $50\%$      |
| 3   | baseline-75   | RF-DETR default              | Inisialisasi bawaan              | $75\%$      |
| 4   | baseline-100  | RF-DETR default              | Inisialisasi bawaan              | $100\%$     |
| 5   | ssl-25        | RF-DETR + backbone SSL P16   | Continual self-supervised CXR    | $25\%$      |
| 6   | ssl-50        | RF-DETR + backbone SSL P16   | Continual self-supervised CXR    | $50\%$      |
| 7   | ssl-75        | RF-DETR + backbone SSL P16   | Continual self-supervised CXR    | $75\%$      |
| 8   | ssl-100       | RF-DETR + backbone SSL P16   | Continual self-supervised CXR    | $100\%$     |
| 9   | supervised-25 | RF-DETR + ViT-S/16 timm      | ImageNet-21k/1k supervised       | $25\%$      |
| 10  | supervised-50| RF-DETR + ViT-S/16 timm      | ImageNet-21k/1k supervised       | $50\%$      |
| 11  | supervised-75| RF-DETR + ViT-S/16 timm      | ImageNet-21k/1k supervised       | $75\%$      |
| 12  | supervised-100| RF-DETR + ViT-S/16 timm     | ImageNet-21k/1k supervised       | $100\%$     |

Baseline dan SSL memakai RF-DETR Small sebagai detector dan backbone target yang sama; supervised menggunakan ViT-S/16 sumber yang bobotnya dipetakan ke backbone RF-DETR. Oleh sebab itu, baseline-vs-SSL adalah pasangan inferensi utama yang paling terkontrol. Tidak boleh menyatakan perbedaan seluruh tiga mode semata-mata disebabkan oleh objective pretraining atau mengklaim atribusi kausal tanpa replikasi dan analisis lebih lanjut.

## 3.5. Perangkat dan Lingkungan Penelitian

Seluruh eksperimen dijalankan pada platform Kaggle Notebooks yang menyediakan akses GPU secara gratis dengan kuota waktu terbatas. Spesifikasi perangkat keras dan perangkat lunak yang digunakan ditunjukkan pada Tabel III-6.

**Tabel III-6. Spesifikasi Perangkat Penelitian**

| Komponen                | Spesifikasi                               |
| :---------------------- | :---------------------------------------- |
| **Perangkat Keras**     |                                           |
| Platform komputasi      | Kaggle Notebooks                          |
| GPU                     | Dua GPU Kaggle yang tersedia pada run (contoh eksperimen: T4 x2); catat dari `nvidia-smi` |
| RAM/storage             | Catat nilai aktual pada versi notebook; kelola batas output Kaggle dan sisakan ruang untuk checkpoint |
| **Perangkat Lunak**     |                                           |
| Sistem operasi          | Linux (Ubuntu, Kaggle environment)        |
| Bahasa pemrograman      | Versi Python dari image Kaggle; dicatat di `run_config.json` |
| Framework deep learning | PyTorch dan PyTorch Lightning versi environment |
| Library deteksi         | RF-DETR versi yang tercatat pada run |
| Evaluasi deteksi        | `faster_coco_eval` atau fallback COCO API yang tersedia |
| Pelacakan eksperimen    | Weights & Biases melalui CoreWeave Forge |
| Manajemen bobot         | `timm` untuk sumber ViT supervised |
| Version control         | Git, GitHub                               |

Kaggle dipilih karena dataset dan checkpoint dapat dipasang sebagai input notebook dan training dapat dilanjutkan dari output versi sebelumnya. Simpan commit kode, dependency versions, GPU aktual, dan status resume per run. Jangan menulis spesifikasi GPU/RAM/storage sebagai permanen karena resource yang diberikan dapat berubah.

## 3.6. Manajemen Proyek Penelitian

Penjadwalan penelitian disusun dalam enam tahap kegiatan dengan estimasi durasi total $14$ minggu. Jadwal pelaksanaan ditunjukkan pada Tabel III-7.

**Tabel III-7. Jadwal Pelaksanaan Penelitian**

| No  | Kegiatan                           |    Mg 1–2    |     Mg 3     |   Mg 4–10    |    Mg 11     |   Mg 12–13   |    Mg 14     |
| :-- | :--------------------------------- | :----------: | :----------: | :----------: | :----------: | :----------: | :----------: |
| 1   | Studi literatur dan persiapan data | $\checkmark$ |              |              |              |              |              |
| 2   | SSL pre-training domain-spesifik   |              | $\checkmark$ |              |              |              |              |
| 3   | Fine-tuning 12 eksperimen RF-DETR  |              |              | $\checkmark$ |              |              |              |
| 4   | Evaluasi RSNA dan uji statistik    |              |              |              | $\checkmark$ |              |              |
| 5   | Analisis hasil dan visualisasi     |              |              |              | $\checkmark$ |              |              |
| 6   | Penulisan laporan skripsi          |              |              |              |              | $\checkmark$ | $\checkmark$ |

Eksperimen tidak dijalankan sebagai satu proses panjang yang mengandalkan sesi interaktif. Setiap konfigurasi menargetkan 100 epoch, tetapi proses per sesi berhenti rapi di boundary checkpoint, paling lama 40 epoch atau 600 menit. Setelah Save & Run All selesai, output notebook yang mencakup `last.ckpt`, `progress.json`, manifest, log, dan konfigurasi dipasang kembali sebagai input untuk resume pada path yang sama. Jalankan satu mode/fraksi per notebook version; ukuran log/output harus dipantau agar tidak melampaui batas Kaggle yang berlaku saat eksperimen.

## 3.7. Kesimpulan

Metodologi ini membandingkan tiga inisialisasi RF-DETR pada 12 kombinasi mode-fraksi, dengan split dan manifest yang tetap. Perbandingan baseline dengan continual-SSL merupakan analisis utama yang lebih terkontrol; supervised ViT menjadi pembanding tambahan. Evaluasi melaporkan skor RSNA dan metrik COCO menggunakan validasi untuk seleksi serta test lokal untuk evaluasi akhir. Replikasi seed, keterbatasan asal checkpoint SSL, dan ketidakpastian hasil dilaporkan secara transparan; desain ini tidak mengklaim sebab-akibat jika replikasi yang memadai belum dilakukan.

---

# DAFTAR PUSTAKA

- Bosma, J. S., Peeters, D., Alves, N., Saha, A., Saghir, Z., Jacobs, C., & Huisman, H. (2024). Reproducibility of Training Deep Learning Models for Medical Image Analysis. _Proceedings of Machine Learning for Health (MIDL 2023)_, PMLR 227, 1269–1287. https://proceedings.mlr.press/v227/bosma24a.html
- Jin, C., Guo, Z., Lin, Y., Luo, L., & Chen, H. (2023). Label-Efficient Deep Learning in Medical Image Analysis: Challenges and Future Directions. _arXiv preprint_, arXiv:2303.12484. https://arxiv.org/abs/2303.12484
- Kim, T. S., Jang, G., Lee, S., & Kooi, T. (2022). Did You Get What You Paid For? Rethinking Annotation Cost of Deep Learning Based Computer Aided Detection in Chest Radiographs. _arXiv preprint_, arXiv:2209.15314. https://arxiv.org/abs/2209.15314
- Li, Z., Yang, L. T., Ren, B., Nie, X., Gao, Z., Tan, C., & Li, S. Z. (2024). MLIP: Enhancing Medical Visual Representation with Divergence Encoder and Knowledge-guided Contrastive Learning. _Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)_, 11704–11714. https://doi.org/10.1109/CVPR52733.2024.01112
- Ebouky, B., Chhatkuli, A., Malossi, C., Studer, C., Assaf, R., & Bartezzaghi, A. (2025). Enhancing Semantic Segmentation with Continual Self-Supervised Pre-training. https://arxiv.org/abs/2509.17816
- Feng, W., Young, S., & Xu, L. (2026). Efficient Chest X-ray Representation Learning via Semantic-Partitioned Contrastive Learning. In _arXiv preprint_. https://doi.org/10.48550/arXiv.2603.07113
- Hao, R., Wang, X., Du, X., Zhang, J., Liu, J., & Liu, L. (2022). End-to-End Deep Learning-Based Cells Detection in Microscopic Leucorrhea Images. _Microscopy and Microanalysis_. https://doi.org/10.1017/S1431927622000265
- Luo, Z., Rui, S., Tang, Z., Wang, G., & Wang, X. (2025). InvCoSS: Inversion-driven Continual Self-supervised Learning in Medical Multi-modal Image Pre-training. In _arXiv preprint_. https://arxiv.org/abs/2512.19213
- Lv, W., Zhao, Y., Chang, Q., Huang, K., Wang, G., & Liu, Y. (2024). RT-DETRv2: Improved Baseline with Bag-of-Freebies for Real-Time Detection Transformer. https://arxiv.org/abs/2407.17140
- Oquab, M., Darcet, T., Moutakanni, T., Vo, H. V., Szafraniec, M., Khalidov, V., Fernandez, P., Haziza, D., Massa, F., El-nouby, A., Assran, M., Ballas, N., Galuba, W., Howes, R., Huang, P., Li, S., Misra, I., Rabbat, M., Sharma, V., ... Bojanowski, P. (2024). DINOv2: Learning Robust Visual Features without Supervision. _Transactions on Machine Learning Research (TMLR)_. https://arxiv.org/abs/2304.07193
- RSNA. (n.d.). RSNA Pneumonia Detection Challenge: Evaluation. _Kaggle Competitions_. https://www.kaggle.com/competitions/rsna-pneumonia-detection-challenge/overview/evaluation
- Robinson, I., Robicheaux, P., Popov, M., Ramanan, D., & Peri, N. (2026). RF-DETR: Neural Architecture Search for Real-Time Detection Transformers. _International Conference on Learning Representations (ICLR 2026)_, 1–24. https://arxiv.org/abs/2511.09554
- Roth, M., Nowak, M. V., Krenzer, A., & Puppe, F. (2024). Domain-Adaptive Pre-training of Self-Supervised Foundation Models for Medical Image Classification in Gastrointestinal Endoscopy. https://arxiv.org/abs/2410.21302
- Shehzadi, T., Hashmi, K. A., Stricker, D., & Afzal, M. Z. (2023). Object Detection with Transformers: A Review. _arXiv preprint_, arXiv:2306.04670. https://arxiv.org/abs/2306.04670
- timm. (n.d.). `vit_small_patch16_224.augreg_in21k_ft_in1k` model card. _Hugging Face_. https://huggingface.co/timm/vit_small_patch16_224.augreg_in21k_ft_in1k
- World Health Organization. (2022). _Pneumonia in Children_. https://www.who.int/news-room/fact-sheets/detail/pneumonia
- Zhang, S. Z. (2023). _RSNA Pneumonia Detection Challenge (Processed Dataset)_. https://www.kaggle.com/datasets/stevezeyuzhang/rsna-pneumonia-detection-challenge
