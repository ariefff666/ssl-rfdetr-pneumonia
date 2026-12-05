# Evaluasi Dampak Continual Self-Supervised Pre-Training pada RF-DETR untuk Deteksi Opasitas Paru pada Berbagai Fraksi Data RSNA

**Diajukan Sebagai Syarat Untuk Menyelesaikan Pendidikan Program Strata-1 Pada Jurusan Teknik Informatika**

**Oleh:**  
Muhammad Arief Pratama  
09021182328020

**JURUSAN TEKNIK INFORMATIKA**  
**FAKULTAS ILMU KOMPUTER UNIVERSITAS SRIWIJAYA**  
**2026**

---

## ABSTRACT

Pneumonia remains one of the leading causes of mortality worldwide, and chest X-ray (CXR) is the primary imaging modality used to assess pulmonary opacities. Developing automated object detection systems for CXR requires expert bounding-box annotations that are expensive, time-consuming, and difficult to produce consistently due to subtle radiographic patterns and inter-observer variability. This study evaluates whether continual self-supervised pre-training on unlabeled CXR images improves the label efficiency and detection performance of RF-DETR Small across limited training data regimes. Three backbone initializations are compared under a controlled protocol: (1) default RF-DETR Small (DINOv2 pre-trained on natural images), (2) continual self-supervised pre-trained DINOv2 on CXR images (Patch-16), and (3) ImageNet-supervised ViT-S/16 mapped into the RF-DETR backbone as a supporting reference. All configurations are trained using the natural RSNA Stage 2 class distribution on four uniformly spaced, nested training fractions ($25\%$, $50\%$, $75\%$, and $100\%$) derived from a single fixed 80/10/10 stratified split. Evaluation uses the official RSNA Pneumonia Detection Challenge metric ($\text{mAP@[0.40:0.75]}$) as the primary clinical benchmark alongside standard COCO metrics ($\text{mAP@[0.50:0.95]}$, $\text{mAP@50}$, $\text{mAP@75}$, $\text{mAR@500}$) and operational metrics ($\text{F1@50}$, specificity, negative false-positive rate). Model checkpoints and confidence thresholds are selected exclusively on the validation split and frozen for final evaluation on the held-out local test split, supported by paired statistical significance tests (Wilcoxon signed-rank, McNemar's test, and bootstrap 95% confidence intervals).

**Keywords:** continual self-supervised pre-training, domain adaptation, label efficiency, vision transformer, RF-DETR, pneumonia detection, chest X-ray

---

## ABSTRAK

Pneumonia masih menjadi salah satu penyebab utama kematian di dunia, dengan rontgen dada (*chest X-ray*/CXR) sebagai modalitas pencitraan lini pertama untuk menilai opasitas paru. Pengembangan sistem deteksi objek otomatis pada CXR membutuhkan anotasi *bounding box* oleh tenaga ahli radiologi yang mahal, sulit dilakukan secara konsisten, dan memakan waktu lama. Penelitian ini mengevaluasi apakah *continual self-supervised pre-training* pada citra CXR tanpa label mampu meningkatkan efisiensi penggunaan sampel berlabel serta performa deteksi arsitektur RF-DETR Small. Tiga konfigurasi inisialisasi *backbone* dibandingkan pada protokol yang terkontrol: (1) RF-DETR Small bawaan (DINOv2 *pre-trained* citra natural), (2) *backbone* DINOv2 yang menjalani *continual self-supervised pre-training* pada citra CXR (Patch-16), serta (3) ViT-S/16 *supervised* ImageNet yang dipetakan ke *backbone* RF-DETR sebagai pembanding pendukung. Ketiganya dilatih mempertahankan distribusi kelas natural RSNA Stage 2 pada empat fraksi data latih bertingkat berpola seragam ($25\%$, $50\%$, $75\%$, dan $100\%$) dari satu pembagian terstratifikasi tetap 80/10/10. Evaluasi menggunakan metrik resmi RSNA Pneumonia Detection Challenge ($\text{mAP@[0.40:0.75]}$) sebagai acuan utama bersama metrik standar COCO ($\text{mAP@[0.50:0.95]}$, $\text{mAP@50}$, $\text{mAP@75}$, $\text{mAR@500}$) serta metrik operasional ($\text{F1@50}$, spesifisitas, dan tingkat *false positive* citra negatif). Seleksi *checkpoint* dan kalibrasi ambang *confidence* hanya dilakukan pada data validasi lalu dibekukan untuk evaluasi akhir pada data uji lokal, dilengkapi uji signifikansi statistik berpasangan (*Wilcoxon signed-rank*, *McNemar*, dan *bootstrap* 95% CI).

**Kata kunci:** *continual self-supervised pre-training*, adaptasi domain, efisiensi data, *vision transformer*, RF-DETR, deteksi pneumonia, *chest X-ray*

---

# BAB I PENDAHULUAN

## 1.1. Pendahuluan

Bab ini menguraikan latar belakang permasalahan yang mendasari penelitian, rumusan masalah, hipotesis, tujuan, manfaat, batasan masalah, sistematika penulisan, serta kesimpulan bab pendahuluan.

## 1.2. Latar Belakang Masalah

Pneumonia merupakan infeksi akut pada parenkim paru yang menyebabkan kantung udara (*alveoli*) terisi cairan atau nanah sehingga mengganggu pertukaran oksigen. World Health Organization (2022) melaporkan pneumonia sebagai penyebab kematian infeksius terbesar pada anak di bawah lima tahun di seluruh dunia, dengan estimasi $740.180$ kematian balita pada tahun 2019 atau sekitar $14\%$ dari total kematian balita global. Pemeriksaan rontgen dada (*chest X-ray*/CXR) menjadi modalitas pencitraan lini pertama untuk mendeteksi temuan pneumonia karena ketersediaannya luas, biaya terjangkau, dan dosis radiasi rendah. Namun, interpretasi manual citra CXR menghadapi beban kerja radiolog yang tinggi serta variabilitas antar-pengamat (*inter-observer variability*) akibat pola opasitas paru yang samar dan bertumpang tindih dengan struktur anatomi toraks (Alapat et al., 2022). Kondisi ini mendorong pengembangan sistem *Computer-Aided Detection* (CAD) berbasis *deep learning* sebagai alat bantu analisis untuk mendeteksi sekaligus melokalisasi area *Lung Opacity* secara cepat dan konsisten.

Meskipun sistem deteksi objek berbasis *deep learning* menunjukkan potensi besar, kendala utama pengembangannya pada citra medis terletak pada ketergantungan terhadap data berlabel berskala besar. Berbeda dari klasifikasi citra yang hanya membutuhkan label tingkat gambar, deteksi objek memerlukan anotasi kotak pembatas (*bounding box*) yang presisi pada setiap area patologi. Pembuatan anotasi lokasi tersebut sangat mahal, sulit karena batas opasitas paru sering kali kabur, dan menyita waktu dokter spesialis radiologi; studi biaya anotasi CAD radiografi dada menegaskan bahwa kuantitas, kualitas, dan tingkat granularitas anotasi secara langsung menentukan besarnya biaya pengembangan sekaligus performa model (Kim et al., 2022). Oleh karena itu, pendekatan yang mampu **mengurangi kebutuhan jumlah sampel berlabel (*label efficiency*)** sekaligus **menekan biaya dan waktu anotasi ahli** menjadi urgensi penting dalam riset deteksi pneumonia berbasis citra medis (Jin et al., 2023).

Salah satu strategi menjanjikan untuk mengatasi keterbatasan data berlabel adalah *Self-Supervised Learning* (SSL), yang memanfaatkan citra medis tanpa label untuk membentuk representasi visual yang kaya sebelum tahap *fine-tuning* terawasi (Jin et al., 2023). Di sisi arsitektur deteksi objek, paradigma *Detection Transformer* (DETR) menyederhanakan deteksi menjadi prediksi himpunan langsung (*direct set prediction*) tanpa *anchor boxes* maupun *Non-Maximum Suppression* (NMS), sehingga mampu menangkap konteks spasial global melalui mekanisme *self-attention* (Shehzadi et al., 2023). Evolusi detektor *transformer real-time* seperti RT-DETRv2 (Lv et al., 2024) dan RF-DETR (Robinson et al., 2026) membawa akurasi tinggi dengan efisiensi komputasi yang baik. Secara khusus, RF-DETR menggunakan *backbone* Vision Transformer DINOv2 yang dilatih secara *self-supervised* pada $142$ juta citra natural (Oquab et al., 2024).

Akan tetapi, terdapat kesenjangan domain (*domain gap*) antara citra natural yang digunakan pada *pre-training* awal DINOv2 dengan karakteristik visual citra CXR yang berskala abu-abu (*grayscale*), berproyeksi dua dimensi, dan memiliki kontras patologi yang halus. Penelitian *domain-adaptive continual self-supervised pre-training* menunjukkan bahwa melanjutkan pelatihan SSL pada citra medis tanpa label dapat mempersempit kesenjangan domain tersebut, sebagaimana dibuktikan pada model fondasi radiografi RAD-DINO berbasis DINOv2 (Pérez-García et al., 2025), adaptasi citra endoskopi (Roth et al., 2024), serta segmentasi medis dengan data terbatas (Ebouky et al., 2025). Meski demikian, efektivitas *continual* SSL pada *backbone* RF-DETR untuk tugas deteksi *Lung Opacity* pada distribusi data natural RSNA—terutama seberapa besar pengurangan sampel berlabel yang dapat dicapai—masih perlu diuji secara empiris.

Berdasarkan permasalahan tersebut, penelitian ini mengevaluasi dampak *continual self-supervised pre-training* CXR pada *backbone* RF-DETR Small untuk deteksi *Lung Opacity* pada dataset RSNA Pneumonia Detection Challenge. Evaluasi dilakukan secara terkontrol dengan membandingkan inisialisasi bawaan RF-DETR (*baseline*), *backbone* hasil *continual* SSL CXR, serta pembanding pendukung berupa ViT-S/16 *supervised* ImageNet pada empat fraksi data latih bertingkat berpola seragam ($25\%$, $50\%$, $75\%$, dan $100\%$). Seluruh eksperimen menggunakan satu manifest pembagian data tetap dengan mempertahankan distribusi kelas natural (positif dan negatif), sehingga efisiensi penggunaan sampel dan besarnya dampak adaptasi domain dapat diukur secara objektif dan dapat direproduksi.

## 1.3. Rumusan Masalah

Ketergantungan detektor objek modern terhadap anotasi *bounding box* radiolog yang mahal dan terbatas, disertai adanya kesenjangan domain antara *pre-training* citra natural pada *backbone* DINOv2 RF-DETR dengan karakteristik citra CXR, menimbulkan pertanyaan empiris mengenai sejauh mana *continual* SSL CXR mampu meningkatkan performa deteksi dan efisiensi jumlah sampel berlabel.

Berdasarkan uraian tersebut, pertanyaan penelitian yang diajukan adalah:

1. Bagaimana perubahan performa deteksi *Lung Opacity* pada model RF-DETR Small setelah *backbone*-nya menjalani *continual self-supervised pre-training* pada citra CXR dibandingkan inisialisasi bawaan RF-DETR?
2. Bagaimana perbandingan performa inisialisasi *continual* SSL CXR terhadap inisialisasi *backbone* ViT-S/16 *supervised* ImageNet yang dipetakan ke RF-DETR?
3. Bagaimana pola perubahan performa deteksi pada masing-masing inisialisasi *backbone* terhadap variasi fraksi data latih berpola seragam ($25\%$, $50\%$, $75\%$, dan $100\%$)?
4. Apakah perbedaan performa antar konfigurasi *backbone* pada evaluasi data uji bersifat signifikan secara statistik?

## 1.4. Hipotesis Penelitian

Hipotesis penelitian dirumuskan secara dua arah dan objektif agar hasil eksperimen diukur tanpa prasangka keunggulan metode tertentu:

- **Hipotesis Utama ($H_1$):** Terdapat perbedaan skor deteksi resmi RSNA ($\text{mAP@[0.40:0.75]}$) yang signifikan antara RF-DETR Small dengan *backbone continual* SSL CXR dibandingkan *baseline* RF-DETR Small bawaan pada fraksi data yang sama ($H_0: \mu_{\text{SSL}} = \mu_{\text{baseline}}$; $H_1: \mu_{\text{SSL}} \neq \mu_{\text{baseline}}$).
- **Hipotesis Pembanding Pendukung ($H_2$):** Terdapat perbedaan skor deteksi antara inisialisasi *continual* SSL CXR dan inisialisasi ViT-S/16 *supervised* ImageNet pada fraksi data yang sama, yang ditafsirkan dengan memperhatikan perbedaan pemetaan bobot *checkpoint*.
- **Hipotesis Efisiensi Data ($H_3$):** Pola peningkatan performa terhadap penambahan fraksi data latih ($25\% \rightarrow 50\% \rightarrow 75\% \rightarrow 100\%$) berbeda antar inisialisasi *backbone*, khususnya pada kondisi jumlah data berlabel yang lebih sedikit.

## 1.5. Tujuan Penelitian

Sejalan dengan permasalahan yang telah dirumuskan, penelitian ini dilaksanakan untuk mencapai sasaran berikut:

1. Mengimplementasikan *pipeline* adaptasi domain berbasis *continual self-supervised pre-training* (DINOv2 Patch-16) pada citra CXR serta mengintegrasikan bobot *backbone*-nya ke dalam arsitektur RF-DETR Small.
2. Mengevaluasi dan membandingkan kinerja lokalisasi *Lung Opacity* antara tiga strategi inisialisasi *backbone* (bawaan RF-DETR, *continual* SSL CXR, dan ViT-S/16 *supervised* ImageNet) menggunakan metrik resmi RSNA dan metrik standar COCO.
3. Memetakan kurva efisiensi data (*learning curve*) pada interval fraksi data latih berjarak seragam ($25\%$, $50\%$, $75\%$, dan $100\%$) guna mengkaji potensi pengurangan kebutuhan sampel berlabel.
4. Memvalidasi signifikansi perbedaan kinerja antar model pada data uji menggunakan uji statistik berpasangan (*Wilcoxon signed-rank*, *McNemar*, dan *bootstrap* 95% *confidence interval*).

## 1.6. Manfaat Penelitian

1. **Kontribusi Ilmiah.** Menyediakan bukti empiris terkontrol mengenai dampak *continual self-supervised pre-training* domain CXR pada detektor berbasis *Vision Transformer* (RF-DETR) pada distribusi kelas natural.
2. **Kontribusi Praktis.** Menghasilkan *pipeline* pelatihan, evaluasi resmi RSNA, dan analisis yang dapat direplikasi untuk mendukung pengembangan sistem CAD yang lebih hemat anotasi pada radiografi dada maupun modalitas citra medis lain.
3. **Kontribusi Metodologis.** Menyediakan protokol pembagian data tetap berbasis manifest SHA-256, fraksi latih bertingkat berpola seragam, serta pemisahan ketat antara kalibrasi ambang validasi dan evaluasi data uji.

## 1.7. Batasan Masalah

1. Dataset yang digunakan adalah data berlabel RSNA Pneumonia Detection Challenge Stage 2 sebanyak $26.684$ citra CXR yang telah dikonversi ke format PNG (Zhang, 2023). Karena anotasi data uji resmi kompetisi bersifat privat, evaluasi akhir dilakukan pada *holdout test split* lokal ($10\%$) dari data berlabel.
2. Arsitektur detektor yang digunakan adalah RF-DETR Small (*backbone* ViT-S Patch-16, resolusi input $512 \times 512$, satu kelas target `Lung Opacity`).
3. Distribusi kelas dipertahankan dalam kondisi **natural** (tanpa *balanced sampling* 1:1) agar mencerminkan prevalensi sesungguhnya pada dataset RSNA ($\sim 22,5\%$ positif, $\sim 77,5\%$ negatif) dan mengevaluasi dampak *false positive* pada citra negatif secara realistis.
4. Bobot *supervised* pembanding menggunakan `timm/vit_small_patch16_224.augreg_in21k_ft_in1k` yang dipetakan ke struktur *backbone* RF-DETR dengan *QKV splitting* dan interpolasi *positional embedding bicubic*.
5. Metrik evaluasi utama adalah RSNA Official $\text{mAP@[0.40:0.75]}$, dilengkapi metrik standar COCO ($\text{mAP@[0.50:0.95]}$, $\text{mAP@50}$, $\text{mAP@75}$, $\text{mAR@500}$) serta $\text{F1@50}$ dan tingkat *false positive* citra negatif.
6. Seluruh eksperimen dijalankan pada platform Kaggle Notebooks (GPU NVIDIA Tesla T4 $\times 2$, $16\text{ GB}$ VRAM per GPU) dengan mekanisme *early stopping* dan *checkpoint resume*.
7. Penelitian berfokus pada deteksi *bounding box* kelas tunggal (*Lung Opacity*) dan tidak mencakup klasifikasi subtipe etiologi pneumonia maupun segmentasi paru.

## 1.8. Sistematika Penulisan

- **BAB I. PENDAHULUAN:** Menguraikan latar belakang, urgensi efisiensi sampel dan anotasi, rumusan masalah, hipotesis, tujuan, manfaat, batasan masalah, sistematika penulisan, dan kesimpulan bab.
- **BAB II. KAJIAN LITERATUR:** Membahas konsep citra medis dan radiografi toraks, pneumonia, evolusi deteksi objek hingga DETR dan RF-DETR, *Vision Transformer*, DINOv2 dan *continual* SSL, *transfer learning*, metrik evaluasi RSNA dan COCO, uji signifikansi statistik, serta tinjauan penelitian terdahulu yang relevan.
- **BAB III. METODOLOGI PENELITIAN:** Menjelaskan sumber dan persiapan data tetap, audit *checkpoint* SSL, protokol *fine-tuning* RF-DETR dengan *early stopping*, evaluasi RSNA dan COCO, desain $12$ konfigurasi eksperimen, perangkat penelitian, serta jadwal pelaksanaan.

## 1.9. Kesimpulan

Tingginya bahaya pneumonia, kompleksitas interpretasi manual CXR, serta mahalnya biaya dan waktu anotasi *bounding box* oleh tenaga ahli melatarbelakangi perlunya evaluasi metode pembelajaran hemat-label. Penelitian ini menguji pengaruh *continual* SSL CXR pada RF-DETR Small secara objektif pada empat fraksi data berpola seragam ($25\%$, $50\%$, $75\%$, $100\%$) dengan protokol pembagian data tetap dan evaluasi terpisah antara validasi dan uji.

---

# BAB II KAJIAN LITERATUR

## 2.1. Pendahuluan

Bab ini menyajikan landasan teori yang mendasari penelitian, meliputi konsep citra medis dan radiografi toraks, pneumonia, deteksi objek hingga *Detection Transformer* dan RF-DETR, *Vision Transformer*, *self-supervised learning* (DINOv2) dan *continual pre-training*, *transfer learning*, metrik evaluasi deteksi objek, uji signifikansi statistik, serta tinjauan penelitian terdahulu yang relevan.

## 2.2. Landasan Teori

### 2.2.1. Citra Medis dan Radiografi Toraks (*Chest X-Ray*)

Citra medis adalah representasi visual struktur anatomi dan kondisi fisiologis tubuh manusia yang dihasilkan oleh perangkat pencitraan klinis untuk membantu proses skrining, diagnosis, perencanaan terapi, dan pemantauan penyakit (Shamshad et al., 2023). Berbagai modalitas pencitraan medis umum digunakan di fasilitas kesehatan, antara lain radiografi sinar-X (*X-ray*), *Computed Tomography* (CT), *Magnetic Resonance Imaging* (MRI), dan ultrasonografi (USG). Masing-masing modalitas memiliki karakteristik resolusi spasial, kontras jaringan, biaya pemeriksaan, serta tingkat paparan radiasi yang berbeda.

Dibandingkan dengan citra natural pada tugas *computer vision* umum, citra medis memiliki karakteristik unik yang menantang pemodelan *deep learning* (Jin et al., 2023; Shamshad et al., 2023):

1. **Modalitas *grayscale* dan rentang intensitas sempit.** Citra radiografi umumnya hanya memiliki satu kanal intensitas (atenuasi sinar-X), bukan informasi warna RGB, sehingga pembedaan jaringan normal dan patologis sangat bergantung pada tekstur halus dan gradien kontras lokal.
2. **Proyeksi dua dimensi dengan tumpang tindih anatomi.** Pada *chest X-ray* (CXR), seluruh struktur tiga dimensi rongga dada—meliputi tulang rusuk, klavikula, jantung, pembuluh darah besar, diafragma, dan jaringan paru—diproyeksikan ke satu bidang 2D sehingga bayangan patologi dapat tersamarkan oleh struktur anatomi normal.
3. **Batas patologi yang samar dan variatif.** Tidak seperti objek sehari-hari (mobil atau manusia) yang memiliki tepi geometris tegas, kelainan radiologis seperti opasitas paru sering memiliki tepi difus tanpa batas pasti.
4. **Ketidakseimbangan kelas dan mahalnya anotasi ahli.** Dalam praktik klinis, mayoritas pemeriksaan tidak menunjukkan patologi target, sementara pelabelan lokasi (*bounding box* atau *mask*) wajib dilakukan oleh dokter spesialis radiologi sehingga memakan biaya tinggi dan waktu yang lama (Kim et al., 2022).

### 2.2.2. Pneumonia dan Tantangan Deteksi pada CXR

Pneumonia merupakan infeksi peradangan akut pada jaringan parenkim paru yang menyebabkan alveoli terisi cairan atau eksudat sehingga memicu gejala demam, batuk, dan sesak napas (World Health Organization, 2022). Pada citra CXR, kecurigaan pneumonia umumnya tampak sebagai area *Lung Opacity* (peningkatan densitas putih) atau konsolidasi pada lapangan paru. Namun, temuan opasitas tidak secara eksklusif dimiliki oleh pneumonia karena dapat pula disebabkan oleh efusi pleura, edema paru, atelektasis, atau massa paru (Alapat et al., 2022).

Kombinasi batas opasitas yang tidak tegas, perbedaan kualitas paparan alat rontgen, dan tumpang tindih anatomi menyebabkan tingginya variabilitas antar-pengamat (*inter-observer variability*) dalam pembacaan CXR secara manual (Alapat et al., 2022). Dalam pengembangan sistem *Computer-Aided Detection* (CAD) berbasis *object detection*, model dilatih untuk memprediksi lokasi *bounding box* area *Lung Opacity* sebagai penunjang keputusan radiolog, bukan pengganti diagnosis klinis. Gambar II-1 mengilustrasikan perbandingan citra CXR normal dan CXR dengan anotasi *Lung Opacity*.

> **[Deskripsi Gambar]:** Gambar menampilkan dua buah citra rontgen dada (*Chest X-ray*/CXR) secara berdampingan. Citra di sebelah kiri menunjukkan kondisi paru-paru normal yang bersih dengan keterangan *"Tidak ditemukan opasitas pada parenkim paru"*. Citra di sebelah kanan menunjukkan kondisi paru-paru dengan temuan pneumonia bertanda *bounding box* merah berlabel *"Lung Opacity"* pada area konsolidasi paru.  
> **Gambar II-1. Contoh Citra CXR Normal (kiri) dan CXR dengan Temuan *Lung Opacity* (kanan).**

### 2.2.3. *Object Detection* dalam *Computer Vision*

Deteksi objek (*object detection*) bertujuan mengenali kategori sekaligus menentukan lokasi spasial objek pada citra dalam bentuk *bounding box*. Pendekatan deteksi objek modern secara garis besar terbagi menjadi tiga kelompok arsitektur utama sebagaimana dirangkum oleh Shehzadi et al. (2023):

1. **Detektor Dua Tahap (*Two-Stage Detectors*).** Memisahkan proses menjadi pembangkitan kandidat wilayah (*region proposal*) diikuti klasifikasi dan regresi kotak pembatas, seperti keluarga Faster R-CNN. Pendekatan ini unggul dalam ketelitian lokalisasi tetapi cenderung lebih lambat.
2. **Detektor Satu Tahap (*One-Stage Detectors*).** Memprediksi kelas dan koordinat kotak pembatas secara langsung dalam satu *forward pass*, seperti keluarga YOLO dan detektor *anchor-free* modern (Wu et al., 2024). Pendekatan ini menawarkan kecepatan inferensi tinggi untuk aplikasi *real-time*.
3. **Detektor Berbasis *Transformer*.** Memanfaatkan mekanisme *self-attention* untuk memodelkan dependensi spasial global dan memprediksi himpunan objek secara *end-to-end* tanpa *anchor boxes* maupun *Non-Maximum Suppression* (NMS) (Shehzadi et al., 2023).

**Tabel II-1. Perbandingan Konseptual Generasi Arsitektur Deteksi Objek**

| Karakteristik         | Dua Tahap (Faster R-CNN) | Satu Tahap (YOLO / Anchor-Free) | Transformer (DETR / RF-DETR) |
| :-------------------- | :----------------------- | :------------------------------ | :--------------------------- |
| Mekanisme deteksi     | Proposal + Klasifikasi   | Prediksi langsung (*one-stage*) | *Direct set prediction*      |
| *Anchor boxes*        | Ya                       | Ya / Opsional (*anchor-free*)   | Tidak                        |
| *Post-processing* NMS | Ya                       | Ya                              | Tidak                        |
| Konteks spasial       | Lokal (konvolusi)        | Lokal (konvolusi)               | Global (*self-attention*)    |
| Kecepatan inferensi   | Relatif lambat           | Cepat (*real-time*)             | Cepat pada varian *real-time* |

### 2.2.4. *Detection Transformer* (DETR)

*Detection Transformer* (DETR) memformulasikan deteksi objek sebagai masalah prediksi himpunan langsung (*direct set prediction*) menggunakan arsitektur *encoder-decoder transformer* dan *bipartite matching loss* berbasis algoritma Hungarian (Shehzadi et al., 2023). Tiga komponen utamanya adalah:

1. ***Backbone* Ekstraktor Fitur.** Mengubah citra input menjadi peta fitur (*feature maps*) berdimensi spasial lebih ringkas.
2. ***Transformer Encoder-Decoder*.** *Encoder* memproses fitur yang dilengkapi *positional encoding* melalui *multi-head self-attention* untuk menangkap relasi global, sedangkan *decoder* memanfaatkan *learnable object queries* melalui *cross-attention* untuk menghasilkan prediksi kelas dan kotak pembatas.
3. ***Bipartite Matching Loss*.** Memasangkan setiap prediksi dengan *ground truth* secara satu-ke-satu (*one-to-one*) sehingga meniadakan duplikasi kotak dan kebutuhan NMS.

Perkembangan lanjutan seperti mekanisme *deformable multi-scale attention* dan arsitektur *real-time* RT-DETRv2 (Lv et al., 2024) mengatasi konvergensi lambat serta biaya komputasi kuadratik pada DETR awal dengan memfokuskan *attention* pada sejumlah kecil titik sampling di sekitar lokasi referensi (Shehzadi et al., 2023). Gambar II-2 menyajikan diagram konseptual prediksi himpunan pada detektor *transformer*.

> **[Deskripsi Gambar]:** Diagram blok alur kerja detektor berbasis *transformer* dari kiri ke kanan: citra input masuk ke *backbone* ekstraktor fitur, dilanjutkan ke *transformer encoder-decoder* dengan *object queries* untuk menghasilkan sekumpulan prediksi kotak pembatas dan kelas (termasuk kelas *no object* $\varnothing$), lalu dicocokkan satu-ke-satu dengan *ground truth* melalui *bipartite matching loss*.  
> **Gambar II-2. Diagram Konseptual Prediksi Himpunan pada Detektor *Transformer* (diadaptasi dari Shehzadi et al., 2023).**

### 2.2.5. RF-DETR

RF-DETR (*Roboflow Detection Transformer*) merupakan arsitektur deteksi objek *real-time* berbasis *transformer* yang mengintegrasikan *backbone Vision Transformer* DINOv2 dengan pencarian arsitektur berbasis *weight-sharing Neural Architecture Search* (NAS) (Robinson et al., 2026). Pada *benchmark* COCO, RF-DETR menjadi detektor *real-time* pertama yang melampaui $60$ AP (RF-DETR $2\times$Large mencapai $60,1$ $\text{AP}_{50:95}$), sementara varian ringan RF-DETR Small mencapai $51,9$ $\text{AP}_{50:95}$ dengan latensi rendah ($4,2\text{ ms}$) (Robinson et al., 2026).

Komponen utama RF-DETR meliputi:

- ***Backbone* DINOv2 ViT:** Mengekstraksi fitur *patch* berukuran $16 \times 16$ piksel dengan *windowed* dan *global self-attention* sejak tahap awal (Oquab et al., 2024).
- **Proyektor Multi-Skala & *Deformable Decoder*:** Memproyeksikan fitur *backbone* ke representasi multi-skala lalu memproses *object queries* melalui *deformable cross-attention* dengan *group DETR* selama pelatihan untuk mempercepat konvergensi.
- ***Query-Based Detection Head*:** Memprediksi koordinat *bounding box* dan probabilitas kelas secara *end-to-end* tanpa NMS.
- ***Weight-Sharing* NAS:** Memungkinkan penyesuaian resolusi dan kapasitas jaringan terhadap kurva Pareto akurasi-latensi tanpa melatih ulang *backbone* dari nol (Robinson et al., 2026).

Penelitian ini menggunakan varian **RF-DETR Small** (resolusi input $512 \times 512$, *backbone* ViT-S/16) karena keseimbangan antara kapasitas representasi dan efisiensi memori pada lingkungan GPU terbatas. Gambar II-3 dan Tabel II-2 merangkum arsitektur serta profil varian RF-DETR pada *benchmark* COCO.

> **[Deskripsi Gambar]:** Skema alur arsitektur RF-DETR mulai dari pemecahan *Image Patches* + *Positional Embeddings* menuju *ViT Backbone* (*Windowed* dan *Non-Windowed Encoder Layers*), dilanjutkan *Projector* multi-skala dan *Query Selection* menuju *Decoder* (*Self-Attention*, *Deformable Cross-Attention*, *FFN*), hingga *Detection Head* (*Class Head* dan *Box Head*).  
> **Gambar II-3. Skema Arsitektur RF-DETR (diadaptasi dari Robinson et al., 2026).**

**Tabel II-2. Profil Varian RF-DETR pada *Benchmark* COCO (Robinson et al., 2026)**

| Varian                 | Backbone | $\text{AP}_{50:95}$ (COCO) | Latensi (ms) | Parameter          |
| :--------------------- | :------- | :------------------------- | :----------- | :----------------- |
| RF-DETR Nano           | ViT-S    | $48,0$                     | $2,5$        | $\sim 10\text{M}$  |
| RF-DETR Small          | ViT-S    | $51,9$                     | $4,2$        | $\sim 25\text{M}$  |
| RF-DETR Base           | ViT-B    | $54,6$                     | $6,1$        | $\sim 86\text{M}$  |
| RF-DETR Large          | ViT-L    | $57,9$                     | $11,8$       | $\sim 300\text{M}$ |
| RF-DETR $2\times$Large | ViT-L    | $60,1$                     | $18,4$       | $\sim 300\text{M}$ |

### 2.2.6. *Vision Transformer* (ViT)

*Vision Transformer* (ViT) memproses citra dengan membaginya menjadi sekuens potongan (*patches*) berukuran tetap, memproyeksikan setiap *patch* secara linear ke ruang *embedding* berdimensi $D$, menambahkan token `[CLS]` serta *positional embedding*, lalu memproses seluruh token melalui tumpukan *Transformer Encoder* (*Multi-Head Self-Attention* dan *Feed-Forward Network*) (Shamshad et al., 2023). Untuk citra input $512 \times 512$ dengan *patch size* $16 \times 16$, dihasilkan $(512/16)^2 = 1.024$ token *patch*. Pada pencitraan medis, mekanisme *self-attention* global ViT bermanfaat untuk membandingkan simetri lapangan paru kiri-kanan dan memahami konteks anatomi toraks secara menyeluruh (Azad et al., 2024; Shamshad et al., 2023).

Penelitian ini menggunakan spesifikasi ViT-S (*Small*) dengan dimensi *embedding* $D = 384$, $6$ *attention heads*, kedalaman $12$ lapisan, dan *patch size* $16$. Sebagai pembanding *supervised*, digunakan bobot `vit_small_patch16_224.augreg_in21k_ft_in1k` dari *library* `timm` ($22,1$ juta parameter, dilatih *supervised* pada ImageNet-21K dan *fine-tuned* pada ImageNet-1K). Gambar II-4 mengilustrasikan alur kerja ViT.

> **[Deskripsi Gambar]:** Diagram arsitektur *Vision Transformer* (ViT): citra dipecah menjadi potongan *patches*, diproyeksikan secara linear, ditambahkan token `[CLS]` dan *positional embedding*, kemudian diproses oleh $L$ lapisan *Transformer Encoder* (*LayerNorm*, *Multi-Head Self-Attention* dengan koneksi residual, *LayerNorm*, dan *MLP* dengan koneksi residual).  
> **Gambar II-4. Diagram Konseptual Arsitektur *Vision Transformer* (diadaptasi dari Shamshad et al., 2023).**

### 2.2.7. *Self-Supervised Learning*, DINOv2, dan *Continual Pre-Training*

*Self-Supervised Learning* (SSL) melatih jaringan untuk mempelajari representasi visual tanpa anotasi manual dengan membangun sinyal supervisi dari struktur internal citra itu sendiri (Jin et al., 2023). Secara umum, metode SSL visual dikelompokkan menjadi tiga paradigma utama pada Tabel II-3.

**Tabel II-3. Paradigma Utama *Self-Supervised Learning* pada Citra Medis**

| Kategori                    | Mekanisme                                                                   | Contoh Studi Terkini                        |
| :-------------------------- | :-------------------------------------------------------------------------- | :------------------------------------------ |
| *Contrastive Learning*      | Memaksimalkan kemiripan pasangan positif dan memisahkan pasangan negatif    | MGCA (Wang et al., 2022); S-PCL (Feng et al., 2026) |
| *Self-Distillation*         | Jaringan *teacher* (EMA) memandu *student* lintas augmentasi tanpa sampel negatif | DINOv2 (Oquab et al., 2024); RAD-DINO (Pérez-García et al., 2025) |
| *Masked Image Modeling* (MIM) | Merekonstruksi *patch* citra yang disembunyikan (*masked*)                | Survei MIM citra medis (Jin et al., 2023)   |

DINOv2 (Oquab et al., 2024) merupakan kerangka kerja *self-distillation* skala besar yang dilatih pada dataset terkurasi LVD-142M ($142$ juta citra natural) menggunakan regularisasi KoLeo dan *Sinkhorn-Knopp centering* sehingga menghasilkan fitur visual serbaguna hingga tingkat *patch*. Gambar II-5 menampilkan mekanisme *teacher-student* pada DINOv2.

> **[Deskripsi Gambar]:** Diagram alir mekanisme *teacher-student* DINOv2: satu citra input $x$ menghasilkan dua augmentasi $x_1$ dan $x_2$; $x_1$ masuk ke jaringan *student* $g_{\theta_s}$, sedangkan $x_2$ masuk ke jaringan *teacher* $g_{\theta_t}$ (*stop-gradient*, bobot diperbarui via EMA dari *student*); kesamaan distribusi keduanya dioptimasi menggunakan *cross-entropy loss*.  
> **Gambar II-5. Mekanisme *Teacher-Student Self-Distillation* pada DINOv2 (diadaptasi dari Ebouky et al., 2025).**

***Continual Pre-Training* untuk Adaptasi Domain** adalah strategi melanjutkan pelatihan SSL dari model *pre-trained* citra natural (seperti DINOv2) menggunakan korpus citra domain target (CXR tanpa label) sebelum *fine-tuning* pada tugas hilir (Ebouky et al., 2025; Luo et al., 2025). Studi terbaru menunjukkan bahwa *domain-adaptive continual pre-training* berbasis ViT efektif menjembatani kesenjangan domain pada pencitraan medis—termasuk radiografi dada pada RAD-DINO (Pérez-García et al., 2025), endoskopi (Roth et al., 2024), dan segmentasi semantik hemat-label (Ebouky et al., 2025). Alur *continual pre-training* dalam penelitian ini ditunjukkan pada Gambar II-6.

> **[Deskripsi Gambar]:** Diagram vertikal empat tahap: (1) DINOv2 (*pre-trained* 142M citra natural) $\rightarrow$ *Continual SSL pre-training* pada citra CXR tanpa label $\rightarrow$ (2) DINOv2-CXR (*backbone* teradaptasi domain medis) $\rightarrow$ *Fine-tuning* RF-DETR dengan *bounding box* $\rightarrow$ (3) RF-DETR *fine-tuned* $\rightarrow$ (4) Model Deteksi *Lung Opacity*.  
> **Gambar II-6. Alur *Continual Self-Supervised Pre-Training* pada Penelitian.**

### 2.2.8. *Transfer Learning* dan *Fine-Tuning*

*Transfer learning* memindahkan representasi fitur hasil *pre-training* sebagai titik awal pelatihan pada tugas target guna mempercepat konvergensi dan mengurangi kebutuhan data berlabel (Jin et al., 2023). Strategi *fine-tuning* yang umum meliputi *full fine-tuning* (seluruh parameter diperbarui), *partial freezing* (lapisan awal dibekukan), dan *differential/layer-wise learning rate* (lapisan *backbone* menggunakan *learning rate* lebih kecil daripada *detection head* agar fitur *pre-trained* tetap terjaga sementara *head* beradaptasi lebih cepat). Penelitian ini menerapkan *full fine-tuning* dengan *differential learning rate* ($\text{lr}_{\text{encoder}} < \text{lr}_{\text{head}}$) disertai *Exponential Moving Average* (EMA) bobot dan *early stopping* untuk mencegah *overfitting* pada fraksi data terbatas.

### 2.2.9. Metrik Evaluasi Deteksi Objek

Evaluasi deteksi objek menggunakan tumpang tindih geometris *Intersection over Union* (IoU) antara kotak prediksi ($B_{\text{pred}}$) dan *ground truth* ($B_{\text{gt}}$):

$$\text{IoU} = \frac{\text{Area}(B_{\text{pred}} \cap B_{\text{gt}})}{\text{Area}(B_{\text{pred}} \cup B_{\text{gt}})}$$

Dari pencocokan *True Positive* (TP), *False Positive* (FP), dan *False Negative* (FN), dihitung $\text{Precision} = \frac{TP}{TP + FP}$, $\text{Recall} = \frac{TP}{TP + FN}$, dan $\text{F1-Score} = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$ (Rainio et al., 2024).

Terdapat dua protokol utama *Mean Average Precision* (mAP) yang digunakan secara komplementer pada penelitian ini agar dapat dibandingkan dengan literatur kompetisi RSNA maupun literatur deteksi objek umum:

1. **Metrik Resmi RSNA ($\text{mAP@[0.40:0.75]}$) — Metrik Utama:** Sesuai protokol resmi RSNA Pneumonia Detection Challenge (RSNA, Kaggle), kotak prediksi diurutkan berdasarkan *confidence* secara menurun lalu dicocokkan *greedy* pada $8$ ambang IoU ($t \in \{0,40; 0,45; 0,50; 0,55; 0,60; 0,65; 0,70; 0,75\}$). Skor per citra adalah rata-rata presisi pada kedelapan ambang tersebut:
   $$\text{AP}_{\text{citra}} = \frac{1}{8} \sum_{t \in \{0,40\dots 0,75\}} \frac{TP(t)}{TP(t) + FP(t) + FN(t)}$$
   Sesuai aturan resmi kompetisi: apabila citra tidak memiliki *ground truth* (citra negatif) namun model menghasilkan satu atau lebih prediksi (*false positive*), citra tersebut diberi skor $0,0$ dan **dimasukkan** dalam perhitungan rata-rata; sedangkan citra negatif tanpa prediksi (*true negative*) dikecualikan dari penyebut rata-rata resmi agar skor tidak terdistorsi oleh proporsi citra negatif yang dominan ($\sim 77,5\%$). Untuk transparansi klinis, penelitian ini turut melaporkan *Negative False Positive Rate*, *Specificity*, serta skor RSNA khusus citra positif (*RSNA positive-only*).
2. **Metrik Standar COCO ($\text{mAP@[0.50:0.95]}$, $\text{mAP@50}$, $\text{mAP@75}$, $\text{mAR@500}$) — Metrik Pelengkap:** Mengukur area di bawah kurva *precision-recall* pada $10$ ambang IoU ($0,50$ hingga $0,95$ interval $0,05$). Pelaporan metrik COCO (khususnya $\text{mAP@50}$ dan $\text{mAP@50:95}$) penting sebagai jembatan pembanding terhadap publikasi detektor modern seperti YOLO, Faster R-CNN, *anchor-free*, dan DETR (Shehzadi et al., 2023; Wu et al., 2024).

### 2.2.10. Uji Signifikansi Statistik

Untuk menguji apakah perbedaan performa antar dua konfigurasi model pada set uji yang sama bukan semata kebetulan statistik, digunakan tiga uji berpasangan non-parametrik yang direkomendasikan untuk evaluasi *machine learning* medis (Bosma et al., 2024; Rainio et al., 2024):

1. ***Wilcoxon Signed-Rank Test*:** Uji non-parametrik untuk membandingkan median selisih skor RSNA AP berpasangan per citra tanpa mengasumsikan distribusi normal ($\alpha = 0,05$).
2. ***McNemar's Test*:** Membandingkan proporsi keberhasilan deteksi biner berpasangan pada tabel kontingensi $2 \times 2$ dengan koreksi kontinuitas Yates ($\chi^2 = \frac{(|b - c| - 1)^2}{b + c}$).
3. ***Paired Bootstrap 95% Confidence Interval*:** Melakukan *resampling* dengan pengembalian sebanyak $1.000$ kali pada himpunan skor berpasangan untuk mengestimasi interval kepercayaan $95\%$ bagi selisih rata-rata $\Delta\text{mAP}$. Selain ketidakpastian sampel uji, interpretasi tetap memperhatikan potensi variasi antar-*seed* pelatihan sebagaimana ditekankan oleh Bosma et al. (2024).

## 2.3. Penelitian Lain yang Relevan

Bagian ini merangkum penelitian terdahulu dalam lima tahun terakhir ($2022\text{--}2026$) yang relevan dengan urgensi biaya anotasi, deteksi pneumonia pada dataset RSNA (baik detektor CNN, *anchor-free*, maupun *transformer*), adaptasi domain berbasis *continual* SSL, serta validasi reproduksibilitas. Ringkasan disajikan pada Tabel II-4.

**Tabel II-4. Ringkasan Penelitian Terdahulu yang Relevan (2022–2026)**

| No  | Penulis (Tahun)              | Fokus / Judul Penelitian                                                                                                        | Metode, Dataset & Metrik Utama                                                                                                                                             |
| :-- | :--------------------------- | :------------------------------------------------------------------------------------------------------------------------------ | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1   | Alapat et al. (2022)         | *A Review on Detection of Pneumonia in Chest X-Ray Images Using Neural Networks*                                                | Tinjauan sistematis sistem CAD pneumonia pada CXR (termasuk tantangan *inter-observer variability* dan tolok ukur RSNA Pneumonia Detection Challenge).                     |
| 2   | Kim et al. (2022)            | *Did You Get What You Paid For? Rethinking Annotation Cost of Deep Learning Based CAD in Chest Radiographs*                     | Analisis kuantitatif pengaruh kuantitas, kualitas, dan granularitas anotasi ahli terhadap biaya pengembangan serta performa CAD radiografi dada.                            |
| 3   | Wang et al. (2022)           | *Multi-Granularity Cross-Modal Alignment for Generalized Medical Visual Representation Learning* (MGCA, NeurIPS)                | *Pre-training* representasi CXR dievaluasi pada deteksi objek RSNA (ResNet-50-YOLOv3) fraksi $1\%$, $10\%$, $100\%$; mencapai RSNA mAP $12,9\% / 16,8\% / 24,9\%$ vs ImageNet $3,6\% / 8,0\% / 15,7\%$. |
| 4   | Jin et al. (2023)            | *Label-Efficient Deep Learning in Medical Image Analysis: Challenges and Future Directions*                                     | Tinjauan komprehensif SSL, *transfer learning*, dan strategi hemat-label untuk menekan ketergantungan anotasi pada pencitraan medis.                                       |
| 5   | Shamshad et al. (2023)       | *Transformers in Medical Imaging: A Survey* (*Medical Image Analysis*)                                                          | Tinjauan menyeluruh arsitektur ViT dan *transformer* pada pencitraan medis beserta perbandingannya terhadap CNN konvensional.                                              |
| 6   | Shehzadi et al. (2023)       | *Object Detection with Transformers: A Review*                                                                                  | Tinjauan komprehensif perkembangan detektor berbasis *transformer* (DETR, *deformable attention*, dan varian efisien) menggunakan metrik COCO mAP.                         |
| 7   | Bosma et al. (2024)          | *Reproducibility of Training Deep Learning Models for Medical Image Analysis* (MIDL / PMLR)                                     | Analisis sumber variabilitas dan pentingnya transparansi reproduksibilitas pelatihan model *deep learning* medis.                                                           |
| 8   | Li et al. (2024)             | *MLIP: Enhancing Medical Visual Representation with Divergence Encoder and Knowledge-Guided Contrastive Learning* (CVPR)        | Evaluasi deteksi objek RSNA (ResNet-50-YOLOv3) pada fraksi data $1\%$, $10\%$, dan $100\%$ menggunakan metrik RSNA mAP untuk mengukur efisiensi data.                      |
| 9   | Lv et al. (2024)             | *RT-DETRv2: Improved Baseline with Bag-of-Freebies for Real-Time Detection Transformer*                                         | Pengembangan detektor *transformer real-time* efisien pada *benchmark* COCO ($\text{AP}_{50:95}$).                                                                          |
| 10  | Oquab et al. (2024)          | *DINOv2: Learning Robust Visual Features without Supervision* (*TMLR*)                                                          | *Self-distillation* ViT pada $142$ juta citra natural (LVD-142M) menghasilkan fitur visual padat untuk berbagai tugas hilir.                                               |
| 11  | Rainio et al. (2024)         | *Evaluation Metrics and Statistical Tests for Machine Learning* (*Scientific Reports*)                                          | Panduan metodologis pemilihan metrik evaluasi dan uji signifikansi statistik (Wilcoxon, McNemar) pada studi *machine learning* medis.                                      |
| 12  | Roth et al. (2024)           | *Domain-Adaptive Pre-Training of Self-Supervised Foundation Models for Medical Image Classification*                            | *Continual domain-adaptive pre-training* model fondasi ViT berbasis SSL pada citra endoskopi medis; memotivasi uji adaptasi pada domain CXR.                               |
| 13  | Wu et al. (2024)             | *Pneumonia Detection Based on RSNA Dataset and Anchor-Free Deep Learning Detector* (*Scientific Reports*)                       | Detektor objek *anchor-free* pada data latih RSNA Stage 2, mencapai $\text{AP} = 51,5\%$ dengan metrik evaluasi berbasis IoU/COCO dibandingkan detektor *anchor-based*.    |
| 14  | Ebouky et al. (2025)         | *Enhancing Semantic Segmentation with Continual Self-Supervised Pre-Training*                                                   | Menunjukkan bahwa *continual* SSL pada domain target meningkatkan performa tugas padat (*dense prediction*) terutama saat data berlabel terbatas.                          |
| 15  | Luo et al. (2025)            | *InvCoSS: Inversion-Driven Continual Self-Supervised Learning in Medical Multi-Modal Image Pre-Training*                        | Kerangka kerja *continual* SSL medis untuk mengurangi *catastrophic forgetting* saat adaptasi domain.                                                                      |
| 16  | Pérez-García et al. (2025)   | *Exploring Scalable Medical Image Encoders Beyond Text Supervision* (RAD-DINO, *Nature Machine Intelligence*)                   | *Pre-training* unimodal DINOv2 khusus citra CXR; membuktikan SSL citra-saja kompetitif hingga mengungguli model *vision-language* pada *benchmark* CXR termasuk RSNA.      |
| 17  | Feng et al. (2026)           | *Efficient Chest X-Ray Representation Learning via Semantic-Partitioned Contrastive Learning*                                   | Pembelajaran representasi SSL khusus CXR dievaluasi pada berbagai fraksi data RSNA ($1\%$, $10\%$, $100\%$).                                                                |
| 18  | Robinson et al. (2026)       | *RF-DETR: Neural Architecture Search for Real-Time Detection Transformers* (ICLR 2026)                                          | Memperkenalkan RF-DETR berbasis *backbone* DINOv2 ViT dan *weight-sharing* NAS dengan performa *state-of-the-art* pada COCO ($\text{AP}_{50:95}$ hingga $60,1$).           |

Dari tinjauan literatur di atas, diperoleh empat landasan penting bagi rancangan penelitian ini:

1. **Pemilihan Metrik Evaluasi Ganda.** Studi berbasis kompetisi dan *SSL transfer* pada RSNA (Wang et al., 2022; Li et al., 2024) menggunakan **RSNA Official $\text{mAP@[0.40:0.75]}$** (di mana solusi *ensemble* terbaik papan peringkat privat kompetisi berkisar di $0,248\text{--}0,255$, sedangkan detektor tunggal berbasis *transfer learning* berkisar di $0,157\text{--}0,249$), sementara studi detektor modern pada *split* data latih RSNA (Wu et al., 2024) melaporkan **COCO $\text{mAP@50}$ dan $\text{mAP@[0.50:0.95]}$**. Oleh karena itu, penelitian ini menggunakan RSNA Official sebagai metrik utama sekaligus melaporkan COCO $\text{mAP@50:95}$, $\text{mAP@50}$, $\text{mAP@75}$, dan $\text{mAR@500}$ agar hasil dapat dibandingkan lintas literatur secara transparan.
2. **Urgensi Efisiensi Label & Potensi DINOv2-CXR.** Kim et al. (2022) dan Jin et al. (2023) menegaskan tingginya biaya anotasi radiologi, sedangkan Pérez-García et al. (2025) membuktikan potensi besar adaptasi unimodal DINOv2 pada citra CXR.
3. **Kesenjangan Riset pada RF-DETR Medis.** Belum ada evaluasi terkontrol yang membandingkan DINOv2 bawaan, *continual* SSL CXR, dan ViT-S/16 *supervised* ImageNet secara langsung di dalam arsitektur *real-time* RF-DETR pada distribusi kelas natural RSNA.
4. **Rasionalitas Pola Fraksi Seragam ($25\%, 50\%, 75\%, 100\%$).** Literatur *pre-training* CXR tidak memiliki satu standar fraksi tunggal (misalnya Wang et al., 2022 dan Li et al., 2024 memakai skala logaritmik $1\%, 10\%, 100\%$ pada ResNet-50-YOLOv3). Untuk detektor berbasis *transformer* pada distribusi natural, pemilihan pola seragam kelipatan $+25\%$ ($25\%, 50\%, 75\%, 100\%$) memungkinkan analisis pertambahan performa marjinal per kenaikan volume data yang sama sambil menjaga jumlah eksperimen ($12$ konfigurasi) tetap realistis untuk dieksekusi dan direplikasi.

## 2.4. Kesimpulan

Berdasarkan kajian literatur terkini ($2022\text{--}2026$), RF-DETR Small dengan *backbone* DINOv2 ViT-S/16 dipilih sebagai arsitektur detektor yang terukur, *continual* SSL CXR diuji sebagai hipotesis empiris untuk meningkatkan efisiensi data dan mengatasi *domain gap*, serta evaluasi ganda (RSNA Official + COCO) beserta uji statistik berpasangan ditetapkan sebagai standar validasi penelitian.

---

# BAB III METODOLOGI PENELITIAN

## 3.1. Pendahuluan

Bab ini menguraikan metodologi penelitian secara sistematis, mencakup sumber dan persiapan data, lima tahapan penelitian (persiapan data, audit *checkpoint* SSL, *fine-tuning* RF-DETR dengan *early stopping*, evaluasi RSNA dan COCO serta uji statistik, dan visualisasi), desain eksperimen, spesifikasi perangkat, serta manajemen jadwal penelitian.

## 3.2. Pengumpulan dan Persiapan Data

### 3.2.1. Sumber Data

Penelitian menggunakan data berlabel **RSNA Pneumonia Detection Challenge Stage 2** yang diperoleh melalui platform Kaggle dalam format citra PNG terkonversi (Zhang, 2023), terdiri dari $26.684$ citra CXR unik beserta berkas anotasi `stage_2_train_labels.csv` dan `stage_2_detailed_class_info.csv`. Komposisi distribusi kelas natural dataset disajikan pada Tabel III-1.

**Tabel III-1. Distribusi Kelas Natural Dataset RSNA Stage 2**

| Kategori Klinis      | Status Deteksi Objek          | Jumlah Citra | Proporsi  |
| :------------------- | :---------------------------- | :----------- | :-------- |
| *Lung Opacity*       | Positif (memiliki *box*)      | $6.012$      | $22,5\%$  |
| *Normal*             | Negatif (tanpa *box*)         | $8.851$      | $33,2\%$  |
| *Not Normal / Other* | Negatif (tanpa *box*)         | $11.821$     | $44,3\%$  |
| **Total**            | **Seluruh citra unik**        | **$26.684$** | **$100\%$** |

Satu citra positif dapat memiliki lebih dari satu *bounding box* *Lung Opacity*. Seluruh citra negatif tetap dipertahankan agar evaluasi mencerminkan kondisi klinis natural dan memperhitungkan *false positive* pada paru tanpa pneumonia.

### 3.2.2. Persiapan Data dan Manifest Split Tetap

Alur persiapan data diimplementasikan secara deterministik melalui modul `new_train/prepare_dataset.py` sebagaimana diilustrasikan pada Gambar III-1.

> **[Deskripsi Gambar]:** Diagram alur persiapan data dari kiri ke kanan: `stage_2_train_labels.csv` dan folder PNG $\rightarrow$ validasi integritas pasangan & koordinat *box* $\rightarrow$ *Stratified Split* tetap 80/10/10 (`seed=42`) disimpan ke `rsna_split_manifest.csv` $\rightarrow$ pemilihan fraksi *train* bertingkat berpola seragam ($25\% \subset 50\% \subset 75\% \subset 100\%$) tanpa *balancing* $\rightarrow$ ekspor format COCO JSON (`train/`, `valid/`, `test/`).  
> **Gambar III-1. Diagram Alur Persiapan Data.**

1. **Pembagian Data Konstan (80/10/10):** Seluruh $26.684$ `patientId` diurutkan secara leksikografis terlebih dahulu lalu diacak secara deterministik per kelas (`seed=42`) sehingga tidak bergantung pada urutan baris CSV. Pembagian menghasilkan $21.347$ citra *train* ($80\%$), $2.668$ citra *valid* ($10\%$: $601$ positif, $2.067$ negatif), dan $2.669$ citra *test* lokal ($10\%$: $602$ positif, $2.067$ negatif). Penetapan split disimpan ke berkas manifest permanen `rsna_split_manifest.csv` beserta *checksum* SHA-256 agar setiap mode dan fraksi memakai *valid* dan *test* yang 100% identik.
2. **Distribusi Natural (Tanpa *Balanced Sampling*):** Tidak dilakukan penghapusan citra negatif maupun *oversampling* pada data *train*. Rasio kelas natural ($\sim 22,5\%$ positif, $\sim 77,5\%$ negatif) dipertahankan di seluruh *split*.
3. **Fraksionasi Bertingkat Berpola Seragam ($25\%, 50\%, 75\%, 100\%$):** Setiap citra *train* diberi peringkat acak deterministik per kelas (`train_rank`) sehingga subset yang lebih besar selalu merupakan *superset* dari subset yang lebih kecil ($25\% \subset 50\% \subset 75\% \subset 100\%$) dengan proporsi positif/negatif yang identik (Tabel III-2).

**Tabel III-2. Komposisi Citra pada Empat Fraksi Data Latih (Distribusi Natural)**

| Fraksi Latih | Citra Positif | Citra Negatif | Total Citra *Train* | *Valid* (Tetap) | *Test* Lokal (Tetap) |
| :----------- | ------------: | ------------: | ------------------: | --------------: | -------------------: |
| $25\%$       | $1.202$       | $4.134$       | $5.336$             | $2.668$         | $2.669$              |
| $50\%$       | $2.404$       | $8.269$       | $10.673$            | $2.668$         | $2.669$              |
| $75\%$       | $3.606$       | $12.404$      | $16.010$            | $2.668$         | $2.669$              |
| $100\%$      | $4.809$       | $16.538$      | $21.347$            | $2.668$         | $2.669$              |

4. **Konversi Format COCO JSON:** Setiap *split* diekspor ke struktur direktori standar RF-DETR (`train/`, `valid/`, `test/`) yang memuat `_annotations.coco.json` (satu kategori `id=1: "Lung Opacity"`) serta *symlink* citra PNG. Citra negatif tetap terdaftar pada entri `images` dengan $0$ anotasi.

## 3.3. Tahapan Penelitian

Tahapan penelitian terdiri dari lima tahap berurutan sebagaimana ditunjukkan pada Gambar III-2.

> **[Deskripsi Gambar]:** Diagram alir lima tahap penelitian: (1) Persiapan Data & Manifest Tetap 80/10/10, (2) Audit & Penyiapan *Backbone Continual* SSL CXR, (3) *Fine-Tuning* RF-DETR Small pada $12$ Konfigurasi dengan *Early Stopping* & *Dual-Best Checkpointing*, (4) Evaluasi RSNA Official + COCO & Uji Signifikansi Statistik, serta (5) Analisis Kurva Efisiensi Data & Visualisasi Deteksi.  
> **Gambar III-2. Diagram Alur Tahapan Penelitian.**

### 3.3.1. Tahap 1: Persiapan Data

Meliputi validasi citra dan label, pembentukan `rsna_split_manifest.csv`, fraksionasi bertingkat $25\%\text{--}100\%$, serta ekspor COCO JSON seperti diuraikan pada Sub-bab 3.2.

### 3.3.2. Tahap 2: *Continual SSL Pre-Training* Domain CXR

Tahap kedua menghasilkan *backbone* ViT-S/16 teradaptasi domain medis melalui *continual self-distillation* DINOv2 pada citra CXR tanpa label (Gambar III-3). Proses ini melanjutkan bobot *pre-trained* DINOv2 dengan dua jaringan *student* dan *teacher* (EMA) menggunakan *cross-entropy loss* lintas augmentasi global dan lokal.

> **[Deskripsi Gambar]:** Skema *self-distillation* DINOv2 pada citra CXR: satu citra CXR diaugmentasi menjadi dua cabang (*global crop 1* ke *Student ViT-S* dan *global crop 2* ke *Teacher ViT-S* tanpa gradien yang diperbarui via EMA), lalu keluaran distribusi keduanya dioptimasi menggunakan *cross-entropy loss*.  
> **Gambar III-3. Mekanisme *Self-Distillation* DINOv2 pada Citra CXR.**

*Checkpoint* utama yang digunakan untuk injeksi *backbone* adalah `backbone_epoch_100.pth` (Patch-16), dengan `backbone_epoch_50 (p16).pth` tersedia sebagai opsi uji ablasi. Sebelum digunakan, sistem mencatat hash SHA-256 berkas, jumlah tensor yang cocok, serta persentase cakupan parameter (*parameter coverage* minimal $75\%$) ke dalam berkas audit `run_config.json`.

### 3.3.3. Tahap 3: *Fine-Tuning* RF-DETR Small

Tahap ketiga melatih detektor **RF-DETR Small** menggunakan tiga kondisi inisialisasi *backbone* pada empat fraksi data ($3 \times 4 = 12$ konfigurasi eksperimen):

1. **Mode `baseline` (RF-DETR Bawaan):** Menggunakan bobot *pre-trained* standar RF-DETR Small (*backbone* DINOv2 citra natural) tanpa injeksi eksternal.
2. **Mode `ssl` (*Continual* SSL CXR):** Memuat *backbone student* dari `backbone_epoch_100.pth` (Patch-16) ke encoder RF-DETR Small dan memverifikasi *parameter coverage* $\ge 75\%$.
3. **Mode `supervised` (ViT-S/16 ImageNet):** Memuat bobot `timm/vit_small_patch16_224.augreg_in21k_ft_in1k`, memecah matriks *fused QKV* menjadi proyeksi `query`, `key`, dan `value`, menginterpolasi *positional embedding* dari grid $14 \times 14$ ke $32 \times 32$ secara *bicubic*, serta mereset parameter khusus DINOv2 (*LayerScale* dan *register/mask token*) agar tidak terjadi kebocoran representasi SSL.

Seluruh konfigurasi memakai hyperparameter identik pada Tabel III-3 dengan augmentasi bawaan RF-DETR agar perbandingan antar mode tetap adil.

**Tabel III-3. Konfigurasi Hyperparameter *Fine-Tuning* RF-DETR Small (`configs/rfdetr_research.yaml`)**

| Parameter                      | Nilai                                                                   |
| :----------------------------- | :---------------------------------------------------------------------- |
| Arsitektur & resolusi          | RF-DETR Small (`num_classes = 1`, `Lung Opacity`), $512 \times 512$     |
| Maksimum epoch                 | $50$ epoch per konfigurasi                                              |
| *Batch size* & *accumulation*  | $8$ per GPU $\times 1$ accum $\times 2$ GPU = $16$ (*single-GPU*: $8 \times 2 = 16$) |
| *Optimizer* & *weight decay*   | AdamW, *weight decay* $= 1 \times 10^{-4}$                              |
| *Learning rate*                | *Detection head* $= 1 \times 10^{-4}$; *encoder* $= 5 \times 10^{-5}$   |
| *LR scheduler* & *warmup*      | *Cosine annealing* dengan *warmup* $2$ epoch                            |
| EMA bobot                      | Aktif (`use_ema = true`), validasi dilakukan pada bobot EMA             |
| *Early stopping*               | Aktif pada metrik validasi EMA (`patience = 15`, `min_delta = 0,001`)   |
| Seleksi *checkpoint* ganda     | `checkpoint_best_rsna.pth` (RSNA Official tertinggi) & `checkpoint_best_total.pth` (COCO $\text{mAP@50:95}$ tertinggi) |
| Manajemen sesi Kaggle 12 jam   | Batas aman $600$ menit per sesi; *resume* via `last.ckpt` dengan `metrics.csv` & *run ID* Forge/W&B tersambung |
| *Random seed* & determinisme   | `seed = 42` (`pl.seed_everything(workers=True)`, `deterministic="warn"`) |

Penerapan *early stopping* (`patience = 15`, `min_delta = 0,001`) secara identik pada seluruh mode didasarkan pada observasi empiris bahwa performa validasi mencapai puncak sebelum epoch ke-50 dan mulai mengalami *overfitting* pada epoch lanjut; mekanisme ini menghemat $35\text{--}50\%$ biaya komputasi tanpa memotong fase konvergensi pada fraksi data besar maupun memengaruhi keadilan perbandingan.

### 3.3.4. Tahap 4: Evaluasi dan Uji Signifikansi Statistik

1. **Pemantauan Per-Epoch:** Selama pelatihan, `COCOEvalCallback` menghitung metrik COCO ($\text{mAP@50:95}$, $\text{mAP@50}$, $\text{mAP@75}$, $\text{mAR@500}$) dan `RSNAEvalCallback` menghitung metrik resmi RSNA ($\text{mAP@[0.40:0.75]}$) pada seluruh $2.668$ citra *valid* tanpa *forward pass* tambahan, sekaligus menyimpan `checkpoint_best_rsna.pth` saat skor RSNA mencetak rekor baru.
2. **Evaluasi *Standalone* (`new_train/evaluate.py`):**
   - Memuat *checkpoint* terbaik (`checkpoint_best_rsna.pth`, dengan `checkpoint_best_total.pth` tersedia untuk perbandingan metrik COCO).
   - **Kalibrasi Validasi:** Menyapu $16$ ambang *confidence* ($0,05; 0,10; \dots; 0,80$) **hanya pada split `valid`** untuk menentukan *confidence threshold* optimal yang memaksimalkan RSNA Official $\text{mAP@[0.40:0.75]}$.
   - **Evaluasi Akhir Data Uji:** Menerapkan ambang *confidence* yang telah dibekukan dari `valid` ke split **`test`** lokal ($2.669$ citra) tanpa kalibrasi ulang, lalu menghitung RSNA Official, RSNA *positive-only*, rincian per-IoU ($0,40\text{--}0,75$), COCO ($\text{mAP@50:95}$, $\text{mAP@50}$, $\text{mAP@75}$, $\text{mAR@100}$, $\text{mAR@500}$), $\text{F1@50}$, presisi, *recall*, spesifisitas, serta *Negative FP Rate*.
3. **Uji Signifikansi Statistik Berpasangan:** Pada setiap fraksi data, skor per citra data uji dari pasangan (`ssl` vs `baseline`, `supervised` vs `baseline`, dan `ssl` vs `supervised`) diuji menggunakan *Wilcoxon Signed-Rank Test*, *McNemar's Test*, dan *Paired Bootstrap 95% CI* ($1.000$ iterasi) (Rainio et al., 2024).

### 3.3.5. Tahap 5: Analisis dan Visualisasi

Modul `new_train/visualize.py` menghasilkan keluaran analisis non-redundan meliputi: (1) kurva dinamika pelatihan (*train/val loss*, COCO mAP, RSNA Official, F1), (2) tabel perbandingan `.csv`/`.md` beserta grafik batang dan *delta* terhadap *baseline*, (3) kurva lokalisasi RSNA per ambang IoU ($0,40 \rightarrow 0,75$), (4) profil kesalahan tingkat citra (*Matched Positive*, *Missed Positive*, *True Negative*, *False Positive*), (5) contoh deteksi kualitatif TP/FP/FN dan perbandingan *side-by-side* pada citra CXR yang sama, serta (6) kurva efisiensi data lintas fraksi ($25\% \rightarrow 100\%$).

## 3.4. Desain Eksperimen

Eksperimen dirancang sebagai *controlled experiment* faktorial $3 \times 4$ dengan definisi variabel pada Gambar III-4 dan rincian $12$ konfigurasi pada Tabel III-4.

> **[Deskripsi Gambar]:** Diagram hubungan variabel eksperimen: Variabel Independen (inisialisasi *backbone*: `baseline`, `ssl`, `supervised`) dan Variabel Moderator (fraksi data latih: $25\%$, $50\%$, $75\%$, $100\%$) mengarah ke Variabel Dependen (RSNA Official mAP, COCO mAP, F1, spesifisitas, Neg FP Rate), dengan Variabel Terkontrol (RF-DETR Small, manifest split tetap, hyperparameter, augmentasi, *early stopping*, dan seed).  
> **Gambar III-4. Diagram Hubungan Variabel Eksperimen.**

**Tabel III-4. Rincian 12 Konfigurasi Eksperimen**

| No  | ID Eksperimen  | Konfigurasi *Backbone*     | Strategi *Pre-Training*            | Fraksi Data |
| :-- | :------------- | :------------------------- | :--------------------------------- | :---------- |
| 1   | baseline-25    | RF-DETR Small bawaan       | DINOv2 citra natural               | $25\%$      |
| 2   | baseline-50    | RF-DETR Small bawaan       | DINOv2 citra natural               | $50\%$      |
| 3   | baseline-75    | RF-DETR Small bawaan       | DINOv2 citra natural               | $75\%$      |
| 4   | baseline-100   | RF-DETR Small bawaan       | DINOv2 citra natural               | $100\%$     |
| 5   | ssl-25         | RF-DETR + *backbone* SSL P16 | *Continual* SSL CXR (epoch 100)  | $25\%$      |
| 6   | ssl-50         | RF-DETR + *backbone* SSL P16 | *Continual* SSL CXR (epoch 100)  | $50\%$      |
| 7   | ssl-75         | RF-DETR + *backbone* SSL P16 | *Continual* SSL CXR (epoch 100)  | $75\%$      |
| 8   | ssl-100        | RF-DETR + *backbone* SSL P16 | *Continual* SSL CXR (epoch 100)  | $100\%$     |
| 9   | supervised-25  | RF-DETR + ViT-S/16 `timm`  | *Supervised* ImageNet-21K/1K       | $25\%$      |
| 10  | supervised-50  | RF-DETR + ViT-S/16 `timm`  | *Supervised* ImageNet-21K/1K       | $50\%$      |
| 11  | supervised-75  | RF-DETR + ViT-S/16 `timm`  | *Supervised* ImageNet-21K/1K       | $75\%$      |
| 12  | supervised-100 | RF-DETR + ViT-S/16 `timm`  | *Supervised* ImageNet-21K/1K       | $100\%$     |

## 3.5. Perangkat dan Lingkungan Penelitian

Seluruh eksperimen dijalankan pada platform Kaggle Notebooks dengan spesifikasi yang dirangkum pada Tabel III-5. Versi aktual paket dan perangkat keras dicatat otomatis ke dalam berkas `run_config.json` pada setiap eksekusi.

**Tabel III-5. Spesifikasi Lingkungan Penelitian**

| Komponen                | Spesifikasi                                                  |
| :---------------------- | :----------------------------------------------------------- |
| Platform komputasi      | Kaggle Notebooks (batas durasi sesi 12 jam, output $19,5\text{ GiB}$) |
| GPU                     | NVIDIA Tesla T4 $\times 2$ ($16\text{ GB}$ VRAM per GPU, DDP via `torchrun`) |
| CPU & RAM               | $4$ vCPU, $30\text{ GB}$ RAM                                 |
| Sistem operasi & Python | Linux Ubuntu (Kaggle image), Python 3.13                     |
| *Framework deep learning* | PyTorch 2.x, PyTorch Lightning, `rfdetr`                   |
| Evaluasi & statistik    | `faster_coco_eval`, `scipy.stats`, `numpy`, `matplotlib`     |
| Manajemen bobot & *log* | `timm`, CoreWeave Forge / Weights & Biases (`wandb`), Git    |

## 3.6. Manajemen Proyek Penelitian

Jadwal pelaksanaan penelitian direncanakan selama $14$ minggu seperti pada Tabel III-6. Setiap konfigurasi dijalankan melalui sesi *Save Version* Kaggle yang terstruktur; apabila satu konfigurasi pada fraksi besar ($75\%\text{--}100\%$) mendekati batas $10$ jam ($600$ menit), mekanisme *session guard* menghentikan pelatihan secara rapi di batas epoch untuk dilanjutkan lewat `--resume` pada versi berikutnya.

**Tabel III-6. Jadwal Pelaksanaan Penelitian**

| No  | Kegiatan                                |    Mg 1–2    |     Mg 3     |   Mg 4–10    |    Mg 11     |   Mg 12–13   |    Mg 14     |
| :-- | :-------------------------------------- | :----------: | :----------: | :----------: | :----------: | :----------: | :----------: |
| 1   | Studi literatur dan persiapan data      | $\checkmark$ |              |              |              |              |              |
| 2   | Audit & *pre-training* SSL domain CXR   |              | $\checkmark$ |              |              |              |              |
| 3   | *Fine-tuning* 12 eksperimen RF-DETR     |              |              | $\checkmark$ |              |              |              |
| 4   | Evaluasi RSNA/COCO & uji statistik      |              |              |              | $\checkmark$ |              |              |
| 5   | Analisis hasil dan visualisasi          |              |              |              | $\checkmark$ |              |              |
| 6   | Penulisan dan revisi laporan skripsi    |              |              |              |              | $\checkmark$ | $\checkmark$ |

## 3.7. Kesimpulan

Metodologi penelitian ini menyusun *controlled experiment* faktorial $3 \times 4$ untuk mengevaluasi pengaruh *continual* SSL CXR pada RF-DETR Small dengan distribusi kelas natural RSNA, pembagian data tetap 80/10/10, pola fraksi seragam ($25\%, 50\%, 75\%, 100\%$), *early stopping* dan *dual-best checkpointing*, evaluasi ganda RSNA Official dan COCO, serta validasi uji signifikansi statistik berpasangan.

---

# DAFTAR PUSTAKA

- Alapat, D. J., Menon, M. V., & Ashok, S. (2022). A review on detection of pneumonia in chest X-ray images using neural networks. *Journal of Biomedical Physics and Engineering*, 12(6), 551–588. https://doi.org/10.31661/jbpe.v0i0.2202-1461
- Azad, R., Kazerouni, A., Heidari, M., Aghdam, E. K., Molaei, A., Jia, Y., Jose, A., Roy, R., & Merhof, D. (2024). Advances in medical image analysis with vision Transformers: A comprehensive review. *Medical Image Analysis*, 91, 103000. https://doi.org/10.1016/j.media.2023.103000
- Bosma, J. S., Peeters, D., Alves, N., Saha, A., Saghir, Z., Jacobs, C., & Huisman, H. (2024). Reproducibility of training deep learning models for medical image analysis. *Proceedings of Machine Learning Research (MIDL)*, 227, 1269–1287. https://proceedings.mlr.press/v227/bosma24a.html
- Ebouky, B., Chhatkuli, A., Malossi, C., Studer, C., Assaf, R., & Bartezzaghi, A. (2025). Enhancing semantic segmentation with continual self-supervised pre-training. *arXiv preprint*, arXiv:2509.17816. https://arxiv.org/abs/2509.17816
- Feng, W., Young, S., & Xu, L. (2026). Efficient chest X-ray representation learning via semantic-partitioned contrastive learning. *arXiv preprint*, arXiv:2603.07113. https://doi.org/10.48550/arXiv.2603.07113
- Jin, C., Guo, Z., Lin, Y., Luo, L., & Chen, H. (2023). Label-efficient deep learning in medical image analysis: Challenges and future directions. *arXiv preprint*, arXiv:2303.12484. https://arxiv.org/abs/2303.12484
- Kim, T. S., Jang, G., Lee, S., & Kooi, T. (2022). Did you get what you paid for? Rethinking annotation cost of deep learning based computer aided detection in chest radiographs. *arXiv preprint*, arXiv:2209.15314. https://arxiv.org/abs/2209.15314
- Li, Z., Yang, L. T., Ren, B., Nie, X., Gao, Z., Tan, C., & Li, S. Z. (2024). MLIP: Enhancing medical visual representation with divergence encoder and knowledge-guided contrastive learning. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 11704–11714. https://doi.org/10.1109/CVPR52733.2024.01112
- Luo, Z., Rui, S., Tang, Z., Wang, G., & Wang, X. (2025). InvCoSS: Inversion-driven continual self-supervised learning in medical multi-modal image pre-training. *arXiv preprint*, arXiv:2512.19213. https://arxiv.org/abs/2512.19213
- Lv, W., Zhao, Y., Chang, Q., Huang, K., Wang, G., & Liu, Y. (2024). RT-DETRv2: Improved baseline with bag-of-freebies for real-time detection transformer. *arXiv preprint*, arXiv:2407.17140. https://arxiv.org/abs/2407.17140
- Oquab, M., Darcet, T., Moutakanni, T., Vo, H. V., Szafraniec, M., Khalidov, V., Fernandez, P., Haziza, D., Massa, F., El-Nouby, A., Assran, M., Ballas, N., Galuba, W., Howes, R., Huang, P., Li, S., Misra, I., Rabbat, M., Sharma, V., ... Bojanowski, P. (2024). DINOv2: Learning robust visual features without supervision. *Transactions on Machine Learning Research (TMLR)*. https://arxiv.org/abs/2304.07193
- Pérez-García, F., Sharma, H., Bond-Taylor, S., Bouzid, K., Salvatelli, V., Ilse, M., Bannur, S., Castro, D. C., Schwaighofer, A., Lungren, M. P., Wetscherek, M. T., Codella, N., Hyland, S. L., Alvarez-Valle, J., & Oktay, O. (2025). Exploring scalable medical image encoders beyond text supervision. *Nature Machine Intelligence*, 7, 119–130. https://doi.org/10.1038/s42256-024-00965-w
- Rainio, O., Teuho, J., & Klén, R. (2024). Evaluation metrics and statistical tests for machine learning. *Scientific Reports*, 14, 6086. https://doi.org/10.1038/s41598-024-56706-x
- Robinson, I., Robicheaux, P., Popov, M., Ramanan, D., & Peri, N. (2026). RF-DETR: Neural architecture search for real-time detection transformers. *International Conference on Learning Representations (ICLR 2026)*, 1–24. https://arxiv.org/abs/2511.09554
- Roth, M., Nowak, M. V., Krenzer, A., & Puppe, F. (2024). Domain-adaptive pre-training of self-supervised foundation models for medical image classification in gastrointestinal endoscopy. *arXiv preprint*, arXiv:2410.21302. https://arxiv.org/abs/2410.21302
- RSNA. (n.d.). *RSNA Pneumonia Detection Challenge: Evaluation*. Kaggle Competitions. https://www.kaggle.com/competitions/rsna-pneumonia-detection-challenge/overview/evaluation
- Shamshad, F., Khan, S., Zamir, S. W., Khan, M. H., Hayat, M., Khan, F. S., & Fu, H. (2023). Transformers in medical imaging: A survey. *Medical Image Analysis*, 88, 102802. https://doi.org/10.1016/j.media.2023.102802
- Shehzadi, T., Hashmi, K. A., Stricker, D., & Afzal, M. Z. (2023). Object detection with transformers: A review. *arXiv preprint*, arXiv:2306.04670. https://arxiv.org/abs/2306.04670
- timm. (n.d.). `vit_small_patch16_224.augreg_in21k_ft_in1k` model card. *Hugging Face*. https://huggingface.co/timm/vit_small_patch16_224.augreg_in21k_ft_in1k
- Wang, F., Zhou, Y., Wang, S., Vardhanabhuti, V., & Yu, L. (2022). Multi-granularity cross-modal alignment for generalized medical visual representation learning. *Advances in Neural Information Processing Systems (NeurIPS 2022)*, 35. https://arxiv.org/abs/2210.06044
- World Health Organization. (2022). *Pneumonia in children*. https://www.who.int/news-room/fact-sheets/detail/pneumonia
- Wu, L., Zhang, J., Wang, Y., Ding, R., Cao, Y., Liu, G., Liufu, C., Xie, B., Kang, S., Liu, R., Li, W., & Guan, F. (2024). Pneumonia detection based on RSNA dataset and anchor-free deep learning detector. *Scientific Reports*, 14, 1929. https://doi.org/10.1038/s41598-024-52156-7
- Zhang, S. Z. (2023). *RSNA Pneumonia Detection Challenge (Processed Dataset)*. Kaggle. https://www.kaggle.com/datasets/stevezeyuzhang/rsna-pneumonia-detection-challenge
