# Sample Data — RSNA Pneumonia Detection Challenge (Subset)

Folder ini berisi **sampel citra** (bukan dataset penuh 26.684 citra) beserta berkas CSV anotasi dari **RSNA Pneumonia Detection Challenge 2018 (Stage 2 PNG)** untuk keperluan inspeksi struktur dan pengujian cepat secara lokal.

## Isi Direktori

- `stage_2_train_images/` — 40 citra sampel X-ray dada (*Chest X-Ray* PNG, 1024×1024 piksel).
- `stage_2_train_images_with_anotation/` — 20 citra sampel positif dengan pratinjau *bounding box* **Lung Opacity**.
- `sample_manifest.csv` — daftar indeks citra sampel beserta status kelasnya.
- `stage_2_train_labels.csv` — tabel koordinat *bounding box* (`x`, `y`, `width`, `height`, `Target`) RSNA Stage 2 (`26.684` citra unik).
- `stage_2_detailed_class_info.csv` — informasi kelas rinci (`Lung Opacity`, `Normal`, `No Lung Opacity / Not Normal`).
- `stage_2_sample_submission.csv` — contoh format berkas *submission* kompetisi.

## Dataset Penuh

Untuk melatih ulang seluruh eksperimen pada 26.684 citra (9.555 anotasi *bounding box*), unduh dataset penuh melalui Kaggle:

- **Kaggle Dataset (PNG Stage 2):** `stevezeyuzhang/rsna-pneumonia-detection-challenge`
- **Kompetisi Resmi:** https://www.kaggle.com/competitions/rsna-pneumonia-detection-challenge
