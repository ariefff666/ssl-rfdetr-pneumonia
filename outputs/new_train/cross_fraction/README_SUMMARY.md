# Ringkasan Analisis Lintas Fraksi (`25% → 50% → 75% → 100%`)

- **Split manifest SHA-256 (identik di semua fraksi):** `46a78f128e39d99aab65e4647af7d5125c275d68c39915beaa52f03f8cf87f25`
- **Total eksperimen:** 12 run (`4` fraksi × `3` mode, `seed=42`, natural distribution)
- **Total komputasi training:** `59.2` jam *wall-time* (`2× Tesla T4 DDP` ≈ **`118.3` T4 GPU-jam**)
- **Bootstrap berpasangan:** `B = 10,000` iterasi (`seed = 42`, *ratio-estimator* untuk `RSNA Official` pada `N = 2,668` citra)

> **Catatan Metodologis Otomatis:**
> - Fraction 50% evaluated on checkpoint_best_total.pth (best COCO EMA; early stopping patience=12, min_delta=0.002).
> - Begitu retrain selesai dan folder fraksi diganti, jalankan ulang perintah di bagian bawah untuk memperbarui semua tabel & grafik secara otomatis tanpa tanda `*`.

## Perbandingan Cepat — `TEST` Split (`RSNA Official mAP@[0.40:0.75]`)

| Fraksi | Baseline | SSL (CXR) | Δ SSL vs Base (95% CI, boot p) | Supervised | Δ Sup vs Base (95% CI, boot p) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **25%** | 0.1870 | 0.1577 | -0.0293 `[-0.0464, -0.0123]` (p=0.0008, ***) | 0.1631 | -0.0239 `[-0.0407, -0.0074]` (p=0.0052, **) |
| **50%*** | 0.1742 | 0.1529 | -0.0213 `[-0.0376, -0.0051]` (p=0.0106, *) | 0.1628 | -0.0114 `[-0.0288, +0.0054]` (p=0.1840, ns) |
| **75%** | 0.1859 | 0.1701 | -0.0158 `[-0.0335, +0.0023]` (p=0.0890, ns) | 0.1848 | -0.0012 `[-0.0184, +0.0170]` (p=0.9111, ns) |
| **100%** | 0.1827 | 0.1749 | -0.0078 `[-0.0269, +0.0114]` (p=0.4244, ns) | 0.1826 | -0.0001 `[-0.0158, +0.0158]` (p=1.0000, ns) |

## Daftar Grafik (`figures/`, 300 DPI)

- `01_scaling_curves_test.png`
- `01b_scaling_curves_valid.png`
- `02_delta_vs_baseline_ci_test.png`
- `03_data_scaling_gain_25_to_100_test.png`
- `04_valid_vs_test_and_peak_ema.png`
- `05_per_iou_localization_test.png`
- `06_clinical_tradeoff_profile_test.png`
- `07_efficiency_heatmap_test.png`
- `08_training_curves_overlay.png`
- `09_threshold_sweep_valid.png`

## Daftar Tabel (`tables/`)

- `master_metrics_test.csv`
- `master_metrics_test.md`
- `master_metrics_valid.csv`
- `master_metrics_valid.md`
- `statistical_tests_summary_test.csv`
- `statistical_tests_summary_test.md`
- `statistical_tests_summary_valid.csv`
- `statistical_tests_summary_valid.md`
- `scaling_tests_intra_mode_test.csv`
- `scaling_tests_intra_mode_test.md`
- `training_convergence_summary.csv`
- `training_convergence_summary.md`
- `per_iou_matrix_test.csv`
- `per_iou_matrix_test.md`
- `data_equivalence_analysis_test.csv`
- `data_equivalence_analysis_test.md`

## Perintah Re-Run (Mis. Setelah Retrain `frac50` Selesai)

```powershell
C:\Python313\python.exe -m new_train.cross_fraction_analysis
```
