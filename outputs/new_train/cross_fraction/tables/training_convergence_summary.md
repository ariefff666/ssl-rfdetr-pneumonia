# Training Convergence, Checkpoint Selection & Compute Summary (Total: 60.7h wall / 121.5 T4 GPU-hours)

| Frac | Mode | Train Set | Pat / δ | Stop Ep | Wall Time (2×T4) | Peak COCO EMA | Peak RSNA EMA | Lag (ep) | Val−Test | Eval Checkpoint | Commit |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 25% | `baseline` | 5,336 (1,202 pos) | 15 / 0.001 | 19 | 1.82h (3.6 GPU-h) | ep 4 (0.1335) | ep 12 (0.2114) | +8 | +0.0221 | `checkpoint_best_rsna.pth` | `3753a544` |
| 25% | `ssl` | 5,336 (1,202 pos) | 15 / 0.001 | 26 | 2.39h (4.8 GPU-h) | ep 11 (0.1158) | ep 19 (0.1716) | +8 | +0.0126 | `checkpoint_best_rsna.pth` | `3753a544` |
| 25% | `supervised` | 5,336 (1,202 pos) | 15 / 0.001 | 30 | 2.74h (5.5 GPU-h) | ep 15 (0.1167) | ep 25 (0.1841) | +10 | +0.0222 | `checkpoint_best_rsna.pth` | `3753a544` |
| 50% | `baseline` | 10,674 (2,405 pos) | 15 / 0.001 | 27 | 4.28h (8.6 GPU-h) | ep 12 (0.1384) | ep 15 (0.1997) | +3 | +0.0106 | `checkpoint_best_rsna.pth` | `dcb5c531` |
| 50% | `ssl` | 10,674 (2,405 pos) | 15 / 0.001 | 25 | 3.98h (8.0 GPU-h) | ep 10 (0.1233) | ep 25 (0.1709) | +15 | +0.0187 | `checkpoint_best_rsna.pth` | `dcb5c531` |
| 50% | `supervised` | 10,674 (2,405 pos) | 15 / 0.001 | 25 | 4.11h (8.2 GPU-h) | ep 10 (0.1227) | ep 20 (0.1840) | +10 | +0.0030 | `checkpoint_best_rsna.pth` | `dcb5c531` |
| 75% | `baseline` | 16,010 (3,607 pos) | 15 / 0.001 | 22 | 4.96h (9.9 GPU-h) | ep 7 (0.1343) | ep 17 (0.2061) | +10 | +0.0197 | `checkpoint_best_rsna.pth` | `3753a544` |
| 75% | `ssl` | 16,010 (3,607 pos) | 15 / 0.001 | 28 | 6.24h (12.5 GPU-h) | ep 13 (0.1232) | ep 24 (0.1793) | +11 | +0.0070 | `checkpoint_best_rsna.pth` | `3753a544` |
| 75% | `supervised` | 16,010 (3,607 pos) | 15 / 0.001 | 27 | 6.46h (12.9 GPU-h) | ep 12 (0.1294) | ep 24 (0.1842) | +12 | -0.0023 | `checkpoint_best_rsna.pth` | `3753a544` |
| 100% | `baseline` | 21,348 (4,810 pos) | 15 / 0.001 | 27 | 8.53h (17.1 GPU-h) | ep 12 (0.1451) | ep 15 (0.2192) | +3 | +0.0402 | `checkpoint_best_rsna.pth` | `3753a544` |
| 100% | `ssl` | 21,348 (4,810 pos) | 15 / 0.001 | 27 | 7.79h (15.6 GPU-h) | ep 12 (0.1293) | ep 23 (0.1722) | +11 | -0.0039 | `checkpoint_best_rsna.pth` | `3753a544` |
| 100% | `supervised` | 21,348 (4,810 pos) | 15 / 0.001 | 26 | 7.44h (14.9 GPU-h) | ep 11 (0.1289) | ep 20 (0.1867) | +9 | -0.0059 | `checkpoint_best_rsna.pth` | `3753a544` |
