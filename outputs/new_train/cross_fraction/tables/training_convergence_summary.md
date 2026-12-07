# Training Convergence, Checkpoint Selection & Compute Summary (Total: 59.2h wall / 118.3 T4 GPU-hours)

| Frac | Mode | Train Set | Pat / δ | Stop Ep | Wall Time (2×T4) | Peak COCO EMA | Peak RSNA EMA | Lag (ep) | Val−Test | Eval Checkpoint | Commit |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 25% | `baseline` | 5,336 (1,202 pos) | 15 / 0.001 | 19 | 1.82h (3.6 GPU-h) | ep 4 (0.1335) | ep 12 (0.2114) | +8 | +0.0221 | `checkpoint_best_rsna.pth` | `3753a544` |
| 25% | `ssl` | 5,336 (1,202 pos) | 15 / 0.001 | 26 | 2.39h (4.8 GPU-h) | ep 11 (0.1158) | ep 19 (0.1716) | +8 | +0.0126 | `checkpoint_best_rsna.pth` | `3753a544` |
| 25% | `supervised` | 5,336 (1,202 pos) | 15 / 0.001 | 30 | 2.74h (5.5 GPU-h) | ep 15 (0.1167) | ep 25 (0.1841) | +10 | +0.0222 | `checkpoint_best_rsna.pth` | `3753a544` |
| 50%* | `baseline` | 10,674 (2,405 pos) | 12 / 0.002 | 20 | 3.18h (6.4 GPU-h) | ep 8 (0.1348) | ep 16 (0.1991) | +8 | +0.0019 | `checkpoint_best_total.pth` | `95c68ddb` |
| 50%* | `ssl` | 10,674 (2,405 pos) | 12 / 0.002 | 26 | 4.09h (8.2 GPU-h) | ep 14 (0.1226) | ep 26 (0.1718) | +12 | +0.0069 | `checkpoint_best_total.pth` | `95c68ddb` |
| 50%* | `supervised` | 10,674 (2,405 pos) | 12 / 0.002 | 22 | 3.52h (7.0 GPU-h) | ep 15 (0.1212) | ep 20 (0.1810) | +5 | +0.0091 | `checkpoint_best_total.pth` | `95c68ddb` |
| 75% | `baseline` | 16,010 (3,607 pos) | 15 / 0.001 | 22 | 4.96h (9.9 GPU-h) | ep 7 (0.1343) | ep 17 (0.2061) | +10 | +0.0197 | `checkpoint_best_rsna.pth` | `3753a544` |
| 75% | `ssl` | 16,010 (3,607 pos) | 15 / 0.001 | 28 | 6.24h (12.5 GPU-h) | ep 13 (0.1232) | ep 24 (0.1793) | +11 | +0.0070 | `checkpoint_best_rsna.pth` | `3753a544` |
| 75% | `supervised` | 16,010 (3,607 pos) | 15 / 0.001 | 27 | 6.46h (12.9 GPU-h) | ep 12 (0.1294) | ep 24 (0.1842) | +12 | -0.0023 | `checkpoint_best_rsna.pth` | `3753a544` |
| 100% | `baseline` | 21,348 (4,810 pos) | 15 / 0.001 | 27 | 8.53h (17.1 GPU-h) | ep 12 (0.1451) | ep 15 (0.2192) | +3 | +0.0402 | `checkpoint_best_rsna.pth` | `3753a544` |
| 100% | `ssl` | 21,348 (4,810 pos) | 15 / 0.001 | 27 | 7.79h (15.6 GPU-h) | ep 12 (0.1293) | ep 23 (0.1722) | +11 | -0.0039 | `checkpoint_best_rsna.pth` | `3753a544` |
| 100% | `supervised` | 21,348 (4,810 pos) | 15 / 0.001 | 26 | 7.44h (14.9 GPU-h) | ep 11 (0.1289) | ep 20 (0.1867) | +9 | -0.0059 | `checkpoint_best_rsna.pth` | `3753a544` |

*Fraction 50% evaluated on checkpoint_best_total.pth (best COCO EMA; early stopping patience=12, min_delta=0.002).
