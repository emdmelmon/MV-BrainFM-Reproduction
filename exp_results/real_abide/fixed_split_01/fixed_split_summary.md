# ABIDE, official protocol: split 1, 10 seeds (train 697 / val 87 / test 87)

Learning rate selected on mean validation accuracy: pretrained 0.0005, scratch 0.0007.

| Metric | Pretrained MV-BrainFM | From scratch | Mean diff (pre - scratch) | paired p over seeds (t / Wilcoxon) |
|---|---|---|---|---|
| acc | 61.49 ± 2.96 | 59.77 ± 2.36 | +1.72 | 0.16 / 0.166 |
| auc | 67.34 ± 2.37 | 63.55 ± 1.95 | +3.80 | 0.00515 / 0.00586 |
| f1 | 60.07 ± 3.88 | 58.73 ± 2.77 | +1.34 | 0.389 / 0.492 |
| sen | 47.80 ± 10.59 | 50.00 ± 10.07 | -2.20 | 0.699 / 0.711 |
| spe | 73.70 ± 6.84 | 68.48 ± 9.03 | +5.22 | 0.287 / 0.385 |

Learning-rate grid (mean over seeds, %):

| lr | Pretrained val acc | Pretrained test acc | Scratch val acc | Scratch test acc |
|---|---|---|---|---|
| 0.001 | 71.38 | 60.57 ± 3.64 | 71.38 | 58.85 ± 4.62 |
| 0.0007 | 71.49 | 61.84 ± 1.98 | 71.38 | 59.77 ± 2.36 |
| 0.0005 | 72.41 | 61.49 ± 2.96 | 71.26 | 58.16 ± 2.37 |
| 0.0002 | 70.69 | 61.49 ± 2.01 | 68.39 | 58.97 ± 3.09 |
| 0.0001 | 64.60 | 59.20 ± 1.94 | 63.79 | 55.86 ± 4.15 |
| 5e-05 | 63.79 | 59.66 ± 2.15 | 62.99 | 55.52 ± 3.92 |

Choosing the lr on test accuracy instead (optimistic, test-set selection): pretrained 0.0007 -> 61.84, scratch 0.0007 -> 59.77.

std is over seeds on one fixed test set (ddof=0), not over folds; it measures training noise only. Preliminary single-dataset experiment, not the paper's 17-dataset setting.
