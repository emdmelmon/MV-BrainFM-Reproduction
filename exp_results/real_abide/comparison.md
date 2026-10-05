# ABIDE: pretrained vs scratch (10 folds: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9])

| Metric | Pretrained MV-BrainFM | From scratch | Mean diff (pre - scratch) | paired p (t / Wilcoxon) |
|---|---|---|---|---|
| acc | 62.00 ± 3.93 | 62.91 ± 4.17 | -0.91 | 0.521 / 0.375 |
| auc | 66.58 ± 3.94 | 66.51 ± 4.12 | +0.06 | 0.923 / 1 |
| f1 | 60.85 ± 4.05 | 61.96 ± 5.17 | -1.11 | 0.496 / 0.129 |
| sen | 54.06 ± 12.46 | 55.12 ± 13.36 | -1.06 | 0.772 / 0.758 |
| spe | 68.82 ± 12.60 | 69.66 ± 6.12 | -0.85 | 0.823 / 0.938 |

Values are percentages, mean ± std over folds (np.std, ddof=0, as in mvbrainfm_repro). sen = ASD recall, spe = TD recall.

Preliminary single-dataset (ABIDE PCP) experiment; not a reproduction of the 17-dataset results reported in the paper.
