# Pooling comparison summary

Positive class: ASD (1 = ASD (positive class), 0 = TD). Primary metric: test ROC-AUC. Values are percentages unless noted.
Checkpoints were selected by validation ROC-AUC; the test partition was not used for selection.

## Methods

`SD folds` = SD (ddof=1) across fold means, after averaging seeds inside each fold. `SD seeds` = mean of the within-fold SD across seeds.

| Atlas:method | Provenance | Folds | Seeds | Metric | Mean | SD folds | SD seeds | Undefined runs |
|---|---|---|---|---|---|---|---|---|
| aal:baseline_fc_logreg | not_applicable | 10 | n/a | auc | 68.80 | 4.50 | n/a | 0 |
| aal:baseline_fc_logreg | not_applicable | 10 | n/a | acc | 65.55 | 3.99 | n/a | 0 |
| aal:baseline_fc_logreg | not_applicable | 10 | n/a | balanced_acc | 64.84 | 4.37 | n/a | 0 |
| aal:baseline_fc_logreg | not_applicable | 10 | n/a | macro_f1 | 64.64 | 4.68 | n/a | 0 |
| aal:baseline_fc_logreg | not_applicable | 10 | n/a | asd_sensitivity | 55.77 | 10.74 | n/a | 0 |
| aal:baseline_fc_logreg | not_applicable | 10 | n/a | td_specificity | 73.91 | 4.71 | n/a | 0 |
| aal:pretrained/attention | verified_fold_specific | 10 | 3 | auc | 67.43 | 5.30 | 2.92 | 0 |
| aal:pretrained/attention | verified_fold_specific | 10 | 3 | acc | 61.96 | 4.47 | 2.79 | 0 |
| aal:pretrained/attention | verified_fold_specific | 10 | 3 | balanced_acc | 61.51 | 4.75 | 2.72 | 0 |
| aal:pretrained/attention | verified_fold_specific | 10 | 3 | macro_f1 | 60.63 | 4.96 | 3.22 | 0 |
| aal:pretrained/attention | verified_fold_specific | 10 | 3 | asd_sensitivity | 55.19 | 11.96 | 11.70 | 0 |
| aal:pretrained/attention | verified_fold_specific | 10 | 3 | td_specificity | 67.83 | 8.24 | 12.04 | 0 |
| aal:pretrained/mean | verified_fold_specific | 10 | 3 | auc | 67.14 | 4.89 | 1.34 | 0 |
| aal:pretrained/mean | verified_fold_specific | 10 | 3 | acc | 62.65 | 4.31 | 3.11 | 0 |
| aal:pretrained/mean | verified_fold_specific | 10 | 3 | balanced_acc | 62.13 | 4.37 | 3.09 | 0 |
| aal:pretrained/mean | verified_fold_specific | 10 | 3 | macro_f1 | 61.29 | 4.64 | 3.75 | 0 |
| aal:pretrained/mean | verified_fold_specific | 10 | 3 | asd_sensitivity | 54.70 | 12.92 | 9.72 | 0 |
| aal:pretrained/mean | verified_fold_specific | 10 | 3 | td_specificity | 69.55 | 11.34 | 9.46 | 0 |

## Paired attention - mean differences

### aal:pretrained:attention-mean

30 pairs over folds [0, 1, 2, 3, 4, 5, 6, 7, 8, 9] and seeds [23, 42, 47].

| Metric | Mean diff | SD across folds | SD across seed means | Mean within-fold seed SD | Min fold | Max fold | Folds +/-/0 |
|---|---|---|---|---|---|---|---|
| auc | 0.30 | 2.39 | 1.72 | 2.52 | -3.16 | 2.70 | 6/4/0 |
| acc | -0.68 | 3.10 | 1.93 | 3.15 | -5.30 | 4.60 | 5/4/1 |
| balanced_acc | -0.62 | 3.11 | 1.83 | 3.41 | -5.64 | 3.82 | 6/4/0 |
| macro_f1 | -0.67 | 3.66 | 1.98 | 4.21 | -7.49 | 4.11 | 5/5/0 |
| asd_sensitivity | 0.49 | 10.24 | 4.11 | 15.01 | -10.57 | 20.83 | 4/6/0 |
| td_specificity | -1.72 | 9.24 | 5.37 | 12.07 | -20.57 | 13.48 | 4/6/0 |

## Reading these numbers

- Repeated seeds reuse the same test subjects, so they measure training variability, not a new population.
- Cross-validation training sets overlap, so folds are not independent samples. No p-value is reported here.
- A single fold, or the best fold, is not evidence of improvement.
- Random subject-level folds share acquisition sites; this is not unseen-site generalization.
