# Pooling comparison summary

Positive class: ASD (1 = ASD (positive class), 0 = TD). Primary metric: test ROC-AUC. Values are percentages unless noted.
Checkpoints were selected by validation ROC-AUC; the test partition was not used for selection.

## Warnings

- some results were produced from a changed or unknown working tree state

## Methods

`SD folds` = SD (ddof=1) across fold means, after averaging seeds inside each fold. `SD seeds` = mean of the within-fold SD across seeds.

| Atlas:method | Provenance | Folds | Seeds | Metric | Mean | SD folds | SD seeds | Undefined runs |
|---|---|---|---|---|---|---|---|---|
| aal:baseline_fc_logreg | not_applicable | 1 | n/a | auc | 64.00 | n/a | n/a | 0 |
| aal:baseline_fc_logreg | not_applicable | 1 | n/a | acc | 50.00 | n/a | n/a | 0 |
| aal:baseline_fc_logreg | not_applicable | 1 | n/a | balanced_acc | 50.00 | n/a | n/a | 0 |
| aal:baseline_fc_logreg | not_applicable | 1 | n/a | macro_f1 | 45.05 | n/a | n/a | 0 |
| aal:baseline_fc_logreg | not_applicable | 1 | n/a | asd_sensitivity | 80.00 | n/a | n/a | 0 |
| aal:baseline_fc_logreg | not_applicable | 1 | n/a | td_specificity | 20.00 | n/a | n/a | 0 |
| aal:scratch/attention | random_init | 1 | 1 | auc | 59.00 | n/a | n/a | 0 |
| aal:scratch/attention | random_init | 1 | 1 | acc | 60.00 | n/a | n/a | 0 |
| aal:scratch/attention | random_init | 1 | 1 | balanced_acc | 60.00 | n/a | n/a | 0 |
| aal:scratch/attention | random_init | 1 | 1 | macro_f1 | 59.60 | n/a | n/a | 0 |
| aal:scratch/attention | random_init | 1 | 1 | asd_sensitivity | 50.00 | n/a | n/a | 0 |
| aal:scratch/attention | random_init | 1 | 1 | td_specificity | 70.00 | n/a | n/a | 0 |
| aal:scratch/mean | random_init | 1 | 1 | auc | 59.00 | n/a | n/a | 0 |
| aal:scratch/mean | random_init | 1 | 1 | acc | 65.00 | n/a | n/a | 0 |
| aal:scratch/mean | random_init | 1 | 1 | balanced_acc | 65.00 | n/a | n/a | 0 |
| aal:scratch/mean | random_init | 1 | 1 | macro_f1 | 64.91 | n/a | n/a | 0 |
| aal:scratch/mean | random_init | 1 | 1 | asd_sensitivity | 60.00 | n/a | n/a | 0 |
| aal:scratch/mean | random_init | 1 | 1 | td_specificity | 70.00 | n/a | n/a | 0 |

## Paired attention - mean differences

### aal:scratch:attention-mean

1 pairs over folds [0] and seeds [42].

| Metric | Mean diff | SD across folds | SD across seed means | Mean within-fold seed SD | Min fold | Max fold | Folds +/-/0 |
|---|---|---|---|---|---|---|---|
| auc | 0.00 | n/a | n/a | n/a | 0.00 | 0.00 | 0/0/1 |
| acc | -5.00 | n/a | n/a | n/a | -5.00 | -5.00 | 0/1/0 |
| balanced_acc | -5.00 | n/a | n/a | n/a | -5.00 | -5.00 | 0/1/0 |
| macro_f1 | -5.32 | n/a | n/a | n/a | -5.32 | -5.32 | 0/1/0 |
| asd_sensitivity | -10.00 | n/a | n/a | n/a | -10.00 | -10.00 | 0/1/0 |
| td_specificity | 0.00 | n/a | n/a | n/a | 0.00 | 0.00 | 0/0/1 |

## Reading these numbers

- Repeated seeds reuse the same test subjects, so they measure training variability, not a new population.
- Cross-validation training sets overlap, so folds are not independent samples. No p-value is reported here.
- A single fold, or the best fold, is not evidence of improvement.
- Random subject-level folds share acquisition sites; this is not unseen-site generalization.
