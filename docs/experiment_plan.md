# Experiment plan: mean vs attention pooling for ASD/TD classification

## Question

Does replacing uniform mean pooling with ROI-adaptive linear attention pooling improve ASD/TD classification under a controlled evaluation?

Attention pooling is an established readout evaluated in this setting, not a new architecture. No improvement is assumed.

## Primary comparison

| Item | Choice | Reason |
|---|---|---|
| Estimand | Mean paired test ROC-AUC difference, attention minus mean | Paired on fold and seed |
| Positive class | ASD (label 1) | Fixed in the data build |
| Data | ABIDE PCP, CPAC `filt_noglobal`, as built by `prepare_abide_real.py` | Existing pipeline |
| Atlas | `aal` | Existing downstream atlas; one atlas only |
| Encoder initialisation | Fold-specific pretrained checkpoint | Train-only pretraining |
| Encoder training | Fine-tuned end to end | Existing setup |
| Partitions | 10 outer folds; 11% of the remainder as validation | Existing split code, seed 42 |
| Seeds | 42, 23, 47 | 42 is the pipeline seed. The others come from the repo's seed list. |

## Held constant between arms

Each is enforced or recorded per run. `held_constant_digest` and `init_digests` must match within a pair, or `aggregate` stops.

| Setting | Value |
|---|---|
| Architecture | L = 4, d = 256, 8 heads, FFN 256, K = 64 |
| Dropout | 0.0 |
| Encoder initial parameters | Identical (hash checked) |
| Classifier initial parameters | Identical (hash checked) |
| Data partitions and order | Same `splits.json`; order comes from a generator seeded by the run seed |
| Loss | Cross-entropy |
| Optimizer | Adam, lr 5e-4, betas (0.9, 0.999) |
| Schedule | 10% warmup, cosine decay to 0.1 × lr |
| Batch size | 128 |
| Epochs | 50 |
| Gradient clipping | Global norm 5.0 |
| Checkpoint selection | Maximum validation ROC-AUC; ties go to the earliest epoch |

These are existing defaults, fixed before seeing results. No tuning is planned. A later learning-rate search would use validation only and the same grid for both arms.

**Known remaining differences between arms:**
- The attention arm has 256 more parameters (`w`).
- `w`'s gradient counts toward the global clipping norm, so clipped updates can differ slightly. This is deliberate: the same rule applies to all trainable parameters.
- `w` starts at zero, so both arms compute the same function until the first update. Differences after that come from attention.

## Pretraining boundary

Primary runs need fold-specific checkpoints pretrained only on that fold's training subjects. `run` checks this before loading a checkpoint:
- saved `splits.json` matches this fold's partitions
- `pretrain_log.json` reports `test_in_pretrain = 0`, `val_in_pretrain = 0`, and a subject count equal to the fold's training set
- architecture in `run_config.json` matches
- downstream atlas was among the pretraining atlases

| Provenance status | Meaning | How to describe results |
|---|---|---|
| `verified_fold_specific` | All checks passed | Inductive with respect to pretraining, based on saved logs and splits |
| `unverified` | A check failed; requires `--allow_unverified_checkpoint` | **Do not call leakage-free** |
| `random_init` | `--init scratch` | Preliminary; says nothing about the pretrained encoder |

A checkpoint pretrained on all subjects would be a transductive setting: test subjects' FC influenced the encoder, even without labels. It fails verification and must not be used for an inductive claim.

Checkpoints absent? Pretraining is never launched automatically. `run` stops and prints the command.

## Baseline

FC upper triangle (excluding the diagonal), `StandardScaler` fitted on train only, and L2 logistic regression. `C` is chosen from `1e-5` to `1` on validation AUC, with ties going to the smaller `C`. The model is not refit on train + validation, matching the neural runs. Same subjects and same partitions. It is deterministic, so it has one result per fold.

This baseline shows whether the encoder adds value beyond a simple method. Baseline results are context only and do not change the primary comparison.

## Metrics

Primary: ROC-AUC. Secondary: accuracy, balanced accuracy, macro F1, ASD sensitivity, TD specificity, confusion matrix. If a partition has one class, AUC is reported as undefined. Validation AUC undefined stops the run, because selection would be impossible.

## Reporting

Report in this order:
1. Per-fold and per-seed values (`per_run.csv`).
2. Mean of fold means for each method, with SD across folds (ddof=1).
3. Mean paired difference, with these reported separately:
   - SD across folds
   - SD across seed means
   - mean within-fold SD across seeds
   - min and max fold
   - counts of folds positive, negative and zero
4. Diagnostics: `val_attention_entropy` and `scorer_weight_norm`. Normalised entropy near 1 means attention stayed close to uniform, so the arms are nearly the same model.

Caveats that must accompany any result:
- Repeated seeds use the same test subjects, so they measure training variability only.
- Cross-validation training sets overlap, so folds are not independent. The SD across folds is descriptive, and naive standard errors would be too small.
- No p-value is used as the decision. Subject-level predictions are saved so a more careful analysis can be added and audited.
- Folds are random by subject and share sites. This is **not** unseen-site generalization.
- Results apply to this cohort, this preprocessing and this atlas.

## Pre-specified interpretation

Proposed before any real result exists. Change it only before looking at results, and record the change.

| Observed | Conclusion |
|---|---|
| Mean ΔAUC ≥ +1 point, at least 7 of 10 folds positive, and consistent sign across all seeds | Suggestive benefit in this setting; needs replication. Not a general claim. |
| Mean ΔAUC ≤ −1 point, at least 7 of 10 folds negative, and consistent sign across all seeds | Suggestive harm in this setting |
| Anything else | No clear difference at this sample size |

The thresholds are a descriptive heuristic, not a significance test. For scale, historical pretrained-vs-scratch paired fold differences had an SD of about 2 AUC points. Effects well under that are hard to separate from noise here.

## Historical results

Historical runs selected on validation accuracy, so they are **not** the mean arm of this experiment. The new `mean` arm is a matched rerun with validation-AUC selection. Do not mix numbers from `exp_results/real_abide/` into paired differences.

## Stages

| Stage | Runs | Purpose |
|---|---|---|
| A. Local checks | Synthetic tests | Done; see runbook |
| B. Data | `audit-data` must pass | Confirms cohort, labels and alignment |
| C. One fold | Pretrain fold 0, then 2 arms × 1 seed, plus baseline | Validates the real-data pipeline. **Not an answer.** |
| D. Full comparison | 10 pretrainings, 60 neural runs, 10 baseline fits | Answers the question |
| E. Optional | Attention-weight analysis | Exploratory, only after D |

Stage D uses 10 folds × 3 seeds × 2 arms. Runtime is not estimated, because no GPU run of this code has happened. Stage C gives a measurement.

## Stage E (not implemented yet)

Attention weights can be returned with `return_attention=True`, and `selected_model.pth` is saved per run. An export step is deliberately deferred until D is finished. When added it must:
- use held-out subjects only
- verify ROI order against `roi_labels__<atlas>`
- check weight stability across folds and seeds
- discuss confounding by site, age, sex and motion
- not interpret weights as causal importance or as biomarkers

## Out of scope for now

Multi-atlas fusion, new spatial biases, SC–FC coupling, architecture search.
