# Project audit: MV-BrainFM reproduction, for the pooling experiment

Audit date: 2026-11-03. Machine: Windows 11, NVIDIA RTX 5060 (8 GB).
Audited code: `origin/main` at `d7c8663`. The reflog shows that ref was fetched on 2026-11-03 at 20:15. This session could not query the remote itself, because `git ls-remote` needs credentials it does not have.

Evidence labels:
- **Verified**: seen directly in code or files during this audit.
- **Recorded**: stated by a committed artifact, not re-derived here.
- **Unverified**: cannot be checked without files that are missing here.

## 1. Summary

| Question | Finding |
|---|---|
| Right project? | Yes. It holds the official code, a reproduction, and an ABIDE pipeline. |
| Real data here? | **No.** `datasets/` does not exist. |
| Checkpoints, splits or per-fold logs here? | **No.** They were never committed. |
| Attention pooling results? | **None.** The 2026-10-05 report states that no results exist yet. |
| Encoder exposes per-ROI representations? | **Yes.** No encoder change was needed. |
| Test data used for selection in the existing pipeline? | No, but see P2 and P3. |
| ComBat, scaler or feature selector leakage? | Not present. None of them exists in this repository's code. |

The existing results cannot answer the pooling question. They select on validation **accuracy**, save no predictions, and have no attention arm. New matched runs are required.

## 2. Repository state

- When the audit began, local `main` was 5 commits behind `origin/main`. Those commits add the committed results and `fixed-split`.
- Work is on the local branch `feature/attention-pooling`, created from `origin/main`. Nothing was pushed.
- During the session, local `main` moved from `f9b95d9` to `d7c8663` by `pull: fast-forward` at 20:48:51 (reflog). No command in this session ran that pull. GitHub Desktop was open at the time and may have done it, but the reflog does not name the program. A fast-forward discards nothing.
- No `AGENTS.md` or `CLAUDE.md` exists.
- `git` is not on `PATH`. A copy ships with GitHub Desktop. Conda is not on `PATH` either.

## 3. Entry points

| Role | File | Status |
|---|---|---|
| Official pretraining and fine-tuning | `original/main_pretrain.py`, `original/main_finetune.py` | **Does not run as-is.** `FastMoEFFN` and `get_disease_embeddings` are undefined. `DiseaseGraphClassifier` calls the encoder with wrong arguments (`original/models/BNFM.py:21`). |
| Encoder | `MVBrainFM`, `my_work/reproduction/mvbrainfm_repro.py:233` | Usable |
| Mean pooling | `mvbrainfm_repro.py:251`, `g = h.sum(dim=1) / N` | Usable |
| Classifier | `Classifier`, `mvbrainfm_repro.py:255` | One linear layer |
| Data build | `my_work/reproduction/prepare_abide_real.py` | Not run here |
| Fold-aware pretraining | `run_abide_pipeline.py:139`, `pretrain_fold` | Exercised on synthetic data in this audit |
| Fine-tuning and evaluation | `run_abide_pipeline.py:158`, `finetune_fold` | Read, not run |
| Result aggregation | `run_abide_pipeline.py:293` (`cmd_compare`), `:331` (`cmd_fixed_split`) | Read, not run |

Encoder output (Verified): `forward` returns `(g, h, node_emb)`. `h` has shape `[batch, n_rois, hidden_dim]`, and the default `hidden_dim` is 256. A check with random inputs gave `H = (8, 116, 256)`.

## 4. Data

Nothing below could be checked on real data here.

The following were searched by file name and not found: `abide_multiatlas*`, `pretrained_encoder*`, `Phenotypic_V1_0b*` and `*_rois_aal.1D`, under `C:\Users\konyang`, `C:\Temp` and `C:\woong`. `C:` is the only mounted drive. Other top-level folders of `C:` were not searched.

| Item | Status | Source |
|---|---|---|
| Cohort | Recorded: 871 subjects, 468 TD and 403 ASD | `exp_results/real_abide/run_config.json` |
| Atlases | Recorded: `cc200`, `aal`, `ho` | same file |
| ROI counts | Documented, unverified: 200, 116, 111 | `my_work/reproduction/README.md` |
| Downstream atlas | Recorded: `aal` | `run_config.json` |
| Tensor format | Verified in code: `conn__<atlas>` float32 `[S, N, N]`, raw Pearson r, no Fisher z | `prepare_abide_real.py:425`, `:295` |
| Subject IDs | Verified in code: ABIDE `FILE_ID`; sorted by `SUB_ID` | `prepare_abide_real.py:109`, `:418` |
| Diagnosis coding | Verified in code: `DX_GROUP` 1 maps to label 1 (ASD), 2 maps to label 0 (TD) | `prepare_abide_real.py:67` |
| Age, sex, site, motion | In `metadata.csv` by design. Values and missingness **unverified** | `prepare_abide_real.py:435` |
| Non-finite values | Time series with NaN or Inf are dropped by the build. **Unverified on the built file** | `prepare_abide_real.py:289` |
| Repeated subjects | The build aborts on repeated `FILE_ID` or `SUB_ID`. Result **unverified** | `prepare_abide_real.py:107` |
| Atlas views aligned | Enforced by construction and checked against raw files during build. **Unverified on the built file** | `prepare_abide_real.py:463` |

`run_pooling_experiment.py audit-data` performs these checks once the file exists. It also compares scan length `T` across atlas views, which tests alignment without raw files.

Constant ROIs need a look when data returns. A zero-variance ROI produces NaN correlations that `pearson_fc` turns into 0 (`mvbrainfm_repro.py:88`). These subjects are kept by default and only counted (`prepare_abide_real.py:292`). The encoder and pooling do not mask them, so attention could weight a meaningless ROI. The audit reports the count.

## 5. Existing artifacts

| Artifact | Here? | Notes |
|---|---|---|
| `exp_results/real_abide/comparison.{md,json}` | Yes | 10-fold, pretrained vs scratch |
| `exp_results/real_abide/fixed_split_01/fixed_split_summary.{md,json}` | Yes | One split, 10 seeds, learning-rate grid |
| `exp_results/real_abide/run_config.json` | Yes | Python 3.12.10, torch 2.11.0+cu128, seed 42, time 2026-09-29T20:54:28 |
| `splits.json` | **No** | Gitignored |
| `fold_XX/pretrained_encoder.pth`, `pretrain_log.json` | **No** | Gitignored |
| Per-fold `finetune_*.json` | **No** | Gitignored |
| Fine-tuned checkpoints | **Never saved** | `finetune_fold` has no save call |
| Held-out predictions | **Never saved** | Only summary metrics are written |
| `original/data/abide/{train,val,test}.index` | Yes | Row positions for the authors' own dataset, not subject IDs. Values exceed 871, so they cannot be mapped to this cohort. |

**Checkpoint contents (Verified in code).** `pretrained_encoder.pth` is a flat encoder `state_dict`, selected by lowest pretraining **training** loss (`mvbrainfm_repro.py:515`). It has no decoder, alignment or classifier head. The new `selected_model.pth` is a fine-tuned file with a different layout, and `load_encoder_checkpoint` refuses to load it as a pretraining checkpoint.

**Recorded historical results (not re-run):**

| Protocol | Pretrained test AUC | Scratch test AUC | Selection | Spread |
|---|---|---|---|---|
| 10-fold CV, lr 5e-4 | 66.58 ± 3.94 | 66.51 ± 4.12 | val accuracy | SD over folds, ddof=0 |
| Split 1 only, 10 seeds | 67.34 ± 2.37 (lr 5e-4) | 63.55 ± 1.95 (lr 7e-4) | val accuracy for epoch and lr | SD over seeds, one test set of 87 |

The second row's small p-value compares seeds on one test set, so it does not establish a population effect. The 10-fold result shows no clear AUC difference (+0.06 points). From the committed per-fold values, the SD of the paired fold differences is about 2.0 points (ddof=1). That gives a rough idea of the noise any pooling comparison faces.

## 6. Evaluation correctness

| Question | Answer | Evidence |
|---|---|---|
| Test used to select epochs? | **No** in the ABIDE pipeline. Test is evaluated every epoch, but selection uses validation accuracy. | `run_abide_pipeline.py:179`, `:185` |
| Test used to select learning rate? | **No** for `fixed-split`, which picks on validation. It also prints a test-selected value, labelled optimistic. | `:373`, `:374` |
| Official code's learning-rate choice | Unclear. `main.sh` sweeps learning rates, and the CSV row holds only test metrics at the best validation epoch. | `original/main.sh:16`, `original/main_finetune.py:424` |
| Scalers, selectors or harmonization before splitting? | **None exist.** A search for ComBat, harmonization, `StandardScaler` and `fit_transform` finds nothing. | whole-repo search of `.py` files |
| Harmonization using held-out diagnosis? | Not applicable. | same |
| Validation or test subjects in pretraining? | **No** in `run_abide_pipeline.py`: it pretrains on `split["train"]`. Its leakage check does not independently prove this; see P4. | `:139` |
| `mvbrainfm_repro.py --npz` path | **Yes, leaks** when the same cohort is used for both stages. The README warns about this. Do not use it for this experiment. | `mvbrainfm_repro.py:695` |
| Can one subject cross partitions? | **No** for ABIDE: one row per subject, split by index, IDs saved. Unverified on real files. | `run_abide_pipeline.py:111` |
| Reported numbers are held-out? | **Yes**, from test at the best validation epoch. | `:185` |
| Negative FC handling | Encoder: kept as signed input features (`Linear`), which is fine. Pretraining alignment only: `adj = x > 0.3` removes negative and weak edges, a deliberate repo convention. | `mvbrainfm_repro.py:359` |
| NaN predictions replaced? | Not with 0.5, but NaN can pass unnoticed; see P1. | `mvbrainfm_repro.py:546` |
| Labels consistent? | **Yes** in code. Sensitivity is ASD recall and AUC uses `prob[:, 1]`. | `mvbrainfm_repro.py:547`, `:555` |

### Issues reported for the older ABIDE GNN project

That repository is separate and was not inspected. Status in **this** workspace:

| Issue | Present here? |
|---|---|
| Test-based epoch selection | No |
| Full-cohort ComBat with diagnosis | No; no ComBat at all |
| NaN training losses | The training-loss check exists. Committed summaries are finite. Per-epoch logs are absent, so this is unverified for past runs. |
| Placeholder structural connectivity | No structural connectivity. `original/main_finetune.py:244` has a thresholded FC adjacency marked "placeholder", on an official path that does not run. |
| False SC–FC coupling parameter | No. "coupling" appears only in the synthetic data generator (`mvbrainfm_repro.py:451`). |

## 7. Confirmed problems

These are in existing code. Existing scripts were left unchanged; the new code avoids each one.

| ID | Problem | Location | Effect | New code |
|---|---|---|---|---|
| P1 | `compute_metrics` turns any `ValueError` from AUC into NaN. Non-finite logits become a NaN AUC, while accuracy still comes from `argmax`, which yields a number. Summaries use `nanmean`, which drops NaNs without notice. | `mvbrainfm_repro.py:549`, `:612`; `run_abide_pipeline.py:312` | A failed run can look like a result | Fails on non-finite logits, loss, gradient or probability. Undefined AUC is `None`, with a reason and a count. |
| P2 | Selection uses validation accuracy, while the primary metric here is AUC. With about 87 validation subjects, accuracy moves in steps of about 1.1 points and ties resolve to the earliest epoch. | `run_abide_pipeline.py:185` | Historical results are not directly comparable | Selects on validation AUC |
| P3 | Test is evaluated every epoch. It does not affect selection, but it invites misuse and costs time. | `:179` | Weak safeguard | Test is read once, after training. `train_and_select` does not receive test rows. |
| P4 | `leakage_check(split, split["train"])` compares a set with itself, so `pretrain_equals_train` is always true. The real guarantee is that `pretrain_fold` uses `split["train"]`. | `:195`, `:341` | The log entry is weaker than it looks | The record is used, along with saved splits, subject counts and architecture |
| P5 | No predictions, confusion matrix or balanced accuracy are saved. No fine-tuned checkpoint is saved. No code revision is recorded. | `finetune_fold` | Cannot audit or analyse later | All saved per run |
| P6 | `run_config.json` is overwritten by every `run` call. | `:232` | Weak provenance; running the old pipeline with its default `--out` overwrites a committed file | Config per run; new output directories |
| P7 | Fold-specific pretraining shuffles with a hard-coded `default_rng(42)`, regardless of `--seed`. | `mvbrainfm_repro.py:493` | Minor; pretraining seed variation is partial | Recorded as a limitation. Pretraining is not varied by seed here. |
| P8 | Non-strict checkpoint loading. `mvbrainfm_repro.finetune` prints differences for fold 0 only; `finetune_fold` stores them without failing. | `mvbrainfm_repro.py:592`; `run_abide_pipeline.py:168` | A mismatched checkpoint may pass unnoticed | Key differences raise an error |
| P9 | Splits are stratified by diagnosis only. | `run_abide_pipeline.py:101` | Results do not show unseen-site generalization | Same splits, reported honestly, with site overlap recorded |

## 8. What is usable, missing and unverified

**Usable:** the encoder, atlas encoding and distance-biased attention; fold-aware pretraining; deterministic split code; the data-build code with its validation command.

**Missing here:** the ABIDE `.npz` and metadata; `splits.json`; fold checkpoints; a GPU Python environment. The recorded environment (Python 3.12.10, torch 2.11.0+cu128) was not found. Conda envs with torch: only `sun1`, which is CPU-only and appears to be separate from this project, so it was used read-only.

**Unverified:**
- All properties of the real data listed in section 4
- Whether new splits match the historical ones. Same code, seed and cohort should give the same splits, but the old file is gone.
- GPU execution of the new code
- `tests/test_abide_pipeline.py`: `sun1` has no `nibabel`, so this older test was not run. The new test does exercise `run_abide_pipeline.py run --stage pretrain`.
- `my_work/weekly_reports/261005.pdf`: no PDF tool is available here. Only its status statement could be decoded. Its remaining pages were not reviewed.

## 9. Smallest valid experiment

One atlas (`aal`), one outer fold, one seed, both pooling arms, and the FC baseline, using a fold-specific checkpoint from `run_abide_pipeline.py run --stage pretrain`. This validates the pipeline but cannot answer the question. The answer needs all 10 folds. See `docs/experiment_plan.md`.
