# MV-BrainFM reproduction

`mvbrainfm_repro.py` is a single-file reproduction of MV-BrainFM (arXiv:2603.20348). It includes the model, both pretraining objectives, fine-tuning, cross-validation and metrics. It needs only `torch`, `numpy` and `scikit-learn`, so it runs without `dgl` and without the original `/data2/...` data paths.

The mean vs attention pooling experiment lives in `pooling.py` and `run_pooling_experiment.py`. See [`docs/research_runbook.md`](../../docs/research_runbook.md).

## Run

```bash
# CPU smoke test (~3-4 min)
python my_work/reproduction/mvbrainfm_repro.py all --quick

# Paper hyper-parameters (L=4, d=256, 8 heads, K=64, N_super=50, P=16, 20 + 50 epochs, 10-fold)
python my_work/reproduction/mvbrainfm_repro.py all

# Real data
python my_work/reproduction/mvbrainfm_repro.py pretrain --npz hbn.npz adni.npz abide.npz --save ckpt.pth
python my_work/reproduction/mvbrainfm_repro.py finetune --npz abide.npz --atlas schaefer100 --pretrained ckpt.pth --lr 5e-4
```

In `all` mode the script pretrains, fine-tunes the pretrained encoder, then fine-tunes a from-scratch encoder as a baseline. It writes the results to `report.json`, next to the checkpoint.

> **Leakage warning.** With `--npz`, `mvbrainfm_repro.py` pretrains on every subject in the files and then cross-validates on the last file. If the same cohort is used for both, test subjects are seen during pretraining. For ABIDE, use `run_abide_pipeline.py` instead (see [Real ABIDE Reproduction](#real-abide-reproduction)).

## Real-data `.npz` format (one file per cohort)

| key | shape | meaning |
|---|---|---|
| `conn__<atlas>` | `[S, N_a, N_a]` | Pearson FC. Row *s* must be the same subject in every atlas. |
| `coords__<atlas>` | `[N_a, 3]` | ROI centroids (MNI mm) |
| `labels` | `[S]` | class labels (can be dummy values for pretraining-only cohorts) |

## Code map (paper equation → function)

| Paper | Reproduction | Original repo |
|---|---|---|
| Eq. 1–4 Random Fourier Atlas Encoder | `RandomFourierAtlasEncoder` | `attention.RandomFourierPositionalEncoding` |
| Eq. 5–7 Gaussian distance bias | `CoordEncoder` | `attention.CoordEncoder` |
| Eq. 8–10 DASA | `DistBiasedSelfAttention` | `attention.DistBiasedSelfAttention` |
| Eq. 11 DBT layer | `DBTLayer` | `BNFM.BrainNetAttentionLayer` |
| Encoder | `MVBrainFM` | `BNFM.MVBNFM` |
| Eq. 12–15 Node alignment + L_ent | `NodeAlignment` | `ConsistancyAE.NodeAlignment` |
| Eq. 16–17 L_rec | `ConsistencyPretrainer.masked_reconstruction` | `ConsistancyAE._reconstruct_from_same_view` |
| Eq. 18–20 L_cc | `ClusteringConsistencyLoss` | `losses.ClusteringConsistencyLoss` |
| Eq. 21 total loss | `ConsistencyPretrainer.forward` | `ConsistancyAE.forward` |
| Fine-tuning | `finetune` | `main_finetune.FoldRunner` |

## Where this differs from the repo (and why)

The paper text and the official code disagree in a few places. By default the script follows the code, because the code produced the reported numbers.

- **`FastMoEFFN` and `get_disease_embeddings` are not defined in the repo.** The repo always runs with `moe_experts=1`, so the script uses an ordinary 2-layer FFN in their place. The disease embeddings are never read in `forward()`, so the script leaves them out.
- **`DiseaseGraphClassifier` calls the encoder with the wrong arguments** (5 arguments, but `MVBNFM.forward` accepts 2–3). The script's `Classifier` fixes the call.
- **Reconstruction target (L_rec).** The code masks the encoder's node tokens and reconstructs the atlas-encoder output. The paper masks the supernodes instead. `--rec_mode paper` switches to the paper's version.
- **L_rec is summed over views** in the code; the paper averages it.
- **The sign of L_ent.** The code adds entropy to the loss, which minimises it. The paper text says the term should encourage high entropy. The script keeps the code's behaviour.
- **The graph-level cross-view loss in ConsistancyAE** is computed but never added to the total loss, so the script omits it.

## Synthetic data

`SyntheticBrain` generates a point cloud shaped like an MNI brain with 8 latent networks. Each atlas is a Voronoi parcellation of that cloud with a different number of ROIs, so one subject produces several brain networks that share the same underlying connectome. The class label strengthens the coupling between two networks. A logistic regression on the FC upper triangle reaches about 97% accuracy on this data, which confirms the label is learnable. The synthetic data only checks that the pipeline works. It does not reproduce the paper's reported numbers, which need the real 17 datasets.

## Real ABIDE Reproduction

This is a preliminary real-data run of the MV-BrainFM pipeline on one public cohort. It does not reproduce the paper's 17-dataset results. Every stage runs on the school computer. Nothing here downloads data unless you run `download`.

| File | Role |
|---|---|
| `prepare_abide_real.py` | `check-env`, `download`, `build`, `validate` |
| `run_abide_pipeline.py` | `smoke`, `run --stage pretrain/finetune/scratch/all`, `compare`. Reuses the model and loops of `mvbrainfm_repro.py` unchanged. |
| `requirements_abide.txt` | Python dependencies |
| `tests/test_abide_pipeline.py` | Offline test on a tiny fake ABIDE layout (no network, under a minute) |

### 1. Data source
ABIDE Preprocessed Connectomes Project (PCP, Craddock et al. 2013, the paper's reference [50]). Files come from `https://s3.amazonaws.com/fcp-indi/data/Projects/ABIDE_Initiative`, using the same URL layout as `nilearn.datasets.fetch_abide_pcp` (nilearn itself is not needed).

### 2. Pipeline and derivative
Default `--pipeline cpac --strategy filt_noglobal` (band-pass filtered, no global signal regression). The derivative is the per-ROI mean time series `rois_<atlas>` (`.1D` files). The paper does not say which PCP pipeline or strategy produced its ABIDE networks, so both are flags (`cpac|ccs|dparsf|niak`, `{filt,nofilt}_{global,noglobal}`). Only `cpac/filt_noglobal` was checked by hand.

### 3. Selected atlases
`cc200` (Craddock 200, functional), `aal` (AAL 116, anatomical) and `ho` (Harvard-Oxford, 111 ROIs in PCP). Why these three:
- All three are PCP ROI derivatives with a label map in `Resources/`.
- Their `.1D` headers match the label maps exactly.
- They cover two parcellation types and three resolutions.
- They correspond to atlases the repo already uses: `aal116`, and `craddock200` in HBN / REST-meta-MDD pretraining.

The downstream (fine-tuning) atlas is `aal`, the only ABIDE atlas the paper also evaluates (Table I). Schaefer atlases are **not** PCP ROI derivatives. Using them would mean downloading `func_preproc` NIfTI volumes and parcellating them yourself, which is out of scope here. Other valid `--atlases` values are `cc400` (392 ROIs), `dosenbach160` (161 ROIs), `ez` and `tt`. The last two were not checked by hand, but the per-file header check still applies to them.

### 4. QC
`--qc nilearn` (default) applies the same rater filter as `fetch_abide_pcp(quality_checked=True)`:
- `qc_rater_1 = OK`
- `qc_{anat,func}_rater_2 ∈ {OK, maybe}`
- `qc_{anat,func}_rater_3 = OK`

On the phenotype file (2026-09-28), 1035 subjects have files and 871 pass QC (ASD 403 / TD 468, 20 sites). `--qc none` keeps all 1035. After QC, the pipeline drops a subject if any selected atlas has:
- a missing or unreadable file
- an ROI header different from the atlas label map
- NaN or Inf in the time series
- fewer than `--min_timepoints` (default 50) time points

Zero-variance ROIs are kept, so their FC row is 0 as `pearson_fc` produces, and are counted per subject in `metadata.csv`. `--max_constant_rois N` drops those subjects instead. If any file's ROI header does not match the label map, the build **stops**. `--max_header_mismatch` sets a tolerance.

### 5–7. Preprocessing, subject matching, FC
- Subjects are keyed by `FILE_ID` and sorted by `SUB_ID`. The final set is the **intersection** of subjects that pass every check in **every** atlas.
- Every atlas array is filled in that single order. Before `build` finishes it asserts:
  - `npz subject_ids == subject_ids.npy == metadata.csv`
  - labels match `DX_GROUP`
  - `--verify_subjects` random rows per atlas, **re-derived from the raw `.1D` files**, match the saved FC
- FC is `pearson_fc(ts.T)` from `mvbrainfm_repro.py`: `np.corrcoef`, NaN/Inf → 0, diagonal = 1, symmetrised, `float32`. This is the same convention as the repo's `corr_from_bold_np`.
- **No Fisher-z**, because neither the repo nor the paper applies one, and the repo's `adj = FC > 0.3` threshold assumes raw r.
- Per-subject FC is cached, so `build` resumes after an interruption.

### 8. ROI coordinates
For each atlas, the centroid of every label in the PCP label map is computed in world space (MNI mm, 3 mm grid) with the image affine. ROI order is the ascending label order. This equals the `.1D` column order: every file's `#<label>` header is compared with the label map, and a mismatch drops the subject or stops the build. Checks:
- centroids are finite, distinct and inside an MNI-sized box
- for `cc200`, centroids match the official `CC200_ROI_labels.csv` centre of mass (checked: ≤ 0.08 mm)

Centroids are written to `processed/coords/<atlas>_centroids.csv`.

### 9. Output format
`datasets/ABIDE/processed/`:

| File / key | Content |
|---|---|
| `abide_multiatlas.npz` → `conn__<atlas>` | float32 `[S, N_a, N_a]` |
| `abide_multiatlas.npz` → `coords__<atlas>` | float32 `[N_a, 3]`, MNI mm |
| `abide_multiatlas.npz` → `labels` | int64 `[S]`, **1 = ASD, 0 = TD**, so sensitivity = ASD recall |
| `abide_multiatlas.npz` → `subject_ids` | str `[S]` |
| `abide_multiatlas.npz` → `roi_labels__<atlas>` | int64 `[N_a]` |
| `subject_ids.npy` | subject order |
| `metadata.csv` | ID, site, DX, label, sex, age, mean FD, QC ratings, T and constant-ROI count per atlas |
| `dropped_subjects.csv` | dropped subjects with reasons |
| `build_summary.json` | counts, settings, phenotype SHA-256 |
| `validation_report.json` | result of `validate` |

The row `s` of every `conn__<atlas>`, `labels[s]` and `subject_ids[s]` are the same participant. `mvbrainfm_repro.load_npz_dataset` reads the file unchanged.

### Leakage-safe protocol
Pretraining is self-supervised, but pretraining on the test subjects is still transductive leakage. What each source does:
- **Paper** (Sec. IV-B.a): pretrains internal-test datasets on 80% of subjects and keeps 10% / 10% for validation / test.
- **Official code:** pretrains ABIDE on the split-1 training subjects only (`BrainDataset(...).train[1]`, `multi_data.py`). For ABIDE, ADHD and ADNI, `main_finetune.py` then fine-tunes on that same split 10 times with seeds 23, 42, 47, 233, 666, 888, 999, 1113, 1998 and 2025, and reports mean ± std over those seeds. It does not cross-validate these datasets, so its test subjects stay out of pretraining. `main.sh` sweeps the fine-tuning learning rate over 1e-3, 7e-4, 5e-4, 2e-4, 1e-4 and 5e-5; the code does not say how the reported value was chosen. `fixed-split` below reproduces this protocol.
- **`run_abide_pipeline.py`:** for **each** outer fold k (StratifiedKFold, then 11% of the rest as validation, identical to `mvbrainfm_repro.finetune`), it:
  1. pretrains on `train_k` only
  2. fine-tunes on `train_k` with the `aal` view
  3. selects the model on `val_k` accuracy
  4. tests on `test_k`

  The scratch baseline uses the same splits, seed, architecture, optimiser, schedule and evaluation. Splits are saved once in `splits.json` and reused by every stage. Every fold records `test_in_pretrain = 0` and `val_in_pretrain = 0`. The cost is one pretraining per fold (10 by default).
- **`run_abide_pipeline.py fixed-split`:** the official protocol. It takes split `--split_id` (default 1) from the same `splits.json`, pretrains on its training subjects (reusing `fold_01/pretrained_encoder.pth` if `run` already made it), then fine-tunes pretrained and scratch models for every `--seeds` × `--lrs` pair (defaults: the repo's 10 seeds and the `main.sh` grid). Each arm's learning rate is selected on mean validation accuracy. The test-selected learning rate is also reported, labelled as optimistic. Its ± std is over seeds on one test set, so it measures training noise only and is not comparable with the fold std of `compare`.

### 10. School-computer setup
```bash
git clone <this repo> && cd MV-BrainFM-main        # or: git pull
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu121   # pick the CUDA build that matches
pip install -r my_work/reproduction/requirements_abide.txt
python my_work/reproduction/tests/test_abide_pipeline.py                # offline self-test, < 1 min
```
Run everything from the repository root. The defaults `--data_root datasets/ABIDE` and `--out exp_results/real_abide` resolve relative to the repository, and both can be overridden.

### 11–16. Commands, in order
| # | Command | Expected output |
|---|---|---|
| 1 | `python my_work/reproduction/prepare_abide_real.py check-env` | versions, CUDA, CPUs, RAM, free disk; exits non-zero if a package is missing |
| 2a | `python my_work/reproduction/prepare_abide_real.py download --dry_run` | downloads only the phenotype CSV and prints the number of files (871 × 3 with defaults) |
| 2b | `python my_work/reproduction/prepare_abide_real.py download --workers 8` | `datasets/ABIDE/raw/{Resources,Outputs/cpac/filt_noglobal/rois_*}`, `processed/download_failures.csv`; re-run to resume |
| 3 | `python my_work/reproduction/prepare_abide_real.py build --workers 8` | summary (subjects found / QC-passed / ASD / TD / per-atlas / common / dropped / ROIs), `abide_multiatlas.npz`, metadata, coords, `[verify] subject alignment OK` |
| 4 | `python my_work/reproduction/prepare_abide_real.py validate --recheck_raw 20` | PASS/FAIL per check; **do not train unless every check passes** |
| 5 | `python my_work/reproduction/run_abide_pipeline.py smoke` | 60 subjects, small model, 1 pretraining + 2 fine-tuning epochs; `[smoke] PASSED`, `exp_results/real_abide/smoke/smoke_report.json` |
| 6 | `python my_work/reproduction/run_abide_pipeline.py run --stage pretrain` | `fold_XX/pretrained_encoder.pth`, `fold_XX/pretrain_log.json` (per-epoch total / rec / cc / ent, runtime, leakage record) |
| 7 | `python my_work/reproduction/run_abide_pipeline.py run --stage finetune` | `fold_XX/finetune_pretrained.json` (best epoch, test acc / auc / f1 / sen / spe, learning curve) |
| 8 | `python my_work/reproduction/run_abide_pipeline.py run --stage scratch` | `fold_XX/finetune_scratch.json` |
| 9 | `python my_work/reproduction/run_abide_pipeline.py compare` | `comparison.md` / `comparison.json`: mean ± std over folds, paired differences, paired t-test and Wilcoxon p-values |
| 10 | `python my_work/reproduction/run_abide_pipeline.py fixed-split` | official protocol: `fixed_split_01/<arm>_lr<lr>_seed<seed>.json` (120 runs) and `fixed_split_summary.{md,json}` (selected learning rates, mean ± std over seeds, paired tests, full learning-rate grid) |

`run --stage all` does steps 6–8 fold by fold. The run can be controlled with these options:
- `--fold_ids 0 1 2` runs only some folds, for example to split the work across GPUs or sessions.
- Finished stages are skipped, so an interrupted run resumes. `--overwrite` recomputes them.
- `--device cuda:0` and `--threads 8` choose the device and the number of CPU threads.
- Hyper-parameters default to `mvbrainfm_repro.py`'s paper values (L = 4, d = 256, 8 heads, K = 64, N_super = 50, P = 16, pretraining 20 epochs, lr 1e-4, bs 64, dropout 0.5; fine-tuning 50 epochs, lr 5e-4, bs 128). Any of them can be overridden, for example `--pretrain_bs 32` if GPU memory is short.
- There is no DataLoader, because all FC matrices are held in memory (~0.25 GB), so there is no workers setting for training.
- `run_config.json` records the hyper-parameters, seed, device, versions and class counts.

### Storage and memory (estimated from one subject's files)
- **Raw `.1D` files** (cc200 + aal + ho): ~0.85 MB per subject, so **~0.75 GB** for 871 subjects. The size depends on each site's scan length.
- **FC cache**: ~0.25 GB. **Final `.npz`**: ~0.25 GB.
- **`build` RAM:** about one atlas array at a time (≤ 0.15 GB) plus the workers.
- **Training runtime:** not estimated, because it depends on the GPU.

Only `comparison.{md,json}`, `fixed_split_summary.{md,json}` and `run_config.json` under `exp_results/` pass `.gitignore`. Data, caches, checkpoints, per-fold logs and `splits.json` stay local.

### 17. Known differences from the paper experiment
- **Pretraining data:** one cohort (ABIDE PCP) instead of 12 pretraining datasets and more than 20,000 subjects.
- **Atlases:** cc200 / aal / ho, not Schaefer100/200/500 + AAL116. Only AAL116 overlaps with the paper.
- **Preprocessing:** the paper's ABIDE networks were built by Xu et al. [8], with a pipeline and strategy it does not state, and it has 1025 downstream / 819 pretraining subjects. This run uses PCP CPAC `filt_noglobal` with 871 QC subjects.
- **Evaluation:** `run` uses 10-fold CV with one pretraining per fold. The repo instead repeats one 80/10/10 split with 10 seeds; `fixed-split` does that. Both keep validation and test data out of pretraining.
- **Model behaviour:** as in the rest of `mvbrainfm_repro.py`, the code is followed where it differs from the paper (see "Where this differs from the repo" above).

### 18. Limitations and open checks
- Multi-site effects: the splits are stratified by label only, not by site, as in the repo. Site is recorded in `metadata.csv` for later analysis.
- Scan length varies by site (T is recorded per subject). FC is computed from each subject's full length.
- The pretraining learning rate differs across sources: `mvbrainfm_repro` uses 1e-4, `main_pretrain.py` defaults to 5e-5, and `main.sh` sweeps 1e-4 to 1e-5. Any tuning must use validation folds, not test results.
- Neither `ccs`, `dparsf`, `niak` nor the `ez` / `tt` atlases were checked by hand. The ROI header check guards ROI order, but availability should be confirmed with `download --dry_run` plus a small `--max_subjects` download.
- Results from this run are preliminary and should be reported as such.
