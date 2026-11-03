# Research runbook: mean vs attention pooling

Run every command from the repository root, in PowerShell. Check the status column: only commands marked **ran** have been executed.

| Command group | Status on 2026-11-03 |
|---|---|
| `tests/test_pooling.py`, `smoke --synthetic` | **Ran**, CPU, synthetic data, `sun1` env (Python 3.9, torch 2.8 CPU) |
| Everything on real data or GPU | **Not run yet**; entry points were read and exercised only on synthetic data |
| `prepare_abide_real.py` | Not run here; it comes from the existing pipeline |

## 1. Environment

The GPU environment recorded for the earlier runs (Python 3.12.10, torch 2.11.0+cu128) was not found on this machine. Creating one downloads packages, so do it yourself when ready. Open **Anaconda Prompt**, because `conda` is not on the PowerShell `PATH`:

```bat
conda create -n mvbrainfm python=3.12 -y
conda activate mvbrainfm
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

The last line should print `True`. In later commands, `python` means this environment's interpreter.

To record the code revision, git must be findable. It is not on `PATH` here, so set this once per shell (the version in the path may change):

```powershell
$env:GIT_EXECUTABLE = "$env:LOCALAPPDATA\GitHubDesktop\app-3.6.10\resources\app\git\cmd\git.exe"
```

Without it, runs still record the commit by reading `.git`, but the changed-files state is `null`, and `aggregate` warns about it.

For tests only, the existing CPU env works without changes:

```powershell
& "$env:USERPROFILE\anaconda3\envs\sun1\python.exe" my_work\reproduction\tests\test_pooling.py
```

## 2. Required files

| Path | Needed for | Status now |
|---|---|---|
| `datasets/ABIDE/processed/abide_multiatlas.npz` | Everything real | **Missing** |
| `datasets/ABIDE/processed/metadata.csv` | Site, age, sex, motion checks | **Missing** |
| `exp_results/pooling_pretrain/fold_XX/pretrained_encoder.pth` | `--init pretrained` | Not created yet |

**Option A: you have a copy of the old files.** Restore `datasets/ABIDE/` to the repository root. If you also have the old `exp_results/real_abide/` with `splits.json` and `fold_XX/`, restore it too and see section 7.

**Option B: rebuild.** About 0.75 GB of raw files, per the project README. Network required.

```powershell
python my_work/reproduction/prepare_abide_real.py check-env
python my_work/reproduction/prepare_abide_real.py download --dry_run
python my_work/reproduction/prepare_abide_real.py download --workers 8
python my_work/reproduction/prepare_abide_real.py build --workers 8
python my_work/reproduction/prepare_abide_real.py validate --recheck_raw 20
```

Continue only if `validate` passes every check. A rebuilt cohort might differ from the old one if the source changed; compare with the recorded 871 subjects (468 TD, 403 ASD).

## 3. Short checks

```powershell
python my_work/reproduction/tests/test_pooling.py
python my_work/reproduction/run_pooling_experiment.py smoke --synthetic
python my_work/reproduction/run_pooling_experiment.py audit-data
python my_work/reproduction/run_pooling_experiment.py smoke --device cuda
```

- The first two need no real data.
- `audit-data` writes `exp_results/pooling_comparison/data_audit.{json,md}` and must pass. **Read the constant-ROI count in it.**
- The last uses a 60-subject real subset and a tiny model. Do not report smoke numbers. Smoke output goes to `exp_results/pooling_smoke/smoke_<time>/`.

## 4. One fold for each method

This validates the pipeline. It does **not** answer the research question.

```powershell
# Pretrain on fold 0's training subjects only. This also creates splits.json.
python my_work/reproduction/run_abide_pipeline.py run --stage pretrain --fold_ids 0 --out exp_results/pooling_pretrain

# Reuse those exact splits for the comparison
python my_work/reproduction/run_pooling_experiment.py make-splits --from_splits exp_results/pooling_pretrain/splits.json

# Both pooling arms from the same checkpoint
python my_work/reproduction/run_pooling_experiment.py run --init pretrained --pretrained_dir exp_results/pooling_pretrain --pooling mean attention --fold_ids 0 --seeds 42 --device cuda

# FC baseline
python my_work/reproduction/run_pooling_experiment.py baseline --fold_ids 0

# Summary
python my_work/reproduction/run_pooling_experiment.py aggregate
```

Use a new `--out` for pretraining, as above. Running the old pipeline with its default `--out` would overwrite the committed `exp_results/real_abide/run_config.json`.

Check before going further:
- the run reports `provenance verified_fold_specific`
- `history` in `result.json` shows a finite, generally decreasing `train_loss`
- `val_attention_entropy` and `scorer_weight_norm` change over epochs
- `selected_epoch` is not always 1 or always 50
- runtime, so you can estimate the full run

## 5. Full comparison

10 pretrainings, 60 neural runs and 10 baseline fits. Results that already exist are skipped, so an interrupted command can be re-run as is.

```powershell
python my_work/reproduction/run_abide_pipeline.py run --stage pretrain --out exp_results/pooling_pretrain
python my_work/reproduction/run_pooling_experiment.py run --init pretrained --pretrained_dir exp_results/pooling_pretrain --pooling mean attention --seeds 42 23 47 --device cuda
python my_work/reproduction/run_pooling_experiment.py baseline
python my_work/reproduction/run_pooling_experiment.py aggregate
```

Interpret results using the rules in `docs/experiment_plan.md`, written before any real result exists.

**Preliminary alternative without pretraining.** Results land under `scratch/`, labelled `random_init`. Both arms start from identical random parameters. They do not test the pretrained encoder.

```powershell
python my_work/reproduction/run_pooling_experiment.py run --init scratch --pooling mean attention --seeds 42 23 47 --device cuda
```

## 6. Where artifacts go

```
exp_results/pooling_comparison/
  splits.json                     subject IDs per fold and partition
  split_manifest.json             where the splits came from, class and site counts
  data_audit.{json,md}
  aal/pretrained/{mean,attention}/fold_XX/seed_S/
    result.json                   config, provenance, partitions, selected epoch, history, metrics,
                                  confusion matrix, parameters, runtime, code revision
    test_predictions.csv          subject_id, y_true, prob_asd, pred_label, logits
    val_predictions.csv
    selected_model.pth            fine-tuned model at the selected epoch; NOT a pretraining checkpoint
  aal/scratch/...                 same layout
  aal/baseline_fc_logreg/fold_XX/ result.json, predictions
  per_run.csv, aggregate_summary.{md,json}
```

`result.json` is written last, so its presence marks a complete run. An earlier crash leaves no `result.json`, and that run restarts. Only `aggregate_summary.*` and `per_run.csv` pass `.gitignore`; data, predictions and checkpoints stay local.

Results are never overwritten. Different settings in an existing directory stop with an error, so choose a new `--out`. `aggregate` regenerates its summaries from all `result.json` files under `--out`.

## 7. Reusing old fold checkpoints

Only if `exp_results/real_abide/` was restored with `splits.json`, `run_config.json` and `fold_XX/`:

```powershell
python my_work/reproduction/run_pooling_experiment.py make-splits --from_splits exp_results/real_abide/splits.json
python my_work/reproduction/run_pooling_experiment.py run --init pretrained --pretrained_dir exp_results/real_abide --pooling mean attention --fold_ids 0 --seeds 42 --device cuda
```

Do not run `run_abide_pipeline.py run` against that directory unless you intend to refresh its `run_config.json`.

## 8. Common failures

| Message | Meaning | Action |
|---|---|---|
| `... abide_multiatlas.npz not found` | Data absent | Section 2 |
| `splits.json not found; run make-splits first` | Experiment not set up | Section 4 |
| `pretrained_encoder.pth not found` | Fold not pretrained | Run the printed command |
| `checkpoint provenance could not be verified` | Log, splits or architecture do not match | Read the listed problems. Prefer fixing. `--allow_unverified_checkpoint` labels results as unverified. |
| `looks like a fine-tuned classifier checkpoint` | Wrong file | Use `pretrained_encoder.pth` |
| `checkpoint keys differ from the encoder` | Architecture or atlas set changed | Match the pretraining settings |
| `belong to a different cohort` | Splits and `.npz` disagree | Use matching files, or a new `--out` with new splits |
| `was produced with different settings` | Would overwrite a result | Use a new `--out` |
| `non-finite logits / loss / gradient` | Training failed | Do not rerun blindly. Note fold, seed and epoch, then check `data_audit.md`. Lower lr only as a separate, documented experiment applied to **both** arms. |
| `validation AUC undefined` | Validation has one class | Check the splits |
| `settings differ between arms` or `same encoder and head` in `aggregate` | A pair is not controlled | Find which run changed. Do not report that pair. |
| CUDA out of memory | 8 GB exceeded | Lower `--finetune_bs` for **all** runs, in a new `--out`. For pretraining, use `--pretrain_bs`. |
| `run` warns that the tree is dirty | Uncommitted code changes | Commit first, for traceable results |
| `AUC undefined` in a test partition | One class in that partition | Reported as undefined and counted; excluded from means. Check why. |
