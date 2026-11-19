"""
run_pooling_experiment.py -- controlled mean vs attention pooling comparison for ASD/TD classification.

Research question: does replacing uniform mean pooling with ROI-adaptive attention pooling improve
held-out ROC-AUC under a controlled evaluation? ASD (label 1) is the positive class throughout.

Protocol for every run
    * subject-level partitions come from one saved splits.json (same format as run_abide_pipeline.py)
    * the model is fitted on the train partition only
    * the epoch is selected by the maximum validation ROC-AUC (ties: earliest epoch)
    * the test partition is read once, after training, by the selected model
    * non-finite features, logits, loss or gradients stop the run; nothing is replaced by 0.5

Subcommands
    audit-data   check one built .npz and metadata.csv; writes data_audit.{json,md}
    make-splits  create <out>/splits.json, or validate and copy an existing one (--from_splits)
    run          train --pooling mean attention for --fold_ids x --seeds; existing results are never overwritten
    baseline     FC upper triangle + StandardScaler + logistic regression (C chosen on validation)
    aggregate    per-run table, fold and seed variability, paired attention - mean differences
    smoke        short end-to-end check; --synthetic needs no real data. Its numbers are not research results

Pretraining is not launched from here. Use `run_abide_pipeline.py run --stage pretrain`, then point
--pretrained_dir at its output directory.
"""
import argparse
import copy
import csv
import datetime
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import warnings
from argparse import Namespace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

import sklearn  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from sklearn.exceptions import ConvergenceWarning  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, log_loss, roc_auc_score  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

import mvbrainfm_repro as repro  # noqa: E402
import run_abide_pipeline as abide  # noqa: E402
from pooling import POOLING_CHOICES, PooledClassifier, load_encoder_checkpoint  # noqa: E402

METRICS = ["auc", "acc", "balanced_acc", "macro_f1", "asd_sensitivity", "td_specificity"]
PRIMARY_METRIC = "auc"
SELECTION_RULE = "maximum validation ROC-AUC; ties resolved to the earliest epoch"
LABEL_CODING = "1 = ASD (positive class), 0 = TD"
ARCH_KEYS = ["hidden_dim", "ff_hidden_size", "nhead", "layers", "self_att_layers", "n_frequencies"]
TRAIN_KEYS = ["finetune_epochs", "lr", "finetune_bs", "finetune_dropout", "warmup_ratio", "min_lr_ratio"]
MAX_GRAD_NORM = 5.0                                                     # same value as mvbrainfm_repro.run_epoch
DEFAULT_C_GRID = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]
SMOKE_HP = dict(hidden_dim=16, ff_hidden_size=16, nhead=2, layers=1, n_frequencies=4,
                finetune_epochs=2, finetune_bs=8)


# =============================================================================
# Small helpers
# =============================================================================
def write_json(path, obj):
    """Atomic strict JSON: a NaN is a bug here, so allow_nan=False raises instead of writing it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False, default=_json_default), encoding="utf-8")
    os.replace(tmp, path)


def _json_default(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, Path):
        return str(x)
    raise TypeError(f"not JSON serialisable: {type(x)}")


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def text_sha256(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def digest_obj(obj):
    return text_sha256(json.dumps(obj, sort_keys=True, default=_json_default))


def state_digest(model, prefix):
    h = hashlib.sha256()
    state = model.state_dict()
    for k in sorted(state):
        if k.startswith(prefix):
            h.update(k.encode())
            h.update(state[k].detach().cpu().numpy().tobytes())
    return h.hexdigest()


def code_revision():
    """Git commit and working-tree state when available, plus hashes of the files that define a run.

    git may not be on PATH (set GIT_EXECUTABLE then). The fallback reads .git directly; it knows the
    commit but cannot tell whether the tree has changes, so dirty is None rather than a guess.

    exp_results/ is excluded from the dirty check: .gitignore lets run_config.json, aggregate
    summaries and per_run.csv through, so the experiment's own outputs would otherwise mark every
    later run dirty. Code state is still covered by code_sha256 below.
    """
    info = dict(commit=None, dirty=None, source=None)
    exe = os.environ.get("GIT_EXECUTABLE") or shutil.which("git")
    if exe:
        try:
            info["commit"] = subprocess.check_output([exe, "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True,
                                                     stderr=subprocess.DEVNULL).strip()
            status = subprocess.check_output([exe, "status", "--porcelain", "--", ".", ":(exclude)exp_results"], cwd=REPO_ROOT, text=True,
                                             stderr=subprocess.DEVNULL)
            info.update(dirty=bool(status.strip()), source="git")
        except (OSError, subprocess.CalledProcessError):
            pass
    if info["commit"] is None:
        head = REPO_ROOT / ".git" / "HEAD"
        if head.exists():
            ref = head.read_text().strip()
            if ref.startswith("ref: "):
                name = ref[5:]
                loose, packed = REPO_ROOT / ".git" / name, REPO_ROOT / ".git" / "packed-refs"
                if loose.exists():
                    info["commit"] = loose.read_text().strip()
                elif packed.exists():
                    for line in packed.read_text().splitlines():
                        if line.endswith(" " + name):
                            info["commit"] = line.split()[0]
            else:
                info["commit"] = ref
            info["source"] = ".git files (git executable not found; dirty state unknown)"
    info["code_sha256"] = {p.name: file_sha256(p) for p in
                           (HERE / "pooling.py", HERE / "run_pooling_experiment.py",
                            HERE / "mvbrainfm_repro.py", HERE / "run_abide_pipeline.py")}
    return info


def environment(device):
    return dict(time=datetime.datetime.now().isoformat(timespec="seconds"), device=str(device),
                cuda_name=torch.cuda.get_device_name(0) if device.type == "cuda" else None,
                torch=torch.__version__, numpy=np.__version__, sklearn=sklearn.__version__,
                python=platform.python_version(), platform=platform.platform())


# =============================================================================
# Metrics (ASD = 1 is the positive class)
# =============================================================================
def binary_metrics(y_true, prob_asd):
    """Metrics for one partition. AUC is None with a reason when the partition has one class."""
    y = np.asarray(y_true)
    p = np.asarray(prob_asd, dtype=np.float64)
    if not np.isfinite(p).all():
        raise FloatingPointError(f"{int((~np.isfinite(p)).sum())} non-finite ASD probabilities")
    if set(np.unique(y).tolist()) - {0, 1}:
        raise ValueError(f"labels must be 0/1, got {np.unique(y).tolist()}")
    pred = (p > 0.5).astype(np.int64)                                   # same as argmax of two softmax outputs
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    both = len(np.unique(y)) == 2
    sens = float(tp / (tp + fn)) if tp + fn else None
    spec = float(tn / (tn + fp)) if tn + fp else None
    return dict(auc=float(roc_auc_score(y, p)) if both else None,
                auc_undefined_reason=None if both else f"partition contains only class {int(y[0])}",
                acc=float(accuracy_score(y, pred)),
                balanced_acc=float(balanced_accuracy_score(y, pred)) if both else None,
                macro_f1=float(f1_score(y, pred, labels=[0, 1], average="macro", zero_division=0)),
                asd_sensitivity=sens, td_specificity=spec,
                confusion_matrix=dict(tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp)),
                n=int(len(y)), n_asd=int((y == 1).sum()), n_td=int((y == 0).sum()))


# =============================================================================
# Data and partitions
# =============================================================================
def require_npz(npz):
    if not Path(npz).exists():
        raise SystemExit(f"{npz} not found. See docs/research_runbook.md, section 2, to restore or build the data.")


def load_cohort(npz, atlas):
    require_npz(npz)
    ds, sid = abide.load_data(npz)
    sid = np.asarray(sid).astype(str)
    if atlas not in ds.atlases:
        raise SystemExit(f"--atlas {atlas} not in {ds.atlases}")
    if len(set(sid.tolist())) != len(sid):
        raise SystemExit(f"{npz}: duplicate subject IDs")
    if set(np.unique(ds.labels).tolist()) != {0, 1}:
        raise SystemExit(f"{npz}: expected labels 0/1, got {np.unique(ds.labels).tolist()}")
    conn = ds.conn[atlas]
    if conn.ndim != 3 or conn.shape[1] != conn.shape[2] or conn.shape[0] != len(sid):
        raise SystemExit(f"{npz}: conn__{atlas} has shape {conn.shape}; expected [S, N, N] with S = {len(sid)}")
    bad = int((~np.isfinite(conn)).sum())
    if bad:
        raise SystemExit(f"{npz}: conn__{atlas} has {bad} non-finite values; fix the build, do not mask them here")
    return ds, sid


def cohort_digest(sid, labels):
    return digest_obj(dict(subject_ids=[str(s) for s in sid], labels=[int(v) for v in labels]))


def validate_splits(record, sid, labels):
    """Raise unless every outer fold is a disjoint, complete subject-level partition of this cohort."""
    cohort = set(sid.tolist())
    label_of = dict(zip(sid.tolist(), labels.tolist()))
    seen_test, warnings_out = [], []
    if not record.get("splits"):
        raise SystemExit("splits file has no 'splits' entry")
    for k, fold in enumerate(record["splits"]):
        tr, va, te = (fold[p] for p in ("train", "val", "test"))
        a, b, c = set(tr), set(va), set(te)
        if len(a) != len(tr) or len(b) != len(va) or len(c) != len(te):
            raise SystemExit(f"fold {k}: a subject is repeated inside one partition")
        if a & b or a & c or b & c:
            raise SystemExit(f"fold {k}: subjects overlap between partitions")
        if (a | b | c) != cohort:
            raise SystemExit(f"fold {k}: partitions cover {len(a | b | c)} subjects, cohort has {len(cohort)} "
                             "(the splits belong to a different cohort)")
        for name, part in (("train", tr), ("val", va), ("test", te)):
            if len({label_of[s] for s in part}) < 2:
                warnings_out.append(f"fold {k} {name} has one class; its AUC is undefined")
        seen_test += te
    if len(seen_test) != len(set(seen_test)) or set(seen_test) != cohort:
        raise SystemExit("outer test folds must contain each subject exactly once")
    return warnings_out


def splits_to_indices(fold, sid):
    pos = {s: i for i, s in enumerate(sid.tolist())}
    return {p: np.sort(np.array([pos[s] for s in fold[p]], dtype=np.int64)) for p in ("train", "val", "test")}


def load_splits(out_dir, sid, labels):
    path = Path(out_dir) / "splits.json"
    if not path.exists():
        raise SystemExit(f"{path} not found; run make-splits first")
    record = json.loads(path.read_text(encoding="utf-8"))
    validate_splits(record, sid, labels)
    return record, path


def load_metadata(npz, sid):
    """metadata.csv next to the .npz, in the .npz order; None if it does not exist."""
    path = Path(npz).parent / "metadata.csv"
    if not path.exists():
        return None
    import pandas as pd
    meta = pd.read_csv(path)
    if "FILE_ID" not in meta.columns or meta["FILE_ID"].astype(str).tolist() != sid.tolist():
        raise SystemExit(f"{path}: FILE_ID order differs from the .npz subject_ids")
    return meta


def split_report(record, sid, labels, meta):
    """Class and site counts per partition. Stratification covers diagnosis only, not site."""
    label_of = dict(zip(sid.tolist(), labels.tolist()))
    site_of = dict(zip(sid.tolist(), meta["SITE_ID"].astype(str).tolist())) if meta is not None and "SITE_ID" in meta else None
    folds = []
    for k, fold in enumerate(record["splits"]):
        row = dict(fold=k)
        for p in ("train", "val", "test"):
            ids = fold[p]
            row[p] = dict(n=len(ids), asd=sum(label_of[s] == 1 for s in ids), td=sum(label_of[s] == 0 for s in ids))
        if site_of:
            train_sites = {site_of[s] for s in fold["train"]}
            test_sites = {site_of[s] for s in fold["test"]}
            row["sites"] = dict(train=len(train_sites), test=len(test_sites),
                                test_sites_absent_from_train=sorted(test_sites - train_sites))
        folds.append(row)
    return dict(note="Random subject-level CV stratified by diagnosis; sites overlap between partitions, "
                     "so this does not measure unseen-site generalization.",
                site_information_available=bool(site_of), folds=folds)


# =============================================================================
# Pretraining checkpoint provenance
# =============================================================================
def resolve_provenance(init, pretrained_dir, fold_id, record, hp, atlas, allow_unverified):
    """Return (checkpoint path or None, provenance dict). Fold-specific claims are checked, not assumed."""
    if init == "scratch":
        return None, dict(status="random_init", checkpoint=None,
                          statement="No pretraining; the encoder is randomly initialised from the run seed.")
    if not pretrained_dir:
        raise SystemExit("--init pretrained needs --pretrained_dir (the --out directory of "
                         "`run_abide_pipeline.py run --stage pretrain`)")
    root = Path(pretrained_dir).resolve()
    ckpt, log_path = root / f"fold_{fold_id:02d}" / "pretrained_encoder.pth", root / f"fold_{fold_id:02d}" / "pretrain_log.json"
    if not ckpt.exists():
        raise SystemExit(f"{ckpt} not found.\nCreate it first (not launched automatically):\n"
                         f"  python my_work/reproduction/run_abide_pipeline.py run --stage pretrain --fold_ids {fold_id} "
                         f"--out {root}")
    problems = []
    fold = record["splits"][fold_id]
    saved_path = root / "splits.json"
    if not saved_path.exists():
        problems.append(f"{saved_path} is missing, so the training subjects cannot be confirmed")
    else:
        saved = json.loads(saved_path.read_text(encoding="utf-8"))["splits"]
        if fold_id >= len(saved) or any(set(saved[fold_id][p]) != set(fold[p]) for p in ("train", "val", "test")):
            problems.append(f"fold {fold_id} of {saved_path} differs from this experiment's splits")
    if not log_path.exists():
        problems.append(f"{log_path} is missing")
    else:
        log = json.loads(log_path.read_text(encoding="utf-8"))
        leak = log.get("leakage", {})
        if leak.get("test_in_pretrain") != 0 or leak.get("val_in_pretrain") != 0 or leak.get("pretrain_equals_train") is not True:
            problems.append(f"pretrain_log leakage record does not confirm train-only pretraining: {leak}")
        if leak.get("n_pretrain") != len(fold["train"]):
            problems.append(f"pretrained on {leak.get('n_pretrain')} subjects; fold {fold_id} has {len(fold['train'])} training subjects")
        if atlas not in log.get("atlases", []):
            problems.append(f"atlas {atlas} is not among the pretraining atlases {log.get('atlases')}")
    cfg_path = root / "run_config.json"
    if cfg_path.exists():
        saved_hp = json.loads(cfg_path.read_text(encoding="utf-8")).get("hparams", {})
        diff = {k: (saved_hp.get(k), hp[k]) for k in ARCH_KEYS if saved_hp.get(k) != hp[k]}
        if diff:
            problems.append(f"architecture differs from run_config.json (saved, current): {diff}")
    else:
        problems.append(f"{cfg_path} is missing")
    verified = not problems
    if not verified and not allow_unverified:
        raise SystemExit("checkpoint provenance could not be verified:\n  - " + "\n  - ".join(problems) +
                         "\nFix this, or pass --allow_unverified_checkpoint (results are then labelled unverified "
                         "and must not be presented as leakage-free).")
    return ckpt, dict(status="verified_fold_specific" if verified else "unverified", checkpoint=str(ckpt),
                      checkpoint_sha256=file_sha256(ckpt), problems=problems,
                      statement=("Saved splits and pretrain_log.json agree that only this fold's training subjects "
                                 "were used for pretraining." if verified else
                                 "Provenance NOT verified; do not present these results as leakage-free."))


# =============================================================================
# Training
# =============================================================================
def build_model(hp, coords, pooling, seed, checkpoint, allow_partial=False):
    """Same construction order as abide.finetune_fold: seed -> encoder -> checkpoint -> head."""
    a = Namespace(**hp)
    repro.set_seed(seed)
    enc = repro.build_encoder(a, coords, a.finetune_dropout)
    load_info = None
    if checkpoint is not None:
        load_info = load_encoder_checkpoint(enc, checkpoint, allow_partial=allow_partial)
    return PooledClassifier(enc, a.hidden_dim, 2, pooling=pooling), load_info


def predict(model, conn, labels, idx, atlas, bs, device, want_attention=False):
    """Forward pass in a fixed subject order. Returns logits, mean loss and optional attention [S, N]."""
    model.eval()
    crit = nn.CrossEntropyLoss(reduction="sum")
    logits_all, weights_all, total = [], [], 0.0
    with torch.no_grad():
        for i in range(0, len(idx), bs):
            b = idx[i:i + bs]
            x = torch.from_numpy(conn[b]).to(device)
            y = torch.from_numpy(labels[b]).to(device)
            if want_attention:
                logits, weights = model(x, atlas, return_attention=True)
                weights_all.append(weights.cpu())
            else:
                logits = model(x, atlas)
            if not torch.isfinite(logits).all():
                raise FloatingPointError("non-finite logits during evaluation")
            total += float(crit(logits, y).item())
            logits_all.append(logits.cpu())
    weights = torch.cat(weights_all).numpy() if want_attention else None
    return torch.cat(logits_all), total / len(idx), weights


def prob_asd(logits):
    return torch.softmax(logits, dim=-1)[:, 1].numpy()


def train_and_select(model, hp, conn, labels, atlas, train_idx, val_idx, seed, device, freeze_encoder=False):
    """Fit on train, select by validation AUC. Test rows are not an argument, so they cannot be read here."""
    a = Namespace(**hp)
    if freeze_encoder:
        model.encoder.requires_grad_(False)
    model.to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=a.lr, betas=(0.9, 0.999))
    sch = repro.WarmupCosineLR(opt, int(a.finetune_epochs * a.warmup_ratio), a.finetune_epochs, a.min_lr_ratio)
    crit = nn.CrossEntropyLoss()
    order_rng = np.random.default_rng(seed)                              # data order depends on the seed only
    best_auc, best_epoch, best_state, history = -1.0, -1, None, []
    scorer = model.pool.w if model.pooling_name == "attention" else None
    for epoch in range(1, a.finetune_epochs + 1):
        model.train()
        if freeze_encoder:
            model.encoder.eval()
        order = order_rng.permutation(train_idx)
        lr_now, total, scorer_grad = opt.param_groups[0]["lr"], 0.0, []
        for i in range(0, len(order), a.finetune_bs):
            b = order[i:i + a.finetune_bs]
            x = torch.from_numpy(conn[b]).to(device)
            y = torch.from_numpy(labels[b]).to(device)
            logits = model(x, atlas)
            if not torch.isfinite(logits).all():
                raise FloatingPointError(f"non-finite logits at epoch {epoch}")
            loss = crit(logits, y)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite training loss at epoch {epoch}")
            opt.zero_grad()
            loss.backward()
            try:                                                         # clipping rule of mvbrainfm_repro.run_epoch
                nn.utils.clip_grad_norm_(params, MAX_GRAD_NORM, error_if_nonfinite=True)
            except RuntimeError as e:
                raise FloatingPointError(f"non-finite gradient at epoch {epoch}: {e}") from e
            if scorer is not None and scorer.grad is not None:
                scorer_grad.append(float(scorer.grad.norm()))
            opt.step()
            total += float(loss.item()) * len(b)
        val_logits, val_loss, val_weights = predict(model, conn, labels, val_idx, atlas, a.finetune_bs * 2, device,
                                                    want_attention=scorer is not None)
        sch.step()
        val = binary_metrics(labels[val_idx], prob_asd(val_logits))
        if val["auc"] is None:
            raise ValueError(f"validation AUC undefined: {val['auc_undefined_reason']}; cannot select a checkpoint")
        row = dict(epoch=epoch, lr=lr_now, train_loss=total / len(order), val_loss=val_loss,
                   val_auc=val["auc"], val_acc=val["acc"])
        if scorer is not None:
            # 1.0 means uniform weights. This shows whether attention actually moved away from mean pooling.
            ent = -(val_weights * np.log(np.clip(val_weights, 1e-12, None))).sum(1) / np.log(val_weights.shape[1])
            row.update(val_attention_entropy=float(ent.mean()), scorer_weight_norm=float(scorer.detach().norm()),
                       scorer_grad_norm=float(np.mean(scorer_grad)) if scorer_grad else None)
        history.append(row)
        if val["auc"] > best_auc:
            best_auc, best_epoch = val["auc"], epoch
            best_state = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
    model.load_state_dict(best_state)
    return dict(best_epoch=best_epoch, best_val_auc=best_auc, history=history)


def write_predictions(path, sid, y, logits):
    prob = prob_asd(logits)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["subject_id", "y_true", "prob_asd", "pred_label", "logit_td", "logit_asd"])
        for s, t, p, row in zip(sid, y, prob, logits.numpy()):
            w.writerow([s, int(t), f"{p:.8f}", int(p > 0.5), f"{row[0]:.8f}", f"{row[1]:.8f}"])


def run_one(args, hp, ds, sid, record, splits_sha, npz_sha, fold_id, seed, pooling, ckpt, provenance, device, revision):
    atlas, conn, labels = args.atlas, ds.conn[args.atlas], ds.labels
    idx = splits_to_indices(record["splits"][fold_id], sid)
    run_dir = Path(args.out).resolve() / atlas / args.init / pooling / f"fold_{fold_id:02d}" / f"seed_{seed}"
    held = dict(atlas=atlas, init=args.init, encoder_mode=args.encoder_mode, fold=fold_id, seed=seed,
                hparams={k: hp[k] for k in ARCH_KEYS + TRAIN_KEYS}, max_grad_norm=MAX_GRAD_NORM,
                selection_rule=SELECTION_RULE, label_coding=LABEL_CODING, npz_sha256=npz_sha, splits_sha256=splits_sha,
                checkpoint_sha256=provenance.get("checkpoint_sha256"))
    held_digest = digest_obj(held)
    result_path = run_dir / "result.json"
    if result_path.exists():
        old = json.loads(result_path.read_text(encoding="utf-8"))
        if old["held_constant_digest"] != held_digest or old["pooling"] != pooling:
            raise SystemExit(f"{result_path} was produced with different settings. Results are never overwritten: "
                             "use a new --out directory.")
        print(f"[run] exists, skipping: {run_dir}")
        return old

    model, load_info = build_model(hp, ds.coords, pooling, seed, ckpt)
    digests = dict(encoder=state_digest(model, "encoder."), head=state_digest(model, "head."))
    n_all = sum(p.numel() for p in model.parameters())
    frozen = args.encoder_mode == "frozen"
    t0 = time.time()
    fit = train_and_select(model, hp, conn, labels, atlas, idx["train"], idx["val"], seed, device, freeze_encoder=frozen)
    runtime = time.time() - t0

    bs = hp["finetune_bs"] * 2
    val_logits, val_loss, _ = predict(model, conn, labels, idx["val"], atlas, bs, device)
    val = binary_metrics(labels[idx["val"]], prob_asd(val_logits))
    if abs(val["auc"] - fit["best_val_auc"]) > 1e-6:
        raise RuntimeError(f"restored model gives val AUC {val['auc']}, selection saw {fit['best_val_auc']}")
    # The only read of the test partition in this run: the selected model, after training has finished.
    test_logits, test_loss, _ = predict(model, conn, labels, idx["test"], atlas, bs, device)
    test = binary_metrics(labels[idx["test"]], prob_asd(test_logits))

    run_dir.mkdir(parents=True, exist_ok=True)
    write_predictions(run_dir / "test_predictions.csv", sid[idx["test"]], labels[idx["test"]], test_logits)
    write_predictions(run_dir / "val_predictions.csv", sid[idx["val"]], labels[idx["val"]], val_logits)
    if not args.no_save_model:
        torch.save(dict(checkpoint_type="finetuned_classifier", pooling=pooling, atlas=atlas, fold=fold_id, seed=seed,
                        selected_epoch=fit["best_epoch"], model_state={k: v.cpu() for k, v in model.state_dict().items()}),
                   run_dir / "selected_model.pth")
    result = dict(method=f"{args.init}/{pooling}", pooling=pooling, init=args.init, encoder_mode=args.encoder_mode, atlas=atlas,
                  fold=fold_id, seed=seed, positive_class="ASD", label_coding=LABEL_CODING,
                  selection_rule=SELECTION_RULE, selected_epoch=fit["best_epoch"], selected_val_auc=fit["best_val_auc"],
                  val_metrics=val, val_loss=val_loss, test_metrics=test, test_loss=test_loss, history=fit["history"],
                  hparams={k: hp[k] for k in ARCH_KEYS + TRAIN_KEYS}, max_grad_norm=MAX_GRAD_NORM,
                  held_constant_digest=held_digest, init_digests=digests, provenance=provenance, checkpoint_load=load_info,
                  npz=str(Path(args.npz).resolve()), npz_sha256=npz_sha, cohort_digest=cohort_digest(sid, labels),
                  splits_sha256=splits_sha, partitions={p: sid[idx[p]].tolist() for p in idx},
                  parameters=dict(total=n_all, trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                                  pooling=sum(p.numel() for p in model.pool.parameters()),
                                  head=sum(p.numel() for p in model.head.parameters())),
                  runtime_s=runtime, code_revision=revision, environment=environment(device), argv=sys.argv[1:])
    write_json(result_path, result)                                     # written last: its presence marks a complete run
    print(f"[run] {args.init}/{pooling} fold {fold_id} seed {seed}: selected epoch {fit['best_epoch']} "
          f"val AUC {fit['best_val_auc']:.4f} -> test AUC {_fmt(test['auc'])} ({runtime:.0f}s)")
    return result


def _fmt(x, digits=4):
    return "undefined" if x is None else f"{x:.{digits}f}"


# =============================================================================
# Subcommands: audit-data
# =============================================================================
def cmd_audit_data(args):
    import pandas as pd
    require_npz(args.npz)
    z = np.load(args.npz, allow_pickle=False)
    keys = set(z.files)
    problems, notes = [], []
    if not {"labels", "subject_ids"} <= keys:
        raise SystemExit(f"{args.npz}: needs labels and subject_ids, has {sorted(keys)}")
    labels, sid = z["labels"], z["subject_ids"].astype(str)
    audit = dict(npz=str(Path(args.npz).resolve()), npz_sha256=file_sha256(args.npz), n_subjects=int(len(sid)),
                 labels=dict(dtype=str(labels.dtype), values={str(v): int((labels == v).sum()) for v in np.unique(labels)}),
                 subject_ids_unique=len(set(sid.tolist())) == len(sid), atlases={})
    if not audit["subject_ids_unique"]:
        problems.append("duplicate subject IDs")
    if set(np.unique(labels).tolist()) != {0, 1}:
        problems.append(f"labels are not exactly 0/1: {np.unique(labels).tolist()}")
    digests = {}
    for atlas in sorted(k[6:] for k in keys if k.startswith("conn__")):
        c = z[f"conn__{atlas}"]
        nonfinite = int((~np.isfinite(c)).sum())
        n = c.shape[1]
        off = ~np.eye(n, dtype=bool)
        row_zero = (np.abs(c[:, off].reshape(len(c), n, n - 1)).sum(-1) == 0)    # constant-ROI rows: FC set to 0 by the build
        hashes = [hashlib.sha256(m.tobytes()).hexdigest() for m in c]
        dup = len(hashes) - len(set(hashes))
        coords = z[f"coords__{atlas}"] if f"coords__{atlas}" in keys else None
        audit["atlases"][atlas] = dict(
            shape=list(c.shape), dtype=str(c.dtype), n_rois=int(n), nonfinite_values=nonfinite,
            max_asymmetry=float(max(np.abs(c[i:i + 64] - c[i:i + 64].transpose(0, 2, 1)).max() for i in range(0, len(c), 64))),
            max_abs_diag_minus_1=float(np.abs(np.diagonal(c, axis1=1, axis2=2) - 1).max()),
            fc_min=float(np.nanmin(c)), fc_max=float(np.nanmax(c)), fraction_offdiag_negative=float((c[:, off] < 0).mean()),
            subjects_with_all_zero_roi_rows=int(row_zero.any(1).sum()), total_all_zero_roi_rows=int(row_zero.sum()),
            duplicate_fc_matrices=dup, coords_shape=None if coords is None else list(coords.shape),
            roi_labels_present=f"roi_labels__{atlas}" in keys)
        digests[atlas] = hashes
        if c.shape[0] != len(sid) or c.shape[1] != c.shape[2]:
            problems.append(f"{atlas}: shape {c.shape} does not match [S, N, N]")
        if nonfinite:
            problems.append(f"{atlas}: {nonfinite} non-finite FC values")
        if dup:
            problems.append(f"{atlas}: {dup} FC matrices are exact duplicates of another subject")
        if coords is None or coords.shape != (n, 3):
            problems.append(f"{atlas}: coords missing or wrong shape")
        if row_zero.any():
            notes.append(f"{atlas}: {int(row_zero.any(1).sum())} subjects have constant-ROI rows set to zero "
                         "(these are not masked in the encoder or in pooling)")
    meta_path = Path(args.npz).parent / "metadata.csv"
    if meta_path.exists():
        meta = pd.read_csv(meta_path)
        m = dict(path=str(meta_path), rows=int(len(meta)))
        order_ok = "FILE_ID" in meta and meta["FILE_ID"].astype(str).tolist() == sid.tolist()
        m["file_id_order_matches_npz"] = order_ok
        if not order_ok:
            problems.append("metadata FILE_ID order differs from npz subject_ids")
        if "label" in meta and len(meta) == len(labels):
            m["labels_match_npz"] = bool(np.array_equal(meta["label"].to_numpy(), labels))
            if not m["labels_match_npz"]:
                problems.append("metadata labels differ from npz labels")
        if "DX_GROUP" in meta and len(meta) == len(labels):
            m["labels_match_dx_group"] = bool(np.array_equal(meta["DX_GROUP"].map({1: 1, 2: 0}).to_numpy(), labels))
            if not m["labels_match_dx_group"]:
                problems.append("labels do not follow DX_GROUP (1 = autism -> label 1; 2 = control -> label 0)")
        for col in ("SUB_ID", "FILE_ID"):
            if col in meta:
                d = int(meta[col].duplicated().sum())
                m[f"duplicate_{col}"] = d
                if d:
                    problems.append(f"{d} repeated {col} values")
        # Scan length must agree between atlas views of one subject; this checks view alignment without raw data.
        t_cols = [c for c in meta.columns if c.startswith("T_")]
        if len(t_cols) >= 2:
            disagree = int((meta[t_cols].nunique(axis=1) > 1).sum())
            m["subjects_with_scan_length_disagreeing_across_atlases"] = disagree
            if disagree:
                problems.append(f"{disagree} subjects have different T across atlas views")
        fields = {}
        for col in ("AGE_AT_SCAN", "SEX", "SITE_ID", "func_mean_fd"):
            if col in meta:
                missing = meta[col].isna() | meta[col].isin([-9999, "-9999"])      # ABIDE phenotype sentinel
                fields[col] = dict(missing=int(missing.sum()))
                if pd.api.types.is_numeric_dtype(meta[col]):
                    v = meta.loc[~missing, col]
                    fields[col].update(min=float(v.min()), max=float(v.max()), mean=float(v.mean()))
            else:
                fields[col] = "column absent"
                notes.append(f"metadata has no {col} column")
        m["fields"] = fields
        if "SEX" in meta and "label" in meta:
            m["sex_by_label"] = {f"sex_{k[0]}_label_{k[1]}": int(v) for k, v in meta.groupby(["SEX", "label"]).size().items()}
        if "SITE_ID" in meta and "label" in meta:
            m["site_by_label"] = {str(k): dict(asd=int((g["label"] == 1).sum()), td=int((g["label"] == 0).sum()))
                                  for k, g in meta.groupby("SITE_ID")}
        audit["metadata"] = m
    else:
        notes.append(f"{meta_path} not found: age, sex, site, motion and repeated-scan checks were not possible")
    audit.update(problems=problems, notes=notes, passed=not problems)
    out = Path(args.out).resolve()
    write_json(out / "data_audit.json", audit)
    lines = [f"# Data audit: {audit['npz']}", "", f"Subjects: {audit['n_subjects']}. Labels: {audit['labels']['values']} ({LABEL_CODING}).", "",
             "| Atlas | Shape | Non-finite | FC range | Negative off-diagonal | Subjects with zero ROI rows | Duplicate FC |",
             "|---|---|---|---|---|---|---|"]
    for a, s in audit["atlases"].items():
        lines.append(f"| {a} | {s['shape']} | {s['nonfinite_values']} | [{s['fc_min']:.3f}, {s['fc_max']:.3f}] | "
                     f"{s['fraction_offdiag_negative']:.3f} | {s['subjects_with_all_zero_roi_rows']} | {s['duplicate_fc_matrices']} |")
    lines += ["", f"Result: {'PASSED' if not problems else 'FAILED'}", ""] + [f"- PROBLEM: {p}" for p in problems] + [f"- Note: {n}" for n in notes]
    (out / "data_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\n-> {out / 'data_audit.json'}")
    if problems:
        raise SystemExit("[audit-data] FAILED")


# =============================================================================
# Subcommands: make-splits
# =============================================================================
def cmd_make_splits(args):
    ds, sid = load_cohort(args.npz, args.atlas)
    out = Path(args.out).resolve()
    path = out / "splits.json"
    if path.exists():
        raise SystemExit(f"{path} already exists and is not overwritten. Validate it with `run`, or use a new --out.")
    if args.from_splits:
        source = Path(args.from_splits).resolve()
        record = json.loads(source.read_text(encoding="utf-8"))
        origin = dict(kind="reused", source=str(source), source_sha256=file_sha256(source))
    else:
        parts = abide.make_splits(ds.labels, args.folds, args.split_seed)
        record = dict(folds=args.folds, seed=args.split_seed, n_subjects=len(sid),
                      splits=[{k: sid[v].tolist() for k, v in p.items()} for p in parts])
        origin = dict(kind="generated", generator="run_abide_pipeline.make_splits",
                      seed=args.split_seed, folds=args.folds)
    for w in validate_splits(record, sid, ds.labels):
        print(f"[make-splits] warning: {w}")
    write_json(path, record)
    report = split_report(record, sid, ds.labels, load_metadata(args.npz, sid))
    write_json(out / "split_manifest.json", dict(origin=origin, splits_sha256=file_sha256(path), cohort_digest=cohort_digest(sid, ds.labels),
                                                 npz=str(Path(args.npz).resolve()), label_coding=LABEL_CODING, report=report))
    print(f"[make-splits] {origin['kind']} {len(record['splits'])} folds, {len(sid)} subjects -> {path}")
    print(f"[make-splits] {report['note']}")


# =============================================================================
# Subcommands: run
# =============================================================================
def cmd_run(args, hp):
    device = abide.resolve_device(args.device)
    ds, sid = load_cohort(args.npz, args.atlas)
    record, splits_path = load_splits(args.out, sid, ds.labels)
    splits_sha, npz_sha = file_sha256(splits_path), file_sha256(args.npz)
    fold_ids = args.fold_ids if args.fold_ids is not None else list(range(len(record["splits"])))
    revision = code_revision()
    if revision["dirty"] is not False:
        print(f"[run] warning: working tree state is dirty={revision['dirty']}; recorded in every result")
    print(f"[run] device={device} atlas={args.atlas} ROIs={ds.conn[args.atlas].shape[1]} subjects={len(sid)} "
          f"init={args.init} pooling={args.pooling} folds={fold_ids} seeds={args.seeds} encoder_mode={args.encoder_mode}")
    if args.init == "scratch":
        print("[run] NOTE: random initialisation, labelled init=scratch; this does not test the pretrained encoder.")
    for fold_id in fold_ids:
        if not 0 <= fold_id < len(record["splits"]):
            raise SystemExit(f"fold {fold_id} is outside 0..{len(record['splits']) - 1}")
        ckpt, provenance = resolve_provenance(args.init, args.pretrained_dir, fold_id, record, hp, args.atlas,
                                              args.allow_unverified_checkpoint)
        print(f"[run] fold {fold_id}: provenance {provenance['status']}")
        for seed in args.seeds:
            for pooling in args.pooling:
                run_one(args, hp, ds, sid, record, splits_sha, npz_sha, fold_id, seed, pooling, ckpt, provenance, device, revision)


# =============================================================================
# Subcommands: baseline
# =============================================================================
def upper_triangle(conn):
    n = conn.shape[1]
    sym = max(float(np.abs(conn[i:i + 64] - conn[i:i + 64].transpose(0, 2, 1)).max()) for i in range(0, len(conn), 64))
    if sym > 1e-5:
        raise SystemExit(f"FC matrices are not symmetric (max difference {sym:.2e}); the upper triangle would lose information")
    iu = np.triu_indices(n, k=1)
    return conn[:, iu[0], iu[1]].astype(np.float64)


def run_baseline_fold(x, labels, idx, c_grid, max_iter):
    """Scaler and model fit on train only. C chosen on validation. Test is read once, by the selected model."""
    tr, va, te = idx["train"], idx["val"], idx["test"]
    scaler = StandardScaler().fit(x[tr])
    x_tr, x_va = scaler.transform(x[tr]), scaler.transform(x[va])
    grid, best, best_auc = [], None, -1.0
    for c in sorted(c_grid):                                             # ascending C: ties keep the stronger penalty
        model = LogisticRegression(C=c, solver="lbfgs", max_iter=max_iter)   # the default penalty is L2
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)          # recorded below through n_iter_
            model.fit(x_tr, labels[tr])
        p = model.predict_proba(x_va)[:, list(model.classes_).index(1)]
        m = binary_metrics(labels[va], p)
        if m["auc"] is None:
            raise ValueError(f"validation AUC undefined: {m['auc_undefined_reason']}")
        n_iter = int(np.max(model.n_iter_))
        grid.append(dict(C=c, val_auc=m["auc"], val_loss=float(log_loss(labels[va], p, labels=[0, 1])),
                         n_iter=n_iter, converged=n_iter < max_iter))
        if m["auc"] > best_auc:
            best_auc, best = m["auc"], dict(C=c, model=model)
    model = best["model"]
    pos = list(model.classes_).index(1)
    p_va = model.predict_proba(x_va)[:, pos]
    p_te = model.predict_proba(scaler.transform(x[te]))[:, pos]
    return dict(selected_C=best["C"], selected_val_auc=best_auc, grid=grid, n_features=x.shape[1],
                val_prob=p_va, test_prob=p_te)


def _logits_from_prob(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    z = np.log(p / (1 - p))
    return torch.from_numpy(np.stack([np.zeros_like(z), z], axis=1))


def cmd_baseline(args):
    ds, sid = load_cohort(args.npz, args.atlas)
    record, splits_path = load_splits(args.out, sid, ds.labels)
    splits_sha, npz_sha = file_sha256(splits_path), file_sha256(args.npz)
    x = upper_triangle(ds.conn[args.atlas])
    revision = code_revision()
    fold_ids = args.fold_ids if args.fold_ids is not None else list(range(len(record["splits"])))
    print(f"[baseline] atlas={args.atlas} features={x.shape[1]} C grid={args.c_grid} folds={fold_ids}")
    for fold_id in fold_ids:
        idx = splits_to_indices(record["splits"][fold_id], sid)
        run_dir = Path(args.out).resolve() / args.atlas / "baseline_fc_logreg" / f"fold_{fold_id:02d}"
        held = dict(atlas=args.atlas, fold=fold_id, c_grid=sorted(args.c_grid), max_iter=args.max_iter, npz_sha256=npz_sha, splits_sha256=splits_sha)
        digest = digest_obj(held)
        if (run_dir / "result.json").exists():
            old = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
            if old["held_constant_digest"] != digest:
                raise SystemExit(f"{run_dir / 'result.json'} used different settings; results are never overwritten: use a new --out")
            print(f"[baseline] exists, skipping: {run_dir}")
            continue
        t0 = time.time()
        fit = run_baseline_fold(x, ds.labels, idx, args.c_grid, args.max_iter)
        runtime = time.time() - t0
        val = binary_metrics(ds.labels[idx["val"]], fit["val_prob"])
        test = binary_metrics(ds.labels[idx["test"]], fit["test_prob"])
        run_dir.mkdir(parents=True, exist_ok=True)
        write_predictions(run_dir / "test_predictions.csv", sid[idx["test"]], ds.labels[idx["test"]], _logits_from_prob(fit["test_prob"]))
        write_predictions(run_dir / "val_predictions.csv", sid[idx["val"]], ds.labels[idx["val"]], _logits_from_prob(fit["val_prob"]))
        n_params = x.shape[1] + 1
        result = dict(method="baseline_fc_logreg", pooling=None, init=None, atlas=args.atlas, fold=fold_id, seed=None,
                      positive_class="ASD", label_coding=LABEL_CODING, features="upper triangle of raw Pearson FC, excluding the diagonal",
                      preprocessing="StandardScaler fitted on the train partition only",
                      selection_rule="maximum validation ROC-AUC over C; ties resolved to the smallest C",
                      selected_C=fit["selected_C"], selected_val_auc=fit["selected_val_auc"], c_search=fit["grid"],
                      val_metrics=val, test_metrics=test, held_constant_digest=digest, npz=str(Path(args.npz).resolve()), npz_sha256=npz_sha,
                      cohort_digest=cohort_digest(sid, ds.labels), splits_sha256=splits_sha,
                      partitions={p: sid[idx[p]].tolist() for p in idx}, parameters=dict(total=n_params, trainable=n_params),
                      runtime_s=runtime, code_revision=revision, environment=environment(torch.device("cpu")), argv=sys.argv[1:])
        write_json(run_dir / "result.json", result)
        conv = next(g["converged"] for g in fit["grid"] if g["C"] == fit["selected_C"])
        print(f"[baseline] fold {fold_id}: C={fit['selected_C']:g} val AUC {fit['selected_val_auc']:.4f} -> "
              f"test AUC {_fmt(test['auc'])} (converged={conv}, {runtime:.0f}s)")


# =============================================================================
# Subcommands: aggregate
# =============================================================================
def _sd(values):
    v = [x for x in values if x is not None]
    return float(np.std(v, ddof=1)) if len(v) >= 2 else None


def _mean(values):
    v = [x for x in values if x is not None]
    return float(np.mean(v)) if v else None


def _cell(x, pct=True):
    if x is None:
        return "n/a"
    return f"{100 * x:.2f}" if pct else f"{x:.4f}"


def collect_results(out):
    runs = []
    for p in sorted(Path(out).resolve().rglob("result.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        r["_path"] = str(p)
        runs.append(r)
    return runs


def method_summary(runs):
    """Fold means first (seeds averaged inside a fold), so seed repeats are not counted as extra samples."""
    out = {}
    folds = sorted({r["fold"] for r in runs})
    seeds = sorted({r["seed"] for r in runs if r["seed"] is not None})
    for m in METRICS:
        fold_means, within_seed_sd, undefined = [], [], 0
        for f in folds:
            vals = [r["test_metrics"][m] for r in runs if r["fold"] == f]
            undefined += sum(v is None for v in vals)
            fold_means.append(_mean(vals))
            within_seed_sd.append(_sd(vals))
        out[m] = dict(mean_of_fold_means=_mean(fold_means), sd_across_folds=_sd(fold_means),
                      mean_within_fold_sd_across_seeds=_mean(within_seed_sd),
                      fold_means={str(f): v for f, v in zip(folds, fold_means)}, n_undefined_runs=undefined)
    return dict(n_runs=len(runs), folds=folds, seeds=seeds, metrics=out)


def paired_differences(runs_a, runs_b, label):
    """a - b for pairs that share fold and seed. Refuses pairs that were not actually controlled."""
    key = lambda r: (r["atlas"], r["fold"], r["seed"])  # noqa: E731
    a, b = {key(r): r for r in runs_a}, {key(r): r for r in runs_b}
    shared = sorted(set(a) & set(b))
    for k in shared:
        ra, rb = a[k], b[k]
        if ra["held_constant_digest"] != rb["held_constant_digest"]:
            raise SystemExit(f"{label} {k}: settings differ between arms\n  {ra['_path']}\n  {rb['_path']}")
        if ra["init_digests"] != rb["init_digests"]:
            raise SystemExit(f"{label} {k}: arms did not start from the same encoder and head parameters")
        if ra["partitions"] != rb["partitions"]:
            raise SystemExit(f"{label} {k}: partitions differ between arms")
    folds = sorted({k[1] for k in shared})
    seeds = sorted({k[2] for k in shared})
    out = dict(label=label, n_pairs=len(shared), folds=folds, seeds=seeds,
               unpaired_runs=sorted(str(k) for k in set(a) ^ set(b)), metrics={})
    for m in METRICS:
        d = {k: a[k]["test_metrics"][m] - b[k]["test_metrics"][m] for k in shared
             if a[k]["test_metrics"][m] is not None and b[k]["test_metrics"][m] is not None}
        by_fold = [_mean([v for k, v in d.items() if k[1] == f]) for f in folds]
        by_seed = [_mean([v for k, v in d.items() if k[2] == s]) for s in seeds]
        within = [_sd([v for k, v in d.items() if k[1] == f]) for f in folds]
        defined = [v for v in by_fold if v is not None]
        out["metrics"][m] = dict(mean_difference=_mean(by_fold), sd_across_folds=_sd(by_fold),
                                 sd_across_seeds_of_seed_means=_sd(by_seed), mean_within_fold_sd_across_seeds=_mean(within),
                                 min_fold=min(defined) if defined else None, max_fold=max(defined) if defined else None,
                                 folds_positive=sum(v > 0 for v in defined), folds_negative=sum(v < 0 for v in defined),
                                 folds_zero=sum(v == 0 for v in defined), by_fold={str(f): v for f, v in zip(folds, by_fold)},
                                 by_seed={str(s): v for s, v in zip(seeds, by_seed)}, n_pairs_defined=len(d))
    return out


def cmd_aggregate(args):
    out = Path(args.out).resolve()
    runs = collect_results(out)
    if not runs:
        raise SystemExit(f"no result.json under {out}")
    if len({r["splits_sha256"] for r in runs}) != 1 or len({r["npz_sha256"] for r in runs}) != 1:
        raise SystemExit("results under this directory do not share one dataset and one splits file")
    with open(out / "per_run.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["atlas", "method", "fold", "seed", "provenance", "selected_epoch", "selected_C", "selected_val_auc", *[f"test_{m}" for m in METRICS],
                    "tn", "fp", "fn", "tp", "parameters", "runtime_s", "commit", "dirty"])
        for r in runs:
            t, cm = r["test_metrics"], r["test_metrics"]["confusion_matrix"]
            w.writerow([r["atlas"], r["method"], r["fold"], r["seed"], r.get("provenance", {}).get("status"), r.get("selected_epoch"), r.get("selected_C"),
                        r["selected_val_auc"], *[t[m] for m in METRICS], cm["tn"], cm["fp"], cm["fn"], cm["tp"], r["parameters"]["total"],
                        r["runtime_s"], r["code_revision"]["commit"], r["code_revision"]["dirty"]])
    summary = dict(positive_class="ASD", primary_metric=PRIMARY_METRIC, label_coding=LABEL_CODING, methods={}, paired={}, warnings=[])
    groups = {}
    for r in runs:
        groups.setdefault((r["atlas"], r["method"]), []).append(r)
    for (atlas, method), rs in sorted(groups.items()):
        statuses = sorted({r.get("provenance", {}).get("status", "not_applicable") for r in rs})
        summary["methods"][f"{atlas}:{method}"] = dict(method_summary(rs), provenance=statuses)
        if "unverified" in statuses:
            summary["warnings"].append(f"{atlas}:{method} uses checkpoints with unverified provenance; do not call it leakage-free")
    if len({r["code_revision"]["commit"] for r in runs}) > 1:
        summary["warnings"].append("results come from more than one code revision")
    if any(r["code_revision"]["dirty"] is not False for r in runs):
        summary["warnings"].append("some results were produced from a changed or unknown working tree state")
    for atlas in sorted({r["atlas"] for r in runs}):
        for init in sorted({r["init"] for r in runs if r["init"]}):
            arm = lambda p: [r for r in runs if r["atlas"] == atlas and r["init"] == init and r["pooling"] == p]  # noqa: E731
            if arm("attention") and arm("mean"):
                summary["paired"][f"{atlas}:{init}:attention-mean"] = paired_differences(arm("attention"), arm("mean"), f"{init} attention-mean")
            elif arm("attention") or arm("mean"):
                summary["warnings"].append(f"{atlas}:{init}: only one pooling arm has results; no paired difference")
    write_json(out / "aggregate_summary.json", summary)

    lines = ["# Pooling comparison summary", "",
             f"Positive class: ASD ({LABEL_CODING}). Primary metric: test ROC-AUC. Values are percentages unless noted.",
             "Checkpoints were selected by validation ROC-AUC; the test partition was not used for selection.", ""]
    if summary["warnings"]:
        lines += ["## Warnings", ""] + [f"- {w}" for w in summary["warnings"]] + [""]
    lines += ["## Methods", "", "`SD folds` = SD (ddof=1) across fold means, after averaging seeds inside each fold. "
              "`SD seeds` = mean of the within-fold SD across seeds.", "",
              "| Atlas:method | Provenance | Folds | Seeds | Metric | Mean | SD folds | SD seeds | Undefined runs |", "|---|---|---|---|---|---|---|---|---|"]
    for name, s in summary["methods"].items():
        for m in METRICS:
            v = s["metrics"][m]
            lines.append(f"| {name} | {','.join(s['provenance'])} | {len(s['folds'])} | {len(s['seeds']) or 'n/a'} | {m} | {_cell(v['mean_of_fold_means'])} | "
                         f"{_cell(v['sd_across_folds'])} | {_cell(v['mean_within_fold_sd_across_seeds'])} | {v['n_undefined_runs']} |")
    lines += ["", "## Paired attention - mean differences", ""]
    if not summary["paired"]:
        lines.append("No complete pair of arms yet.")
    for name, p in summary["paired"].items():
        lines += [f"### {name}", "", f"{p['n_pairs']} pairs over folds {p['folds']} and seeds {p['seeds']}.", "",
                  "| Metric | Mean diff | SD across folds | SD across seed means | Mean within-fold seed SD | Min fold | Max fold | Folds +/-/0 |", "|---|---|---|---|---|---|---|---|"]
        for m in METRICS:
            v = p["metrics"][m]
            lines.append(f"| {m} | {_cell(v['mean_difference'])} | {_cell(v['sd_across_folds'])} | {_cell(v['sd_across_seeds_of_seed_means'])} | "
                         f"{_cell(v['mean_within_fold_sd_across_seeds'])} | {_cell(v['min_fold'])} | {_cell(v['max_fold'])} | "
                         f"{v['folds_positive']}/{v['folds_negative']}/{v['folds_zero']} |")
        if p["unpaired_runs"]:
            lines += ["", f"Runs without a partner (excluded): {p['unpaired_runs']}"]
        lines.append("")
    lines += ["## Reading these numbers", "",
              "- Repeated seeds reuse the same test subjects, so they measure training variability, not a new population.",
              "- Cross-validation training sets overlap, so folds are not independent samples. No p-value is reported here.",
              "- A single fold, or the best fold, is not evidence of improvement.",
              "- Random subject-level folds share acquisition sites; this is not unseen-site generalization."]
    (out / "aggregate_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\n-> {out / 'aggregate_summary.md'}\n-> {out / 'aggregate_summary.json'}\n-> {out / 'per_run.csv'}")


# =============================================================================
# Subcommands: smoke
# =============================================================================
def make_synthetic_npz(path, n_subjects=48, seed=0):
    """Clearly synthetic two-atlas cohort. It tests the code path and says nothing about ASD."""
    sizes = {"synth16": 16, "synth24": 24}
    brain = repro.SyntheticBrain(sizes, n_voxels=800, seed=seed)
    ds = brain.cohort("SYNTHETIC", list(sizes), n_subjects, n_classes=2, T=60, effect=0.7, seed=seed + 1)
    arrays = dict(labels=ds.labels, subject_ids=np.array([f"SYNTHETIC_{i:04d}" for i in range(n_subjects)]))
    for a in sizes:
        arrays[f"conn__{a}"] = ds.conn[a]
        arrays[f"coords__{a}"] = ds.coords[a]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)
    return path


def subset_npz(src, dst, n_subjects, seed):
    """Balanced subject subset of a real cohort, used only by the smoke check."""
    with np.load(src, allow_pickle=False) as z:
        labels = z["labels"]
        rng = np.random.default_rng(seed)
        keep = np.sort(np.concatenate([rng.choice(np.where(labels == c)[0], size=min(n_subjects // 2, int((labels == c).sum())), replace=False)
                                       for c in (0, 1)]))
        arrays = {k: (z[k][keep] if k.startswith("conn__") or k in ("labels", "subject_ids") else z[k]) for k in z.files}
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    np.savez(dst, **arrays)
    return dst


def cmd_smoke(args):
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path(args.out).resolve() / f"smoke_{stamp}"
    if args.synthetic:
        npz, atlas = make_synthetic_npz(out / "SYNTHETIC_cohort.npz", args.smoke_subjects), "synth16"
        print("[smoke] SYNTHETIC data: this checks code paths, not ASD classification.")
    else:
        if not Path(args.npz).exists():
            raise SystemExit(f"{args.npz} not found. Build the data first, or run this check with --synthetic.")
        npz, atlas = subset_npz(args.npz, out / "smoke_subset.npz", args.smoke_subjects, args.split_seed), args.atlas
        print(f"[smoke] real-data subset of {args.smoke_subjects} subjects, tiny model; its metrics are not research results.")
    common = ["--npz", str(npz), "--out", str(out), "--atlas", atlas]
    tiny = [x for k, v in SMOKE_HP.items() for x in (f"--{k}", str(v))]
    main(["make-splits", *common, "--folds", "3"])
    main(["run", *common, "--init", "scratch", "--pooling", "mean", "attention", "--fold_ids", "0",
          "--seeds", "42", "--device", args.device, *tiny])
    main(["baseline", *common, "--fold_ids", "0", "--c_grid", "0.01", "1"])
    main(["aggregate", "--out", str(out)])
    a = json.loads((out / atlas / "scratch" / "attention" / "fold_00" / "seed_42" / "result.json").read_text(encoding="utf-8"))
    m = json.loads((out / atlas / "scratch" / "mean" / "fold_00" / "seed_42" / "result.json").read_text(encoding="utf-8"))
    if a["init_digests"] != m["init_digests"]:
        raise SystemExit("[smoke] FAILED: arms did not share initial parameters")
    print(f"\n[smoke] PASSED: finite training, shared initial parameters, saved predictions -> {out}")
    print("[smoke] These are smoke-check numbers. Do not report them.")


# =============================================================================
# CLI
# =============================================================================
def parse_args(argv=None):
    d = abide.repro_defaults()
    default_npz = str(REPO_ROOT / "datasets" / "ABIDE" / "processed" / "abide_multiatlas.npz")
    default_out = str(REPO_ROOT / "exp_results" / "pooling_comparison")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)

    def common(p, data=True):
        p.add_argument("--out", default=default_out, help="experiment directory; results are never overwritten")
        if data:
            p.add_argument("--npz", default=default_npz)
            p.add_argument("--atlas", default="aal", help="downstream atlas; default aal, as in the existing pipeline")

    p = sub.add_parser("audit-data")
    common(p)

    p = sub.add_parser("make-splits")
    common(p)
    p.add_argument("--from_splits", default=None, help="validate and copy an existing splits.json instead of generating")
    p.add_argument("--folds", type=int, default=10)
    p.add_argument("--split_seed", type=int, default=d["seed"])

    p = sub.add_parser("run")
    common(p)
    p.add_argument("--pooling", nargs="+", choices=POOLING_CHOICES, default=list(POOLING_CHOICES))
    p.add_argument("--init", choices=["pretrained", "scratch"], default="pretrained")
    p.add_argument("--pretrained_dir", default=None, help="--out of `run_abide_pipeline.py run --stage pretrain`")
    p.add_argument("--allow_unverified_checkpoint", action="store_true", help="run anyway and label results as unverified")
    p.add_argument("--encoder_mode", choices=["finetune", "frozen"], default="finetune", help="finetune is the existing setup")
    p.add_argument("--fold_ids", type=int, nargs="*", default=None)
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--device", default="auto", help="auto | cpu | cuda | cuda:1 ...")
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--no_save_model", action="store_true", help="do not write selected_model.pth")
    for k in ARCH_KEYS + TRAIN_KEYS:
        p.add_argument(f"--{k}", type=type(d[k]), default=d[k])

    p = sub.add_parser("baseline")
    common(p)
    p.add_argument("--fold_ids", type=int, nargs="*", default=None)
    p.add_argument("--c_grid", type=float, nargs="+", default=DEFAULT_C_GRID)
    p.add_argument("--max_iter", type=int, default=2000)

    p = sub.add_parser("aggregate")
    common(p, data=False)

    p = sub.add_parser("smoke")
    p.add_argument("--out", default=str(REPO_ROOT / "exp_results" / "pooling_smoke"))
    p.add_argument("--npz", default=default_npz)
    p.add_argument("--atlas", default="aal")
    p.add_argument("--synthetic", action="store_true", help="labelled synthetic cohort; no real data needed")
    p.add_argument("--smoke_subjects", type=int, default=60)
    p.add_argument("--split_seed", type=int, default=d["seed"])
    p.add_argument("--device", default="cpu")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.command == "run":
        if args.threads:
            torch.set_num_threads(args.threads)
        cmd_run(args, {k: getattr(args, k) for k in ARCH_KEYS + TRAIN_KEYS})
    else:
        {"audit-data": cmd_audit_data, "make-splits": cmd_make_splits, "baseline": cmd_baseline,
         "aggregate": cmd_aggregate, "smoke": cmd_smoke}[args.command](args)


if __name__ == "__main__":
    main()
