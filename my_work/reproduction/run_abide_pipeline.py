"""
run_abide_pipeline.py -- leakage-safe real-data MV-BrainFM experiment on ABIDE.

Uses the model, losses and training loops of mvbrainfm_repro.py unchanged; this file only
adds the fold-aware protocol around them.

Protocol (paper Sec. IV-B.a: "80% of the subjects are used during the pretraining stage and
subsequently fine-tuned ... the remaining subjects are split into validation and test sets"):
    for every outer fold k  (StratifiedKFold, then 11% of the rest as validation -- the same
    split code as mvbrainfm_repro.finetune):
        pretrain   on train_k only, all atlas views        -> fold_k/pretrained_encoder.pth
        finetune   pretrained encoder on train_k (atlas A), model selection on val_k, test on test_k
        scratch    identical run from a randomly initialised encoder
    val_k and test_k never enter pretraining (asserted and recorded per fold).

Subcommands
    smoke     tiny model, a few subjects, 1 pretraining epoch + 2 fine-tuning epochs on fold 0:
              checks forward/backward, finite losses, checkpoint save/reload
    run       --stage pretrain | finetune | scratch | all   (resumable, --fold_ids to split work)
    compare   pretrained vs scratch: mean +- std over folds, paired per-fold differences
    fixed-split
              the official code's ABIDE protocol (main_finetune.py + main.sh): one 80/10/10 split
              (--split_id, default 1 as in the repo), pretraining on its training subjects only,
              fine-tuning repeated with the repo's 10 seeds for every learning rate of the main.sh
              grid, pretrained and scratch; the learning rate is selected on mean validation accuracy
"""
import argparse
import datetime
import json
import math
import platform
import sys
import time
from argparse import Namespace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from sklearn.model_selection import StratifiedKFold, train_test_split  # noqa: E402

import mvbrainfm_repro as repro  # noqa: E402

METRICS = ["acc", "auc", "f1", "sen", "spe"]
# hyper-parameters forwarded to mvbrainfm_repro; defaults are read from its own parser
HPARAMS = ["hidden_dim", "ff_hidden_size", "nhead", "layers", "self_att_layers", "n_frequencies", "n_super",
           "n_proto", "rec_mode", "pretrain_epochs", "pretrain_lr", "pretrain_bs", "pretrain_dropout",
           "finetune_epochs", "lr", "finetune_bs", "finetune_dropout", "warmup_ratio", "min_lr_ratio"]
SMOKE_OVERRIDES = dict(repro.QUICK_DEFAULTS, pretrain_epochs=1, finetune_epochs=2)
ORIGINAL_SEEDS = [23, 42, 47, 233, 666, 888, 999, 1113, 1998, 2025]    # main_finetune.py (abide/adhd/adni)
ORIGINAL_LRS = [1e-3, 7e-4, 5e-4, 2e-4, 1e-4, 5e-5]                     # main.sh fine-tuning grid


def repro_defaults():
    """Defaults of mvbrainfm_repro.py (paper / repo hyper-parameters), without duplicating them."""
    argv = sys.argv
    sys.argv = ["mvbrainfm_repro.py", "all"]
    try:
        return vars(repro.parse_args())
    finally:
        sys.argv = argv


# =============================================================================
# helpers
# =============================================================================
def resolve_device(name):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=float))


def environment(device, args):
    return dict(time=datetime.datetime.now().isoformat(timespec="seconds"), device=str(device),
                cuda_name=torch.cuda.get_device_name(0) if device.type == "cuda" else None,
                torch=torch.__version__, numpy=np.__version__, python=platform.python_version(),
                seed=args.seed, npz=str(Path(args.npz).resolve()))


def load_data(path):
    z = np.load(path, allow_pickle=False)
    if "subject_ids" not in z.files:
        raise SystemExit(f"{path} has no subject_ids; build it with prepare_abide_real.py")
    ds = repro.load_npz_dataset(str(path))
    if not np.array_equal(ds.labels, z["labels"]):
        raise SystemExit("labels changed when loaded by mvbrainfm_repro (expected 0/1 with ASD = 1)")
    return ds, z["subject_ids"]


def make_splits(labels, folds, seed):
    """Identical to the split code inside mvbrainfm_repro.finetune."""
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    out = []
    for k, (rest, test) in enumerate(skf.split(np.zeros(len(labels)), labels)):
        tr, va = train_test_split(rest, test_size=0.11, stratify=labels[rest], random_state=seed + k)
        out.append(dict(train=np.sort(tr), val=np.sort(va), test=np.sort(test)))
    return out


def load_or_create_splits(out_dir, labels, sid, folds, seed):
    """Splits are written once and re-used by every stage, so pretrain/finetune/scratch agree."""
    path = Path(out_dir) / "splits.json"
    splits = make_splits(labels, folds, seed)
    record = dict(folds=folds, seed=seed, n_subjects=len(labels),
                  splits=[{k: sid[v].tolist() for k, v in s.items()} for s in splits])
    if path.exists():
        saved = json.loads(path.read_text())
        if saved != record:
            raise SystemExit(f"{path} disagrees with the current data/seed/folds; use a new --out directory")
    else:
        write_json(path, record)
    return splits


def leakage_check(split, pretrain_idx):
    tr, va, te = (set(split[k].tolist()) for k in ("train", "val", "test"))
    pre = set(np.asarray(pretrain_idx).tolist())
    assert not (tr & va) and not (tr & te) and not (va & te), "train/val/test overlap"
    assert not (pre & te), "test subjects in pretraining"
    assert not (pre & va), "validation subjects in pretraining"
    return dict(n_train=len(tr), n_val=len(va), n_test=len(te), n_pretrain=len(pre),
                pretrain_equals_train=pre == tr, test_in_pretrain=0, val_in_pretrain=0)


# =============================================================================
# stages
# =============================================================================
def pretrain_fold(hp, ds, split, fold_dir, device, seed):
    """Self-supervised pretraining (mvbrainfm_repro.pretrain) on the training subjects of this fold."""
    tr = split["train"]
    sub = repro.MultiAtlasDataset(f"abide_train_fold", {a: ds.conn[a][tr] for a in ds.atlases}, ds.coords,
                                  ds.labels[tr])
    ckpt = fold_dir / "pretrained_encoder.pth"
    pargs = Namespace(**hp, seed=seed, save=str(ckpt))
    t0 = time.time()
    state, history = repro.pretrain(pargs, [sub], ds.coords, device)
    bad = [h for h in history if not all(math.isfinite(v) for v in h.values())]
    if bad:
        raise RuntimeError(f"non-finite pretraining loss: {bad[0]}")
    log = dict(stage="pretrain", runtime_s=time.time() - t0, checkpoint=str(ckpt), atlases=ds.atlases,
               leakage=leakage_check(split, tr),
               history=[dict(epoch=i + 1, **h) for i, h in enumerate(history)])
    write_json(fold_dir / "pretrain_log.json", log)
    return state


def finetune_fold(hp, ds, split, atlas, device, seed, state, tag):
    """One fold of mvbrainfm_repro.finetune, with the split given explicitly."""
    a = Namespace(**hp)
    conn, labels = ds.conn[atlas], ds.labels
    n_classes = int(labels.max()) + 1
    tr, va, te = split["train"], split["val"], split["test"]
    repro.set_seed(seed)
    enc = repro.build_encoder(a, ds.coords, a.finetune_dropout)
    load_info = None
    if state is not None:
        missing, unexpected = enc.load_state_dict(state, strict=False)
        load_info = dict(missing=list(missing), unexpected=list(unexpected))
    model = repro.Classifier(enc, a.hidden_dim, n_classes).to(device)
    crit = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, betas=(0.9, 0.999))
    sch = repro.WarmupCosineLR(opt, int(a.finetune_epochs * a.warmup_ratio), a.finetune_epochs, a.min_lr_ratio)
    best_val, best_test, best_epoch, curve = -1.0, None, -1, []
    t0 = time.time()
    for epoch in range(a.finetune_epochs):
        _, _, tr_loss = repro.run_epoch(model, conn, labels, tr, atlas, a.finetune_bs, device, opt, crit, shuffle=True)
        lv, yv, _ = repro.run_epoch(model, conn, labels, va, atlas, a.finetune_bs * 2, device, crit=crit)
        lt, yt, _ = repro.run_epoch(model, conn, labels, te, atlas, a.finetune_bs * 2, device, crit=crit)
        sch.step()
        val = repro.compute_metrics(lv, yv, n_classes)
        if not math.isfinite(tr_loss):
            raise RuntimeError(f"[{tag}] non-finite training loss at epoch {epoch + 1}")
        curve.append(dict(epoch=epoch + 1, train_loss=tr_loss, val_acc=val["acc"], val_auc=val["auc"]))
        if val["acc"] > best_val:                                       # model selection on val acc (repo)
            best_val, best_epoch, best_test = val["acc"], epoch + 1, repro.compute_metrics(lt, yt, n_classes)
    return dict(stage=tag, atlas=atlas, best_val_acc=best_val, best_epoch=best_epoch, test=best_test,
                runtime_s=time.time() - t0, load_state=load_info, curve=curve)


def run_stages(args, hp, ds, sid, device, out_dir, splits, fold_ids, stages):
    for k in fold_ids:
        fold_dir = out_dir / f"fold_{k:02d}"
        split = splits[k]
        leak = leakage_check(split, split["train"])
        print(f"\n===== fold {k} | train {leak['n_train']} val {leak['n_val']} test {leak['n_test']} =====")
        ckpt = fold_dir / "pretrained_encoder.pth"
        if "pretrain" in stages:
            if ckpt.exists() and not args.overwrite:
                print(f"[pretrain] fold {k}: checkpoint exists, skipping ({ckpt})")
            else:
                pretrain_fold(hp, ds, split, fold_dir, device, args.seed)
        for tag in ("pretrained", "scratch"):
            if tag == "pretrained" and "finetune" not in stages or tag == "scratch" and "scratch" not in stages:
                continue
            res_path = fold_dir / f"finetune_{tag}.json"
            if res_path.exists() and not args.overwrite:
                print(f"[{tag}] fold {k}: result exists, skipping")
                continue
            state = None
            if tag == "pretrained":
                if not ckpt.exists():
                    raise SystemExit(f"fold {k}: {ckpt} missing -- run --stage pretrain first")
                state = torch.load(ckpt, map_location="cpu")
            res = finetune_fold(hp, ds, split, args.atlas, device, args.seed, state, tag)
            res.update(fold=k, leakage=leak, env=environment(device, args))
            write_json(res_path, res)
            print(f"[{tag}] fold {k}: best val acc {res['best_val_acc']:.3f} (epoch {res['best_epoch']}) -> test "
                  + " ".join(f"{m}={res['test'][m]:.3f}" for m in METRICS))


# =============================================================================
# subcommands
# =============================================================================
def cmd_run(args, hp):
    device = resolve_device(args.device)
    ds, sid = load_data(args.npz)
    if args.atlas not in ds.atlases:
        raise SystemExit(f"--atlas {args.atlas} not in {ds.atlases}")
    out_dir = Path(args.out).resolve()
    splits = load_or_create_splits(out_dir, ds.labels, sid, args.folds, args.seed)
    write_json(out_dir / "run_config.json", dict(hparams=hp, atlas=args.atlas, folds=args.folds, seed=args.seed,
                                                 atlases=ds.atlases, n_subjects=len(ds),
                                                 class_counts=np.bincount(ds.labels).tolist(),
                                                 label_coding="1 = ASD, 0 = TD", env=environment(device, args)))
    stages = ["pretrain", "finetune", "scratch"] if args.stage == "all" else [args.stage]
    fold_ids = args.fold_ids if args.fold_ids is not None else list(range(args.folds))
    print(f"[run] device={device} subjects={len(ds)} atlases={ds.atlases} downstream={args.atlas} "
          f"folds={fold_ids} stages={stages} out={out_dir}")
    run_stages(args, hp, ds, sid, device, out_dir, splits, fold_ids, stages)


def cmd_smoke(args, hp):
    """Small real-data check before the full run: forward, finite losses, backward, checkpointing."""
    device = resolve_device(args.device)
    ds, sid = load_data(args.npz)
    hp = dict(hp, **SMOKE_OVERRIDES)
    rng = np.random.default_rng(args.seed)
    n = min(args.smoke_subjects, len(ds))
    keep = np.sort(np.concatenate([rng.choice(np.where(ds.labels == c)[0],
                                              size=min(n // 2, int((ds.labels == c).sum())), replace=False)
                                   for c in np.unique(ds.labels)]))
    small = repro.MultiAtlasDataset("abide_smoke", {a: ds.conn[a][keep] for a in ds.atlases}, ds.coords,
                                    ds.labels[keep])
    out_dir = Path(args.out).resolve() / "smoke"
    split = make_splits(small.labels, 3, args.seed)[0]
    print(f"[smoke] device={device} subjects={len(small)} atlases={small.atlases} hparams={hp}")
    t0 = time.time()
    state = pretrain_fold(hp, small, split, out_dir, device, args.seed)
    ckpt = out_dir / "pretrained_encoder.pth"
    assert ckpt.exists(), "checkpoint not written"
    fresh = repro.build_encoder(Namespace(**hp), small.coords, 0.0)
    fresh.load_state_dict(torch.load(ckpt, map_location="cpu"), strict=True)   # checkpoint is complete
    repro.set_seed(args.seed)
    init = repro.build_encoder(Namespace(**hp), small.coords, 0.0).state_dict()
    changed = sum(not torch.equal(init[k], v.cpu()) for k, v in state.items())
    assert changed > 0, "no encoder parameter changed during pretraining (backward/step failed)"
    results = {}
    for tag, st in (("pretrained", state), ("scratch", None)):
        results[tag] = finetune_fold(hp, small, split, args.atlas, device, args.seed, st, tag)
        assert all(math.isfinite(c["train_loss"]) for c in results[tag]["curve"])
    report = dict(passed=True, runtime_s=time.time() - t0, n_subjects=len(small), changed_tensors=changed,
                  pretrain=json.loads((out_dir / "pretrain_log.json").read_text())["history"],
                  finetune={t: r["test"] for t, r in results.items()}, env=environment(device, args))
    write_json(out_dir / "smoke_report.json", report)
    print(f"[smoke] PASSED in {report['runtime_s']:.0f}s: finite losses, backward updated {changed} tensors, "
          f"checkpoint reloads with strict=True -> {out_dir / 'smoke_report.json'}")


def paired_tests(a, b):
    """Paired t-test and Wilcoxon p-values of a vs b (None without scipy, < 3 pairs or no variation)."""
    try:
        from scipy import stats
    except ImportError:
        return None, None
    d = a - b
    if len(d) < 3 or not np.nanstd(d) > 0:
        return None, None
    return (float(stats.ttest_rel(a, b, nan_policy="omit").pvalue),
            float(stats.wilcoxon(d[np.isfinite(d)]).pvalue))


def cmd_compare(args, hp):
    out_dir = Path(args.out).resolve()
    rows = {}
    for tag in ("pretrained", "scratch"):
        rows[tag] = {int(p.parent.name.split("_")[1]): json.loads(p.read_text())["test"]
                     for p in sorted(out_dir.glob(f"fold_*/finetune_{tag}.json"))}
    both = sorted(set(rows["pretrained"]) & set(rows["scratch"]))
    if not both:
        raise SystemExit(f"no fold has both pretrained and scratch results in {out_dir}")
    summary = dict(folds_compared=both, n_folds=len(both), metrics={},
                   note="Preliminary single-dataset (ABIDE PCP) experiment; not a reproduction of the "
                        "17-dataset results reported in the paper.")
    lines = ["| Metric | Pretrained MV-BrainFM | From scratch | Mean diff (pre - scratch) | paired p (t / Wilcoxon) |",
             "|---|---|---|---|---|"]
    for m in METRICS:
        a = np.array([rows["pretrained"][k][m] for k in both])
        b = np.array([rows["scratch"][k][m] for k in both])
        d = a - b
        p_t, p_w = paired_tests(a, b)
        summary["metrics"][m] = dict(pretrained_mean=np.nanmean(a), pretrained_std=np.nanstd(a),
                                     scratch_mean=np.nanmean(b), scratch_std=np.nanstd(b),
                                     diff_mean=np.nanmean(d), diff_std=np.nanstd(d), p_ttest=p_t, p_wilcoxon=p_w,
                                     per_fold_pretrained=a.tolist(), per_fold_scratch=b.tolist())
        fmt = lambda x: "n/a" if x is None else f"{x:.3g}"  # noqa: E731
        lines.append(f"| {m} | {100 * np.nanmean(a):.2f} ± {100 * np.nanstd(a):.2f} | "
                     f"{100 * np.nanmean(b):.2f} ± {100 * np.nanstd(b):.2f} | {100 * np.nanmean(d):+.2f} | "
                     f"{fmt(p_t)} / {fmt(p_w)} |")
    md = [f"# ABIDE: pretrained vs scratch ({len(both)} folds: {both})", "", *lines, "",
          "Values are percentages, mean ± std over folds (np.std, ddof=0, as in mvbrainfm_repro). "
          "sen = ASD recall, spe = TD recall.", "", summary["note"]]
    write_json(out_dir / "comparison.json", summary)
    (out_dir / "comparison.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    missing = sorted(set(rows["pretrained"]) ^ set(rows["scratch"]))
    if missing:
        print(f"\nwarning: folds with only one of the two runs were skipped: {missing}")


def cmd_fixed_split(args, hp):
    """Official ABIDE protocol: one split, pretrain on its train part, 10 seeds x lr grid, lr chosen on val."""
    device = resolve_device(args.device)
    ds, sid = load_data(args.npz)
    if args.atlas not in ds.atlases:
        raise SystemExit(f"--atlas {args.atlas} not in {ds.atlases}")
    if not 0 <= args.split_id < args.folds:
        raise SystemExit(f"--split_id must be in [0, {args.folds})")
    out_dir = Path(args.out).resolve()
    split = load_or_create_splits(out_dir, ds.labels, sid, args.folds, args.seed)[args.split_id]
    leak = leakage_check(split, split["train"])
    fold_dir = out_dir / f"fold_{args.split_id:02d}"             # same checkpoint as `run` on this fold
    res_dir = out_dir / f"fixed_split_{args.split_id:02d}"
    ckpt = fold_dir / "pretrained_encoder.pth"
    print(f"[fixed-split] device={device} split {args.split_id}: train {leak['n_train']} val {leak['n_val']} "
          f"test {leak['n_test']} | seeds {args.seeds} | lrs {args.lrs} -> {res_dir}")
    if ckpt.exists() and not args.overwrite:
        print(f"[pretrain] reusing {ckpt}")
    else:
        pretrain_fold(hp, ds, split, fold_dir, device, args.seed)
    state = torch.load(ckpt, map_location="cpu")

    runs = [(tag, lr, seed) for tag in ("pretrained", "scratch") for lr in args.lrs for seed in args.seeds]
    for i, (tag, lr, seed) in enumerate(runs, 1):
        path = res_dir / f"{tag}_lr{lr:g}_seed{seed}.json"
        if path.exists() and not args.overwrite:
            continue
        res = finetune_fold(dict(hp, lr=lr), ds, split, args.atlas, device, seed,
                            state if tag == "pretrained" else None, tag)
        res.update(split_id=args.split_id, lr=lr, seed=seed, leakage=leak)
        write_json(path, res)
        print(f"[{i}/{len(runs)}] {tag} lr={lr:g} seed={seed}: val acc {res['best_val_acc']:.3f} "
              f"(epoch {res['best_epoch']}) -> test acc {res['test']['acc']:.3f} auc {res['test']['auc']:.3f}")

    # ---- summary ------------------------------------------------------------------
    grid = {}
    for tag in ("pretrained", "scratch"):
        grid[tag] = {}
        for lr in args.lrs:
            rs = [json.loads((res_dir / f"{tag}_lr{lr:g}_seed{s}.json").read_text()) for s in args.seeds]
            grid[tag][lr] = dict(val_acc=np.array([r["best_val_acc"] for r in rs]),
                                 **{m: np.array([r["test"][m] for r in rs]) for m in METRICS})
    pick = {tag: max(args.lrs, key=lambda lr: (grid[tag][lr]["val_acc"].mean(), -lr)) for tag in grid}
    oracle = {tag: max(args.lrs, key=lambda lr: grid[tag][lr]["acc"].mean()) for tag in grid}
    summary = dict(protocol="official ABIDE protocol: one stratified 80/10/10 split, pretraining on its training "
                            "subjects, fine-tuning repeated over seeds; lr selected on mean validation accuracy",
                   split_id=args.split_id, seeds=args.seeds, lrs=args.lrs, atlas=args.atlas, leakage=leak,
                   selected_lr=pick, test_selected_lr=oracle, metrics={},
                   grid={tag: {f"{lr:g}": {k: dict(mean=float(v.mean()), std=float(v.std()), per_seed=v.tolist())
                                           for k, v in g.items()} for lr, g in grid[tag].items()} for tag in grid},
                   note="std is over seeds on one fixed test set (ddof=0), not over folds; it measures training "
                        "noise only. Preliminary single-dataset experiment, not the paper's 17-dataset setting.")
    lines = [f"# ABIDE, official protocol: split {args.split_id}, {len(args.seeds)} seeds "
             f"(train {leak['n_train']} / val {leak['n_val']} / test {leak['n_test']})", "",
             f"Learning rate selected on mean validation accuracy: pretrained {pick['pretrained']:g}, "
             f"scratch {pick['scratch']:g}.", "",
             "| Metric | Pretrained MV-BrainFM | From scratch | Mean diff (pre - scratch) | paired p over seeds (t / Wilcoxon) |",
             "|---|---|---|---|---|"]
    fmt = lambda x: "n/a" if x is None else f"{x:.3g}"  # noqa: E731
    for m in METRICS:
        a, b = grid["pretrained"][pick["pretrained"]][m], grid["scratch"][pick["scratch"]][m]
        p_t, p_w = paired_tests(a, b)
        summary["metrics"][m] = dict(pretrained_mean=a.mean(), pretrained_std=a.std(), scratch_mean=b.mean(),
                                     scratch_std=b.std(), diff_mean=(a - b).mean(), p_ttest=p_t, p_wilcoxon=p_w)
        lines.append(f"| {m} | {100 * a.mean():.2f} ± {100 * a.std():.2f} | {100 * b.mean():.2f} ± {100 * b.std():.2f} | "
                     f"{100 * (a - b).mean():+.2f} | {fmt(p_t)} / {fmt(p_w)} |")
    lines += ["", "Learning-rate grid (mean over seeds, %):", "",
              "| lr | Pretrained val acc | Pretrained test acc | Scratch val acc | Scratch test acc |", "|---|---|---|---|---|"]
    for lr in args.lrs:
        p, s = grid["pretrained"][lr], grid["scratch"][lr]
        lines.append(f"| {lr:g} | {100 * p['val_acc'].mean():.2f} | {100 * p['acc'].mean():.2f} ± {100 * p['acc'].std():.2f} | "
                     f"{100 * s['val_acc'].mean():.2f} | {100 * s['acc'].mean():.2f} ± {100 * s['acc'].std():.2f} |")
    lines += ["", f"Choosing the lr on test accuracy instead (optimistic, test-set selection): pretrained "
              f"{oracle['pretrained']:g} -> {100 * grid['pretrained'][oracle['pretrained']]['acc'].mean():.2f}, scratch "
              f"{oracle['scratch']:g} -> {100 * grid['scratch'][oracle['scratch']]['acc'].mean():.2f}.", "", summary["note"]]
    write_json(res_dir / "fixed_split_summary.json", summary)
    (res_dir / "fixed_split_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


# =============================================================================
# CLI
# =============================================================================
def parse_args(argv=None):
    d = repro_defaults()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["smoke", "run", "compare", "fixed-split"])
    ap.add_argument("--npz", default=str(REPO_ROOT / "datasets" / "ABIDE" / "processed" / "abide_multiatlas.npz"))
    ap.add_argument("--out", default=str(REPO_ROOT / "exp_results" / "real_abide"))
    ap.add_argument("--atlas", default="aal", help="downstream atlas (fine-tuning / evaluation view)")
    ap.add_argument("--stage", default="all", choices=["pretrain", "finetune", "scratch", "all"])
    ap.add_argument("--folds", type=int, default=10)
    ap.add_argument("--fold_ids", type=int, nargs="*", default=None, help="run only these folds (0-based)")
    ap.add_argument("--seed", type=int, default=d["seed"])
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda | cuda:1 ...")
    ap.add_argument("--threads", type=int, default=None, help="torch CPU threads")
    ap.add_argument("--smoke_subjects", type=int, default=60)
    ap.add_argument("--overwrite", action="store_true", help="recompute stages whose outputs exist")
    ap.add_argument("--split_id", type=int, default=1, help="fixed-split: which split (the repo uses 1)")
    ap.add_argument("--seeds", type=int, nargs="+", default=ORIGINAL_SEEDS, help="fixed-split: fine-tuning seeds")
    ap.add_argument("--lrs", type=float, nargs="+", default=ORIGINAL_LRS,
                    help="fixed-split: fine-tuning lr grid (replaces --lr)")
    for k in HPARAMS:
        kw = dict(default=d[k])
        if k == "rec_mode":
            kw["choices"] = ["code", "paper"]
        else:
            kw["type"] = type(d[k])
        ap.add_argument(f"--{k}", **kw)
    args = ap.parse_args(argv)
    return args, {k: getattr(args, k) for k in HPARAMS}


def main(argv=None):
    args, hp = parse_args(argv)
    if args.threads:
        torch.set_num_threads(args.threads)
    {"smoke": cmd_smoke, "run": cmd_run, "compare": cmd_compare,
     "fixed-split": cmd_fixed_split}[args.command](args, hp)


if __name__ == "__main__":
    main()
