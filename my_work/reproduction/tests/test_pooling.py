"""
Checks for pooling.py and run_pooling_experiment.py. All data here is SYNTHETIC, so the tests verify
code behaviour and say nothing about ASD classification. No network, no real data, CPU only.

    python my_work/reproduction/tests/test_pooling.py      (or: pytest my_work/reproduction/tests/test_pooling.py)
"""
import csv
import json
import shutil
import sys
import tempfile
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import mvbrainfm_repro as repro  # noqa: E402
import run_abide_pipeline as abide  # noqa: E402
import run_pooling_experiment as exp  # noqa: E402
from pooling import LinearAttentionPooling, MeanPooling, PooledClassifier, load_encoder_checkpoint  # noqa: E402

HP = dict(hidden_dim=16, ff_hidden_size=16, nhead=2, layers=1, self_att_layers=1, n_frequencies=4,
          finetune_epochs=3, lr=5e-3, finetune_bs=8, finetune_dropout=0.0, warmup_ratio=0.1, min_lr_ratio=0.1)
TINY = [x for k, v in dict(HP, finetune_epochs=2).items() for x in (f"--{k}", str(v))]


def coords(n=6):
    return {"a": np.random.default_rng(0).uniform(-50, 50, size=(n, 3)).astype(np.float32)}


def make_model(pooling, seed=0, n=6):
    return exp.build_model(HP, coords(n), pooling, seed, None)[0]


def fc_batch(b=4, n=6, seed=1):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(b, n, n, generator=g)
    return (x + x.transpose(1, 2)) / 2


def expect_raises(kind, fn, text=None):
    try:
        fn()
    except kind as e:
        assert text is None or text in str(e), f"expected {text!r} in {e!r}"
        return
    raise AssertionError(f"{kind} was not raised")


# ---- pooling modules ---------------------------------------------------------------------------
def test_output_shapes():
    H = torch.randn(3, 7, 16)
    for pool in (MeanPooling(), LinearAttentionPooling(16)):
        z, a = pool(H, return_attention=True)
        assert z.shape == (3, 16) and a.shape == (3, 7)
        assert pool(H).shape == (3, 16)          # default call returns only z
    model = make_model("attention")
    assert model(fc_batch(), "a").shape == (4, 2)
    logits, w = model(fc_batch(), "a", return_attention=True)
    assert logits.shape == (4, 2) and w.shape == (4, 6)


def test_weights_sum_to_one_and_are_subject_specific():
    pool = LinearAttentionPooling(16)
    torch.nn.init.normal_(pool.w)
    _, a = pool(torch.randn(5, 7, 16), return_attention=True)
    assert torch.allclose(a.sum(1), torch.ones(5), atol=1e-6)
    assert (a >= 0).all()
    assert not torch.allclose(a[0], a[1])        # different subjects get different weights
    assert pool.w.shape == (16,) and len(list(pool.parameters())) == 1    # one shared vector, no bias


def test_mask_behaviour():
    H = torch.randn(2, 5, 16)
    mask = torch.tensor([[1, 1, 1, 0, 0], [1, 0, 1, 1, 1]], dtype=torch.bool)
    pool = LinearAttentionPooling(16)
    torch.nn.init.normal_(pool.w)
    z, a = pool(H, mask=mask, return_attention=True)
    assert (a[~mask] == 0).all(), "masked ROIs must receive exactly zero weight"
    assert torch.allclose(a.sum(1), torch.ones(2), atol=1e-6)
    H2 = H.clone()
    H2[~mask] = 1e6                               # the content of masked ROIs must not matter
    assert torch.allclose(pool(H2, mask=mask), z, atol=1e-5)
    # a NaN in a masked ROI does not reach the output or the gradient
    H3 = H.clone().requires_grad_(False)
    H3[~mask] = float("nan")
    out = pool(H3, mask=mask)
    out.sum().backward()
    assert torch.isfinite(out).all() and torch.isfinite(pool.w.grad).all()
    z_mean, a_mean = MeanPooling()(H, mask=mask, return_attention=True)
    assert torch.allclose(z_mean[0], H[0, :3].mean(0), atol=1e-6)
    assert (a_mean[~mask] == 0).all() and torch.allclose(a_mean.sum(1), torch.ones(2), atol=1e-6)
    bad = torch.tensor([[1, 1, 1, 1, 1], [0, 0, 0, 0, 0]], dtype=torch.bool)
    for p in (pool, MeanPooling()):
        expect_raises(ValueError, lambda p=p: p(H, mask=bad), "no valid ROI")
    expect_raises(ValueError, lambda: pool(H, mask=torch.ones(2, 4, dtype=torch.bool)), "does not match")


def test_zero_init_matches_mean():
    H = torch.randn(4, 9, 16)
    pool = LinearAttentionPooling(16)
    assert (pool.w == 0).all()
    assert torch.allclose(pool(H), MeanPooling()(H), atol=1e-5)
    mask = torch.rand(4, 9) > 0.4
    mask[:, 0] = True
    assert torch.allclose(pool(H, mask=mask), MeanPooling()(H, mask=mask), atol=1e-5)


def test_scorer_gradient_finite_and_nonzero():
    """Non-degenerate data: ROI representations differ, so the zero-initialised scorer receives a gradient."""
    model = make_model("attention")
    loss = torch.nn.functional.cross_entropy(model(fc_batch(), "a"), torch.tensor([0, 1, 0, 1]))
    assert torch.isfinite(loss)
    loss.backward()
    g = model.pool.w.grad
    assert g is not None and torch.isfinite(g).all() and g.norm() > 0
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), name


def test_scorer_gradient_is_zero_for_identical_rois():
    """Documents the degenerate case: with identical h_i, attention cannot change z at w = 0."""
    pool = LinearAttentionPooling(4)
    H = torch.ones(2, 5, 4)
    pool(H).pow(2).sum().backward()
    assert pool.w.grad.abs().max() < 1e-5


def test_mean_path_equals_existing_classifier():
    repro.set_seed(3)
    enc = repro.build_encoder(Namespace(**HP), coords(), 0.0)
    old = repro.Classifier(enc, HP["hidden_dim"], 2).eval()
    new = make_model("mean", seed=3).eval()
    assert set(old.state_dict()) == set(new.state_dict())
    for k, v in old.state_dict().items():
        assert torch.equal(v, new.state_dict()[k]), k
    x = fc_batch()
    assert torch.equal(old(x, "a"), new(x, "a"))


def test_both_arms_start_identically():
    m, a = make_model("mean", seed=9), make_model("attention", seed=9)
    assert exp.state_digest(m, "encoder.") == exp.state_digest(a, "encoder.")
    assert exp.state_digest(m, "head.") == exp.state_digest(a, "head.")
    assert exp.state_digest(m, "encoder.") != exp.state_digest(make_model("mean", seed=10), "encoder.")
    assert sum(p.numel() for p in a.parameters()) - sum(p.numel() for p in m.parameters()) == HP["hidden_dim"]
    m.eval(); a.eval()
    x = fc_batch()
    assert torch.allclose(m(x, "a"), a(x, "a"), atol=1e-5)   # identical function before the first step


def test_scorer_is_in_optimizer_and_learns():
    with tempfile.TemporaryDirectory():
        conn, labels = synthetic_arrays()
        model = make_model("attention", n=conn.shape[1])
        fit = exp.train_and_select(model, HP, conn, labels, "a", np.arange(24), np.arange(24, 32), 0, torch.device("cpu"))
    assert fit["history"][-1]["scorer_weight_norm"] > 0, "scorer did not update"
    assert all(h["scorer_grad_norm"] > 0 for h in fit["history"])
    assert model.pool.w.requires_grad


def test_frozen_encoder_trains_only_pooling_and_head():
    conn, labels = synthetic_arrays()
    model = make_model("attention", n=conn.shape[1])
    before = exp.state_digest(model, "encoder.")
    exp.train_and_select(model, HP, conn, labels, "a", np.arange(24), np.arange(24, 32), 0, torch.device("cpu"), freeze_encoder=True)
    assert exp.state_digest(model, "encoder.") == before
    assert model.pool.w.norm() > 0


def test_frozen_zero_scorer_tracks_the_mean_arm():
    """With w fixed at zero the attention arm must follow the mean arm through training: same data order and updates."""
    conn, labels = synthetic_arrays()
    cpu = torch.device("cpu")
    tr, va = np.arange(24), np.arange(24, 32)
    m = make_model("mean", n=conn.shape[1])
    fit_m = exp.train_and_select(m, HP, conn, labels, "a", tr, va, 0, cpu)
    a = make_model("attention", n=conn.shape[1])
    a.pool.w.requires_grad_(False)
    fit_a = exp.train_and_select(a, HP, conn, labels, "a", tr, va, 0, cpu)
    for rm, ra in zip(fit_m["history"], fit_a["history"]):
        assert abs(rm["train_loss"] - ra["train_loss"]) < 1e-3, (rm, ra)
        assert abs(rm["val_loss"] - ra["val_loss"]) < 1e-3, (rm, ra)


# ---- checkpoints --------------------------------------------------------------------------------
def test_checkpoint_loading_reports_keys():
    with tempfile.TemporaryDirectory() as tmp:
        repro.set_seed(1)
        src = repro.build_encoder(Namespace(**HP), coords(), 0.5)
        path = Path(tmp) / "enc.pth"
        torch.save(src.state_dict(), path)
        dst = repro.build_encoder(Namespace(**HP), coords(), 0.0)
        info = load_encoder_checkpoint(dst, path)
        assert info["missing"] == [] and info["unexpected"] == [] and info["n_loaded"] == len(src.state_dict())
        for k, v in src.state_dict().items():
            assert torch.equal(v, dst.state_dict()[k]), k

        s = dict(src.state_dict())
        s["extra.weight"] = torch.zeros(1)
        del s["atlas_encoder.B"]
        torch.save(s, path)
        expect_raises(ValueError, lambda: load_encoder_checkpoint(dst, path), "keys differ")
        info = load_encoder_checkpoint(dst, path, allow_partial=True)
        assert info["missing"] == ["atlas_encoder.B"] and info["unexpected"] == ["extra.weight"]

        # a fine-tuned checkpoint is not a pretraining checkpoint, in either saved layout
        torch.save(PooledClassifier(src, HP["hidden_dim"], 2, "mean").state_dict(), path)
        expect_raises(ValueError, lambda: load_encoder_checkpoint(dst, path), "fine-tuned")
        torch.save(dict(checkpoint_type="finetuned_classifier", model_state=src.state_dict()), path)
        expect_raises(ValueError, lambda: load_encoder_checkpoint(dst, path), "fine-tuned")


# ---- metrics and failure behaviour --------------------------------------------------------------
def test_binary_metrics_use_asd_as_positive():
    y = np.array([1, 1, 1, 0, 0])
    p = np.array([0.9, 0.8, 0.2, 0.1, 0.7])
    m = exp.binary_metrics(y, p)
    assert m["confusion_matrix"] == dict(tn=1, fp=1, fn=1, tp=2)
    assert abs(m["asd_sensitivity"] - 2 / 3) < 1e-9 and abs(m["td_specificity"] - 0.5) < 1e-9
    assert abs(m["balanced_acc"] - (2 / 3 + 0.5) / 2) < 1e-9 and abs(m["acc"] - 0.6) < 1e-9
    assert abs(m["auc"] - 5 / 6) < 1e-9        # 5 of the 6 ASD/TD pairs are ranked correctly


def test_one_class_auc_is_undefined_not_nan():
    m = exp.binary_metrics(np.ones(4, dtype=int), np.array([0.2, 0.3, 0.6, 0.9]))
    assert m["auc"] is None and "only class 1" in m["auc_undefined_reason"]
    assert m["td_specificity"] is None and m["balanced_acc"] is None
    json.dumps(m, allow_nan=False)


def test_nan_probabilities_fail():
    expect_raises(FloatingPointError, lambda: exp.binary_metrics(np.array([0, 1]), np.array([0.5, np.nan])), "non-finite")


def test_nonfinite_gradient_or_logits_fail():
    conn, labels = synthetic_arrays()
    cpu = torch.device("cpu")
    bad = conn.copy()
    bad[3] = np.nan
    expect_raises(FloatingPointError, lambda: exp.train_and_select(make_model("mean", n=conn.shape[1]), HP, bad, labels, "a",
                                                                   np.arange(24), np.arange(24, 32), 0, cpu), "non-finite")
    model = make_model("attention", n=conn.shape[1])
    model.pool.w.register_hook(lambda g: g * float("inf"))
    expect_raises(FloatingPointError, lambda: exp.train_and_select(model, HP, conn, labels, "a", np.arange(24), np.arange(24, 32), 0, cpu),
                  "non-finite gradient")


def test_training_cannot_read_test_rows():
    """Selection runs with NaN in every test row: any read of them would fail, so test data stays out of selection."""
    conn, labels = synthetic_arrays()
    test_idx = np.arange(32, 40)
    poisoned = conn.copy()
    poisoned[test_idx] = np.nan
    cpu = torch.device("cpu")
    fit_a = exp.train_and_select(make_model("attention", n=conn.shape[1]), HP, poisoned, labels, "a", np.arange(24), np.arange(24, 32), 0, cpu)
    fit_b = exp.train_and_select(make_model("attention", n=conn.shape[1]), HP, conn, labels, "a", np.arange(24), np.arange(24, 32), 0, cpu)
    assert [h["val_auc"] for h in fit_a["history"]] == [h["val_auc"] for h in fit_b["history"]]


def test_validation_selects_best_auc_earliest():
    conn, labels = synthetic_arrays()
    model = make_model("mean", n=conn.shape[1])
    fit = exp.train_and_select(model, dict(HP, finetune_epochs=4), conn, labels, "a", np.arange(24), np.arange(24, 32), 0, torch.device("cpu"))
    aucs = [h["val_auc"] for h in fit["history"]]
    assert fit["best_val_auc"] == max(aucs) and fit["best_epoch"] == aucs.index(max(aucs)) + 1
    logits, _, _ = exp.predict(model, conn, labels, np.arange(24, 32), "a", 16, torch.device("cpu"))
    assert abs(exp.binary_metrics(labels[24:32], exp.prob_asd(logits))["auc"] - fit["best_val_auc"]) < 1e-6


def synthetic_arrays(n_subjects=40, n=6, seed=0):
    rng = np.random.default_rng(seed)
    ts = rng.standard_normal((n_subjects, n, 40))
    labels = np.array([i % 2 for i in range(n_subjects)], dtype=np.int64)
    ts[labels == 1, 1] = 0.8 * ts[labels == 1, 0] + 0.6 * ts[labels == 1, 1]
    return np.stack([repro.pearson_fc(t) for t in ts]), labels


# ---- baseline ------------------------------------------------------------------------------------
def test_baseline_fits_preprocessing_on_train_only():
    conn, labels = synthetic_arrays(n_subjects=60)
    x = exp.upper_triangle(conn)
    assert x.shape == (60, 6 * 5 // 2)
    idx = dict(train=np.arange(40), val=np.arange(40, 50), test=np.arange(50, 60))
    fit = exp.run_baseline_fold(x, labels, idx, [0.01, 1.0], 2000)
    changed = x.copy()
    changed[50:] += 1000.0                    # test rows must not affect the scaler, the fit or the choice of C
    changed[40:50] = x[40:50]
    fit2 = exp.run_baseline_fold(changed, labels, idx, [0.01, 1.0], 2000)
    assert fit["selected_C"] == fit2["selected_C"] and np.array_equal(fit["val_prob"], fit2["val_prob"])
    asym = conn.copy()
    asym[0, 0, 1] += 0.5
    expect_raises(SystemExit, lambda: exp.upper_triangle(asym), "not symmetric")


# ---- full command-line flow on a synthetic cohort ------------------------------------------------
def test_end_to_end_with_verified_pretraining():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        npz = str(exp.make_synthetic_npz(tmp / "data" / "SYNTHETIC.npz", n_subjects=40))
        out, pre = str(tmp / "exp"), str(tmp / "pre")
        cli = ["--npz", npz, "--atlas", "synth16"]

        # fold-specific pretraining through the existing pipeline, then its splits are reused as they are
        tiny_pre = ["--hidden_dim", "16", "--ff_hidden_size", "16", "--nhead", "2", "--layers", "1", "--self_att_layers", "1",
                    "--n_frequencies", "4", "--n_super", "4", "--n_proto", "4", "--pretrain_epochs", "1", "--pretrain_bs", "8"]
        abide.main(["run", "--stage", "pretrain", "--npz", npz, "--atlas", "synth16", "--out", pre, "--folds", "3", "--fold_ids", "0",
                    "--device", "cpu", *tiny_pre])
        exp.main(["make-splits", *cli, "--out", out, "--from_splits", str(Path(pre) / "splits.json")])
        record = json.loads((Path(out) / "splits.json").read_text())
        assert record == json.loads((Path(pre) / "splits.json").read_text())
        expect_raises(SystemExit, lambda: exp.main(["make-splits", *cli, "--out", out]), "not overwritten")

        run_cmd = ["run", *cli, "--out", out, "--init", "pretrained", "--pretrained_dir", pre, "--fold_ids", "0", "--seeds", "1", "2", "--device", "cpu", *TINY]
        exp.main(run_cmd)
        root = Path(out) / "synth16" / "pretrained"
        r_a = json.loads((root / "attention" / "fold_00" / "seed_1" / "result.json").read_text())
        r_m = json.loads((root / "mean" / "fold_00" / "seed_1" / "result.json").read_text())

        assert r_a["provenance"]["status"] == "verified_fold_specific" and r_a["checkpoint_load"]["missing"] == []
        assert r_a["init_digests"] == r_m["init_digests"] and r_a["held_constant_digest"] == r_m["held_constant_digest"]
        assert r_a["parameters"]["total"] - r_m["parameters"]["total"] == 16 and r_a["parameters"]["pooling"] == 16
        parts = r_a["partitions"]
        assert not set(parts["train"]) & set(parts["test"]) and not set(parts["train"]) & set(parts["val"]) and not set(parts["val"]) & set(parts["test"])
        assert parts == record["splits"][0] or all(set(parts[p]) == set(record["splits"][0][p]) for p in parts)
        for key in ("selected_epoch", "selected_val_auc", "history", "test_metrics", "parameters", "runtime_s", "code_revision", "partitions", "seed", "provenance"):
            assert key in r_a, key
        assert {"train_loss", "val_loss", "val_auc", "val_attention_entropy"} <= set(r_a["history"][0])
        for name in ("test_predictions.csv", "val_predictions.csv", "selected_model.pth"):
            assert (root / "attention" / "fold_00" / "seed_1" / name).exists(), name
        with open(root / "attention" / "fold_00" / "seed_1" / "test_predictions.csv", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        assert [row["subject_id"] for row in rows] == parts["test"]
        assert abs(exp.binary_metrics([int(row["y_true"]) for row in rows], [float(row["prob_asd"]) for row in rows])["acc"] - r_a["test_metrics"]["acc"]) < 1e-9

        # a fine-tuned file cannot be used as a pretraining checkpoint
        enc = repro.build_encoder(Namespace(**HP), json_coords(npz), 0.0)
        expect_raises(ValueError, lambda: load_encoder_checkpoint(enc, root / "attention" / "fold_00" / "seed_1" / "selected_model.pth"), "fine-tuned")

        # resume skips finished runs; changed settings are refused, and nothing is overwritten
        stamp = (root / "mean" / "fold_00" / "seed_1" / "result.json").stat().st_mtime_ns
        exp.main(run_cmd)
        assert (root / "mean" / "fold_00" / "seed_1" / "result.json").stat().st_mtime_ns == stamp
        changed = [*run_cmd, "--lr", "1e-3"]
        expect_raises(SystemExit, lambda: exp.main(changed), "never overwritten")

        # broken provenance is refused, and labelled when explicitly allowed
        bad_pre = tmp / "pre_bad"
        shutil.copytree(pre, bad_pre)
        log_path = bad_pre / "fold_00" / "pretrain_log.json"
        log = json.loads(log_path.read_text())
        log["leakage"]["test_in_pretrain"] = 5
        log_path.write_text(json.dumps(log))
        bad_out = str(tmp / "exp_bad")
        exp.main(["make-splits", *cli, "--out", bad_out, "--from_splits", str(Path(pre) / "splits.json")])
        bad_cmd = ["run", *cli, "--out", bad_out, "--init", "pretrained", "--pretrained_dir", str(bad_pre), "--pooling", "mean", "--fold_ids", "0", "--seeds", "1", "--device", "cpu", *TINY]
        expect_raises(SystemExit, lambda: exp.main(bad_cmd), "could not be verified")
        exp.main([*bad_cmd, "--allow_unverified_checkpoint"])
        bad = json.loads((Path(bad_out) / "synth16" / "pretrained" / "mean" / "fold_00" / "seed_1" / "result.json").read_text())
        assert bad["provenance"]["status"] == "unverified"
        exp.main(["aggregate", "--out", bad_out])
        assert "unverified" in (Path(bad_out) / "aggregate_summary.md").read_text(encoding="utf-8")

        # a missing checkpoint gives the exact pretraining command rather than starting pretraining
        expect_raises(SystemExit, lambda: exp.main(["run", *cli, "--out", out, "--init", "pretrained", "--pretrained_dir", pre, "--fold_ids", "1", "--seeds", "1", "--device", "cpu", *TINY]),
                      "--stage pretrain")

        # scratch arm, baseline, aggregation
        exp.main(["run", *cli, "--out", out, "--init", "scratch", "--fold_ids", "0", "1", "--seeds", "1", "--device", "cpu", *TINY])
        exp.main(["baseline", *cli, "--out", out, "--fold_ids", "0", "1", "--c_grid", "0.01", "1"])
        exp.main(["aggregate", "--out", out])
        summary = json.loads((Path(out) / "aggregate_summary.json").read_text())
        assert set(summary["paired"]) == {"synth16:pretrained:attention-mean", "synth16:scratch:attention-mean"}
        p = summary["paired"]["synth16:pretrained:attention-mean"]
        assert p["n_pairs"] == 2 and p["seeds"] == [1, 2] and p["folds"] == [0]
        assert p["metrics"]["auc"]["sd_across_folds"] is None             # one fold: no fold SD, and no invented one
        assert "synth16:baseline_fc_logreg" in summary["methods"]
        assert (Path(out) / "per_run.csv").exists()

        # aggregation refuses a pair that was not controlled
        f = root / "attention" / "fold_00" / "seed_1" / "result.json"
        tampered = json.loads(f.read_text())
        tampered["init_digests"]["head"] = "different"
        f.write_text(json.dumps(tampered))
        expect_raises(SystemExit, lambda: exp.main(["aggregate", "--out", out]), "same encoder and head")


def json_coords(npz):
    with np.load(npz) as z:
        return {k[8:]: z[k] for k in z.files if k.startswith("coords__")}


def test_splits_validation_rejects_leaks():
    sid = np.array([f"S{i}" for i in range(9)])
    labels = np.array([0, 1] * 4 + [0])
    good = dict(splits=[dict(train=[f"S{i}" for i in range(3, 9)], val=["S1", "S2"], test=["S0"])])
    expect_raises(SystemExit, lambda: exp.validate_splits(good, sid, labels), "exactly once")   # other subjects are never tested
    leak = dict(splits=[dict(train=[f"S{i}" for i in range(0, 9)], val=["S1"], test=["S0"])])
    expect_raises(SystemExit, lambda: exp.validate_splits(leak, sid, labels), "overlap")
    other = dict(splits=[dict(train=["X1"], val=["X2"], test=["X3"])])
    expect_raises(SystemExit, lambda: exp.validate_splits(other, sid, labels), "different cohort")


def test_audit_data_on_synthetic_cohort():
    import pandas as pd
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        npz = exp.make_synthetic_npz(tmp / "d" / "SYNTHETIC.npz", n_subjects=20)
        with np.load(npz) as z:
            sid, labels = z["subject_ids"].astype(str), z["labels"]
        meta = pd.DataFrame(dict(FILE_ID=sid, SUB_ID=np.arange(20), SITE_ID=["A", "B"] * 10, DX_GROUP=np.where(labels == 1, 1, 2), label=labels,
                                 SEX=[1, 2] * 10, AGE_AT_SCAN=np.linspace(8, 30, 20), func_mean_fd=[-9999.0] + [0.1] * 19, T_synth16=60, T_synth24=60))
        meta.to_csv(tmp / "d" / "metadata.csv", index=False)
        exp.main(["audit-data", "--npz", str(npz), "--out", str(tmp / "a")])
        a = json.loads((tmp / "a" / "data_audit.json").read_text())
        assert a["passed"] and a["metadata"]["fields"]["func_mean_fd"]["missing"] == 1

        meta.loc[0, "T_synth24"] = 99                       # views of one subject disagree
        meta.loc[1, "label"] = 1 - meta.loc[1, "label"]     # label disagreement
        meta.to_csv(tmp / "d" / "metadata.csv", index=False)
        expect_raises(SystemExit, lambda: exp.main(["audit-data", "--npz", str(npz), "--out", str(tmp / "b")]), "FAILED")
        problems = json.loads((tmp / "b" / "data_audit.json").read_text())["problems"]
        assert any("different T" in p for p in problems) and any("labels differ" in p for p in problems)


def run_all():
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        fn()
        print(f"PASS {name}")
    print(f"\nALL {len(tests)} POOLING TESTS PASSED (synthetic data only)")


if __name__ == "__main__":
    run_all()
