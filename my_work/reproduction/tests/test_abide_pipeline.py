"""
Offline test of prepare_abide_real.py + run_abide_pipeline.py on a tiny fake ABIDE layout
(2 atlases with 6 / 5 ROIs, ~40 subjects, T = 60). No network, runs in well under a minute.

    python my_work/reproduction/tests/test_abide_pipeline.py      (or: pytest my_work/reproduction/tests)
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import prepare_abide_real as prep  # noqa: E402
import run_abide_pipeline as run  # noqa: E402
from mvbrainfm_repro import pearson_fc  # noqa: E402

ATLAS_LABELS = {"cc200": [1, 2, 3, 4, 5, 6], "aal": [2001, 2002, 2101, 2102, 2111]}
QC_OK = dict(qc_rater_1="OK", qc_anat_rater_2="OK", qc_func_rater_2="maybe",
             qc_anat_rater_3="OK", qc_func_rater_3="OK")


def subject_ts(sub_id, n, T, asd):
    """Deterministic ROI time series of one subject: [T, n]."""
    rng = np.random.default_rng(sub_id * 10 + n)
    ts = rng.standard_normal((T, n))
    if asd:
        ts[:, 1] = 0.8 * ts[:, 0] + 0.6 * ts[:, 1]
    return ts


def write_1d(path, labels, ts):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, ts, delimiter="\t", header="\t".join(f"#{v}" for v in labels), comments="", fmt="%.6f")


def make_fake_abide(root):
    import nibabel as nib
    import pandas as pd
    raw = root / "raw"
    res = raw / "Resources"
    res.mkdir(parents=True)
    affine = np.diag([-3.0, 3.0, 3.0, 1.0])
    affine[:3, 3] = [30.0, -36.0, -30.0]
    for atlas, labels in ATLAS_LABELS.items():
        img = np.zeros((20, 24, 20), dtype=np.int16)
        for i, v in enumerate(labels):                           # one slab per ROI along x
            img[i * 3:(i + 1) * 3, 4:20, 4:16] = v
        nib.save(nib.Nifti1Image(img, affine), str(res / f"{prep.ATLAS_RESOURCE[atlas]}_roi_atlas.nii.gz"))

    rows, special = [], {}
    for i in range(40):
        sid = 50001 + i
        fid = f"SITE{i % 2}_{sid:07d}"
        dx = 1 if i % 2 == 0 else 2
        rows.append(dict(SUB_ID=sid, FILE_ID=fid, SITE_ID=f"SITE{i % 2}", DX_GROUP=dx, SEX=1 + (i % 3 == 0),
                         AGE_AT_SCAN=10 + i / 4, func_mean_fd=0.1, **QC_OK))
        special[i] = fid
    rows[4]["qc_rater_1"] = "fail"                               # QC failure
    rows.append(dict(rows[0], SUB_ID=59999, FILE_ID="no_filename"))
    pd.DataFrame(rows).to_csv(raw / prep.PHENO_CSV, index=False)

    rois = raw / "Outputs" / "cpac" / "filt_noglobal"
    for i, r in enumerate(rows[:40]):
        for atlas, labels in ATLAS_LABELS.items():
            ts = subject_ts(r["SUB_ID"], len(labels), 60, r["DX_GROUP"] == 1)
            lab = list(labels)
            if i == 0 and atlas == "aal":
                continue                                         # missing file
            if i == 1 and atlas == "cc200":
                lab[0], lab[1] = lab[1], lab[0]                  # ROI header in a different order
            if i == 2 and atlas == "aal":
                ts[5, 2] = np.nan                                # corrupt time series
            if i == 3 and atlas == "cc200":
                ts[:, 4] = 1.0                                   # constant ROI (kept, FC row = 0)
            if i == 5:
                ts = ts[:30]                                     # too short
            write_1d(rois / f"rois_{atlas}" / f"{r['FILE_ID']}_rois_{atlas}.1D", lab, ts)
    return rows[:40]


def test_pipeline():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "ABIDE"
        rows = make_fake_abide(root)
        common = ["--data_root", str(root), "--atlases", "cc200", "aal"]

        # 1) a header mismatch aborts the build by default (ROI order cannot be trusted)
        try:
            prep.main(["build", *common, "--workers", "1"])
            raise AssertionError("build should stop on an ROI header mismatch")
        except SystemExit as e:
            assert "ROI headers" in str(e)

        # 2) tolerate it explicitly -> subject is dropped; run with 2 worker processes
        prep.main(["build", *common, "--workers", "2", "--max_header_mismatch", "0.05"])
        out = root / "processed"
        summary = json.loads((out / "build_summary.json").read_text())
        assert summary["qc_passed"] == 39                        # subject 4 failed QC
        dropped = {r["FILE_ID"] for r in rows[:6]} - {rows[3]["FILE_ID"]}
        z = np.load(out / "abide_multiatlas.npz")
        sid = z["subject_ids"].tolist()
        assert summary["final_subjects"] == 35 == len(sid), summary["final_subjects"]
        assert not dropped & set(sid) and rows[3]["FILE_ID"] in sid
        assert summary["subjects_with_constant_rois"]["cc200"] == 1

        # 3) every saved row is the right subject, in every atlas
        by_fid = {r["FILE_ID"]: r for r in rows}
        for s, fid in enumerate(sid):
            r = by_fid[fid]
            assert z["labels"][s] == (1 if r["DX_GROUP"] == 1 else 0)
            for atlas, labels in ATLAS_LABELS.items():
                ts = subject_ts(r["SUB_ID"], len(labels), 60, r["DX_GROUP"] == 1)
                if s == sid.index(rows[3]["FILE_ID"]) and atlas == "cc200":
                    ts[:, 4] = 1.0
                ref = pearson_fc(ts.T)
                assert np.allclose(z[f"conn__{atlas}"][s], ref, atol=1e-5), (fid, atlas)
        cc = z["coords__cc200"]
        assert cc.shape == (6, 3) and np.all(np.diff(cc[:, 0]) < 0)   # x decreases with voxel i (affine -3)
        z.close()

        # 4) validation passes, and catches a reordered subject_ids.npy
        prep.main(["validate", *common, "--recheck_raw", "5"])
        ids = np.load(out / "subject_ids.npy")
        np.save(out / "subject_ids.npy", ids[::-1])
        try:
            prep.main(["validate", *common])
            raise AssertionError("validate should fail on misaligned subject ids")
        except SystemExit as e:
            assert "FAILED" in str(e)
        np.save(out / "subject_ids.npy", ids)

        # 5) smoke test + a tiny fold-aware run + comparison
        npz = str(out / "abide_multiatlas.npz")
        exp = str(Path(tmp) / "exp")
        tiny = ["--hidden_dim", "16", "--ff_hidden_size", "16", "--nhead", "2", "--layers", "1",
                "--n_frequencies", "4", "--n_super", "4", "--n_proto", "4", "--pretrain_epochs", "1",
                "--finetune_epochs", "2", "--pretrain_bs", "8", "--finetune_bs", "8", "--device", "cpu"]
        run.main(["smoke", "--npz", npz, "--out", exp, "--smoke_subjects", "30", "--device", "cpu"])
        run.main(["run", "--npz", npz, "--out", exp, "--folds", "3", "--fold_ids", "0", "1", *tiny])
        run.main(["run", "--npz", npz, "--out", exp, "--folds", "3", "--fold_ids", "0", *tiny])   # resumes
        run.main(["compare", "--out", exp])
        fold0 = json.loads((Path(exp) / "fold_00" / "finetune_pretrained.json").read_text())
        assert fold0["leakage"]["test_in_pretrain"] == 0 and fold0["leakage"]["pretrain_equals_train"]
        splits = json.loads((Path(exp) / "splits.json").read_text())["splits"]
        for sp in splits:
            assert not set(sp["test"]) & set(sp["train"]) and not set(sp["val"]) & set(sp["train"])
        assert (Path(exp) / "comparison.md").exists()
        # 6) official fixed-split protocol reuses fold 1's checkpoint, runs seeds x lrs, selects lr on val
        run.main(["fixed-split", "--npz", npz, "--out", exp, "--folds", "3", "--split_id", "1",
                  "--seeds", "1", "2", "3", "--lrs", "1e-3", "1e-4", *tiny])
        fs = json.loads((Path(exp) / "fixed_split_01" / "fixed_split_summary.json").read_text())
        assert fs["leakage"]["test_in_pretrain"] == 0 and len(fs["grid"]["pretrained"]) == 2
        assert fs["selected_lr"]["pretrained"] in (1e-3, 1e-4)
        assert len(list((Path(exp) / "fixed_split_01").glob("*_seed*.json"))) == 2 * 2 * 3
        # a different fold count must not silently reuse the saved splits
        try:
            run.main(["run", "--npz", npz, "--out", exp, "--folds", "4", "--fold_ids", "0", *tiny])
            raise AssertionError("changed --folds should be rejected")
        except SystemExit as e:
            assert "disagrees" in str(e)
    print("\nALL ABIDE PIPELINE TESTS PASSED")


if __name__ == "__main__":
    test_pipeline()
