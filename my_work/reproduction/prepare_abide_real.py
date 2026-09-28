"""
prepare_abide_real.py -- build the real-data ABIDE input for mvbrainfm_repro.py.

Data source: ABIDE Preprocessed Connectomes Project (PCP), the same S3 layout that
nilearn.datasets.fetch_abide_pcp uses:
    {BASE}/Phenotypic_V1_0b_preprocessed1.csv
    {BASE}/Outputs/{pipeline}/{strategy}/rois_{atlas}/{FILE_ID}_rois_{atlas}.1D
    {BASE}/Resources/{atlas}_roi_atlas.nii.gz            (ROI label maps, MNI 3 mm)

Subcommands (run in this order on the machine that holds the data):
    check-env   report Python/package versions, CUDA, CPU, RAM and free disk
    download    fetch phenotype, atlas label maps and the ROI time series (resumable)
    build       QC -> per-subject checks -> Pearson FC -> subject matching across atlases
                -> ROI centroids -> datasets/ABIDE/processed/abide_multiatlas.npz
    validate    re-open the outputs and check shapes, values and subject alignment

Every path defaults to a location inside this repository (datasets/ABIDE/...), and can
be overridden with --data_root / --out_dir, so the script is portable between machines.

Output .npz keys (read by mvbrainfm_repro.load_npz_dataset, which ignores extra keys):
    conn__<atlas>        float32 [S, N_a, N_a]  Pearson FC, same subject order in every atlas
    coords__<atlas>      float32 [N_a, 3]       ROI centroids, MNI mm, same ROI order as FC
    labels               int64   [S]            1 = ASD, 0 = TD (typically developing control)
    subject_ids          str     [S]            ABIDE FILE_ID, e.g. Pitt_0050003
    roi_labels__<atlas>  int64   [N_a]          atlas label value of every FC row/column
"""
import argparse
import concurrent.futures as cf
import datetime
import hashlib
import json
import os
import platform
import re
import shutil
import sys
import time
import urllib.error
import urllib.request
import warnings
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

BASE_URL = "https://s3.amazonaws.com/fcp-indi/data/Projects/ABIDE_Initiative"
PHENO_CSV = "Phenotypic_V1_0b_preprocessed1.csv"

# derivative names listed by nilearn.datasets.fetch_abide_pcp; resource prefixes checked
# against the S3 listing of {BASE}/Resources/ (2026-09-28)
ATLAS_RESOURCE = {"cc200": "cc200", "cc400": "cc400", "aal": "aal", "ho": "ho",
                  "dosenbach160": "dos160", "ez": "ez", "tt": "tt"}
PIPELINES = ["cpac", "ccs", "dparsf", "niak"]
STRATEGIES = ["filt_noglobal", "filt_global", "nofilt_noglobal", "nofilt_global"]

# QC used by nilearn.datasets.fetch_abide_pcp(quality_checked=True)
NILEARN_QC = {"qc_rater_1": ["OK"], "qc_anat_rater_2": ["OK", "maybe"],
              "qc_func_rater_2": ["OK", "maybe"], "qc_anat_rater_3": ["OK"],
              "qc_func_rater_3": ["OK"]}

# DX_GROUP in the phenotype file: 1 = autism, 2 = control.  ASD is stored as the positive
# class 1 so that sensitivity in compute_metrics() is the ASD recall.
DX_TO_LABEL = {1: 1, 2: 0}

# generous MNI bounding box (mm) used to sanity-check centroids
MNI_BOX = np.array([[-100, 100], [-130, 100], [-90, 110]], dtype=float)


# =============================================================================
# paths
# =============================================================================
def paths(args):
    root = Path(args.data_root).resolve()
    raw = root / "raw"
    out = Path(args.out_dir).resolve() if getattr(args, "out_dir", None) else root / "processed"
    return dict(root=root, raw=raw, pheno=raw / PHENO_CSV, resources=raw / "Resources",
                rois=raw / "Outputs" / args.pipeline / args.strategy, out=out,
                cache=out / "cache" / f"{args.pipeline}_{args.strategy}",
                npz=out / "abide_multiatlas.npz", subject_ids=out / "subject_ids.npy",
                metadata=out / "metadata.csv", dropped=out / "dropped_subjects.csv",
                summary=out / "build_summary.json", validation=out / "validation_report.json",
                coords_dir=out / "coords")


def roi_file(p, atlas, file_id):
    return p["rois"] / f"rois_{atlas}" / f"{file_id}_rois_{atlas}.1D"


def atlas_file(p, atlas):
    return p["resources"] / f"{ATLAS_RESOURCE[atlas]}_roi_atlas.nii.gz"


# =============================================================================
# phenotype + QC
# =============================================================================
def load_phenotype(path):
    import pandas as pd
    df = pd.read_csv(path)
    for col in ["SUB_ID", "FILE_ID", "DX_GROUP", "SITE_ID"]:
        if col not in df.columns:
            raise SystemExit(f"phenotype file {path} has no column {col}")
    df = df[df["FILE_ID"].astype(str) != "no_filename"].copy()
    if df["FILE_ID"].duplicated().any() or df["SUB_ID"].duplicated().any():
        raise SystemExit("duplicate FILE_ID / SUB_ID in the phenotype file")
    return df.sort_values("SUB_ID").reset_index(drop=True)


def apply_qc(df, qc):
    if qc == "none":
        return df.copy()
    keep = np.ones(len(df), dtype=bool)
    for col, ok in NILEARN_QC.items():
        keep &= df[col].isin(ok).to_numpy()
    return df[keep].copy()


# =============================================================================
# download
# =============================================================================
def fetch(url, dest, retries=3, timeout=60):
    """Download url -> dest atomically. Returns 'cached', 'ok' or 'missing' (HTTP 404)."""
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        return "cached"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f, length=1 << 16)
            if tmp.stat().st_size == 0:
                raise IOError("empty response")
            os.replace(tmp, dest)
            return "ok"
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):
                tmp.unlink(missing_ok=True)
                return "missing"
            err = e
        except Exception as e:  # noqa: BLE001 -- network errors are retried
            err = e
        time.sleep(2 * attempt)
    tmp.unlink(missing_ok=True)
    raise IOError(f"failed after {retries} attempts: {url} ({err})")


def cmd_download(args):
    p = paths(args)
    print(f"[download] raw dir: {p['raw']}")
    print(f"[download] phenotype: {fetch(f'{BASE_URL}/{PHENO_CSV}', p['pheno'])}")
    df = apply_qc(load_phenotype(p["pheno"]), args.qc)
    if args.max_subjects:
        df = df.iloc[:args.max_subjects]
    jobs = []
    for a in args.atlases:
        for name in [f"{ATLAS_RESOURCE[a]}_roi_atlas.nii.gz"] + (["CC200_ROI_labels.csv"] if a == "cc200" else []):
            jobs.append((f"{BASE_URL}/Resources/{name}", p["resources"] / name, "resource", a))
        for fid in df["FILE_ID"]:
            jobs.append((f"{BASE_URL}/Outputs/{args.pipeline}/{args.strategy}/rois_{a}/{fid}_rois_{a}.1D",
                         roi_file(p, a, fid), fid, a))
    print(f"[download] {len(df)} subjects (qc={args.qc}) x {len(args.atlases)} atlases -> {len(jobs)} files")
    if args.dry_run:
        for j in jobs[:3] + jobs[-2:]:
            print("   ", j[0])
        print("[download] dry run: nothing else downloaded")
        return
    status, failures = {}, []
    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(fetch, url, dest): (url, dest, fid, a) for url, dest, fid, a in jobs}
        for i, fu in enumerate(cf.as_completed(futs), 1):
            url, dest, fid, a = futs[fu]
            try:
                s = fu.result()
            except Exception as e:  # noqa: BLE001
                s = "error"
                failures.append(dict(file_id=fid, atlas=a, url=url, error=str(e)))
            status[s] = status.get(s, 0) + 1
            if s == "missing":
                failures.append(dict(file_id=fid, atlas=a, url=url, error="HTTP 403/404"))
            if i % 500 == 0 or i == len(jobs):
                print(f"   {i}/{len(jobs)} {status}")
    p["out"].mkdir(parents=True, exist_ok=True)
    log = p["out"] / "download_failures.csv"
    import pandas as pd
    pd.DataFrame(failures, columns=["file_id", "atlas", "url", "error"]).to_csv(log, index=False)
    print(f"[download] done {status}; failures -> {log}")
    if status.get("error"):
        raise SystemExit("[download] some files failed with network errors; re-run the same command to resume")


# =============================================================================
# atlases and ROI centroids
# =============================================================================
def load_atlas(p, atlas):
    """-> (sorted label values [N], centroids [N,3] in MNI mm, info dict)."""
    import nibabel as nib
    f = atlas_file(p, atlas)
    if not f.exists():
        raise SystemExit(f"atlas label map missing: {f} (run the download step)")
    img = nib.load(str(f))
    lab = np.asarray(img.dataobj)
    if lab.ndim != 3:
        raise SystemExit(f"{f}: expected a 3D label image, got shape {lab.shape}")
    if not np.allclose(lab, np.round(lab)):
        raise SystemExit(f"{f}: non-integer labels")
    lab = np.round(lab).astype(np.int64)
    values = np.unique(lab)
    values = values[values != 0]
    cent = np.stack([nib.affines.apply_affine(img.affine, np.argwhere(lab == v)).mean(0) for v in values])
    info = dict(file=str(f), shape=list(lab.shape), zooms=[float(z) for z in img.header.get_zooms()[:3]],
                orientation="".join(nib.aff2axcodes(img.affine)), n_rois=int(len(values)))
    return values, cent.astype(np.float32), info


def check_centroids(atlas, values, cent, p):
    """Fail loudly unless every centroid is finite, distinct and inside an MNI-sized box."""
    if not np.isfinite(cent).all():
        raise SystemExit(f"{atlas}: non-finite centroid")
    lo, hi = cent.min(0), cent.max(0)
    if (lo < MNI_BOX[:, 0]).any() or (hi > MNI_BOX[:, 1]).any():
        raise SystemExit(f"{atlas}: centroids outside the MNI box ({lo} .. {hi}); check the atlas affine")
    d = np.linalg.norm(cent[:, None] - cent[None], axis=-1)
    np.fill_diagonal(d, np.inf)
    if d.min() <= 0:
        raise SystemExit(f"{atlas}: two ROIs share a centroid")
    check = {}
    ref = p["resources"] / "CC200_ROI_labels.csv"
    if atlas == "cc200" and ref.exists():                  # official centre-of-mass table
        table = {}
        for line in ref.read_text().splitlines()[1:]:
            m = re.match(r"\s*(\d+),\s*\d+,\s*\(([-\d.]+);([-\d.]+);([-\d.]+)\)", line)
            if m:
                table[int(m.group(1))] = [float(m.group(i)) for i in (2, 3, 4)]
        if set(table) != set(values.tolist()):
            raise SystemExit("cc200: label set differs from CC200_ROI_labels.csv")
        err = np.linalg.norm(cent - np.array([table[int(v)] for v in values]), axis=1).max()
        if err > 0.5:
            raise SystemExit(f"cc200: centroids differ from the official table by {err:.2f} mm")
        check["max_mm_vs_official_CC200_table"] = round(float(err), 3)
    return check


# =============================================================================
# per-subject processing  (runs in worker processes)
# =============================================================================
def read_roi_timeseries(path):
    """PCP .1D file: header '#<label> #<label> ...', then T rows x N columns."""
    with open(path) as f:
        header = f.readline().split()
    if not header or not all(h.startswith("#") for h in header):
        raise ValueError("missing '#label' header")
    labels = [int(float(h.lstrip("#"))) for h in header]
    ts = np.loadtxt(path, comments="#", ndmin=2)
    return labels, ts


def process_one(task):
    """Validate one subject/atlas file, compute Pearson FC and cache it."""
    from mvbrainfm_repro import pearson_fc            # identical FC convention to the reproduction
    file_id, atlas, src, cache, expected, min_tp = task
    res = dict(file_id=file_id, atlas=atlas, ok=False, reason="", T=0, n_const=0)
    cache = Path(cache)
    if cache.exists():
        with np.load(cache) as z:
            res.update(ok=True, T=int(z["T"]), n_const=int(z["n_const"]))
        return res
    if not Path(src).exists() or Path(src).stat().st_size == 0:
        res["reason"] = "missing_file"
        return res
    try:
        labels, ts = read_roi_timeseries(src)
    except Exception as e:  # noqa: BLE001
        res["reason"] = f"unreadable: {e}"
        return res
    if labels != list(expected):
        res["reason"] = "roi_header_mismatch"
        return res
    if ts.ndim != 2 or ts.shape[1] != len(expected):
        res["reason"] = f"bad_shape {ts.shape}"
        return res
    res["T"] = int(ts.shape[0])
    if ts.shape[0] < min_tp:
        res["reason"] = f"too_few_timepoints ({ts.shape[0]})"
        return res
    if not np.isfinite(ts).all():
        res["reason"] = "nonfinite_timeseries"
        return res
    res["n_const"] = int((ts.std(0) < 1e-8).sum())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)    # constant ROIs -> NaN, zeroed by pearson_fc
        fc = pearson_fc(ts.T)                              # [N, T] -> [N, N]
    n = len(expected)
    if fc.shape != (n, n) or not np.isfinite(fc).all():
        res["reason"] = "bad_fc"
        return res
    if np.abs(fc - fc.T).max() > 1e-5:
        res["reason"] = "asymmetric_fc"
        return res
    fc = (0.5 * (fc + fc.T)).astype(np.float32)
    np.fill_diagonal(fc, 1.0)
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_name(cache.stem + ".tmp.npz")
    np.savez(tmp, fc=fc, T=res["T"], n_const=res["n_const"])
    os.replace(tmp, cache)
    res["ok"] = True
    return res


def recompute_fc(p, atlas, file_id):
    from mvbrainfm_repro import pearson_fc
    _, ts = read_roi_timeseries(roi_file(p, atlas, file_id))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        fc = pearson_fc(ts.T)
    fc = 0.5 * (fc + fc.T)
    np.fill_diagonal(fc, 1.0)
    return fc.astype(np.float32)


# =============================================================================
# build
# =============================================================================
class NpzWriter:
    """Write an uncompressed .npz one array at a time, so only one atlas is ever in memory."""

    def __init__(self, path):
        self.path, self.tmp = Path(path), Path(str(path) + ".tmp")
        self.zf = zipfile.ZipFile(self.tmp, "w", compression=zipfile.ZIP_STORED, allowZip64=True)

    def add(self, key, arr):
        with self.zf.open(f"{key}.npy", "w", force_zip64=True) as f:
            np.lib.format.write_array(f, np.asarray(arr), allow_pickle=False)

    def close(self):
        self.zf.close()
        os.replace(self.tmp, self.path)


def cmd_build(args):
    import pandas as pd
    p = paths(args)
    for d in (p["out"], p["cache"], p["coords_dir"]):
        d.mkdir(parents=True, exist_ok=True)
    if not p["pheno"].exists():
        raise SystemExit(f"phenotype file missing: {p['pheno']} (run the download step)")
    pheno = load_phenotype(p["pheno"])
    cohort = apply_qc(pheno, args.qc)
    if args.max_subjects:
        cohort = cohort.iloc[:args.max_subjects]
    print(f"[build] phenotype rows with a FILE_ID: {len(pheno)} | QC ({args.qc}) passed: {len(cohort)}")

    # ---- atlases: label order and centroids ------------------------------------------
    atlas_values, atlas_cent, atlas_info = {}, {}, {}
    for a in args.atlases:
        values, cent, info = load_atlas(p, a)
        info.update(check_centroids(a, values, cent, p))
        atlas_values[a], atlas_cent[a], atlas_info[a] = values, cent, info
        pd.DataFrame({"roi_label": values, "x": cent[:, 0], "y": cent[:, 1], "z": cent[:, 2]}) \
            .to_csv(p["coords_dir"] / f"{a}_centroids.csv", index=False)
        print(f"[build] atlas {a}: {len(values)} ROIs, voxel {info['zooms']} mm, {info['orientation']}")

    # ---- per subject x atlas: checks + FC (cached, resumable) -----------------------
    tasks = [(fid, a, str(roi_file(p, a, fid)), str(p["cache"] / a / f"{fid}.npz"),
              atlas_values[a].tolist(), args.min_timepoints)
             for a in args.atlases for fid in cohort["FILE_ID"]]
    results = []
    t0 = time.time()
    if args.workers > 1:
        with cf.ProcessPoolExecutor(max_workers=args.workers) as ex:
            for i, r in enumerate(ex.map(process_one, tasks, chunksize=8), 1):
                results.append(r)
                if i % 500 == 0:
                    print(f"   processed {i}/{len(tasks)} ({time.time() - t0:.0f}s)")
    else:
        results = [process_one(t) for t in tasks]
    res = pd.DataFrame(results)
    print(f"[build] processed {len(tasks)} subject/atlas files in {time.time() - t0:.0f}s")

    if args.max_constant_rois is not None:
        bad = res["ok"] & (res["n_const"] > args.max_constant_rois)
        res.loc[bad, ["ok", "reason"]] = [False, f"more_than_{args.max_constant_rois}_constant_rois"]

    mism = res[res["reason"] == "roi_header_mismatch"]
    if len(mism) > args.max_header_mismatch * len(cohort):
        raise SystemExit(f"[build] {len(mism)} files have ROI headers that do not match the atlas label map; "
                         "ROI order cannot be trusted -- stopping")

    # ---- subject matching across atlases ---------------------------------------------
    ok = {a: set(res[(res["atlas"] == a) & res["ok"]]["file_id"]) for a in args.atlases}
    common = [fid for fid in cohort["FILE_ID"] if all(fid in ok[a] for a in args.atlases)]
    if not common:
        raise SystemExit("[build] no subject is available in every selected atlas")
    final = cohort.set_index("FILE_ID").loc[common].reset_index()
    final["label"] = final["DX_GROUP"].map(DX_TO_LABEL)
    if final["label"].isna().any():
        raise SystemExit("[build] unexpected DX_GROUP values")
    final["label"] = final["label"].astype(np.int64)
    for a in args.atlases:
        r = res[res["atlas"] == a].set_index("file_id")
        final[f"T_{a}"] = r.loc[common, "T"].to_numpy()
        final[f"n_const_rois_{a}"] = r.loc[common, "n_const"].to_numpy()

    dropped, common_set = [], set(common)
    for fid in cohort["FILE_ID"]:
        if fid in common_set:
            continue
        why = res[(res["file_id"] == fid) & ~res["ok"]]
        dropped.append(dict(file_id=fid, reasons="; ".join(f"{x.atlas}:{x.reason}" for x in why.itertuples())))
    qc_failed = pheno[~pheno["FILE_ID"].isin(cohort["FILE_ID"])]["FILE_ID"]
    dropped += [dict(file_id=f, reasons=f"qc_{args.qc}_failed") for f in qc_failed] if args.qc != "none" else []
    pd.DataFrame(dropped, columns=["file_id", "reasons"]).to_csv(p["dropped"], index=False)

    # ---- assemble and save (one atlas in memory at a time) ---------------------------
    subject_ids = np.array(common, dtype=str)
    labels = final["label"].to_numpy(np.int64)
    w = NpzWriter(p["npz"])
    w.add("labels", labels)
    w.add("subject_ids", subject_ids)
    for a in args.atlases:
        n = len(atlas_values[a])
        conn = np.empty((len(common), n, n), dtype=np.float32)
        for s, fid in enumerate(common):
            with np.load(p["cache"] / a / f"{fid}.npz") as z:
                conn[s] = z["fc"]
        w.add(f"conn__{a}", conn)
        w.add(f"coords__{a}", atlas_cent[a])
        w.add(f"roi_labels__{a}", atlas_values[a].astype(np.int64))
        del conn
    w.close()
    np.save(p["subject_ids"], subject_ids)
    meta_cols = ["SUB_ID", "FILE_ID", "SITE_ID", "DX_GROUP", "label", "SEX", "AGE_AT_SCAN", "func_mean_fd"] + \
        list(NILEARN_QC) + [c for c in final.columns if c.startswith(("T_", "n_const_rois_"))]
    final[[c for c in meta_cols if c in final.columns]].to_csv(p["metadata"], index=False)

    # ---- verify alignment on the saved file ------------------------------------------
    verify_alignment(p, args.atlases, n_check=args.verify_subjects, seed=args.seed)

    summary = dict(
        created=datetime.datetime.now().isoformat(timespec="seconds"),
        source=BASE_URL, pipeline=args.pipeline, strategy=args.strategy, qc=args.qc,
        phenotype_sha256=hashlib.sha256(p["pheno"].read_bytes()).hexdigest(),
        subjects_in_phenotype=int(len(pheno)), qc_passed=int(len(cohort)),
        qc_passed_asd=int((cohort["DX_GROUP"] == 1).sum()), qc_passed_td=int((cohort["DX_GROUP"] == 2).sum()),
        available_per_atlas={a: len(ok[a]) for a in args.atlases},
        final_subjects=len(common), final_asd=int(labels.sum()), final_td=int((labels == 0).sum()),
        final_sites=int(final["SITE_ID"].nunique()),
        dropped_after_qc=int(len(cohort) - len(common)),
        drop_reasons=res[~res["ok"]].groupby(["atlas", "reason"]).size().rename("n").reset_index()
        .to_dict("records"),
        subjects_with_constant_rois={a: int((final[f"n_const_rois_{a}"] > 0).sum()) for a in args.atlases},
        rois_per_atlas={a: int(len(atlas_values[a])) for a in args.atlases},
        atlases=atlas_info, fisher_z=False, min_timepoints=args.min_timepoints,
        label_coding="1 = ASD (DX_GROUP 1), 0 = TD (DX_GROUP 2)",
        outputs={k: str(p[k]) for k in ("npz", "subject_ids", "metadata", "dropped", "coords_dir")})
    p["summary"].write_text(json.dumps(summary, indent=2))
    print_summary(summary)


def verify_alignment(p, atlases, n_check=10, seed=0):
    """Recompute FC from the raw .1D files for random subjects and compare with the saved rows."""
    import pandas as pd
    z = np.load(p["npz"])
    sid = z["subject_ids"]
    meta = pd.read_csv(p["metadata"])
    assert np.array_equal(sid, np.load(p["subject_ids"])), "subject_ids.npy != npz subject_ids"
    assert list(meta["FILE_ID"]) == sid.tolist(), "metadata.csv order != npz subject_ids"
    assert np.array_equal(meta["label"].to_numpy(), z["labels"]), "metadata labels != npz labels"
    assert np.array_equal(z["labels"], meta["DX_GROUP"].map(DX_TO_LABEL).to_numpy()), "label coding broken"
    rng = np.random.default_rng(seed)
    for a in atlases:
        conn = z[f"conn__{a}"]
        assert conn.shape[0] == len(sid), f"{a}: subject count differs from subject_ids"
        assert z[f"coords__{a}"].shape == (conn.shape[1], 3), f"{a}: coords/FC ROI count differ"
        for s in rng.choice(len(sid), size=min(n_check, len(sid)), replace=False):
            if not np.allclose(conn[s], recompute_fc(p, a, sid[s]), atol=1e-6):
                raise AssertionError(f"{a}: saved row {s} is not subject {sid[s]}")
    print(f"[verify] subject alignment OK ({min(n_check, len(sid))} random subjects x {len(atlases)} atlases "
          "re-derived from raw files)")


def print_summary(s):
    print("\n================ ABIDE build summary ================")
    for k in ("subjects_in_phenotype", "qc_passed", "qc_passed_asd", "qc_passed_td"):
        print(f"{k:28s}: {s[k]}")
    for a, n in s["available_per_atlas"].items():
        print(f"{'available ' + a:28s}: {n}   ROIs: {s['rois_per_atlas'][a]}")
    print(f"{'final common subjects':28s}: {s['final_subjects']} (ASD {s['final_asd']} / TD {s['final_td']}, "
          f"{s['final_sites']} sites)")
    print(f"{'dropped after QC':28s}: {s['dropped_after_qc']}")
    for r in s["drop_reasons"]:
        print(f"    {r['atlas']:8s} {r['reason']}: {r['n']}")
    print("=====================================================\n")


# =============================================================================
# validate
# =============================================================================
def cmd_validate(args):
    import pandas as pd
    p = paths(args)
    checks, failed = [], []

    def check(name, cond, detail=""):
        checks.append(dict(check=name, ok=bool(cond), detail=str(detail)))
        if not cond:
            failed.append(name)
        print(f"  [{'PASS' if cond else 'FAIL'}] {name} {detail}")

    if not p["npz"].exists():
        raise SystemExit(f"{p['npz']} not found (run the build step)")
    z = np.load(p["npz"])
    keys = set(z.files)
    atlases = sorted(k[6:] for k in keys if k.startswith("conn__"))
    print(f"[validate] {p['npz']}  atlases={atlases}")
    check("required keys", {"labels", "subject_ids"} <= keys and atlases,
          sorted(keys))
    check("coords for every atlas", all(f"coords__{a}" in keys for a in atlases))
    labels, sid = z["labels"], z["subject_ids"]
    S = len(labels)
    check("labels int64 in {0,1}", labels.dtype == np.int64 and set(np.unique(labels)) <= {0, 1},
          f"dtype={labels.dtype}")
    check("both classes present", set(np.unique(labels)) == {0, 1},
          f"S={S} ASD(1)={int((labels == 1).sum())} TD(0)={int((labels == 0).sum())}")
    check("subject ids unique", len(set(sid.tolist())) == S)
    for a in atlases:
        conn, xyz = z[f"conn__{a}"], z[f"coords__{a}"]
        n = conn.shape[1] if conn.ndim == 3 else -1
        check(f"{a}: FC shape [S,N,N] float32", conn.shape == (S, n, n) and conn.dtype == np.float32,
              f"{conn.shape} {conn.dtype}")
        check(f"{a}: coords shape [N,3] float32", xyz.shape == (n, 3) and xyz.dtype == np.float32, xyz.shape)
        if f"roi_labels__{a}" in keys:
            check(f"{a}: roi_labels length N", len(z[f"roi_labels__{a}"]) == n)
        nonfinite = int((~np.isfinite(conn)).sum())
        check(f"{a}: FC NaN/Inf count", nonfinite == 0, nonfinite)
        asym = max(float(np.abs(conn[i:i + 64] - conn[i:i + 64].transpose(0, 2, 1)).max())
                   for i in range(0, S, 64))
        check(f"{a}: FC symmetric", asym <= 1e-6, f"max|A-A^T|={asym:.2e}")
        diag = float(np.abs(np.diagonal(conn, axis1=1, axis2=2) - 1).max())
        check(f"{a}: FC diagonal == 1", diag <= 1e-6, f"max|diag-1|={diag:.2e}")
        check(f"{a}: FC in [-1,1]", float(np.abs(conn).max()) <= 1 + 1e-5)
        check(f"{a}: coords finite", np.isfinite(xyz).all(), int((~np.isfinite(xyz)).sum()))
        check(f"{a}: coords inside MNI box",
              ((xyz >= MNI_BOX[:, 0]) & (xyz <= MNI_BOX[:, 1])).all(), f"{xyz.min(0)} .. {xyz.max(0)}")
        del conn
    check("same subject count in every atlas", len({z[f'conn__{a}'].shape[0] for a in atlases}) == 1)
    if p["subject_ids"].exists():
        check("subject_ids.npy matches npz", np.array_equal(np.load(p["subject_ids"]), sid))
    if p["metadata"].exists():
        meta = pd.read_csv(p["metadata"])
        check("metadata.csv order matches", list(meta["FILE_ID"]) == sid.tolist())
        check("metadata labels match", np.array_equal(meta["label"].to_numpy(), labels))
        check("labels follow DX_GROUP (ASD=1)", np.array_equal(meta["DX_GROUP"].map(DX_TO_LABEL).to_numpy(), labels))
    # the reproduction's own loader must see the same atlases and keep ASD = 1
    from mvbrainfm_repro import load_npz_dataset
    ds = load_npz_dataset(str(p["npz"]))
    check("mvbrainfm_repro.load_npz_dataset reads it", sorted(ds.atlases) == atlases and len(ds) == S)
    check("loader keeps label coding (ASD=1)", np.array_equal(ds.labels, labels))
    if args.recheck_raw:
        try:
            verify_alignment(p, atlases, n_check=args.recheck_raw, seed=args.seed)
            check("FC rows re-derived from raw files", True, f"{args.recheck_raw} subjects/atlas")
        except (AssertionError, FileNotFoundError, OSError) as e:
            check("FC rows re-derived from raw files", False, e)
    p["validation"].write_text(json.dumps(dict(npz=str(p["npz"]), passed=not failed, checks=checks), indent=2))
    if failed:
        raise SystemExit(f"[validate] FAILED: {failed}")
    print(f"[validate] all {len(checks)} checks passed -> {p['validation']}")


# =============================================================================
# check-env
# =============================================================================
def cmd_check_env(args):
    import importlib
    print(f"python   : {sys.version.split()[0]} ({platform.platform()})")
    missing = []
    for mod in ["numpy", "pandas", "nibabel", "sklearn", "torch", "scipy"]:
        try:
            m = importlib.import_module(mod)
            print(f"{mod:9s}: {getattr(m, '__version__', '?')}")
        except Exception as e:  # noqa: BLE001 -- e.g. a torch DLL that fails to load is not an ImportError
            print(f"{mod:9s}: MISSING / BROKEN ({type(e).__name__}: {str(e)[:120]})"
                  f"{' (optional, used by compare)' if mod == 'scipy' else ''}")
            if mod != "scipy":
                missing.append(mod)
    if "torch" not in missing:
        import torch
        print(f"cuda     : {torch.cuda.is_available()}"
              + (f" ({torch.cuda.get_device_name(0)}, {torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GB)"
                 if torch.cuda.is_available() else ""))
    print(f"cpus     : {os.cpu_count()}")
    try:
        import psutil
        print(f"ram      : {psutil.virtual_memory().total / 2**30:.1f} GB total, "
              f"{psutil.virtual_memory().available / 2**30:.1f} GB available")
    except ImportError:
        print("ram      : (install psutil to report)")
    root = Path(args.data_root).resolve()
    probe = root if root.exists() else REPO_ROOT
    print(f"disk     : {shutil.disk_usage(probe).free / 2**30:.1f} GB free at {probe}")
    print(f"data_root: {root}")
    if missing:
        raise SystemExit(f"missing packages: {missing}  (pip install -r {HERE / 'requirements_abide.txt'})")


# =============================================================================
# CLI
# =============================================================================
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["check-env", "download", "build", "validate"])
    ap.add_argument("--data_root", default=str(REPO_ROOT / "datasets" / "ABIDE"),
                    help="raw files go to <data_root>/raw, outputs to <data_root>/processed")
    ap.add_argument("--out_dir", default=None, help="override <data_root>/processed")
    ap.add_argument("--atlases", nargs="+", default=["cc200", "aal", "ho"], choices=sorted(ATLAS_RESOURCE))
    ap.add_argument("--pipeline", default="cpac", choices=PIPELINES)
    ap.add_argument("--strategy", default="filt_noglobal", choices=STRATEGIES)
    ap.add_argument("--qc", default="nilearn", choices=["nilearn", "none"],
                    help="nilearn = the rater filter of fetch_abide_pcp(quality_checked=True)")
    ap.add_argument("--workers", type=int, default=4, help="parallel downloads / preprocessing processes")
    ap.add_argument("--max_subjects", type=int, default=None, help="only the first N subjects (testing)")
    ap.add_argument("--min_timepoints", type=int, default=50)
    ap.add_argument("--max_constant_rois", type=int, default=None,
                    help="drop subjects with more constant (zero-variance) ROIs than this; default keeps them "
                         "(their FC rows are 0, as pearson_fc does)")
    ap.add_argument("--max_header_mismatch", type=float, default=0.0,
                    help="abort if more than this fraction of files has an ROI header != atlas labels")
    ap.add_argument("--verify_subjects", type=int, default=10, help="build: subjects re-derived from raw per atlas")
    ap.add_argument("--recheck_raw", type=int, default=0, help="validate: also re-derive N subjects from raw")
    ap.add_argument("--dry_run", action="store_true", help="download: only the phenotype file, print the plan")
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    {"check-env": cmd_check_env, "download": cmd_download,
     "build": cmd_build, "validate": cmd_validate}[args.command](args)


if __name__ == "__main__":
    main()
