"""P0 verification: train-fold imputation, checkpoint/resume, integrity gate.

Produces three machine-readable reports under ``results_v3/verification/``:

* ``preprocessing_equivalence.json``  -- 100 archived splits element-wise
  identical under the new train-fold imputation; gmsc imputation provably
  active and leak-free.
* ``resume_test.json``                -- real interruption/resume, missing
  checkpoint, stale fingerprint, corrupt checkpoint and error-retry tests.
* ``integrity_test.json``             -- missing-model / duplicate-key
  detection and refusal-to-publish on an empty/incomplete result root.
* ``p0_summary.json``                 -- aggregate pass/fail with timings.

Run::

    set PYTHONPATH=src_v2
    python src_v2/verify_p0_v3.py
"""
from __future__ import annotations

import json
import os
import pickle
import shutil
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src_v2")
VER = os.path.join(ROOT, "results_v3", "verification")
PY = sys.executable
sys.path.insert(0, SRC)

from data_v2 import (PROTOCOL_LEGACY, PROTOCOL_TRAINFOLD,  # noqa: E402
                     FoldPreprocessor, dataset_info, load_raw, make_splits,
                     split_indices)
from config import ABLATION, ALL_METHODS  # noqa: E402
from integrity_v3 import _check_row, check_main_rows  # noqa: E402


def _env(results_root):
    env = dict(os.environ)
    env.update({
        "PYTHONPATH": SRC,
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "V3_RESULTS_ROOT": results_root,
        "PYTHONUNBUFFERED": "1",
    })
    return env


def _run(args, results_root, timeout=3600):
    t0 = time.time()
    r = subprocess.run([PY, "-u"] + args, cwd=ROOT,
                       env=_env(results_root), capture_output=True,
                       text=True, timeout=timeout)
    return {"returncode": r.returncode,
            "elapsed_s": round(time.time() - t0, 1),
            "stdout_tail": (r.stdout or "")[-1200:],
            "stderr_tail": (r.stderr or "")[-800:]}


def _fresh_dir(path):
    if os.path.exists(path):
        shutil.rmtree(path)
    os.makedirs(path, exist_ok=True)
    return path


def _load_archived():
    rows = {}
    for ds in ("australian", "lending", "chinese", "default"):
        with open(os.path.join(ROOT, "results_v2",
                               f"main_{ds}_v2.pkl"), "rb") as fh:
            for r in pickle.load(fh):
                rows[(ds, r["seed"], r["fold"])] = r
    return rows


# ---------------------------------------------------------------------------
def verify_preprocessing():
    print("[p0] preprocessing equivalence ...", flush=True)
    t0 = time.time()
    report = {"pass": True, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
              "protocol_old": PROTOCOL_LEGACY,
              "protocol_new": PROTOCOL_TRAINFOLD,
              "n_splits_checked": 0, "max_abs_diff": 0.0,
              "datasets": {}, "gmsc": {}}
    issues = []
    max_all = 0.0
    for ds in ("australian", "lending", "chinese", "default"):
        max_ds = 0.0
        for seed in range(5):
            new = list(make_splits(ds, seed, protocol=PROTOCOL_TRAINFOLD))
            old = list(make_splits(ds, seed, protocol=PROTOCOL_LEGACY))
            for fold, (a, b) in enumerate(zip(new, old)):
                report["n_splits_checked"] += 1
                for ia, ib in zip(a[:6], b[:6]):
                    d = float(np.max(np.abs(np.asarray(ia) - np.asarray(ib))))
                    max_ds = max(max_ds, d)
                if not (np.array_equal(a[0], b[0]) and
                        np.array_equal(a[2], b[2]) and
                        np.array_equal(a[4], b[4])):
                    issues.append(f"{ds}/s{seed}/f{fold}: arrays differ")
        report["datasets"][ds] = {"n_splits": 25, "max_abs_diff": max_ds,
                                  "n_missing_raw": dataset_info(ds)["n_missing"]}
        max_all = max(max_all, max_ds)
        if max_ds != 0.0:
            issues.append(f"{ds}: max_abs_diff={max_ds}")
    report["max_abs_diff"] = max_all

    # gmsc: imputation must be active, fitted on the training fold only
    info = dataset_info("gmsc")
    gmsc = {"n_missing_raw": info["n_missing"],
            "n_rows_with_missing": info["n_rows_with_missing"]}
    X, y, _ = load_raw("gmsc", global_impute=False)
    per_fold = []
    overall_max = 0.0
    for seed in range(5):
        legacy = list(make_splits("gmsc", seed, protocol=PROTOCOL_LEGACY))
        idx = split_indices("gmsc", seed)
        for fold in range(5):
            tr, val, te = idx[fold]
            pp = FoldPreprocessor().fit(X[tr])
            impute_expected = np.nanmean(X[tr], axis=0)
            impute_ok = np.allclose(pp.impute_, impute_expected, atol=0,
                                    rtol=0, equal_nan=False)
            Xtr = pp.transform(X[tr])
            Xv = pp.transform(X[val])
            Xte = pp.transform(X[te])
            no_nan = (np.all(np.isfinite(Xtr)) and np.all(np.isfinite(Xv))
                      and np.all(np.isfinite(Xte)))
            # independent recomputation of the val/test transform
            def manual(part):
                Z = part.copy()
                inds = np.where(~np.isfinite(Z))
                Z[inds] = np.take(pp.impute_, inds[1])
                Z = np.clip(Z, pp.lo_, pp.hi_)
                return (Z - pp.mu_) / pp.sd_
            manual_ok = (np.array_equal(manual(X[val]), Xv) and
                         np.array_equal(manual(X[te]), Xte))
            # train-fold means must differ from global means (leak avoided)
            global_mu = np.nanmean(X, axis=0)
            active = float(np.max(np.abs(pp.impute_ - global_mu)))
            d_legacy = float(np.max(np.abs(Xv - legacy[fold][2])))
            overall_max = max(overall_max, d_legacy)
            per_fold.append({"seed": seed, "fold": fold,
                             "impute_fit_on_train": bool(impute_ok),
                             "no_nan_after_transform": bool(no_nan),
                             "manual_transform_equal": bool(manual_ok),
                             "max_abs_diff_impute_vs_global": active,
                             "max_abs_diff_val_vs_legacy": d_legacy})
            if not (impute_ok and no_nan and manual_ok):
                issues.append(f"gmsc/s{seed}/f{fold}: imputation check failed")
            if active <= 1e-12:
                issues.append(f"gmsc/s{seed}/f{fold}: imputation inactive")
    gmsc["per_fold"] = per_fold
    gmsc["max_abs_diff_trainfold_vs_legacy"] = overall_max
    gmsc["imputation_active"] = overall_max > 1e-6
    report["gmsc"] = gmsc
    report["gmsc_imputation_active"] = bool(gmsc["imputation_active"])
    if not report["gmsc_imputation_active"]:
        issues.append("gmsc train-fold imputation did not change the transform")
    report["issues"] = issues
    report["pass"] = not issues
    report["elapsed_s"] = round(time.time() - t0, 1)
    os.makedirs(VER, exist_ok=True)
    with open(os.path.join(VER, "preprocessing_equivalence.json"), "w",
              encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
    print(f"[p0] preprocessing: pass={report['pass']} "
          f"max_diff={max_all} gmsc_active={report['gmsc_imputation_active']} "
          f"({report['elapsed_s']}s)", flush=True)
    return report


# ---------------------------------------------------------------------------
def _ckpt(root, ds, seed, fold):
    return os.path.join(root, "checkpoints", "main",
                        f"{ds}__s{seed}__f{fold}.pkl")


def _read_ckpt(path):
    with open(path, "rb") as fh:
        return pickle.load(fh)


def verify_resume(archive):
    from protocol_v3 import task_fingerprint, write_checkpoint
    print("[p0] checkpoint/resume ...", flush=True)
    t0 = time.time()
    base = {
        "pass": True, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "tests": {}, "issues": [],
    }
    issues = base["issues"]
    ds, seed = "australian", 0
    common = ["src_v2/run_experiments_v3.py", "--datasets", ds, "--seeds",
              str(seed), "--folds", "0", "1", "--jobs", "1",
              "--backend", "sequential", "--allow-archived-rerun",
              "--curves", "none"]

    # (a) uninterrupted reference
    ref_root = _fresh_dir(os.path.join(VER, "_p0_resume_ref"))
    r = _run(common, ref_root)
    ref_ok = r["returncode"] == 0 and os.path.exists(
        os.path.join(ref_root, "main_australian_v3.pkl"))
    rows = {}
    if ref_ok:
        with open(os.path.join(ref_root, "main_australian_v3.pkl"), "rb") as fh:
            rows = {(x["seed"], x["fold"]): x for x in pickle.load(fh)}
    mism = []
    for fold in (0, 1):
        new = rows.get((seed, fold))
        old = archive[(ds, seed, fold)]
        if new is None:
            mism.append(f"fold{fold}: missing")
            continue
        for m in ALL_METHODS:
            if new[m]["AUC"] != old[m]["AUC"]:
                mism.append(f"fold{fold}/{m}: {new[m]['AUC']} != {old[m]['AUC']}")
    base["tests"]["reference_run"] = {
        "pass": ref_ok and not mism, "returncode": r["returncode"],
        "elapsed_s": r["elapsed_s"], "auc_mismatches": mism}

    # (b) simulated interruption after 1 task, then resume
    int_root = _fresh_dir(os.path.join(VER, "_p0_resume_interrupt"))
    r1 = _run(common + ["--stop-after", "1"], int_root)
    ck1 = [f for f in ("0", "1") if os.path.exists(_ckpt(int_root, ds, seed, int(f)))]
    r2 = _run(common, int_root)
    ck2 = [f for f in ("0", "1") if os.path.exists(_ckpt(int_root, ds, seed, int(f)))]
    resumed = {}
    if os.path.exists(os.path.join(int_root, "main_australian_v3.pkl")):
        with open(os.path.join(int_root, "main_australian_v3.pkl"), "rb") as fh:
            resumed = {(x["seed"], x["fold"]): x for x in pickle.load(fh)}
    same = all(resumed.get((seed, f), {}).get(m, {}).get("AUC")
               == rows[(seed, f)][m]["AUC"]
               for f in (0, 1) for m in ALL_METHODS) if resumed else False
    base["tests"]["interruption_resume"] = {
        "pass": (r1["returncode"] == 3 and len(ck1) >= 1 and
                 r2["returncode"] == 0 and len(ck2) == 2 and same),
        "interrupted_returncode": r1["returncode"],
        "checkpoints_after_interrupt": len(ck1),
        "resume_returncode": r2["returncode"],
        "checkpoints_after_resume": len(ck2),
        "results_equal_to_reference": bool(same),
    }
    if not base["tests"]["interruption_resume"]["pass"]:
        issues.append("interruption/resume test failed")

    # (c) resume must skip an unchanged complete checkpoint
    p0 = _ckpt(int_root, ds, seed, 0)
    mtime0 = os.path.getmtime(p0)
    r3 = _run(common, int_root)
    skip_ok = (r3["returncode"] == 0 and
               os.path.getmtime(p0) == mtime0)
    base["tests"]["skip_completed"] = {
        "pass": skip_ok, "returncode": r3["returncode"],
        "checkpoint_mtime_unchanged": os.path.getmtime(p0) == mtime0,
        "stdout_tail": r3["stdout_tail"][-300:]}

    # (d) missing checkpoint -> only that task recomputed
    p1 = _ckpt(int_root, ds, seed, 1)
    os.remove(p1)
    r4 = _run(common, int_root)
    missing_ok = (r4["returncode"] == 0 and os.path.exists(p1) and
                  os.path.getmtime(p0) == mtime0)
    base["tests"]["missing_checkpoint"] = {
        "pass": missing_ok, "returncode": r4["returncode"],
        "recomputed_fold1": os.path.exists(p1),
        "fold0_untouched": os.path.getmtime(p0) == mtime0}

    # (e) stale fingerprint -> checkpoint rejected and recomputed
    payload = _read_ckpt(p1)
    payload["fingerprint"]["digest"] = "0" * 64
    with open(p1, "wb") as fh:
        pickle.dump(payload, fh)
    r5 = _run(common, int_root)
    fresh = task_fingerprint(ds, seed, 1)["digest"]
    payload2 = _read_ckpt(p1)
    stale_ok = (r5["returncode"] == 0 and
                payload2["fingerprint"]["digest"] == fresh and
                payload2["status"] == "ok")
    base["tests"]["stale_fingerprint"] = {
        "pass": stale_ok, "returncode": r5["returncode"],
        "digest_restored": payload2["fingerprint"]["digest"] == fresh}

    # (f) corrupt checkpoint -> treated as missing and recomputed
    with open(p1, "wb") as fh:
        fh.write(b"not a pickle")
    r6 = _run(common, int_root)
    corrupt_ok = (r6["returncode"] == 0 and
                  _read_ckpt(p1).get("status") == "ok")
    base["tests"]["corrupt_checkpoint"] = {
        "pass": corrupt_ok, "returncode": r6["returncode"]}

    # (g) error checkpoint with attempts=1 -> retried and healed
    fp = task_fingerprint(ds, seed, 0)
    write_checkpoint(p0, fp, "error", result=None, error="synthetic failure",
                     attempts=1)
    r7 = _run(common, int_root)
    healed = _read_ckpt(p0)
    error_ok = (r7["returncode"] == 0 and healed.get("status") == "ok" and
                int(healed.get("attempts", 0)) == 2)
    base["tests"]["error_retry"] = {
        "pass": error_ok, "returncode": r7["returncode"],
        "status": healed.get("status"),
        "attempts": healed.get("attempts")}

    # (h) ablation per-value checkpoints + exact v2 equivalence
    from run_ablations_v2 import ab_k
    abl_root = _fresh_dir(os.path.join(VER, "_p0_resume_abl"))
    common_abl = ["src_v2/run_ablations_v3.py", "--mode", "k", "--datasets",
                  ds, "--seeds", "0", "--folds", "0", "--jobs", "1",
                  "--backend", "sequential"]
    a1 = _run(common_abl + ["--stop-after", "2"], abl_root)
    n_partial = len([f for f in os.listdir(os.path.join(
        abl_root, "checkpoints", "ablations", "k")) if f.endswith(".pkl")])
    a2 = _run(common_abl, abl_root)
    n_full = len([f for f in os.listdir(os.path.join(
        abl_root, "checkpoints", "ablations", "k")) if f.endswith(".pkl")])
    ref = ab_k(ds, 0, 0)
    from protocol_v3 import ablation_fingerprint, inspect_checkpoint
    abl_mism = []
    for value in ABLATION["k"]:
        fp = ablation_fingerprint(ds, 0, 0, "k", value)
        info = inspect_checkpoint(os.path.join(
            abl_root, "checkpoints", "ablations", "k",
            f"{ds}__s0__f0__p{format(float(value), 'g').replace('.', 'p')}.pkl"),
            fp["digest"])
        got = (info.get("payload") or {}).get("result", {}).get("AUC")
        want = ref["out"][float(value)]["AUC"]
        if got != want:
            abl_mism.append((value, got, want))
    base["tests"]["ablation_resume_equivalence"] = {
        "pass": (a1["returncode"] == 3 and 0 < n_partial < len(ABLATION["k"])
                 and a2["returncode"] == 0 and
                 n_full == len(ABLATION["k"]) and not abl_mism),
        "interrupted_returncode": a1["returncode"],
        "checkpoints_after_interrupt": n_partial,
        "resume_returncode": a2["returncode"],
        "checkpoints_after_resume": n_full,
        "v2_auc_mismatches": abl_mism,
    }
    if not base["tests"]["ablation_resume_equivalence"]["pass"]:
        issues.append("ablation resume/equivalence test failed")

    base["elapsed_s"] = round(time.time() - t0, 1)
    base["pass"] = not issues
    with open(os.path.join(VER, "resume_test.json"), "w", encoding="utf-8") as fh:
        json.dump(base, fh, indent=2, ensure_ascii=False)
    print(f"[p0] resume: pass={base['pass']} ({base['elapsed_s']}s)",
          flush=True)
    return base


# ---------------------------------------------------------------------------
def verify_integrity_gate(archive):
    print("[p0] integrity gate ...", flush=True)
    t0 = time.time()
    report = {"pass": True, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
              "tests": {}, "issues": []}
    issues = report["issues"]

    # missing model is detected
    row = archive[("australian", 0, 0)]
    good_issues = []
    ok = _check_row(row, "australian", 0, 0, good_issues, "unit")
    missing_model = dict(row)
    missing_model.pop("FuzzySynergy")
    bad_issues = []
    bad_ok = _check_row(missing_model, "australian", 0, 0, bad_issues, "unit")
    report["tests"]["missing_model_detected"] = {
        "pass": ok and not good_issues and not bad_ok and
                any("FuzzySynergy" in s for s in bad_issues),
        "valid_row_ok": bool(ok), "valid_row_issues": good_issues,
        "missing_model_rejected": not bad_ok,
        "issues_sample": bad_issues[:3]}

    # duplicate split keys are rejected
    dup_issues = []
    check_main_rows([row, row], dup_issues)
    report["tests"]["duplicate_split_detected"] = {
        "pass": any("duplicate" in s for s in dup_issues),
        "issues_sample": dup_issues[:3]}

    # export must refuse to publish on an empty result root
    empty_root = _fresh_dir(os.path.join(VER, "_p0_empty"))
    r = _run(["src_v2/export_v3.py"], empty_root, timeout=300)
    produced = os.path.exists(os.path.join(empty_root, "runs.csv"))
    report["tests"]["refuse_publish_when_incomplete"] = {
        "pass": r["returncode"] != 0 and not produced,
        "returncode": r["returncode"], "runs_csv_created": produced,
        "stdout_tail": r["stdout_tail"][-400:]}
    if not report["tests"]["refuse_publish_when_incomplete"]["pass"]:
        issues.append("export published from an empty root")
    for name, t in report["tests"].items():
        if not t["pass"]:
            issues.append(f"{name} failed")
    report["elapsed_s"] = round(time.time() - t0, 1)
    report["pass"] = not issues
    with open(os.path.join(VER, "integrity_test.json"), "w",
              encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
    print(f"[p0] integrity: pass={report['pass']} "
          f"({report['elapsed_s']}s)", flush=True)
    return report


def main():
    os.makedirs(VER, exist_ok=True)
    t0 = time.time()
    archive = _load_archived()
    pre = verify_preprocessing()
    resume = verify_resume(archive)
    integ = verify_integrity_gate(archive)
    summary = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "pass": bool(pre["pass"] and resume["pass"] and integ["pass"]),
        "preprocessing": pre["pass"],
        "resume": resume["pass"],
        "integrity_gate": integ["pass"],
        "elapsed_s": round(time.time() - t0, 1),
        "reports": {
            "preprocessing": "results_v3/verification/"
                             "preprocessing_equivalence.json",
            "resume": "results_v3/verification/resume_test.json",
            "integrity": "results_v3/verification/integrity_test.json",
        },
    }
    with open(os.path.join(VER, "p0_summary.json"), "w",
              encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2), flush=True)
    if not summary["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
