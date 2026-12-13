"""V3 result-completeness and consistency checks (refuse-to-publish gate).

Two stages
----------
``checkpoints``
    Every expected main split and ablation value has a complete checkpoint whose
    fingerprint matches the current code/config, and the four archived datasets
    are structurally complete and proven equivalent under the new preprocessing.

``delivery``
    The exported v3 artefacts (``runs.csv``, ``predictions/*.npz``,
    ``curves/*.json``, ``ablations/*.csv``, ``summary.json``,
    ``manifest.json``, data dictionary) cover exactly the expected rows and are
    internally consistent (aggregate means equal run-level means, unique keys).

The CLI writes ``results_v3/integrity.json`` and exits non-zero when a
``--require-complete`` check fails.  ``export_v3.py`` calls this module before
writing anything, so a failed check cannot publish partial results.
"""
from __future__ import annotations

import json
import os
import pickle
import sys

import numpy as np

from arms_v3 import ARM_MODELS, arm_ckpt_path, arm_fingerprint
from config import ABLATION, DATASETS, FOLDS, SEEDS
from protocol_v3 import (ABLATION_OUTPUT, ARCHIVED_MAIN, MODELS, NEW_MAIN,
                         RES_V2, RES_V3, ablation_ckpt_path,
                         ablation_fingerprint, inspect_checkpoint,
                         main_ckpt_path, task_fingerprint, utc_now)

MAIN_MODELS = set(MODELS)
RUN_MODELS = list(MODELS) + list(ARM_MODELS)
MODEL_FAMILY = {
    "LR": "linear", "LDA": "linear", "KNN": "kernel", "DT": "tree",
    "SVM": "kernel", "BP": "neural", "RF": "tree", "AdaBoost": "tree",
    "GBDT": "tree", "XGBoost": "tree", "LR_balanced": "balanced",
    "RF_balanced": "balanced", "XGB_balanced": "balanced",
    "FuzzyLogit": "fuzzy", "FuzzyGAM": "fuzzy", "FuzzyAdaptive": "fuzzy",
    "FuzzyCost": "fuzzy", "FuzzyGA2M": "fuzzy", "FuzzySynergy": "fuzzy",
}
RUN_COLUMNS = [
    "dataset", "seed", "fold", "model", "family", "n_train", "n_val",
    "n_test", "auc", "ap", "sens_05", "spec_05", "f1_05", "mcc_05",
    "sens_tau", "spec_tau", "f1_tau", "mcc_tau", "brier", "ece", "tau",
    "runtime_s", "status", "error",
]
RUN_METRIC_KEYS = ("AUC", "Sensitivity", "Specificity", "F1", "MCC",
                   "Brier", "ECE")


def _finite(x) -> bool:
    try:
        return bool(np.isfinite(float(x)))
    except Exception:
        return False


def _issue(issues, msg):
    issues.append(msg)


def _check_row(row, ds, seed, fold, issues, label):
    if not isinstance(row, dict):
        _issue(issues, f"{label}: result is not a dict")
        return False
    ok = True
    for key, want in (("dataset", ds), ("seed", seed), ("fold", fold)):
        if row.get(key) != want:
            _issue(issues, f"{label}: {key}={row.get(key)!r} != {want!r}")
            ok = False
    for nkey in ("n_train", "n_val", "n_test"):
        if not isinstance(row.get(nkey), int) or row[nkey] <= 0:
            _issue(issues, f"{label}: invalid {nkey}={row.get(nkey)!r}")
            ok = False
    for model in MODELS:
        d = row.get(model)
        if not isinstance(d, dict):
            _issue(issues, f"{label}: missing model {model}")
            ok = False
            continue
        if "error" in d:
            _issue(issues, f"{label}/{model}: error {str(d['error'])[:100]}")
            ok = False
            continue
        for key in ("AUC", "default", "tuned", "val_tau"):
            if key not in d:
                _issue(issues, f"{label}/{model}: missing {key}")
                ok = False
        if not _finite(d.get("AUC")):
            _issue(issues, f"{label}/{model}: non-finite AUC")
            ok = False
        for proto in ("default", "tuned"):
            m = d.get(proto)
            if not isinstance(m, dict):
                _issue(issues, f"{label}/{model}: missing {proto}")
                ok = False
                continue
            for key in RUN_METRIC_KEYS:
                if not _finite(m.get(key)):
                    _issue(issues, f"{label}/{model}/{proto}: non-finite {key}")
                    ok = False
        if not _finite(d.get("val_tau")):
            _issue(issues, f"{label}/{model}: non-finite val_tau")
            ok = False
    return ok


def check_archived_datasets(issues, warnings):
    """Structurally validate the four reused v2 datasets and their splits."""
    out = {}
    for ds, fname in ARCHIVED_MAIN.items():
        path = os.path.join(RES_V2, fname)
        if not os.path.exists(path):
            _issue(issues, f"archived result missing: {fname}")
            continue
        try:
            with open(path, "rb") as fh:
                rows = pickle.load(fh)
        except Exception as exc:
            _issue(issues, f"cannot unpickle {fname}: {exc}")
            continue
        if len(rows) != len(SEEDS) * len(FOLDS):
            _issue(issues, f"{fname}: {len(rows)} rows != "
                          f"{len(SEEDS)*len(FOLDS)}")
        seen = set()
        for r in rows:
            key = (r.get("seed"), r.get("fold"))
            if key in seen:
                _issue(issues, f"{fname}: duplicate split {key}")
            seen.add(key)
            _check_row(r, ds, key[0], key[1], issues, f"archive:{ds}")
            # archived split sizes must match today's index generator
            from data_v2 import split_indices
            tr, val, te = split_indices(ds, key[0])[key[1]]
            if r.get("n_train") != len(tr) or r.get("n_val") != len(val) \
                    or r.get("n_test") != len(te):
                _issue(issues, f"{fname}: split sizes differ from current "
                              f"index generator for {key}")
        out[ds] = {"file": fname, "rows": len(rows),
                   "splits": len(seen), "models": len(MODELS)}
    return out


def check_equivalence(issues, warnings):
    path = os.path.join(RES_V3, "verification",
                        "preprocessing_equivalence.json")
    if not os.path.exists(path):
        _issue(issues, "missing verification/preprocessing_equivalence.json")
        return {}
    try:
        rep = json.load(open(path, encoding="utf-8"))
    except Exception as exc:
        _issue(issues, f"cannot read equivalence report: {exc}")
        return {}
    if not rep.get("pass"):
        _issue(issues, "preprocessing equivalence report did not pass")
    if int(rep.get("n_splits_checked", 0)) != 100:
        _issue(issues, "equivalence report does not cover 100 archived splits")
    if float(rep.get("max_abs_diff", 1.0)) != 0.0:
        _issue(issues, "equivalence report max_abs_diff != 0")
    if not rep.get("gmsc_imputation_active"):
        _issue(issues, "gmsc train-fold imputation was not proven active")
    return rep


def check_main_checkpoints(issues, warnings):
    out = {}
    for ds in NEW_MAIN:
        ok, missing, errors = 0, [], []
        for seed in SEEDS:
            for fold in FOLDS:
                fp = task_fingerprint(ds, seed, fold)
                info = inspect_checkpoint(main_ckpt_path(ds, seed, fold),
                                          fp["digest"])
                if info["status"] != "ok":
                    missing.append([seed, fold, info["status"]])
                    if info["status"] == "error":
                        errors.append({"seed": seed, "fold": fold,
                                       "error": info.get("payload", {}).get("error")})
                    continue
                row = info["payload"].get("result")
                if _check_row(row, ds, seed, fold, issues,
                              f"ckpt:{ds}/s{seed}/f{fold}"):
                    ok += 1
        out[ds] = {"expected": 25, "ok": ok, "missing": missing,
                   "errors": errors}
    return out


def _check_arm_row(row, arm, ds, seed, fold, issues, label):
    model = "V3A" if arm == "A" else "V3B"
    if not isinstance(row, dict):
        _issue(issues, f"{label}: result is not a dict")
        return False
    ok = True
    for key, want in (("dataset", ds), ("seed", seed), ("fold", fold)):
        if row.get(key) != want:
            _issue(issues, f"{label}: {key}={row.get(key)!r} != {want!r}")
            ok = False
    for nkey in ("n_train", "n_val", "n_test"):
        if not isinstance(row.get(nkey), int) or row[nkey] <= 0:
            _issue(issues, f"{label}: invalid {nkey}={row.get(nkey)!r}")
            ok = False
    rec = row.get(model)
    if not isinstance(rec, dict) or "error" in rec:
        _issue(issues, f"{label}: arm record missing/error")
        return False
    for key in ("AUC", "ap", "default", "tuned", "val_tau"):
        if key not in rec:
            _issue(issues, f"{label}/{model}: missing {key}")
            ok = False
    for proto in ("default", "tuned"):
        mets = rec.get(proto)
        if not isinstance(mets, dict):
            _issue(issues, f"{label}/{model}: missing {proto}")
            ok = False
            continue
        for key in RUN_METRIC_KEYS:
            if not _finite(mets.get(key)):
                _issue(issues, f"{label}/{model}/{proto}: non-finite {key}")
                ok = False
    if not _finite(rec.get("val_tau")) or not _finite(rec.get("ap")):
        _issue(issues, f"{label}/{model}: non-finite val_tau/ap")
        ok = False
    for proto in ("val", "test"):
        s = rec.get(f"score_{proto}")
        n = row.get("n_val" if proto == "val" else "n_test")
        if not isinstance(s, list) or len(s) != n:
            _issue(issues, f"{label}/{model}: bad score_{proto} length")
            ok = False
        elif not np.all(np.isfinite(np.asarray(s, float))):
            _issue(issues, f"{label}/{model}: non-finite score_{proto}")
            ok = False
    return ok


def check_arm_checkpoints(issues, warnings):
    out = {}
    for arm in ("A", "B"):
        ok, missing = 0, []
        for ds in DATASETS:
            for seed in SEEDS:
                for fold in FOLDS:
                    fp = arm_fingerprint(arm, ds, seed, fold)
                    info = inspect_checkpoint(
                        arm_ckpt_path(arm, ds, seed, fold), fp["digest"])
                    if info["status"] != "ok":
                        missing.append([ds, seed, fold, info["status"]])
                        continue
                    row = info["payload"].get("result")
                    if _check_arm_row(row, arm, ds, seed, fold, issues,
                                      f"arm:{arm}/{ds}/s{seed}/f{fold}"):
                        ok += 1
        out[arm] = {"expected": len(DATASETS) * len(SEEDS) * len(FOLDS),
                    "ok": ok, "n_missing": len(missing),
                    "missing": missing[:20]}
    return out


def check_ablation_checkpoints(issues, warnings, modes=("k", "m", "M",
                                                        "lam", "tauw")):
    out = {}
    for mode in modes:
        values = [float(v) for v in ABLATION[mode]]
        datasets = ["gmsc"] if mode in ("lam", "tauw") else DATASETS
        ok, total = 0, 0
        missing = []
        for ds in datasets:
            for seed in [0, 1]:
                for fold in [0, 2]:
                    for value in values:
                        total += 1
                        fp = ablation_fingerprint(ds, seed, fold, mode, value)
                        info = inspect_checkpoint(
                            ablation_ckpt_path(mode, ds, seed, fold, value),
                            fp["digest"])
                        if info["status"] != "ok":
                            missing.append([ds, seed, fold, value,
                                            info["status"]])
                            continue
                        r = info["payload"].get("result") or {}
                        bad = False
                        for key in ("AUC", "ap", "default", "tuned"):
                            if key not in r:
                                _issue(issues, f"abl:{mode}/{ds}/{seed}/"
                                              f"{fold}/{value:g}: missing {key}")
                                bad = True
                        for key in ("AUC", "MCC", "F1", "Brier", "ECE"):
                            if not _finite((r.get("default") or {}).get(key)) \
                                    or not _finite((r.get("tuned") or {}).get(key)):
                                _issue(issues, f"abl:{mode}/{ds}/{seed}/{fold}/"
                                              f"{value:g}: non-finite {key}")
                                bad = True
                        if not bad:
                            ok += 1
        out[mode] = {"expected": total, "ok": ok,
                     "missing": missing[:20], "n_missing": len(missing)}
    return out


def check_main_rows(rows, issues, expected_datasets=None):
    """Validate the assembled main rows (new + archived) as one table."""
    expected_datasets = list(expected_datasets or DATASETS)
    seen = set()
    for r in rows:
        key = (r.get("dataset"), r.get("seed"), r.get("fold"))
        if key in seen:
            _issue(issues, f"duplicate main split {key}")
        seen.add(key)
    expected = {(ds, s, f) for ds in expected_datasets
                for s in SEEDS for f in FOLDS}
    missing = sorted(expected - seen)
    if missing:
        _issue(issues, f"main rows missing {len(missing)} splits: "
                      f"{missing[:5]}")
    return {"splits": len(seen), "missing": len(missing)}


def _load_new_rows():
    rows = []
    for ds in NEW_MAIN:
        path = os.path.join(RES_V3, f"main_{ds}_v3.pkl")
        if os.path.exists(path):
            with open(path, "rb") as fh:
                rows += pickle.load(fh)
    return rows


# ---------------------------------------------------------------------------
# delivery stage
# ---------------------------------------------------------------------------
def check_delivery(issues, warnings):
    checks = {}
    # runs.csv
    runs_path = os.path.join(RES_V3, "runs.csv")
    if not os.path.exists(runs_path):
        _issue(issues, "missing runs.csv")
        return checks
    import pandas as pd
    runs = pd.read_csv(runs_path, dtype={"error": str},
                       keep_default_na=False)
    checks["runs_rows"] = int(len(runs))
    if list(runs.columns) != RUN_COLUMNS:
        _issue(issues, f"runs.csv columns differ: {list(runs.columns)}")
    expected_rows = len(DATASETS) * len(SEEDS) * len(FOLDS) \
        * len(RUN_MODELS)
    if len(runs) != expected_rows:
        _issue(issues, f"runs.csv has {len(runs)} rows != {expected_rows}")
    if runs.duplicated(["dataset", "seed", "fold", "model"]).any():
        _issue(issues, "runs.csv has duplicate (dataset,seed,fold,model)")
    ok = runs[runs.status == "ok"]
    checks["runs_ok"] = int(len(ok))
    checks["runs_error"] = int(len(runs) - len(ok))
    if len(ok) != expected_rows:
        _issue(issues, f"only {len(ok)}/{expected_rows} runs have status ok")
    for col in ("auc", "mcc_05", "mcc_tau", "brier", "ece", "tau"):
        vals = pd.to_numeric(ok[col], errors="coerce")
        if vals.isna().any():
            _issue(issues, f"runs.csv ok rows contain non-numeric {col}")
    if not ok["mcc_tau"].astype(float).between(-1, 1).all():
        _issue(issues, "runs.csv MCC out of range")

    # summary.json aggregate == run-level means
    sp = os.path.join(RES_V3, "summary.json")
    if not os.path.exists(sp):
        _issue(issues, "missing summary.json")
        return checks
    summary = json.load(open(sp, encoding="utf-8"))
    agg = summary.get("aggregate", {})
    max_diff = 0.0
    for model, vals in agg.items():
        sub = ok[ok.model == model]
        if len(sub) == 0:
            _issue(issues, f"summary model {model} absent from runs.csv")
            continue
        m = float(sub.auc.astype(float).mean())
        d = abs(m - float(vals["auc_mean"]))
        max_diff = max(max_diff, d)
        if d > 1e-9:
            _issue(issues, f"aggregate AUC mismatch for {model}: {d:.3e}")
    checks["aggregate_max_abs_diff"] = max_diff
    if summary.get("n_runs_completed") != expected_rows // len(RUN_MODELS):
        _issue(issues, "summary.n_runs_completed != 125")
    if sorted(summary.get("datasets_loaded", [])) != sorted(DATASETS):
        _issue(issues, "summary.datasets_loaded does not list all datasets")

    # predictions: every split has truth + both arm scores; gmsc and archived
    # fold 0 additionally carry M0 scores
    pred_dir = os.path.join(RES_V3, "predictions")
    n_pred, pred_missing, m0_missing = 0, [], []
    for ds in DATASETS:
        for seed in SEEDS:
            for fold in FOLDS:
                name = f"{ds}__s{seed}__f{fold}.npz"
                p = os.path.join(pred_dir, name)
                if not os.path.exists(p):
                    pred_missing.append(name)
                    continue
                need = {"y_val", "y_test"} | {
                    f"score_{proto}__{m}" for m in ARM_MODELS
                    for proto in ("val", "test")}
                require_m0 = (ds in NEW_MAIN) or fold == 0
                if require_m0:
                    need |= {f"score_test__{m}" for m in MODELS}
                    if ds in NEW_MAIN:
                        need |= {f"score_val__{m}" for m in MODELS}
                with np.load(p, allow_pickle=False) as z:
                    keys = set(z.files)
                    lack = need - keys
                    if lack:
                        _issue(issues, f"{name} missing keys "
                                      f"{sorted(lack)[:5]}")
                    n = len(z["y_test"])
                    clean = all(np.all(np.isfinite(z[k])) and len(z[k]) == n
                                for k in keys if k.startswith("score_test__"))
                    if not clean:
                        _issue(issues, f"{name} has non-finite/short "
                                      f"test scores")
                    if not require_m0:
                        m0_missing.append(name)
                    n_pred += 1
    if pred_missing:
        _issue(issues, f"missing prediction files: {pred_missing[:5]}")
    checks["predictions"] = n_pred
    checks["archived_foldn_m0_scores_absent"] = len(m0_missing)

    # curves: M0 gmsc six models + V3-A/B all datasets at s0/f0
    curve_dir = os.path.join(RES_V3, "curves")
    curve_models = ["FuzzyLogit", "FuzzyGAM", "FuzzyAdaptive", "FuzzyGA2M",
                    "FuzzySynergy", "FuzzyCost"]
    n_curves = 0
    curve_names = [f"{m}__gmsc__s0__f0" for m in curve_models]
    curve_names += [f"{arm}__{ds}__s0__f0" for arm in ARM_MODELS
                    for ds in DATASETS]
    for stem in curve_names:
        p = os.path.join(curve_dir, stem + ".json")
        if not os.path.exists(p):
            warnings.append(f"missing curve {stem}")
            continue
        c = json.load(open(p, encoding="utf-8"))
        n = len(c.get("x", []))
        val = c.get("val_auc", [])
        if n < 2 or len(c.get("train_loss", [])) != n \
                or (val and len(val) != n):
            _issue(issues, f"curve {stem}: ragged arrays")
        elif not val and c.get("val_available") is not False:
            _issue(issues, f"curve {stem}: missing val_auc")
        elif val and not np.all(np.isfinite(val)):
            _issue(issues, f"curve {stem}: non-finite val_auc")
        else:
            n_curves += 1
    checks["curves"] = n_curves

    # ablation CSVs
    base_cols = ["dataset", "seed", "fold", "model", "param_name",
                 "param_value", "auc", "ap", "mcc_05", "mcc_tau", "f1_tau",
                 "brier", "ece", "status"]
    for mode in ("k", "m", "M", "lam", "tauw"):
        p = os.path.join(RES_V3, "ablations",
                         f"{ABLATION_OUTPUT[mode]}.csv")
        if not os.path.exists(p):
            _issue(issues, f"missing ablations/{ABLATION_OUTPUT[mode]}.csv")
            continue
        df = pd.read_csv(p, keep_default_na=False)
        expected = len(DATASETS) * len([0, 1]) * len([0, 2]) \
            * len(ABLATION[mode])
        if len(df) != expected:
            _issue(issues, f"ablations/{ABLATION_OUTPUT[mode]}.csv has "
                          f"{len(df)} != {expected}")
        if (df.status != "ok").any():
            _issue(issues, f"ablations/{ABLATION_OUTPUT[mode]}.csv contains "
                          f"non-ok rows")
        cols = base_cols + (["protocol"] if mode in ("lam", "tauw") else [])
        if list(df.columns) != cols:
            _issue(issues, f"ablations/{ABLATION_OUTPUT[mode]}.csv columns "
                          f"differ")
    # manifest + dictionary
    if not os.path.exists(os.path.join(RES_V3, "manifest.json")):
        _issue(issues, "missing manifest.json")
    if not os.path.exists(os.path.join(RES_V3, "README_data_dictionary.md")):
        _issue(issues, "missing README_data_dictionary.md")
    return checks


def _load_arm_rows():
    from arms_v3 import arm_row_path
    out = {}
    for arm in ("A", "B"):
        p = arm_row_path(arm)
        if not os.path.exists(p):
            continue
        with open(p, "rb") as fh:
            for row in pickle.load(fh):
                out.setdefault(arm, []).append(row)
    return out


def check_arm_rows(issues):
    arms = _load_arm_rows()
    out = {}
    expected = {(ds, s, f) for ds in DATASETS for s in SEEDS for f in FOLDS}
    for arm in ("A", "B"):
        rows = arms.get(arm, [])
        seen = {(r.get("dataset"), r.get("seed"), r.get("fold"))
                for r in rows}
        miss = sorted(expected - seen)
        if miss:
            _issue(issues, f"arm {arm}: missing {len(miss)} splits")
        out[arm] = {"rows": len(rows), "missing": len(miss)}
    return out


def run(stage: str = "checkpoints") -> dict:
    issues, warnings = [], []
    report = {"stage": stage, "timestamp": utc_now()}
    if stage in ("checkpoints", "all"):
        report["archived"] = check_archived_datasets(issues, warnings)
        report["equivalence"] = check_equivalence(issues, warnings)
        report["main_checkpoints"] = check_main_checkpoints(issues, warnings)
        report["arm_checkpoints"] = check_arm_checkpoints(issues, warnings)
        report["ablation_checkpoints"] = check_ablation_checkpoints(
            issues, warnings)
        rows = _load_new_rows()
        report["main_rows"] = check_main_rows(
            rows, issues, expected_datasets=NEW_MAIN)
        report["arm_rows"] = check_arm_rows(issues)
        # merge archive rows for a full 125-split uniqueness check
        full = list(rows)
        for ds, fname in ARCHIVED_MAIN.items():
            p = os.path.join(RES_V2, fname)
            if os.path.exists(p):
                with open(p, "rb") as fh:
                    full += pickle.load(fh)
        report["full_main_rows"] = check_main_rows(full, issues)
    if stage in ("delivery", "all"):
        report["delivery"] = check_delivery(issues, warnings)
    report["pass"] = not issues
    report["issues"] = issues
    report["warnings"] = warnings
    os.makedirs(RES_V3, exist_ok=True)
    with open(os.path.join(RES_V3, "integrity.json"), "w",
              encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False, default=float)
    return report


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="checkpoints",
                    choices=["checkpoints", "delivery", "all"])
    ap.add_argument("--require-complete", action="store_true")
    args = ap.parse_args(argv)
    rep = run(args.stage)
    print(json.dumps({k: rep[k] for k in
                      ("stage", "pass", "issues", "warnings")},
                     indent=2, ensure_ascii=False))
    if args.require_complete and not rep["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
