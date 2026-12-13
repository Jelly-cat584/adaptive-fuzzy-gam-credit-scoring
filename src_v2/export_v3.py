"""Build the frozen v3 delivery artefacts (M0) from checkpoints + archive.

Outputs (interface section 8 of the handoff):

* ``results_v3/runs.csv``                 125 runs x 19 models
* ``results_v3/predictions/*.npz``        new gmsc (25) + archived fold 0 (20)
* ``results_v3/curves/*.json``            gmsc seed 0 / fold 0, six models
* ``results_v3/ablations/{k,m,M}.csv``    120 value rows each
* ``results_v3/summary.json``             aggregate / per-dataset / paired tests
* ``results_v3/manifest.json``            provenance, hashes, counts
* ``results_v3/README_data_dictionary.md``

The exporter refuses to write anything unless the checkpoint-stage integrity
check passes (``integrity_v3.run('checkpoints')``).  The four archived datasets
are read from ``results_v2/`` and are never modified.
"""
from __future__ import annotations

import json
import os
import pickle
import platform
import subprocess
import sys

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, studentized_range, wilcoxon
from sklearn.metrics import average_precision_score

from arms_v3 import ARM_MODELS, arm_ckpt_path, arm_row_path
from config import (ABLATION, ALL_METHODS, DATASETS, FOLDS, SEEDS)
from data_v2 import dataset_info
from integrity_v3 import MODEL_FAMILY, RUN_COLUMNS
from protocol_v3 import (ABLATION_OUTPUT, ARCHIVED_MAIN, NEW_MAIN, RES_V2,
                         RES_V3, ROOT as PROJECT_ROOT, ablation_ckpt_path,
                         ablation_fingerprint, atomic_json_dump,
                         atomic_write_bytes, file_sha256, inspect_checkpoint,
                         source_hashes, utc_now)

RUN_MODELS = list(ALL_METHODS) + list(ARM_MODELS)
ARM_KEY = {"A": "V3A", "B": "V3B"}
ARM_FAMILY = {"V3A": "fuzzy", "V3B": "fuzzy"}

CURVE_MODELS = ["FuzzyLogit", "FuzzyGAM", "FuzzyAdaptive", "FuzzyGA2M",
                "FuzzySynergy", "FuzzyCost"]
ABL_BASE = {"k": "FuzzyGAM", "m": "FuzzyGAM", "M": "FuzzyGA2M",
            "lam": "FuzzyLogit", "tauw": "FuzzyGAM"}


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------
def load_archived_rows():
    out = {}
    for ds, fname in ARCHIVED_MAIN.items():
        with open(os.path.join(RES_V2, fname), "rb") as fh:
            for row in pickle.load(fh):
                out[(ds, int(row["seed"]), int(row["fold"]))] = row
    return out


def load_new_rows():
    out = {}
    for ds in NEW_MAIN:
        path = os.path.join(RES_V3, f"main_{ds}_v3.pkl")
        with open(path, "rb") as fh:
            for row in pickle.load(fh):
                out[(ds, int(row["seed"]), int(row["fold"]))] = row
    return out


def load_arm_rows():
    """Return {(dataset, seed, fold): {'V3A'|'V3B': row}}."""
    out = {}
    for arm, key in (("A", "V3A"), ("B", "V3B")):
        path = arm_row_path(arm)
        if not os.path.exists(path):
            continue
        with open(path, "rb") as fh:
            for row in pickle.load(fh):
                out.setdefault((row["dataset"], int(row["seed"]),
                                int(row["fold"])), {})[key] = row
    return out


def _ap(row, model):
    d = row.get(model) or {}
    y = row.get("score_test_truth")
    s = d.get("score_test")
    if y is None or s is None or len(y) != len(s):
        return d.get("ap", "")
    try:
        return float(average_precision_score(y, s))
    except Exception:
        return d.get("ap", "")


def _record_from_model(ds, seed, fold, row, model):
    d = row.get(model)
    if not isinstance(d, dict):
        return None
    base = dict(dataset=ds, seed=seed, fold=fold, model=model,
                family=MODEL_FAMILY.get(model, ARM_FAMILY.get(model, "fuzzy")),
                n_train=row["n_train"], n_val=row["n_val"],
                n_test=row["n_test"])
    if "error" in d or "default" not in d:
        base.update({k: "" for k in RUN_COLUMNS if k not in base})
        base["status"] = "error"
        base["error"] = str(d.get("error", "missing"))[:300]
        return base
    dflt, tuned = d["default"], d["tuned"]
    base.update({
        "auc": dflt["AUC"], "ap": _ap(row, model),
        "sens_05": dflt["Sensitivity"], "spec_05": dflt["Specificity"],
        "f1_05": dflt["F1"], "mcc_05": dflt["MCC"],
        "sens_tau": tuned["Sensitivity"], "spec_tau": tuned["Specificity"],
        "f1_tau": tuned["F1"], "mcc_tau": tuned["MCC"],
        "brier": dflt["Brier"], "ece": dflt["ECE"],
        "tau": d.get("val_tau", ""), "runtime_s": d.get("runtime_s", ""),
        "status": "ok", "error": "",
    })
    return base


def iter_run_records(rows, arm_rows=None):
    arm_rows = arm_rows or {}
    for ds in DATASETS:
        for seed in SEEDS:
            for fold in FOLDS:
                key = (ds, seed, fold)
                row = rows.get(key)
                if row is not None:
                    for model in ALL_METHODS:
                        rec = _record_from_model(ds, seed, fold, row, model)
                        if rec is not None:
                            yield rec
                arms_here = arm_rows.get(key, {})
                for model in ARM_MODELS:
                    arow = arms_here.get(model)
                    if arow is None:
                        continue
                    rec = _record_from_model(ds, seed, fold, arow, model)
                    if rec is not None:
                        yield rec


def write_runs_csv(rows, arm_rows=None):
    recs = list(iter_run_records(rows, arm_rows))
    df = pd.DataFrame(recs, columns=RUN_COLUMNS)
    path = os.path.join(RES_V3, "runs.csv")
    data = df.to_csv(index=False, lineterminator="\n").encode("utf-8")
    if data.startswith(b"\xef\xbb\xbf"):
        data = data[3:]
    atomic_write_bytes(path, data)
    return df


# ---------------------------------------------------------------------------
# predictions
# ---------------------------------------------------------------------------
def write_predictions(m0_rows, arm_rows):
    pdir = os.path.join(RES_V3, "predictions")
    os.makedirs(pdir, exist_ok=True)
    written, cover = 0, {"m0_scores": 0, "arm_scores": 0, "truth": 0,
                         "missing_m0_scores": []}
    for ds in DATASETS:
        for seed in SEEDS:
            for fold in FOLDS:
                key = (ds, seed, fold)
                m0 = m0_rows.get(key)
                arms = arm_rows.get(key, {})
                truth_source = m0 if (m0 and "score_test_truth" in m0) else \
                    arms.get("V3A") or arms.get("V3B")
                if truth_source is None:
                    continue
                arrays = {
                    "y_val": np.asarray(truth_source["score_val_truth"],
                                        np.int8),
                    "y_test": np.asarray(truth_source["score_test_truth"],
                                         np.int8),
                }
                if m0 is not None:
                    for model in ALL_METHODS:
                        d = m0.get(model) or {}
                        if "score_val" in d:
                            arrays[f"score_val__{model}"] = np.asarray(
                                d["score_val"], np.float32)
                            cover["m0_scores"] += 1
                        if "score_test" in d:
                            arrays[f"score_test__{model}"] = np.asarray(
                                d["score_test"], np.float32)
                            cover["m0_scores"] += 1
                    if "score_val_FuzzyCost" in m0 and \
                            "score_val__FuzzyCost" not in arrays:
                        arrays["score_val__FuzzyCost"] = np.asarray(
                            m0["score_val_FuzzyCost"], np.float32)
                else:
                    cover["missing_m0_scores"].append(f"{ds}/s{seed}/f{fold}")
                for model, arow in arms.items():
                    d = arow.get(model) or {}
                    if "score_val" in d:
                        arrays[f"score_val__{model}"] = np.asarray(
                            d["score_val"], np.float32)
                        cover["arm_scores"] += 1
                    if "score_test" in d:
                        arrays[f"score_test__{model}"] = np.asarray(
                            d["score_test"], np.float32)
                        cover["arm_scores"] += 1
                cover["truth"] += 2
                path = os.path.join(pdir, f"{ds}__s{seed}__f{fold}.npz")
                _save_npz_atomic(path, arrays)
                written += 1
    meta = {
        "files": written,
        "expected_files": len(DATASETS) * len(SEEDS) * len(FOLDS),
        "m0_score_arrays": cover["m0_scores"],
        "arm_score_arrays": cover["arm_scores"],
        "truth_arrays": cover["truth"],
        "missing_m0_scores": cover["missing_m0_scores"],
        "notes": [
            "Archived v2 runs saved full test/validation scores for fold 0 "
            "only; for archived folds != 0 the npz contains the V3-A/V3-B "
            "scores and truth but no M0 model scores (documented, not an "
            "error).",
            "gmsc has full M0 scores for all 25 folds plus V3-A/V3-B.",
        ],
    }
    atomic_json_dump(meta, os.path.join(pdir, "coverage.json"))
    return meta


def _save_npz_atomic(path, arrays):
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, **arrays)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# curves
# ---------------------------------------------------------------------------
def write_curves(m0_rows, arm_rows):
    cdir = os.path.join(RES_V3, "curves")
    os.makedirs(cdir, exist_ok=True)
    written = []
    row = m0_rows[("gmsc", 0, 0)]
    adaptive_curve = (row.get("FuzzyAdaptive") or {}).get("curve")
    for model in CURVE_MODELS:
        d = row.get(model) or {}
        curve = d.get("curve")
        note = "learner 1/10 of the SMOTE-DSR ensemble"
        if curve is None and model == "FuzzyCost" and adaptive_curve:
            curve, note = adaptive_curve, (
                "cost-sensitive aggregation shares the adaptive backbone; "
                "curve is the backbone backfitting objective")
        if curve is None:
            continue
        unit = "epoch" if "epoch" in curve else "sweep"
        x = curve.get(unit) or curve.get("sweep") or curve.get("epoch")
        if not x:
            continue
        if model == "FuzzyGA2M":
            note = ("learner 1/10 backfitting objective before the pairwise "
                    "interaction stage")
        payload = {
            "model": model, "dataset": "gmsc", "seed": 0, "unit": unit,
            "x": [int(v) for v in x],
            "train_loss": [float(v) for v in curve["train_loss"]],
            "val_loss": [float(v) for v in curve.get("val_loss", [])],
            "val_auc": [float(v) for v in curve.get("val_auc", [])],
            "val_available": bool(curve.get("val_auc")),
            "lam": float(d.get("lambda", np.nan)),
            "knots": 5 if unit == "sweep" else None,
            "notes": note,
        }
        path = os.path.join(cdir, f"{model}__gmsc__s0__f0.json")
        atomic_json_dump(payload, path)
        written.append(f"{model}__gmsc__s0__f0")
    # V3-A / V3-B curves for every dataset at seed 0 / fold 0
    for arm, model in (("A", "V3A"), ("B", "V3B")):
        for ds in DATASETS:
            arow = arm_rows.get((ds, 0, 0), {}).get(model)
            if not arow:
                continue
            rec = arow.get(model) or {}
            curve = rec.get("curve")
            if not curve:
                continue
            unit = "epoch" if "epoch" in curve else "sweep"
            x = curve.get(unit) or curve.get("sweep") or curve.get("epoch")
            if not x:
                continue
            cfg = arow.get("arm_config") or {}
            payload = {
                "model": model, "dataset": ds, "seed": 0, "unit": unit,
                "x": [int(v) for v in x],
                "train_loss": [float(v) for v in curve["train_loss"]],
                "val_loss": [float(v) for v in curve.get("val_loss", [])],
                "val_auc": [float(v) for v in curve.get("val_auc", [])],
                "val_available": bool(curve.get("val_auc")),
                "lam": float(cfg.get("lam", 1e6)),
                "knots": int(cfg.get("K", 5)) if unit == "sweep" else None,
                "notes": ("learner 1/10 of the V3-A categorical ensemble"
                          if arm == "A" else
                          "learner 1/10 of the V3-B EPV ensemble"),
            }
            path = os.path.join(cdir, f"{model}__{ds}__s0__f0.json")
            atomic_json_dump(payload, path)
            written.append(f"{model}__{ds}__s0__f0")
    meta = {"written": written,
            "expected": (CURVE_MODELS + [("V3A__%s__s0__f0" % d)
                                         for d in DATASETS] +
                         [("V3B__%s__s0__f0" % d) for d in DATASETS]),
            "notes": ["M0 curves are gmsc seed 0 / fold 0 only; V3-A/B "
                      "curves cover all five datasets at seed 0 / fold 0."]}
    atomic_json_dump(meta, os.path.join(cdir, "coverage.json"))
    return meta


# ---------------------------------------------------------------------------
# ablations
# ---------------------------------------------------------------------------
def write_ablations():
    adir = os.path.join(RES_V3, "ablations")
    os.makedirs(adir, exist_ok=True)
    out = {}
    for mode in ("k", "m", "M"):
        rows = []
        for ds in DATASETS:
            for seed in [0, 1]:
                for fold in [0, 2]:
                    for value in ABLATION[mode]:
                        fp = ablation_fingerprint(ds, seed, fold, mode, value)
                        info = inspect_checkpoint(
                            ablation_ckpt_path(mode, ds, seed, fold, value),
                            fp["digest"])
                        if info["status"] != "ok":
                            rows.append({
                                "dataset": ds, "seed": seed, "fold": fold,
                                "model": ABL_BASE[mode], "param_name": mode,
                                "param_value": float(value), "auc": "",
                                "ap": "", "mcc_05": "", "mcc_tau": "",
                                "f1_tau": "", "brier": "", "ece": "",
                                "status": "error"})
                            continue
                        r = info["payload"]["result"]
                        dflt, tuned = r["default"], r["tuned"]
                        rows.append({
                            "dataset": ds, "seed": seed, "fold": fold,
                            "model": ABL_BASE[mode], "param_name": mode,
                            "param_value": float(value),
                            "auc": dflt["AUC"], "ap": r.get("ap", ""),
                            "mcc_05": dflt["MCC"], "mcc_tau": tuned["MCC"],
                            "f1_tau": tuned["F1"], "brier": dflt["Brier"],
                            "ece": dflt["ECE"], "status": "ok"})
        df = pd.DataFrame(rows, columns=[
            "dataset", "seed", "fold", "model", "param_name", "param_value",
            "auc", "ap", "mcc_05", "mcc_tau", "f1_tau", "brier", "ece",
            "status"])
        path = os.path.join(adir, f"{ABLATION_OUTPUT[mode]}.csv")
        atomic_write_bytes(path, df.to_csv(
            index=False, lineterminator="\n").encode("utf-8"))
        out[ABLATION_OUTPUT[mode]] = {
            "output_id": ABLATION_OUTPUT[mode],
            "rows": int(len(df)),
            "ok": int((df.status == "ok").sum())}

    # lambda / tau_w: new gmsc rows under the train-fold protocol + reused
    # archived rows for the other four datasets (explicitly marked).
    for mode, fname in (("lam", "abl_lam_v2.pkl"),
                        ("tauw", "abl_tauw_v2.pkl")):
        archived = {}
        apath = os.path.join(RES_V2, fname)
        if os.path.exists(apath):
            with open(apath, "rb") as fh:
                for r in pickle.load(fh):
                    archived[(r["dataset"], int(r["seed"]),
                              int(r["fold"]))] = r["out"]
        rows = []
        for ds in DATASETS:
            for seed in [0, 1]:
                for fold in [0, 2]:
                    for value in ABLATION[mode]:
                        base = {"dataset": ds, "seed": seed, "fold": fold,
                                "model": ABL_BASE[mode],
                                "param_name": mode,
                                "param_value": float(value)}
                        if ds == "gmsc":
                            fp = ablation_fingerprint(ds, seed, fold, mode,
                                                      value)
                            info = inspect_checkpoint(
                                ablation_ckpt_path(mode, ds, seed, fold,
                                                   value), fp["digest"])
                            if info["status"] != "ok":
                                base.update({"auc": "", "ap": "",
                                             "mcc_05": "", "mcc_tau": "",
                                             "f1_tau": "", "brier": "",
                                             "ece": "", "status": "error",
                                             "protocol":
                                                 "trainfold_impute_v3"})
                                rows.append(base)
                                continue
                            r = info["payload"]["result"]
                            dflt, tuned = r["default"], r["tuned"]
                            base.update({
                                "auc": dflt["AUC"], "ap": r.get("ap", ""),
                                "mcc_05": dflt["MCC"],
                                "mcc_tau": tuned["MCC"],
                                "f1_tau": tuned["F1"],
                                "brier": dflt["Brier"],
                                "ece": dflt["ECE"], "status": "ok",
                                "protocol": "trainfold_impute_v3"})
                        else:
                            a = archived.get((ds, seed, fold), {}).get(
                                float(value))
                            if a is None:
                                base.update({"auc": "", "ap": "",
                                             "mcc_05": "", "mcc_tau": "",
                                             "f1_tau": "", "brier": "",
                                             "ece": "", "status": "missing",
                                             "protocol":
                                                 "archived_v2_global_impute"})
                            elif mode == "tauw":
                                base.update({
                                    "auc": a.get("AUC", ""), "ap": "",
                                    "mcc_05": "",
                                    "mcc_tau": a.get("MCC", ""),
                                    "f1_tau": a.get("F1", ""),
                                    "brier": a.get("Brier", ""),
                                    "ece": a.get("ECE", ""), "status": "ok",
                                    "protocol":
                                        "archived_v2_global_impute"})
                            else:
                                base.update({
                                    "auc": a.get("AUC", ""), "ap": "",
                                    "mcc_05": a.get("MCC", ""),
                                    "mcc_tau": "", "f1_tau": "",
                                    "brier": a.get("Brier", ""),
                                    "ece": a.get("ECE", ""), "status": "ok",
                                    "protocol":
                                        "archived_v2_global_impute"})
                        rows.append(base)
        cols = ["dataset", "seed", "fold", "model", "param_name",
                "param_value", "auc", "ap", "mcc_05", "mcc_tau", "f1_tau",
                "brier", "ece", "status", "protocol"]
        df = pd.DataFrame(rows, columns=cols)
        path = os.path.join(adir, f"{ABLATION_OUTPUT[mode]}.csv")
        atomic_write_bytes(path, df.to_csv(
            index=False, lineterminator="\n").encode("utf-8"))
        out[ABLATION_OUTPUT[mode]] = {
            "output_id": ABLATION_OUTPUT[mode], "rows": int(len(df)),
            "ok": int((df.status == "ok").sum()),
            "gmsc_protocol": "trainfold_impute_v3",
            "other_datasets": "archived_v2_global_impute"}
    return out


# ---------------------------------------------------------------------------
# statistics
# ---------------------------------------------------------------------------
def _holm(pvals):
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def _block_frame(df, metric):
    """(dataset, fold) blocks, averaging over seeds (prereg unit)."""
    return (df.pivot_table(index=["dataset", "fold"], columns="model",
                           values=metric, aggfunc="mean")
              .sort_index())


def _paired(block_a, block_b, rng, n_boot=2000):
    a = np.asarray(block_a, float)
    b = np.asarray(block_b, float)
    keep = np.isfinite(a) & np.isfinite(b)
    diff = a[keep] - b[keep]
    if len(diff) < 3:
        return {"mean_diff": float(np.mean(diff)) if len(diff) else float("nan"),
                "ci_low": float("nan"), "ci_high": float("nan"),
                "p_raw": 1.0, "n_blocks": int(len(diff))}
    try:
        p = float(wilcoxon(diff, zero_method="wilcox", alternative="two-sided").pvalue)
    except Exception:
        p = 1.0
    boot = np.array([np.mean(rng.choice(diff, size=len(diff), replace=True))
                     for _ in range(n_boot)])
    return {"mean_diff": float(np.mean(diff)),
            "ci_low": float(np.percentile(boot, 2.5)),
            "ci_high": float(np.percentile(boot, 97.5)),
            "p_raw": p, "n_blocks": int(len(diff))}


def _dataset_effects(blocks, a_name, b_name):
    """Per-dataset mean of fold-level paired differences."""
    diff = blocks[a_name] - blocks[b_name]
    eff = diff.groupby(level=0).mean()
    return {str(ds): float(v) for ds, v in eff.items()}


def _cross_dataset(effects, rng, n_boot=2000):
    """Descriptive 95% CI of the mean effect, resampling *datasets*.

    The five datasets are the independent resampling units; folds within a
    dataset are repeated measurements and are averaged first (prereg v3).
    Also reports every leave-one-dataset-out mean and its bootstrap CI.
    """
    names = sorted(effects)
    vals = np.array([effects[d] for d in names], float)
    boot = np.array([rng.choice(vals, size=len(vals), replace=True).mean()
                     for _ in range(n_boot)])
    loo = {}
    for drop in names:
        rest = np.array([effects[d] for d in names if d != drop], float)
        b = np.array([rng.choice(rest, size=len(rest), replace=True).mean()
                      for _ in range(n_boot)])
        loo[drop] = {
            "mean_diff": float(rest.mean()),
            "ci_low": float(np.percentile(b, 2.5)),
            "ci_high": float(np.percentile(b, 97.5)),
            "n_datasets": int(len(rest)),
        }
    return {
        "mean_diff": float(vals.mean()),
        "ci_low": float(np.percentile(boot, 2.5)),
        "ci_high": float(np.percentile(boot, 97.5)),
        "n_datasets": int(len(vals)),
        "dataset_effects": effects,
        "leave_one_out": loo,
        "unit": "dataset",
        "n_boot": int(n_boot),
    }


def build_summary(runs, rows, arm_rows=None):
    arm_rows = arm_rows or {}
    rng = np.random.default_rng(20261210)
    ok = runs[runs.status == "ok"].copy()
    for col in ("auc", "mcc_05", "mcc_tau", "f1_tau", "brier", "ece",
                "f1_05", "sens_tau", "spec_tau", "tau"):
        ok[col] = pd.to_numeric(ok[col], errors="coerce")

    aggregate = {}
    for model, sub in ok.groupby("model"):
        aggregate[model] = {
            "auc_mean": float(sub.auc.mean()),
            "auc_sd": float(sub.auc.std(ddof=1)),
            "mcc_tau_mean": float(sub.mcc_tau.mean()),
            "mcc_05_mean": float(sub.mcc_05.mean()),
            "f1_tau_mean": float(sub.f1_tau.mean()),
            "brier_mean": float(sub.brier.mean()),
            "ece_mean": float(sub.ece.mean()),
            "n_runs": int(len(sub)),
        }
    per_dataset = {}
    for ds, dsub in ok.groupby("dataset"):
        per_dataset[ds] = {}
        for model, sub in dsub.groupby("model"):
            per_dataset[ds][model] = {
                "auc_mean": float(sub.auc.mean()),
                "auc_sd": float(sub.auc.std(ddof=1)),
                "mcc_tau_mean": float(sub.mcc_tau.mean()),
                "mcc_05_mean": float(sub.mcc_05.mean()),
                "brier_mean": float(sub.brier.mean()),
                "ece_mean": float(sub.ece.mean()),
                "n_runs": int(len(sub)),
            }

    blocks_auc = _block_frame(ok, "auc")
    available = set(blocks_auc.columns)
    m1_pairs = [(a, b) for a, b in (("V3A", "FuzzyGAM"),
                                    ("V3B", "FuzzyLogit"))
                if a in available]
    m0_pairs = [(m, "FuzzyLogit") for m in
                ["FuzzyGAM", "FuzzyAdaptive", "FuzzyGA2M",
                 "FuzzySynergy", "FuzzyCost"] if m in available]

    paired_tests = []
    cross_dataset = []
    holm_meta = {}

    for metric in ("auc", "mcc_tau"):
        blocks = _block_frame(ok, metric)

        # ---- M1 primary arms: all datasets, fold-level Wilcoxon ----------
        if m1_pairs:
            family = f"m1_{metric}_primary"
            rows_m1 = []
            for a_name, b_name in m1_pairs:
                pair = f"{a_name}-{b_name}"
                res = _paired(blocks[a_name], blocks[b_name], rng)
                res.update({"pair": pair, "metric": metric,
                            "unit": "dataset_fold",
                            "ci_unit": "dataset_fold_bootstrap",
                            "scope": "all_datasets", "family": family,
                            "holm_applied": True})
                rows_m1.append(res)
            for adj, res in zip(_holm([r["p_raw"] for r in rows_m1]),
                                rows_m1):
                res["p_holm"] = float(adj)
            paired_tests.extend(rows_m1)
            holm_meta[family] = {
                "tests": [r["pair"] for r in rows_m1],
                "n_tests": len(rows_m1), "metric": metric,
                "applied": True,
            }

            # ---- M1 per dataset: 5 fold-level tests per pair, Holm x5 ----
            for a_name, b_name in m1_pairs:
                pair = f"{a_name}-{b_name}"
                fam = f"m1_{metric}_{a_name}_per_dataset"
                rows_ds = []
                for ds in DATASETS:
                    dsub = blocks.loc[ds]
                    res = _paired(dsub[a_name], dsub[b_name], rng)
                    res.update({"pair": pair, "metric": metric,
                                "unit": "fold_within_dataset", "scope": ds,
                                "ci_unit": "fold_bootstrap",
                                "family": fam, "holm_applied": True})
                    rows_ds.append(res)
                for adj, res in zip(_holm([r["p_raw"] for r in rows_ds]),
                                    rows_ds):
                    res["p_holm"] = float(adj)
                paired_tests.extend(rows_ds)
                holm_meta[fam] = {
                    "tests": [f"{pair}@{ds}" for ds in DATASETS],
                    "n_tests": len(rows_ds), "metric": metric,
                    "applied": True,
                }
                eff = _dataset_effects(blocks, a_name, b_name)
                cd = _cross_dataset(eff, rng)
                cd.update({"pair": pair, "metric": metric,
                           "family": fam + "_mean"})
                cross_dataset.append(cd)

        # ---- M0 exploratory fuzzy-vs-logit contrasts --------------------
        rows_m0 = []
        for a_name, b_name in m0_pairs:
            pair = f"{a_name}-{b_name}"
            res = _paired(blocks[a_name], blocks[b_name], rng)
            res.update({"pair": pair, "metric": metric,
                        "unit": "dataset_fold",
                        "ci_unit": "dataset_fold_bootstrap",
                        "scope": "all_datasets",
                        "family": "m0_exploratory_fuzzy_vs_logit",
                        "holm_applied": True})
            rows_m0.append(res)
            eff = _dataset_effects(blocks, a_name, b_name)
            cd = _cross_dataset(eff, rng)
            cd.update({"pair": pair, "metric": metric,
                       "family": "m0_exploratory_fuzzy_vs_logit"})
            cross_dataset.append(cd)
        for adj, res in zip(_holm([r["p_raw"] for r in rows_m0]), rows_m0):
            res["p_holm"] = float(adj)
        paired_tests.extend(rows_m0)
        holm_meta["m0_exploratory_fuzzy_vs_logit"] = {
            "tests": [r["pair"] for r in rows_m0],
            "n_tests": len(rows_m0), "metric": metric, "applied": True,
        }

        # ---- M0 per-dataset GAM-Logit (descriptive, no Holm) ------------
        if "FuzzyGAM" in available and "FuzzyLogit" in available:
            for ds in DATASETS:
                dsub = blocks.loc[ds]
                res = _paired(dsub["FuzzyGAM"], dsub["FuzzyLogit"], rng)
                res.update({"pair": "FuzzyGAM-FuzzyLogit", "metric": metric,
                            "unit": "fold_within_dataset", "scope": ds,
                            "ci_unit": "fold_bootstrap",
                            "family": None, "holm_applied": False,
                            "p_holm": None})
                paired_tests.append(res)

    blocks_auc = _block_frame(ok, "auc")
    models = list(blocks_auc.columns)
    stat, pval = friedmanchisquare(
        *[blocks_auc[m].values for m in models])
    ranks = blocks_auc.rank(axis=1, ascending=False).mean()
    n, k = len(blocks_auc), len(models)
    q = float(studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2.0))
    cd = q * np.sqrt(k * (k + 1) / (6.0 * n))
    rank_summary = {
        "friedman_stat": float(stat), "friedman_p": float(pval),
        "nemenyi_cd": float(cd), "n_blocks": int(n), "n_models": int(k),
        "unit": "dataset_fold_seed_averaged",
        "avg_rank": {m: float(ranks[m]) for m in models},
    }

    calibration = {m: {"brier": float(v["brier_mean"]),
                       "ece": float(v["ece_mean"]),
                       "n_runs": int(v["n_runs"])}
                   for m, v in aggregate.items()}
    convergence = {}
    for m in models:
        sweeps, epochs = [], []
        for ds in NEW_MAIN:
            for seed in SEEDS:
                for fold in FOLDS:
                    d = rows[(ds, seed, fold)].get(m) or {}
                    if d.get("n_sweeps"):
                        sweeps.append(int(d["n_sweeps"]))
                    if d.get("n_epochs"):
                        epochs.append(int(d["n_epochs"]))
        for key, arms_here in arm_rows.items():
            d = (arms_here.get(m) or {}).get(m) or {}
            if d.get("n_sweeps"):
                sweeps.append(int(d["n_sweeps"]))
            if d.get("n_epochs"):
                epochs.append(int(d["n_epochs"]))
        convergence[m] = {
            "median_epochs": float(np.median(epochs)) if epochs else None,
            "median_sweeps": float(np.median(sweeps)) if sweeps else None,
            "n_available": int(len(sweeps) or len(epochs)),
            "note": "M0 gmsc runs plus V3-A/V3-B rows; archived v2 runs did "
                    "not store iteration counts",
        }
    runtime = {ds: {} for ds in DATASETS}
    for ds in NEW_MAIN:
        for m in models:
            vals = []
            for seed in SEEDS:
                for fold in FOLDS:
                    d = rows[(ds, seed, fold)].get(m) or {}
                    if isinstance(d.get("runtime_s"), (int, float)):
                        vals.append(float(d["runtime_s"]))
            runtime[ds][m] = float(np.mean(vals)) if vals else None
    for ds in ARCHIVED_MAIN:
        for m in models:
            vals = []
            for seed in SEEDS:
                for fold in FOLDS:
                    d = (arm_rows.get((ds, seed, fold), {}).get(m) or {})
                    rec = d.get(m) or {}
                    if isinstance(rec.get("runtime_s"), (int, float)):
                        vals.append(float(rec["runtime_s"]))
            runtime[ds][m] = float(np.mean(vals)) if vals else None
    for arm in ARM_MODELS:
        for ds in DATASETS:
            for m in (arm,):
                vals = []
                for seed in SEEDS:
                    for fold in FOLDS:
                        rec = (arm_rows.get((ds, seed, fold), {})
                               .get(m, {}).get(m) or {})
                        if isinstance(rec.get("runtime_s"), (int, float)):
                            vals.append(float(rec["runtime_s"]))
                runtime.setdefault(ds, {})[m] = (float(np.mean(vals))
                                                 if vals else None)
    runtime_note = ("per-model runtime for M0 gmsc runs and all V3-A/V3-B "
                    "runs; archived M0 datasets stored only per-run totals")

    model_display = {
        "XGBoost": "HistGradientBoosting",
        "XGB_balanced": "HistGradientBoosting (balanced)",
        "LR": "Logistic Regression",
        "LR_balanced": "Logistic Regression (balanced)",
        "RF": "Random Forest",
        "RF_balanced": "Random Forest (balanced)",
        "GBDT": "Gradient Boosting",
        "DT": "Decision Tree",
        "SVM": "RBF SVM (capped)",
        "BP": "MLP (capped)",
        "KNN": "KNN (capped)",
        "LDA": "LDA",
        "AdaBoost": "AdaBoost",
        "FuzzyLogit": "Fuzzy logistic-FWE",
        "FuzzyGAM": "Fuzzy-GAM-FWE",
        "FuzzyAdaptive": "Sparse-Adaptive Fuzzy-GAM-FWE",
        "FuzzyGA2M": "Fuzzy-GA2M-FWE",
        "FuzzySynergy": "Sampling-structure Fuzzy-GAM-FWE",
        "FuzzyCost": "Cost-sensitive Fuzzy-GAM-FWE",
        "V3A": "V3-A categorical-aware FuzzyGAM",
        "V3B": "V3-B EPV-aware FuzzyGAM",
    }
    models_present = [m for m in RUN_MODELS if m in aggregate] + \
        [m for m in aggregate if m not in RUN_MODELS]

    summary = {
        "schema": "v3-summary-m1",
        "created": utc_now(),
        "config": {
            "protocol": "8:1:1 stratified, train-fold preprocessing",
            "datasets": DATASETS, "seeds": SEEDS, "folds": FOLDS,
            "models": models_present, "block": "dataset_fold",
            "average_over": "seed", "primary_metric": "auc",
            "secondary_metric": "mcc_tau",
            "primary_holm_families":
                [f"m1_{m}_primary" for m in ("auc", "mcc_tau")],
            "per_dataset_holm": "m1_<metric>_<arm>_per_dataset",
            "cross_dataset_unit": "dataset",
        },
        "datasets_loaded": list(DATASETS),
        "n_runs_expected": len(DATASETS) * len(SEEDS) * len(FOLDS),
        "n_runs_completed": int(ok[["dataset", "seed", "fold"]]
                                .drop_duplicates().shape[0]),
        "aggregate": aggregate,
        "per_dataset": per_dataset,
        "paired_tests": paired_tests,
        "cross_dataset": cross_dataset,
        "holm": holm_meta,
        "model_display": model_display,
        "ranks": rank_summary,
        "calibration": calibration,
        "convergence": convergence,
        "runtime": runtime,
        "runtime_note": runtime_note,
        "provenance": {},
    }
    return summary


# ---------------------------------------------------------------------------
# manifest / dictionary
# ---------------------------------------------------------------------------
def _pkg_version(name):
    try:
        mod = __import__(name)
        return getattr(mod, "__version__", "unknown")
    except Exception:
        return "missing"


def build_manifest(summary, run_df, pred_meta, curve_meta, abl_meta,
                   arms=None):
    src = source_hashes()
    verification = {}
    vdir = os.path.join(RES_V3, "verification")
    for name in ("preprocessing_equivalence.json", "resume_test.json",
                 "p0_summary.json", "v3_ab_verification.json"):
        p = os.path.join(vdir, name)
        if os.path.exists(p):
            try:
                verification[name] = json.load(open(p, encoding="utf-8"))
            except Exception:
                verification[name] = {"read_error": True}
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=os.path.dirname(RES_V3),
            stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        commit = "unknown"
    datasets_info = {ds: dataset_info(ds) for ds in DATASETS}
    manifest = {
        "timestamp": utc_now(),
        "git_commit": commit,
        "config_hash": file_sha256(os.path.join(
            PROJECT_ROOT, "src_v2", "config.py")),
        "source_sha256": src,
        "v3_source_sha256": __import__("arms_v3",
                                       fromlist=["arm_code_hashes"])
        .arm_code_hashes(),
        "python": sys.version,
        "platform": platform.platform(),
        "packages": {p: _pkg_version(p) for p in
                     ("numpy", "sklearn", "pandas", "scipy", "joblib",
                      "imblearn")},
        "datasets": list(DATASETS),
        "dataset_info": datasets_info,
        "seeds": SEEDS,
        "folds": FOLDS,
        "models": RUN_MODELS,
        "protocol": {
            "split": "stratified 8:1:1, 5 folds",
            "preprocessing": "train-fold imputation/winsorisation/standardisation",
            "imputation": "column mean fitted on the training fold only",
            "archived_reuse": "4 archived datasets reused read-only after "
                              "element-wise preprocessing equivalence proof",
        },
        "tasks_expected": len(DATASETS) * len(SEEDS) * len(FOLDS),
        "tasks_completed": int(summary["n_runs_completed"]),
        "tasks_missing": [],
        "arms": list(ARM_MODELS),
        "arm_tasks_expected": len(ARM_MODELS) * len(DATASETS) * len(SEEDS)
        * len(FOLDS),
        "arm_tasks_completed": int(len(arms or {}) * len(ARM_MODELS)),
        "new_main_tasks": len(NEW_MAIN) * len(SEEDS) * len(FOLDS),
        "reused_main_tasks": len(ARCHIVED_MAIN) * len(SEEDS) * len(FOLDS),
        "run_rows": int(len(run_df)),
        "ablation_value_rows": abl_meta,
        "predictions": pred_meta,
        "curves": curve_meta,
        "verification": verification,
        "artifacts": {
            "runs_csv": "runs.csv",
            "predictions": "predictions/",
            "curves": "curves/",
            "ablations": "ablations/",
            "summary": "summary.json",
            "integrity": "integrity.json",
            "arms": "arms/",
            "m0_snapshot": "m0_snapshot/",
        },
        "notes": [
            "results_v2/ is untouched; M0 archived metrics are reused only "
            "after the preprocessing-equivalence proof.",
            "V3-A/V3-B cover all 125 splits; their fingerprints include the "
            "V3 source files and field dictionary.",
            "Archived M0 runs stored test scores for fold 0 only; V3 arm "
            "scores are present for every split.",
            "XGBoost/XGB_balanced keep their historical keys but are the "
            "HistGradientBoosting implementations; see model_display.",
            "lam/tauw ablations: gmsc is recomputed under train-fold "
            "imputation; the other datasets are archived v2 rows and are "
            "marked by the protocol column.",
        ],
    }
    return manifest


DATA_DICTIONARY = """# results_v3 data dictionary (M1: M0 + V3-A/V3-B, {date})

All files are UTF-8, comma separated, no BOM, missing values are empty strings.
`results_v2/` is read-only. `results_v3/m0_snapshot/` preserves the accepted M0
delivery (runs.csv, summary.json, manifest.json, integrity.json, ablations).

## runs.csv

One row per (dataset, seed, fold, model): 125 splits x 21 models = 2625 rows.
The 19 M0 models keep their historical keys; `V3A` and `V3B` are the new arms.
`XGBoost` and `XGB_balanced` are the historical keys for the tuned
HistGradientBoosting implementation and its balanced version; the display names
are in `summary.json -> model_display` (not renamed in the data files).

| column | meaning |
|---|---|
| dataset | australian / lending / chinese / default / gmsc |
| seed, fold | split identifiers; fold 0-4 of the 8:1:1 stratified partition |
| model | stable model key (19 M0 methods + V3A/V3B) |
| family | fuzzy / tree / linear / kernel / neural / balanced |
| n_train, n_val, n_test | split sizes |
| auc | test ROC-AUC |
| ap | test average precision (empty where scores were not archived) |
| sens_05, spec_05, f1_05, mcc_05 | metrics at threshold 0.5 |
| sens_tau, spec_tau, f1_tau, mcc_tau | metrics at validation-MCC-optimal tau |
| brier, ece | test Brier score and 10-bin ECE at threshold 0.5 |
| tau | selected threshold |
| runtime_s | per-model wall-clock seconds (empty for archived M0 rows) |
| status | ok / error |
| error | error summary when status=error, otherwise empty |

The four archived datasets reuse the accepted M0 rows after the element-wise
preprocessing-equivalence proof. gmsc M0 rows were computed under the
train-fold imputation protocol. V3-A/V3-B rows were computed for all 125
splits under the same split/seed/threshold protocol.

## predictions/{dataset}__s{seed}__f{fold}.npz

All 125 splits now have `y_val`, `y_test`, `score_val__V3A`, `score_test__V3A`,
`score_val__V3B`, `score_test__V3B`. gmsc additionally has all 19 M0 models for
validation and test; archived datasets have all 19 M0 test scores at fold 0
(validation scores only for benchmarks and FuzzyCost). Archived folds != 0
therefore contain arm scores + truth but no M0 scores, as documented in
`predictions/coverage.json` (structural v2 limitation, not an error).

## curves/{model}__{dataset}__s0__f0.json

M0: gmsc, six fuzzy models. M1 adds V3A/V3B for all five datasets. `unit` is
`epoch` for linear endpoints and `sweep` for backfitting; `train_loss` /
`val_loss` are the respective objectives and `val_auc` is validation AUC after
each sweep/epoch block. Curves are learner 1 of the 10-learner ensemble.

## ablations/{k,m,Mint,lam,tauw}.csv

`k/m/Mint`: 5 datasets x seeds[0,1] x folds[0,2] x 6 values = 120 rows,
computed under the V3 protocol.

`lam/tauw`: 160 / 140 rows = 5 datasets x seeds[0,1] x folds[0,2] x
8/7 values. The gmsc subset (32/28 values) is recomputed under the train-fold
imputation protocol; the other four datasets are reused from
`results_v2/abl_lam_v2.pkl` / `abl_tauw_v2.pkl` and marked with
`protocol=archived_v2_global_impute`. The gmsc subset is marked
`protocol=trainfold_impute_v3`. The two protocols must not be pooled without
that column.

## summary.json

`aggregate` / `per_dataset` cover all 21 models. `paired_tests` are fold-level
paired Wilcoxon tests on `(dataset, fold)` blocks (seeds averaged first).
- M1 primary contrasts: `V3A-FuzzyGAM`, `V3B-FuzzyLogit` on AUC and MCC(tau*),
  with Holm applied across the two arms (`m1_<metric>_primary`).
- Per-dataset M1 tests: raw p plus Holm across the five datasets
  (`m1_<metric>_<arm>_per_dataset`); `holm_applied` records what was done.
- M0 fuzzy-vs-logit contrasts keep their exploratory family and Holm across
  five contrasts; M0 per-dataset GAM-Logit rows are descriptive (no Holm).
- The cross-dataset mean effect is bootstrapped by resampling **datasets**
  (5 units, 2000 replicates), with every leave-one-dataset-out mean and CI in
  `cross_dataset`.
`ranks` is Friedman + Nemenyi on 25 seed-averaged blocks.

## manifest.json

Environment, package versions, M0 and V3 source hashes, arm fingerprints,
counts, verification reports and archive-reuse statements.

## Provenance and limitations

* gmsc (150,000 rows, 10 features) is the only dataset with missing inputs
  (33,655 cells in MonthlyIncome / NumberOfDependents); imputation means are
  fitted on the training fold only.
* Chinese_imputed.csv was already imputed upstream; its field types are
  inferred from value semantics because the repository ships no codebook.
* The four archived M0 datasets are not rerun; only the V3-A/V3-B arms are new
  on them. gmsc M0 was rerun in M0 under train-fold imputation.
* V3-C (combination arm), effects/interactions exports and M2 mechanism
  matrices are not part of this delivery.
"""


def write_data_dictionary():
    path = os.path.join(RES_V3, "README_data_dictionary.md")
    text = DATA_DICTIONARY.replace("{date}", utc_now()[:10])
    atomic_write_bytes(path, text.encode("utf-8"))


# ---------------------------------------------------------------------------
def main():
    from integrity_v3 import run as run_integrity
    pre = run_integrity("checkpoints")
    if not pre["pass"]:
        print(json.dumps({"pass": False, "stage": "checkpoints",
                          "issues": pre["issues"][:40]},
                         indent=2, ensure_ascii=False))
        print("REFUSING TO PUBLISH: checkpoint integrity failed", flush=True)
        raise SystemExit(1)
    print(f"[export] checkpoint integrity passed "
          f"({len(pre['issues'])} issues)", flush=True)

    archived = load_archived_rows()
    new = load_new_rows()
    rows = dict(archived)
    rows.update(new)
    if len(rows) != 125:
        raise SystemExit(f"expected 125 main splits, got {len(rows)}")
    arm_rows = load_arm_rows()
    n_arm = sum(len(v) for v in arm_rows.values())
    print(f"[export] M0 splits={len(rows)} arm rows={n_arm}", flush=True)

    df = write_runs_csv(rows, arm_rows)
    pred_meta = write_predictions(rows, arm_rows)
    curve_meta = write_curves(rows, arm_rows)
    abl_meta = write_ablations()
    summary = build_summary(df, rows, arm_rows)
    summary["provenance"] = {
        "new_main": {ds: f"results_v3/main_{ds}_v3.pkl" for ds in NEW_MAIN},
        "reused_main": {ds: f"results_v2/{f}" for ds, f in
                        ARCHIVED_MAIN.items()},
        "arms": {arm: f"results_v3/arms/{arm}_v3.pkl"
                 for arm in ARM_MODELS},
        "verified_equivalence": "results_v3/verification/"
                                "preprocessing_equivalence.json",
    }
    atomic_json_dump(summary, os.path.join(RES_V3, "summary.json"))
    manifest = build_manifest(summary, df, pred_meta, curve_meta, abl_meta,
                              arm_rows)
    atomic_json_dump(manifest, os.path.join(RES_V3, "manifest.json"))
    write_data_dictionary()

    post = run_integrity("all")
    print(json.dumps({"checkpoint_pass": pre["pass"],
                      "delivery_pass": post["pass"],
                      "issues": post["issues"],
                      "warnings": post["warnings"]},
                     indent=2, ensure_ascii=False))
    if not post["pass"]:
        raise SystemExit(1)
    print(f"[export] ALL DONE: {len(df)} run rows, summary.json, "
          f"manifest.json", flush=True)


if __name__ == "__main__":
    main()
