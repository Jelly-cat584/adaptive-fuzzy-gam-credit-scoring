"""Compute the frozen M1 gates and export a compact JSON for the Chinese memo."""
from __future__ import annotations

import json
import os
import pickle
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src_v2"))

DATASETS = ["australian", "lending", "chinese", "default", "gmsc"]
ARCH = ["australian", "lending", "chinese", "default"]
PREVIEW = {
    "australian": {"auc": -0.0045, "mcc": -0.0035},
    "lending": {"auc": 0.0000, "mcc": 0.0000},
    "chinese": {"auc": 0.0048, "mcc": 0.0093},
    "default": {"auc": 0.0010, "mcc": -0.0002},
    "gmsc": {"auc": 0.0000, "mcc": 0.0000},
}


def _load(path):
    with open(path, "rb") as fh:
        return pickle.load(fh)


def _m0(ds):
    if ds == "gmsc":
        return _load(os.path.join(ROOT, "results_v3", "main_gmsc_v3.pkl"))
    return _load(os.path.join(ROOT, "results_v2", f"main_{ds}_v2.pkl"))


def _arm(name):
    return _load(os.path.join(ROOT, "results_v3", "arms",
                              f"{name}_v3.pkl"))


def main():
    A, B = _arm("A"), _arm("B")
    out = {"per_dataset": {}, "preview_check": {}, "gates": {},
           "paired_tests": {}, "cross_dataset": [], "counts": {},
           "audit": {}}
    for ds in DATASETS:
        m0 = {(r["seed"], r["fold"]): r for r in _m0(ds)}
        rows = {}
        for arm, key, base in ((A, "V3A", "FuzzyGAM"),
                               (B, "V3B", "FuzzyLogit")):
            d_auc, d_mcc = [], []
            for r in arm:
                if r["dataset"] != ds:
                    continue
                ref = m0[(r["seed"], r["fold"])][base]
                d_auc.append(r[key]["AUC"] - ref["AUC"])
                d_mcc.append(r[key]["tuned"]["MCC"] - ref["tuned"]["MCC"])
            rows[key] = {"n": len(d_auc),
                         "d_auc": float(np.mean(d_auc)),
                         "d_mcc_tau": float(np.mean(d_mcc))}
        out["per_dataset"][ds] = rows
    # A preview vs final checkpoints
    diffs = []
    for ds in DATASETS:
        a = out["per_dataset"][ds]["V3A"]
        diffs.append({
            "dataset": ds,
            "preview_auc": PREVIEW[ds]["auc"],
            "final_auc": round(a["d_auc"], 4),
            "auc_abs_diff": abs(round(a["d_auc"], 4)
                                - PREVIEW[ds]["auc"]),
            "preview_mcc": PREVIEW[ds]["mcc"],
            "final_mcc": round(a["d_mcc_tau"], 4),
            "mcc_abs_diff": abs(round(a["d_mcc_tau"], 4)
                                - PREVIEW[ds]["mcc"]),
        })
    out["preview_check"] = {
        "items": diffs,
        "max_auc_abs_diff": max(d["auc_abs_diff"] for d in diffs),
        "max_mcc_abs_diff": max(d["mcc_abs_diff"] for d in diffs),
    }
    # Gates
    a_ch = out["per_dataset"]["chinese"]["V3A"]["d_auc"]
    a_le = out["per_dataset"]["lending"]["V3A"]["d_auc"]
    b_ch = out["per_dataset"]["chinese"]["V3B"]["d_auc"]
    b_le = out["per_dataset"]["lending"]["V3B"]["d_auc"]
    # Baseline default GAM - Logit (M0 rows, same splits)
    dm0 = _m0("default")
    gam_minus_logit = float(np.mean([
        r["FuzzyGAM"]["AUC"] - r["FuzzyLogit"]["AUC"] for r in dm0]))
    b_minus_logit = out["per_dataset"]["default"]["V3B"]["d_auc"]
    out["gates"] = {
        "A_chinese_dAUC": a_ch,
        "A_lending_dAUC": a_le,
        "A_both_reach_0.002": bool(a_ch >= 0.002 and a_le >= 0.002),
        "A_chinese_reaches_0.002": bool(a_ch >= 0.002),
        "B_lending_dAUC": b_le,
        "B_chinese_dAUC": b_ch,
        "B_lending_ge_-0.005": bool(b_le >= -0.005),
        "B_chinese_ge_-0.005": bool(b_ch >= -0.005),
        "default_GAM_minus_Logit": float(gam_minus_logit),
        "default_B_minus_Logit": float(b_minus_logit),
        "default_retained_nonlinear_gain": (
            float(b_minus_logit / gam_minus_logit)
            if abs(gam_minus_logit) > 1e-12 else None),
    }
    # Paired tests / cross-dataset from the regenerated summary
    sp = os.path.join(ROOT, "results_v3", "summary.json")
    if os.path.exists(sp):
        s = json.load(open(sp, encoding="utf-8"))
        for pair in ("V3A-FuzzyGAM", "V3B-FuzzyLogit"):
            for metric in ("auc", "mcc_tau"):
                cand = [t for t in s["paired_tests"]
                        if t["pair"] == pair and t["metric"] == metric
                        and t["scope"] == "all_datasets"]
                out["paired_tests"][f"{pair}/{metric}"] = cand[0] if cand else None
        out["cross_dataset"] = [
            t for t in s["cross_dataset"]
            if t["pair"] in ("V3A-FuzzyGAM", "V3B-FuzzyLogit")]
        out["counts"]["runs"] = s.get("n_runs_completed")
    # Migration/refit accounting
    mr = json.load(open(os.path.join(
        ROOT, "results_v3", "verification", "arms_k_migration.json"),
        encoding="utf-8"))
    out["counts"].update({
        "A_reused": mr["migrated"]["A"],
        "B_reused": mr["migrated"]["B"],
        "B_K3_refit_old_archived": len(mr["plan"]["refit_B_K3"]),
        "B_missing_at_snapshot": 36,
        "B_total_new_or_refit": 44,
        "A_total": 125, "B_total": 125,
    })
    ip = os.path.join(ROOT, "results_v3", "integrity.json")
    if os.path.exists(ip):
        integ = json.load(open(ip, encoding="utf-8"))
        out["audit"] = {
            "pass": integ.get("pass"),
            "issues": integ.get("issues", []),
            "warnings": integ.get("warnings", []),
            "checks": list((integ.get("checks") or {}).keys()),
        }
    op = os.path.join(ROOT, "results_v3", "M1_结论数据.json")
    with open(op, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False)
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
