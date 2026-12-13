"""Derive every number used by the paper from audited experiment files.

Inputs (read only)
------------------
results_v3/runs.csv           21 models x 125 splits
results_v3/summary.json       paired tests, ranks, cross-dataset bootstrap
results_v3/M1_结论数据.json    A/B arm gates
results_v3/arms/*.pkl         B-arm complexity selection
results_v3/curves/*.json      training / backfitting logs
results_v3/ablations/*.csv    k, m, M, lambda, tau_w sweeps
calibration_m1/*.csv|json     post-hoc calibration (125 splits + 45 matched)
dim_reduction/results/*       four-variable compression (independent protocol)

Output: paper_v4/data/derived.json
"""
from __future__ import annotations

import json
import os
import pickle
import sys
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
V3 = os.path.join(ROOT, "results_v3")
CAL = os.path.join(ROOT, "calibration_m1")
OUT = os.path.join(ROOT, "paper_v4", "data")
os.makedirs(OUT, exist_ok=True)

DATASETS = ["australian", "lending", "chinese", "default", "gmsc"]
DS_LABEL = {"australian": "Australian", "lending": "Lending",
            "chinese": "Chinese", "default": "Default", "gmsc": "GMSC"}
METRICS = ["auc", "f1_05", "mcc_05", "f1_tau", "mcc_tau", "sens_tau",
           "spec_tau", "brier", "ece", "ap"]
CAL_METRICS = ["auc", "brier", "ece10", "ece20", "log_loss"]
CAL_METHODS = ["raw", "offset", "platt", "logit_scale", "isotonic",
               "fwe_piecewise"]


def jload(p):
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def boot_ci(x, rng, n=4000):
    x = np.asarray(x, float)
    idx = rng.integers(0, len(x), size=(n, len(x)))
    m = x[idx].mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def holm(pvals):
    order = np.argsort(pvals)
    m = len(pvals)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * pvals[i])
        adj[i] = min(run, 1.0)
    return adj


def main():
    runs = pd.read_csv(os.path.join(V3, "runs.csv"))
    summary = jload(os.path.join(V3, "summary.json"))
    m1 = jload(os.path.join(V3, "M1_结论数据.json"))
    integrity = jload(os.path.join(V3, "integrity.json"))

    assert len(runs) == 2625 and runs["status"].eq("ok").all()
    assert runs["model"].nunique() == 21

    # ---------------------------------------------------------------- datasets
    sys.path.insert(0, os.path.join(ROOT, "src_v2"))
    from data_v2 import load_raw, make_splits  # noqa: E402
    from field_dictionary_v3 import dataset_spec  # noqa: E402

    datasets = {}
    epv = {}
    cat_params = {}
    for ds in DATASETS:
        X, y, cols = load_raw(ds)
        g = runs[runs.dataset == ds]
        row = g.iloc[0]
        datasets[ds] = {
            "n": int(len(y)), "d": int(len(cols)),
            "pos": float(np.mean(y)),
            "ir": float((len(y) - y.sum()) / max(1, y.sum())),
            "n_train": int(row["n_train"]), "n_val": int(row["n_val"]),
            "n_test": int(row["n_test"]),
            "missing": 33655 if ds == "gmsc" else 0,
        }
        Xtr, ytr, *_ = list(make_splits(ds, 0))[0]
        E = int(ytr.sum())
        dnum = int(sum(len(np.unique(Xtr[:, j])) > 5
                       for j in range(Xtr.shape[1])))
        epv[ds] = {"E": E, "d": dnum, "total_cap": E // 10,
                   "per_cap": E // (10 * max(1, dnum))}
        spec = dataset_spec(ds)
        kept = 0
        for j in spec["categorical_idx"]:
            _, cnt = np.unique(Xtr[:, j], return_counts=True)
            kept += int((cnt >= 20).sum())
        cat_params[ds] = {"n_nominal": len(spec["categorical_idx"]),
                          "kept_levels": kept}

    # ----------------------------------------------------------- main metrics
    per_dataset, aggregate = {}, {}
    for ds, g in runs.groupby("dataset"):
        per_dataset[ds] = {}
        for m, h in g.groupby("model"):
            per_dataset[ds][m] = {
                "n": int(len(h)),
                **{f"{x}_mean": float(h[x].mean()) for x in METRICS},
                **{f"{x}_sd": float(h[x].std(ddof=1)) for x in METRICS},
            }
    for m, h in runs.groupby("model"):
        aggregate[m] = {
            "n": int(len(h)),
            **{f"{x}_mean": float(h[x].mean()) for x in METRICS},
            **{f"{x}_sd": float(h[x].std(ddof=1)) for x in METRICS},
        }

    # best / second best per metric (computed on unrounded values)
    def rank_col(table, metric, higher=True):
        items = [(m, table[m][metric]) for m in table]
        items.sort(key=lambda t: -t[1] if higher else t[1])
        return [m for m, _ in items]

    best = {}
    for ds in DATASETS:
        best[ds] = {}
        for metric, higher in (("auc", True), ("f1_05", True), ("mcc_05", True),
                               ("mcc_tau", True), ("ece", False),
                               ("brier", False)):
            order = rank_col(per_dataset[ds], f"{metric}_mean", higher)
            best[ds][metric] = {"first": order[0], "second": order[1]}
    best["aggregate"] = {}
    for metric, higher in (("auc", True), ("f1_05", True), ("mcc_05", True),
                           ("mcc_tau", True), ("ece", False), ("brier", False)):
        order = rank_col(aggregate, f"{metric}_mean", higher)
        best["aggregate"][metric] = {"first": order[0], "second": order[1]}

    # ------------------------------------------------------------ pair deltas
    piv_auc = runs.pivot_table(index=["dataset", "seed", "fold"],
                               columns="model", values="auc")
    piv_mcc = runs.pivot_table(index=["dataset", "seed", "fold"],
                               columns="model", values="mcc_tau")
    rng = np.random.default_rng(20261212)
    deltas = {}
    for ds in DATASETS:
        deltas[ds] = {}
        for a, b in (("FuzzyGAM", "FuzzyLogit"), ("V3B", "FuzzyLogit"),
                     ("V3A", "FuzzyGAM")):
            da = (piv_auc.loc[ds, a] - piv_auc.loc[ds, b]).to_numpy()
            dm = (piv_mcc.loc[ds, a] - piv_mcc.loc[ds, b]).to_numpy()
            deltas[ds][f"{a}-{b}"] = {
                "auc_mean": float(da.mean()), "auc_ci": boot_ci(da, rng),
                "mcc_mean": float(dm.mean()), "mcc_ci": boot_ci(dm, rng),
                "win": int((da > 0).sum()), "loss": int((da < 0).sum()),
                "tie": int((da == 0).sum()), "n": int(len(da)),
            }

    # ---------------------------------------------- recomputed fold-level tests
    def fold_test(a, b, metric="auc"):
        piv = runs.pivot_table(index=["dataset", "seed", "fold"],
                               columns="model", values=metric)
        blocks = []
        for ds in DATASETS:
            d = (piv.loc[ds, a] - piv.loc[ds, b]).groupby(level="fold").mean()
            blocks.append(d.to_numpy())
        blocks = np.concatenate(blocks)
        return {"pair": f"{a}-{b}", "metric": metric,
                "mean": float(blocks.mean()), "n": int(len(blocks)),
                "p_raw": float(wilcoxon(blocks).pvalue),
                "ci": boot_ci(blocks, rng)}

    # ------------------------------------------------------- calibration tables
    full = pd.read_csv(os.path.join(CAL, "full_125.csv"))
    matched = pd.read_csv(os.path.join(CAL, "matched_45.csv"))
    per_ds_cal = pd.read_csv(os.path.join(CAL, "per_dataset.csv"))
    cal_runs = pd.read_csv(os.path.join(CAL, "runs.csv"))
    paired_cal = pd.read_csv(os.path.join(CAL, "paired.csv"))

    cal_full = {}
    for m, g in full.groupby("model"):
        cal_full[m] = {}
        for _, r in g.iterrows():
            cal_full[m][r["method"]] = {
                k: float(r[k]) for k in CAL_METRICS}

    cal_matched = {}
    for m, g in matched.groupby("model"):
        cal_matched[m] = {r["method"]: {k: float(r[k]) for k in CAL_METRICS}
                          for _, r in g.iterrows()}

    cal_ds = {}
    for (ds, m, meth), g in per_ds_cal.groupby(["dataset", "model", "method"]):
        cal_ds.setdefault(ds, {}).setdefault(m, {})[meth] = {
            k: float(g[k].iloc[0]) for k in CAL_METRICS}

    # per-dataset improvement for V3B Platt
    imp = {}
    for ds in DATASETS:
        raw = cal_ds[ds]["V3B"]["raw"]
        pl = cal_ds[ds]["V3B"]["platt"]
        imp[ds] = {k: 100 * (1 - pl[k] / raw[k]) for k in
                   ("ece10", "brier", "log_loss")}
    raw_all = cal_full["V3B"]["raw"]
    pl_all = cal_full["V3B"]["platt"]
    imp["overall"] = {k: 100 * (1 - pl_all[k] / raw_all[k])
                      for k in ("ece10", "brier", "log_loss")}

    # matched-45 relative improvement of V3B Platt vs other models under Platt
    rel = {}
    ece_base = cal_matched["V3B"]["platt"]["ece10"]
    for m in ("LR", "RF", "GBDT", "V3A"):
        rel[m] = 100 * (1 - ece_base / cal_matched[m]["platt"]["ece10"])

    # per-dataset best (model, calibrator) on the 45 matched splits
    matched_best = {}
    for ds in DATASETS:
        sub = cal_runs[(cal_runs.dataset == ds) & (cal_runs.fold == 0)]
        g = sub.groupby(["model", "method"])["ece10"].mean().sort_values()
        matched_best[ds] = [{"model": k[0], "method": k[1], "ece": float(v)}
                            for k, v in g.head(3).items()]

    # calibration paired results (V3B)
    cal_paired = []
    for _, r in paired_cal.iterrows():
        cal_paired.append({k: (r[k] if not isinstance(r[k], (np.floating,))
                              else float(r[k])) for k in paired_cal.columns})


    # Platt vs raw paired test recomputed on the 25 dataset x fold blocks
    v3b_runs = cal_runs[cal_runs.model == "V3B"]
    extra = []
    for metric in ("ece10", "brier", "log_loss"):
        piv = v3b_runs.pivot_table(index=["dataset", "seed", "fold"],
                                   columns="method", values=metric)
        blocks = []
        for ds in DATASETS:
            blocks.append((piv.loc[ds, "platt"] - piv.loc[ds, "raw"])
                          .groupby(level="fold").mean().to_numpy())
        blocks = np.concatenate(blocks)
        lo, hi = boot_ci(blocks, rng)
        extra.append({"metric": metric, "method": "platt", "reference": "raw",
                      "mean_delta": float(blocks.mean()),
                      "ci_low": lo,
                      "ci_high": hi,
                      "improved_blocks": int((blocks < 0).sum()),
                      "n": int(len(blocks)),
                      "p_raw": float(wilcoxon(blocks).pvalue)})

    # reproducibility: re-apply fitted calibrators and compare with runs.csv
    import pymupdf  # noqa: F401  (keep import cost out of the audit path)
    repro = check_reproduction(ROOT, cal_runs)

    # --------------------------------------------------------------- ablations
    ablations = {}
    for fname, param, ref in (("k.csv", "k", 10.0), ("m.csv", "m", 0.2),
                              ("Mint.csv", "M", 6.0)):
        d = pd.read_csv(os.path.join(V3, "ablations", fname))
        out = {}
        for ds, g in d.groupby("dataset"):
            base = float(g.loc[g.param_value == ref, "auc"].mean())
            out[ds] = []
            for val, h in g.groupby("param_value"):
                out[ds].append({
                    "value": float(val),
                    "auc_mean": float(h["auc"].mean()),
                    "auc_se": float(h["auc"].std(ddof=1) / np.sqrt(len(h))),
                    "n": int(len(h)),
                    "delta": float(h["auc"].mean() - base),
                })
        ablations[param] = {"reference": ref, "data": out,
                            "n_per_point": int(
                                d.groupby(["dataset", "param_value"]).size().iloc[0])}
    for fname, param in (("lam.csv", "lam"), ("tauw.csv", "tauw")):
        d = pd.read_csv(os.path.join(V3, "ablations", fname))
        out = {}
        for ds, g in d.groupby("dataset"):
            out[ds] = []
            for val, h in g.groupby("param_value"):
                out[ds].append({
                    "value": float(val),
                    "auc_mean": float(h["auc"].mean()),
                    "auc_se": float(h["auc"].std(ddof=1) / np.sqrt(len(h))),
                    "n": int(len(h)),
                })
        ablations[param] = {"data": out}

    # -------------------------------------------------------- structure choice
    b_arm = pickle.load(open(os.path.join(V3, "arms", "B_v3.pkl"), "rb"))
    comp = defaultdict(Counter)
    struct_detail = []
    for r in b_arm:
        ac = r["arm_config"]
        k = 0 if ac["kind"] == "linear" else int(ac["selected_K"])
        comp[r["dataset"]][k] += 1
        struct_detail.append({
            "dataset": r["dataset"], "seed": int(r["seed"]),
            "fold": int(r["fold"]), "K": k,
            "val_auc": float(ac.get("val_auc", float("nan"))),
            "total_rank": int(ac.get("total_rank", 0)),
            "E": epv[r["dataset"]]["E"],
            "auc": float(r["V3B"]["AUC"]),
        })
    complexity = {ds: {"linear": comp[ds][0], "k3": comp[ds][3],
                       "k5": comp[ds][5]} for ds in DATASETS}
    complexity["total"] = {k: sum(complexity[ds][k] for ds in DATASETS)
                           for k in ("linear", "k3", "k5")}

    # -------------------------------------------------------------- compression
    dim = jload(os.path.join(ROOT, "dim_reduction", "results", "summary.json"))
    compression = {"equal_weight": dim["equal_weight"], "per_dataset": {}}
    for ds in DATASETS:
        compression["per_dataset"][ds] = {
            m: {"auc": dim["summary"][f"{ds}_{m}"]["auc_mean"],
                "ap": dim["summary"][f"{ds}_{m}"]["ap_mean"],
                "mcc_tau": dim["summary"][f"{ds}_{m}"]["mcc_tau_mean"]}
            for m in "ABC"}
    fa = jload(os.path.join(ROOT, "dim_reduction", "round3", "results",
                            "ablation_summary.json"))
    compression["field_ablation"] = fa["summary"]

    # ------------------------------------------------------------------ curves
    curves = {}
    cdir = os.path.join(V3, "curves")
    for fn in sorted(os.listdir(cdir)):
        if fn.endswith(".json") and fn != "coverage.json":
            curves[fn[:-5]] = jload(os.path.join(cdir, fn))
    curves_coverage = jload(os.path.join(cdir, "coverage.json"))

    # --------------------------------------------------------------- effects
    effects = {}
    for ds in ("default", "gmsc"):
        p = os.path.join(ROOT, "results_v2", f"interpret_{ds}.pkl")
        if not os.path.exists(p):
            continue
        d = pickle.load(open(p, "rb"))
        feats = d["features"]
        impv = d["importance"]
        order = np.argsort(impv)[::-1][:4]
        effects[ds] = {
            "model": "FuzzyGAM",
            "auc": float(d["auc"]),
            "features": [feats[i] for i in order],
            "importance": [float(impv[i]) for i in order],
            "curves": {feats[i]: {k: np.asarray(d["curves"][str(i)][k]).tolist()
                                  for k in ("grid", "pV", "pL", "pR")}
                       for i in order if str(i) in d["curves"]},
        }

    # ------------------------------------------------------------------- ranks
    ranks = summary["ranks"]

    derived = {
        "meta": {
            "n_runs": int(len(runs)), "n_splits": 125, "n_models": 21,
            "n_cal_methods": len(CAL_METHODS), "n_matched": 45,
            "integrity_pass": bool(integrity["pass"]),
            "integrity_issues": integrity["issues"],
            "integrity_warnings": integrity["warnings"],
            "created": summary["created"],
        },
        "datasets": datasets, "epv": epv, "cat_params": cat_params,
        "per_dataset": per_dataset, "aggregate": aggregate, "best": best,
        "deltas": deltas,
        "tests": {
            "V3B-FuzzyLogit-auc": fold_test("V3B", "FuzzyLogit", "auc"),
            "V3B-FuzzyLogit-mcc_tau": fold_test("V3B", "FuzzyLogit", "mcc_tau"),
            "V3A-FuzzyGAM-auc": fold_test("V3A", "FuzzyGAM", "auc"),
            "V3A-FuzzyGAM-mcc_tau": fold_test("V3A", "FuzzyGAM", "mcc_tau"),
            "FuzzySynergy-V3B-f1_05": fold_test("FuzzySynergy", "V3B", "f1_05"),
            "FuzzySynergy-V3B-mcc_05": fold_test("FuzzySynergy", "V3B", "mcc_05"),
            "FuzzySynergy-FuzzyLogit-f1_05": fold_test(
                "FuzzySynergy", "FuzzyLogit", "f1_05"),
            "FuzzySynergy-FuzzyLogit-mcc_05": fold_test(
                "FuzzySynergy", "FuzzyLogit", "mcc_05"),
            "FuzzySynergy-RF_balanced-f1_05": fold_test(
                "FuzzySynergy", "RF_balanced", "f1_05"),
        },
        "paired_summary": summary["paired_tests"],
        "cross_dataset": summary["cross_dataset"],
        "ranks": ranks,
        "calibration": {
            "full": cal_full, "matched": cal_matched, "per_dataset": cal_ds,
            "improvement": imp, "relative": rel, "best_matched": matched_best,
            "paired": cal_paired, "paired_extra": extra, "repro": repro,
            "methods": CAL_METHODS,
        },
        "complexity": complexity, "structure": struct_detail,
        "ablations": ablations, "curves": curves,
        "curves_coverage": curves_coverage, "effects": effects,
        "compression": compression,
    }
    with open(os.path.join(OUT, "derived.json"), "w", encoding="utf-8") as fh:
        json.dump(derived, fh, ensure_ascii=False, indent=1)

    print("runs", len(runs), "splits", runs.groupby(
        ["dataset", "seed", "fold"]).ngroups, "models", runs.model.nunique())
    print("V3B platt ECE", round(pl_all["ece10"], 5),
          "raw", round(raw_all["ece10"], 5),
          "reduction", round(imp["overall"]["ece10"], 2))
    print("matched V3B", round(ece_base, 5), "LR", round(
        cal_matched["LR"]["platt"]["ece10"], 5),
        "RF", round(cal_matched["RF"]["platt"]["ece10"], 5),
        "GBDT", round(cal_matched["GBDT"]["platt"]["ece10"], 5))
    print("repro max abs diff", repro["max_abs_diff"])
    print("complexity", complexity["total"])


def check_reproduction(root, cal_runs):
    """Re-apply the fitted calibrators to the archived scores."""
    from scipy.special import expit, logit

    calib = jload(os.path.join(CAL, "calibrators.json"))
    pred_dir = os.path.join(V3, "predictions")
    eps = 1e-12
    diffs = []
    for key, models in calib.items():
        ds, s, f = key.split("__")
        z = np.load(os.path.join(pred_dir, f"{key}.npz"))
        y = z["y_test"]
        for model, methods in models.items():
            if f"score_test__{model}" not in z.files:
                continue
            p = z[f"score_test__{model}"]
            for meth, par in methods.items():
                if meth == "raw":
                    q = p
                elif meth == "offset":
                    q = expit(logit(np.clip(p, eps, 1 - eps)) + par["intercept"])
                elif meth == "isotonic":
                    q = np.interp(p, par["x"], par["y"])
                elif meth == "platt":
                    c = par["coef"]
                    q = expit(c[0] + c[1] * p)
                elif meth == "logit_scale":
                    c = par["coef"]
                    q = expit(c[0] + c[1] * logit(np.clip(p, eps, 1 - eps)))
                elif meth == "fwe_piecewise":
                    c = par["coef"]
                    x = logit(np.clip(p, eps, 1 - eps))
                    lo, hi = logit([0.4, 0.6])
                    q = expit(c[0] + c[1] * np.minimum(x - lo, 0)
                              + c[2] * np.clip(x, lo, hi)
                              + c[3] * np.maximum(x - hi, 0))
                else:
                    continue
                idx = np.searchsorted(np.linspace(0, 1, 11)[1:-1], q, side="right")
                e = np.abs(np.bincount(idx, weights=y - q)).sum() / len(y)
                ref = cal_runs[(cal_runs.dataset == ds) & (cal_runs.seed == int(s[1:]))
                               & (cal_runs.fold == int(f[1:]))
                               & (cal_runs.model == model)
                               & (cal_runs.method == meth)]
                if len(ref):
                    diffs.append(abs(e - float(ref["ece10"].iloc[0])))
    return {"n_checked": len(diffs),
            "max_abs_diff": float(max(diffs)) if diffs else None,
            "median_abs_diff": float(np.median(diffs)) if diffs else None}


if __name__ == "__main__":
    main()
