"""125 paired runs: 5 datasets x 5 seeds x 5 folds.

Every model is evaluated at (a) the default threshold 0.5 and (b) its own
validation-MCC-optimal threshold on the SAME validation split.
"""
from __future__ import annotations

import argparse
import os
import pickle
import time
import warnings

import numpy as np
from joblib import Parallel, delayed

from config import (BENCHMARKS, DATASETS, FOLDS, METRICS, SEEDS,
                    TAU_W, COST_RATIO_FN_FP)
from data_v2 import make_splits
from fuzzy_lib_v2 import defuzzify, fwe_aggregate
from models_v2 import (FuzzyEnsemble, benchmark_factories, metrics,
                       run_benchmark, tune_threshold, ece, brier)

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results_v2")
os.makedirs(RES, exist_ok=True)


def _pack(y, score, tau, save_scores=False):
    m = metrics(y, score, 0.5)
    mt = metrics(y, score, tau)
    out = {"AUC": m["AUC"], "default": m, "tuned": mt, "val_tau": float(tau)}
    if save_scores:
        out["score_test"] = np.asarray(score).tolist()
    return out


def run_one(ds, seed, fold, save_scores=False, record_curve=False):
    t0 = time.time()
    Xtr, ytr, Xv, yv, Xte, yte, _ = list(make_splits(ds, seed))[fold]
    out = {"dataset": ds, "seed": seed, "fold": fold,
           "n_train": int(len(ytr)), "n_val": int(len(yv)),
           "n_test": int(len(yte))}

    for name in BENCHMARKS + ["LR_balanced", "RF_balanced", "XGB_balanced"]:
        fac = benchmark_factories(seed)[name]
        t_model = time.time()
        try:
            out[name] = run_benchmark(name, fac, Xtr, ytr, Xv, yv, Xte, yte,
                                      seed, save_scores=save_scores)
            out[name]["runtime_s"] = round(time.time() - t_model, 3)
        except Exception as exc:
            out[name] = {"error": str(exc)[:300],
                         "runtime_s": round(time.time() - t_model, 3)}

    # Lambda is selected once and shared by all GAM-family variants.
    t_sel = time.time()
    selector = FuzzyEnsemble(variant="gam", seed=seed * 100 + fold)
    lam = selector._select_lam(Xtr, ytr, Xv, yv)
    out["lambda_select_s"] = round(time.time() - t_sel, 3)

    variants = ["linear", "gam", "adaptive", "ga2m", "syn"]
    adaptive_ens = None  # fitted adaptive backbone, reused by ga2m (math-equivalent)
    for variant in variants:
        t_model = time.time()
        try:
            ens = FuzzyEnsemble(variant=variant, seed=seed * 100 + fold,
                                lam=lam if variant != "linear" else None,
                                record=save_scores,
                                record_curve=record_curve)
            if variant == "ga2m" and adaptive_ens is not None:
                # GA2M base learners are identical to Adaptive (same seed/lam/
                # subsets); only pairwise interactions differ. Reuse the fitted
                # backbone via deep copy to avoid a second full k-learner fit.
                ens.fit_from_backbone(adaptive_ens, Xtr, ytr, Xv, yv)
            else:
                ens.fit(Xtr, ytr, Xv, yv)
                if variant == "adaptive":
                    adaptive_ens = ens
            s_te = ens.predict_score(Xte)
            s_val = ens.predict_score(Xv)
            key = {"linear": "FuzzyLogit", "gam": "FuzzyGAM",
                   "adaptive": "FuzzyAdaptive", "ga2m": "FuzzyGA2M",
                   "syn": "FuzzySynergy"}[variant]
            out[key] = _pack(yte, s_te, ens.tau_, save_scores)
            if save_scores:
                # Full validation scores are needed for calibration/PR curves.
                out[key]["score_val"] = np.asarray(s_val).tolist()
            out[key]["runtime_s"] = round(time.time() - t_model, 3)
            out[key]["val_AUC_at_tau"] = metrics(yv, s_val, ens.tau_)["AUC"]
            out[key]["val_tau"] = float(ens.tau_)
            out[key]["kinds"] = list(ens.kinds_)
            out[key]["lambda"] = float(getattr(ens, "lam_", -1))
            out[key]["n_epochs"] = int(getattr(ens.models_[0], "epochs", 0))
            out[key]["n_sweeps"] = int(len(getattr(
                ens.models_[0], "history_", {"sweep": []}).get("sweep", [])))
            if record_curve and getattr(ens, "curve_", None):
                out[key]["curve"] = ens.curve_
            if variant == "ga2m":
                out[key]["top_pairs"] = [list(p) for p in
                                         sorted(ens.pair_counts_,
                                                key=ens.pair_counts_.get,
                                                reverse=True)[:10]]
            if variant == "syn":
                out[key]["n_linear_subsets"] = int(
                    sum(k == "linear" for k in ens.kinds_))
            if variant == "adaptive":
                # Cost-sensitive FWE shares the independently fitted adaptive
                # base learners; only the aggregation rule changes.
                t_cost = time.time()
                pv = np.stack([m.predict_fuzzy(Xv) for m in ens.models_], axis=1)
                pt = np.stack([m.predict_fuzzy(Xte) for m in ens.models_], axis=1)
                av = fwe_aggregate(pv, ens.sens_, ens.spec_, TAU_W,
                                   mode="cost", cost_ratio=COST_RATIO_FN_FP)
                at = fwe_aggregate(pt, ens.sens_, ens.spec_, TAU_W,
                                   mode="cost", cost_ratio=COST_RATIO_FN_FP)
                tau_c = tune_threshold(yv, defuzzify(av))
                cost = _pack(yte, defuzzify(at), tau_c, save_scores)
                cost["val_tau"] = float(tau_c)
                cost["runtime_s"] = round(time.time() - t_cost, 3)
                cost["n_epochs"] = int(getattr(ens.models_[0], "epochs", 0))
                cost["n_sweeps"] = int(len(getattr(
                    ens.models_[0], "history_", {"sweep": []}).get("sweep", [])))
                if save_scores:
                    cost["score_val"] = defuzzify(av).tolist()
                out["FuzzyCost"] = cost
                if save_scores:
                    out["score_val_FuzzyCost"] = defuzzify(av).tolist()
        except Exception as exc:
            out[{"linear": "FuzzyLogit", "gam": "FuzzyGAM",
                 "adaptive": "FuzzyAdaptive", "ga2m": "FuzzyGA2M",
                 "syn": "FuzzySynergy"}[variant]] = {
                     "error": str(exc)[:300],
                     "runtime_s": round(time.time() - t_model, 3)}
    out["lambda_selected"] = float(lam)
    out["runtime"] = round(time.time() - t0, 1)
    if save_scores:
        for k in list(out):
            if k.startswith("score_"):
                continue
        out["score_val_truth"] = yv.tolist()
        out["score_test_truth"] = yte.tolist()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=DATASETS)
    ap.add_argument("--seeds", nargs="*", type=int, default=SEEDS)
    ap.add_argument("--folds", nargs="*", type=int, default=FOLDS)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    tasks = [(d, s, f) for d in args.datasets for s in args.seeds for f in args.folds]
    print(f"{len(tasks)} tasks, jobs={args.jobs}", flush=True)
    res = Parallel(n_jobs=args.jobs, verbose=10, batch_size=1)(
        delayed(run_one)(d, s, f, save_scores=(f == 0))
        for d, s, f in tasks)
    name = args.out or ("main_all_v2" if len(args.datasets) > 1
                        else f"main_{args.datasets[0]}_v2")
    path = os.path.join(RES, name + ".pkl")
    with open(path, "wb") as fh:
        pickle.dump(res, fh)
    print("saved", path, flush=True)


if __name__ == "__main__":
    main()
