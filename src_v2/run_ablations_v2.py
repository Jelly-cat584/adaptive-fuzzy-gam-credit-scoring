"""Controlled ablations: k, m, tau_w, lambda, interaction count M."""
from __future__ import annotations

import argparse
import os
import pickle
import warnings

import numpy as np
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score

from config import ABLATION, ABLATION_FILES, DATASETS, FOLDS, SEEDS
from data_v2 import make_splits
from fuzzy_lib_v2 import (FuzzyAdditiveLogit, defuzzify, fuzzify_labels,
                          fwe_aggregate)
from models_v2 import FuzzyEnsemble, metrics, tune_threshold

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results_v2")
os.makedirs(RES, exist_ok=True)


def _split(ds, seed, fold):
    return list(make_splits(ds, seed))[fold]


def ab_k(ds, seed, fold, values=None):
    Xtr, ytr, Xv, yv, Xte, yte, _ = _split(ds, seed, fold)
    out = {}
    for k in values or ABLATION["k"]:
        m = FuzzyEnsemble("gam", k=int(k), seed=seed * 10 + fold).fit(
            Xtr, ytr, Xv, yv)
        out[int(k)] = m.evaluate(Xte, yte)
    return {"mode": "k", "dataset": ds, "seed": seed, "fold": fold, "out": out}


def ab_m(ds, seed, fold, values=None):
    Xtr, ytr, Xv, yv, Xte, yte, _ = _split(ds, seed, fold)
    out = {}
    for mv in values or ABLATION["m"]:
        m = FuzzyEnsemble("gam", k=8, seed=seed * 10 + fold, m=float(mv)).fit(
            Xtr, ytr, Xv, yv)
        out[float(mv)] = m.evaluate(Xte, yte)
    return {"mode": "m", "dataset": ds, "seed": seed, "fold": fold, "out": out}


def ab_tauw(ds, seed, fold, values=None):
    Xtr, ytr, Xv, yv, Xte, yte, _ = _split(ds, seed, fold)
    m = FuzzyEnsemble("gam", k=8, seed=seed * 10 + fold).fit(Xtr, ytr, Xv, yv)
    pv = np.stack([mm.predict_fuzzy(Xv) for mm in m.models_], axis=1)
    pt = np.stack([mm.predict_fuzzy(Xte) for mm in m.models_], axis=1)
    out = {}
    for tw in values or ABLATION["tauw"]:
        av = fwe_aggregate(pv, m.sens_, m.spec_, float(tw))
        at = fwe_aggregate(pt, m.sens_, m.spec_, float(tw))
        tau = tune_threshold(yv, defuzzify(av))
        out[float(tw)] = metrics(yte, defuzzify(at), tau)
    return {"mode": "tauw", "dataset": ds, "seed": seed, "fold": fold,
            "out": out}


def ab_lam(ds, seed, fold, values=None):
    Xtr, ytr, Xv, yv, Xte, yte, _ = _split(ds, seed, fold)
    yf = fuzzify_labels(ytr, rng=np.random.default_rng(seed))
    out = {}
    for lam in values or ABLATION["lam"]:
        m = FuzzyAdditiveLogit(lam=float(lam), n_sweeps=20).fit(Xtr, yf)
        st = defuzzify(m.predict_fuzzy(Xte))
        sv = defuzzify(m.predict_fuzzy(Xv))
        out[float(lam)] = metrics(yte, st, 0.5)
        out[float(lam)]["val_AUC"] = roc_auc_score(yv, sv)
    return {"mode": "lam", "dataset": ds, "seed": seed, "fold": fold,
            "out": out}


def ab_M(ds, seed, fold, values=None):
    Xtr, ytr, Xv, yv, Xte, yte, _ = _split(ds, seed, fold)
    out = {}
    for mv in values or ABLATION["M"]:
        m = FuzzyEnsemble("ga2m", k=8, seed=seed * 10 + fold,
                          top_m=int(mv)).fit(Xtr, ytr, Xv, yv)
        out[int(mv)] = m.evaluate(Xte, yte)
    return {"mode": "M", "dataset": ds, "seed": seed, "fold": fold,
            "out": out}


MODES = {"k": ab_k, "m": ab_m, "tauw": ab_tauw, "lam": ab_lam, "M": ab_M}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=list(MODES))
    ap.add_argument("--datasets", nargs="*", default=DATASETS)
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1])
    ap.add_argument("--folds", nargs="*", type=int, default=[0, 2])
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()
    tasks = [(d, s, f) for d in args.datasets for s in args.seeds
             for f in args.folds]
    print(f"{args.mode}: {len(tasks)} tasks, jobs={args.jobs}", flush=True)
    res = Parallel(n_jobs=args.jobs, verbose=5, batch_size=1)(
        delayed(MODES[args.mode])(d, s, f) for d, s, f in tasks)
    path = os.path.join(RES, ABLATION_FILES[args.mode])
    with open(path, "wb") as fh:
        pickle.dump(res, fh)
    print("saved", path, flush=True)


if __name__ == "__main__":
    main()
