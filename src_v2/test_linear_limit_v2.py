"""Phase-1 acceptance test: linear limit on all five real datasets.

Checks that lam=1e6 makes FuzzyAdditiveLogit agree with FuzzyLogitGD in
validation/test AUC, and that smaller lambdas produce genuinely different
(non-frozen) outputs on Lending Club.
"""
from __future__ import annotations

import json
import os
import warnings

import numpy as np
from scipy.linalg import LinAlgWarning
from sklearn.metrics import roc_auc_score

from config import DATASETS, LAM_LINEAR_LIMIT
from data_v2 import make_splits
from fuzzy_lib_v2 import (FuzzyAdditiveLogit, FuzzyLogitGD, fuzzify_labels,
                          defuzzify)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results_v2", "unit_linear_limit.json")


def auc(y, m, X):
    return float(roc_auc_score(y, defuzzify(m.predict_fuzzy(X))))


def main():
    rows = []
    for ds in DATASETS:
        Xtr, ytr, Xv, yv, Xte, yte, _ = list(make_splits(ds, 0))[0]
        rng = np.random.default_rng(0)
        yf = fuzzify_labels(ytr, rng=rng)
        lin = FuzzyLogitGD(epochs=400, seed=0).fit(Xtr, yf)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", LinAlgWarning)
            gam = FuzzyAdditiveLogit(lam=LAM_LINEAR_LIMIT, n_sweeps=25).fit(Xtr, yf)
        warns = sum(issubclass(w.category, LinAlgWarning) for w in caught)
        row = {
            "dataset": ds, "n_train": int(len(ytr)),
            "lin_val": auc(yv, lin, Xv), "gam_val": auc(yv, gam, Xv),
            "lin_test": auc(yte, lin, Xte), "gam_test": auc(yte, gam, Xte),
            "linalg_warnings": warns,
            "ill_conditioned_fallbacks": int(gam.n_ill_conditioned_),
        }
        row["delta_val"] = row["gam_val"] - row["lin_val"]
        row["delta_test"] = row["gam_test"] - row["lin_test"]
        row["pass"] = (abs(row["delta_val"]) < 0.02 and
                       abs(row["delta_test"]) < 0.02 and warns == 0 and
                       gam.n_ill_conditioned_ == 0)
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)

    # Lending Club: different lambda values must not give a frozen score.
    Xtr, ytr, Xv, yv, Xte, yte, _ = list(make_splits("lending", 0))[0]
    yf = fuzzify_labels(ytr, rng=np.random.default_rng(0))
    scores, aucs = [], []
    for lam in (0.03, 0.3, 3.0, 30.0, LAM_LINEAR_LIMIT):
        m = FuzzyAdditiveLogit(lam=lam, n_sweeps=20).fit(Xtr, yf)
        s = defuzzify(m.predict_fuzzy(Xte))
        scores.append(s)
        aucs.append(float(roc_auc_score(yte, s)))
    spread = float(np.mean([np.mean(np.abs(s - scores[0])) for s in scores[1:]]))
    non_frozen = bool(spread > 1e-5 and np.std(aucs) > 1e-5)
    summary = {"rows": rows, "lending_lambda_aucs": aucs,
               "lending_score_spread": spread, "lending_non_frozen": non_frozen,
               "all_pass": all(r["pass"] for r in rows) and non_frozen}
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    print("SUMMARY", json.dumps(summary, ensure_ascii=False), flush=True)
    if not summary["all_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
