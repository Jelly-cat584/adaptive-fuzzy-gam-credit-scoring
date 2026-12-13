"""Acceptance tests for V3-A / V3-B (prereg v3 §2-§4).

Writes ``results_v3/verification/v3_ab_verification.json`` and exits non-zero
on failure.  Read-only with respect to the arm checkpoints.
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src_v2")
sys.path.insert(0, SRC)

from config import LOW_CARD_MAX_UNIQUE  # noqa: E402
from data_v2 import make_splits  # noqa: E402
from field_dictionary_v3 import (categorical_indices,  # noqa: E402
                                 dataset_spec, validate_field_dictionary)
from fuzzy_lib_v2 import defuzzify, fuzzify_labels  # noqa: E402
from models_v2 import FuzzyEnsemble  # noqa: E402
from v3_lib import (FuzzyAdditiveLogitV3B, FuzzyEnsembleV3,  # noqa: E402
                    select_v3b, smote_dsr_safe, v3b_rank_plan)

REP = os.path.join(ROOT, "results_v3", "verification",
                   "v3_ab_verification.json")


class Checks:
    def __init__(self):
        self.items = {}
        self.issues = []

    def add(self, name, ok, detail=None):
        self.items[name] = {"pass": bool(ok)}
        if detail is not None:
            self.items[name]["detail"] = detail
        if not ok:
            self.issues.append(name)
        print(f"  {'PASS' if ok else 'FAIL'} {name}", flush=True)


def main():
    t0 = time.time()
    c = Checks()
    print("[v3-verify] field dictionary", flush=True)
    for ds in ("australian", "lending", "chinese", "default", "gmsc"):
        r = validate_field_dictionary(ds)
        c.add(f"field_dictionary_{ds}", r["pass"],
              {"nominal": dataset_spec(ds)["categorical_names"],
               "source": r["source"]})

    print("[v3-verify] categorical SMOTE legality", flush=True)
    from data_v2 import load_raw
    Xc, yc, _ = load_raw("chinese", global_impute=False)
    cats = categorical_indices("chinese")
    sets = smote_dsr_safe(Xc[:3000], yc[:3000], 4,
                          np.random.default_rng(0), cats)
    legal = True
    for Xs, ys in sets:
        for j in cats:
            if not set(np.unique(Xs[:, j])).issubset(
                    set(np.unique(Xc[:3000, j]))):
                legal = False
    c.add("smote_categories_legal", legal,
          {"n_sets": len(sets), "categorical_idx": cats})

    print("[v3-verify] V3-A category basis", flush=True)
    Xtr, ytr, Xv, yv, Xte, yte, _ = list(make_splits("chinese", 0))[0]
    ens_a = FuzzyEnsembleV3("A", k=2, seed=0,
                            categorical_idx=cats).fit(Xtr, ytr, Xv, yv)
    m0 = ens_a.models_[0]
    cat_pos = [p for p, j in enumerate(m0.raw_idx_) if j in cats]
    c.add("v3a_category_kinds",
          all(m0.kind_[p] == "category" for p in cat_pos),
          {"positions": cat_pos, "kinds": [m0.kind_[p] for p in cat_pos]})
    Xu = Xte[:5].copy()
    Xu[:, cats[0]] = 9999.0
    blocks = m0._transform(Xu)
    zero_unknown = all(np.all(np.abs(blocks[p]) < 1e-12) for p in cat_pos[:1])
    c.add("v3a_unseen_category_zero_effect", zero_unknown,
          {"feature": int(cats[0])})
    Btr = m0._transform(Xtr)
    centered = all(float(np.max(np.abs(Btr[p].mean(axis=0)))) < 1e-8
                   for p in cat_pos)
    c.add("v3a_train_centered", centered)
    c.add("v3a_predict_finite",
          bool(np.all(np.isfinite(ens_a.predict_score(Xte)))))

    print("[v3-verify] V3-A no-category control", flush=True)
    Xtr, ytr, Xv, yv, Xte, yte, _ = list(make_splits("australian", 0))[0]
    sel = FuzzyEnsemble("gam", k=3, seed=7)
    lam = sel._select_lam(Xtr, ytr, Xv, yv)
    a = FuzzyEnsemble("gam", k=3, seed=7, lam=lam).fit(Xtr, ytr, Xv, yv)
    b = FuzzyEnsembleV3("A", k=3, seed=7, categorical_idx=()).fit(
        Xtr, ytr, Xv, yv)
    same = np.array_equal(a.predict_score(Xte), b.predict_score(Xte))
    c.add("v3a_no_cat_equals_fuzzygam", same,
          {"max_abs_diff": float(np.max(np.abs(
              a.predict_score(Xte) - b.predict_score(Xte))))})

    print("[v3-verify] V3-B exact-linear endpoint", flush=True)
    a = FuzzyEnsemble("linear", seed=123).fit(Xtr, ytr, Xv, yv)
    b = FuzzyEnsembleV3("B", seed=123, exact_linear=True).fit(
        Xtr, ytr, Xv, yv)
    same = np.array_equal(a.predict_score(Xte), b.predict_score(Xte))
    c.add("v3b_linear_endpoint_equals_fuzzylogit", same,
          {"max_abs_diff": float(np.max(np.abs(
              a.predict_score(Xte) - b.predict_score(Xte))))})

    print("[v3-verify] V3-B basis properties (default fold)", flush=True)
    Xtr, ytr, Xv, yv, Xte, yte, _ = list(make_splits("default", 0))[0]
    K = 5
    plan = v3b_rank_plan(Xtr, ytr, K)
    full_budget = max(plan["budgets"])
    caps = plan["budgets"][full_budget]
    mdl = FuzzyAdditiveLogitV3B(n_knots=K, lam=1.0, n_sweeps=3,
                                rank_caps=caps).fit(
        Xtr, fuzzify_labels(ytr, rng=np.random.default_rng(0)))
    blocks = mdl._blocks_train_
    orth, ranks_ok = 0, 0
    for pos, j in enumerate(mdl.raw_idx_):
        B = blocks[pos]
        if B.shape[1] > 2:
            A = np.column_stack([B[:, 0], B[:, 1]])
            Q = B[:, 2:]
            if np.allclose(Q.T @ A, 0, atol=1e-7):
                orth += 1
            if Q.shape[1] == caps.get(j, 0):
                ranks_ok += 1
    n_numeric = sum(1 for B in blocks if B.shape[1] > 2)
    c.add("v3b_orthogonal_to_linear", orth == n_numeric,
          {"numeric_blocks": n_numeric, "orthogonal": orth})
    c.add("v3b_rank_caps_respected", ranks_ok == n_numeric,
          {"per_feature_cap": plan["per_feature_cap"],
           "total_rank": int(sum(caps.values())),
           "total_cap": plan["total_cap"]})
    c.add("v3b_total_cap_within_epv",
          sum(caps.values()) <= plan["total_cap"],
          {"total_rank": int(sum(caps.values())),
           "cap": plan["total_cap"], "E": plan["E"]})

    print("[v3-verify] V3-B shrinkage with lambda", flush=True)
    Xtr, ytr, Xv, yv, Xte, yte, _ = list(make_splits("australian", 0))[0]
    plan = v3b_rank_plan(Xtr, ytr, 5)
    caps = plan["budgets"][max(plan["budgets"])]
    yf = fuzzify_labels(ytr, rng=np.random.default_rng(0))
    norms = {}
    for lam in (0.03, 30.0):
        m = FuzzyAdditiveLogitV3B(n_knots=5, lam=lam, n_sweeps=10,
                                  rank_caps=caps).fit(Xtr, yf)
        norms[lam] = float(sum(np.sum(np.abs(c[2:]))
                               for c, k in zip(m.coef_, m.kind_)
                               if k == "v3b" and len(c) > 2))
    c.add("v3b_nonlinear_shrinks", norms[30.0] <= norms[0.03],
          {"l1_at_lam_0.03": norms[0.03], "l1_at_lam_30": norms[30.0]})

    print("[v3-verify] V3-B rank plans and selection", flush=True)
    plan_ok = []
    for ds in ("australian", "lending", "chinese", "default"):
        X, y, _, _, _, _, _ = list(make_splits(ds, 0))[0]
        for K in (3, 5):
            p = v3b_rank_plan(X, y, K)
            good = all(sum(c.values()) <= p["total_cap"] and
                       all(v <= p["per_feature_cap"]
                           for v in c.values())
                       for c in p["budgets"].values())
            plan_ok.append((ds, K, bool(good), p["E"], p["d"],
                            p["total_cap"], p["per_feature_cap"]))
    c.add("v3b_rank_plans_valid", all(x[2] for x in plan_ok),
          {"plans": plan_ok})
    cfg = select_v3b(Xtr, ytr, Xv, yv, seed=0)
    valid = (cfg.get("kind") in ("linear", "gam") and
             (cfg["kind"] == "linear" or
              (cfg.get("K") in (3, 5) and cfg.get("lam") is not None)))
    c.add("v3b_selection_valid", bool(valid), {
        "kind": cfg.get("kind"), "K": cfg.get("K"),
        "lam": cfg.get("lam"), "total_rank": cfg.get("total_rank"),
        "selection": cfg.get("selection")})

    report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "pass": not c.issues,
        "issues": c.issues,
        "checks": c.items,
        "elapsed_s": round(time.time() - t0, 1),
    }
    os.makedirs(os.path.dirname(REP), exist_ok=True)
    with open(REP, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
    print(json.dumps({"pass": report["pass"], "issues": c.issues},
                     indent=2), flush=True)
    if c.issues:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
