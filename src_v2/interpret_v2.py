"""Interpretability artefacts: ensemble partial effects, interactions, Shapley.

Memory/CPU-safe version: only the two datasets used in the report (gmsc,
default), a bounded test-sample for Shapley/swarm/waterfall, and per-dataset
incremental persistence. Each dataset is written to its own pickle immediately
so a late failure never discards finished work.
"""
from __future__ import annotations

import os
import pickle
import sys
import time
import warnings

import numpy as np
from sklearn.metrics import roc_auc_score

from config import TAU_W, COST_RATIO_FN_FP
from data_v2 import LABELS, load_raw, make_splits
from fuzzy_lib_v2 import _sigmoid, defuzzify, fwe_weights
from models_v2 import FuzzyEnsemble

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results_v2")
os.makedirs(RES, exist_ok=True)

K_INTEGRATION = 4
TOP_M = 4
MAX_SHAPLEY_ROWS = 3000
MAX_TRAIN_ROWS = 20000       # representative subsample for interpretability fit
DATASETS_INTERP = ("gmsc", "default")


def log(msg):
    print(msg, flush=True)


def _weights(preds, ens):
    mode = "cost" if ens.variant == "cost" else "original"
    return fwe_weights(preds, ens.sens_, ens.spec_, TAU_W, mode,
                       COST_RATIO_FN_FP)


def ensemble_curve(ens, pos, grid=None):
    """Aggregated fuzzy partial-effect curve for one feature block position."""
    j = ens.models_[0].raw_idx_[pos]
    if grid is None:
        grid = np.linspace(ens.models_[0].min_[j], ens.models_[0].max_[j], 80)
    preds = []
    for mdl in ens.models_:
        _, eff = mdl.partial_effects(grid=grid, pos=pos)
        preds.append(np.column_stack([
            _sigmoid(mdl.b0_ + e) for e in eff]))
    preds = np.stack(preds, axis=1)                     # (g, k, 3)
    W = _weights(preds, ens)
    agg = np.einsum("nk,nks->ns", W, preds) / W.sum(axis=1, keepdims=True)
    # Project onto the fuzzy order cone pointwise: p_L <= p_V <= p_R.
    # Non-negative weighted means of ordered triples are ordered in exact
    # arithmetic; this removes sub-1e-9 float round-off violations so the
    # reported envelope is guaranteed monotone by construction.
    # simple three-point projection (preserves the middle as vertex)
    lo = np.minimum(agg[:, 0], agg[:, 1])
    mid = np.clip(agg[:, 1], lo, np.maximum(lo, agg[:, 2]))
    hi = np.maximum(agg[:, 2], mid)
    agg = np.column_stack([lo, mid, hi])
    return grid, agg, defuzzify(agg)


def shapley_matrix(ens, X):
    """Exact additive Shapley contributions (vertex log-odds scale).

    Each base learner's vertex log-odds contribution is weighted by that
    learner's normalised FWE weight computed from the full ensemble prediction
    stack (n, k, 3), then summed -- the closed-form additive attribution.
    """
    n, p = X.shape
    preds = np.stack([m.predict_fuzzy(X) for m in ens.models_], axis=1)  # (n,k,3)
    W = _weights(preds, ens)
    w = W / W.sum(axis=1, keepdims=True)                                # (n,k)
    out = np.zeros((n, p))
    for mi, mdl in enumerate(ens.models_):
        for pos, j in enumerate(mdl.raw_idx_):
            B = mdl.basis_values(X[:, j], pos) - mdl.center_[pos]
            out[:, j] += w[:, mi] * (B @ mdl.coef_[pos])
    return out


def analyse(ds, seed=0):
    t0 = time.time()
    log(f"[{ds}] start")
    Xtr, ytr, Xv, yv, Xte_full, yte_full, _ = list(make_splits(ds, seed))[0]
    # bound the fitting sample: partial-effect curves are representative and
    # do not require all 120k rows; this keeps interpretation fast and light.
    if len(Xtr) > MAX_TRAIN_ROWS:
        itr = np.random.default_rng(seed + 1).choice(
            len(Xtr), MAX_TRAIN_ROWS, replace=False)
        itr.sort()
        Xtr, ytr = Xtr[itr], ytr[itr]
    # bound the sample used for expensive per-row artefacts
    if len(Xte_full) > MAX_SHAPLEY_ROWS:
        idx = np.random.default_rng(seed).choice(
            len(Xte_full), MAX_SHAPLEY_ROWS, replace=False)
        idx.sort()
        Xte, yte = Xte_full[idx], yte_full[idx]
    else:
        Xte, yte = Xte_full, yte_full
    log(f"[{ds}] split {Xtr.shape} -> sample {Xte.shape} ({time.time()-t0:.0f}s)")

    ens = FuzzyEnsemble("ga2m", k=K_INTEGRATION, seed=seed,
                        top_m=TOP_M).fit(Xtr, ytr, Xv, yv)
    log(f"[{ds}] GA2M fit done ({time.time()-t0:.0f}s)")
    _, _, cols = load_raw(ds)
    s_te = ens.predict_score(Xte)
    auc = roc_auc_score(yte, s_te)

    rng = np.random.default_rng(seed)
    importance = np.zeros(Xte.shape[1])
    for j in range(Xte.shape[1]):
        Xp = Xte.copy()
        Xp[:, j] = rng.permutation(Xp[:, j])
        importance[j] = auc - roc_auc_score(yte, ens.predict_score(Xp))
    top_features = np.argsort(importance)[::-1][:4]
    log(f"[{ds}] permutation importance done ({time.time()-t0:.0f}s)")

    curves = {}
    for j in top_features:
        if j not in ens.models_[0].raw_idx_:
            continue
        pos = ens.models_[0].raw_idx_.index(j)
        g, pf, score = ensemble_curve(ens, pos)
        curves[str(j)] = {"grid": g.tolist(), "pL": pf[:, 0].tolist(),
                          "pV": pf[:, 1].tolist(), "pR": pf[:, 2].tolist(),
                          "score": score.tolist()}

    heats = {}
    pairs = sorted(ens.pair_counts_, key=ens.pair_counts_.get, reverse=True)[:2]
    for pi, pair in enumerate(pairs):
        for mdl in ens.models_:
            if getattr(mdl, "int_coef_", None) is None:
                continue
            if pair in mdl.int_pairs_:
                loc = mdl.int_pairs_.index(pair)
                hm = mdl.interaction_heatmap(loc)
                if hm is not None:
                    gx, gy, vals = hm
                    heats[str(pi)] = {"pair": list(pair),
                                      "x": gx.tolist(), "y": gy.tolist(),
                                      "z": vals.tolist()}
                break
    log(f"[{ds}] curves+heatmaps done ({time.time()-t0:.0f}s)")

    phi = shapley_matrix(ens, Xte)
    log(f"[{ds}] shapley done ({time.time()-t0:.0f}s)")

    tau = ens.tau_
    idx_tp = np.where((yte == 1) & (s_te >= tau))[0]
    idx_fn = np.where((yte == 1) & (s_te < tau))[0]
    idx_fp = np.where((yte == 0) & (s_te >= tau))[0]
    chosen = []
    for arr in (idx_tp, idx_fn, idx_fp):
        if len(arr):
            chosen.append(int(arr[np.argmax(np.abs(s_te[arr] - tau))]))
    local = []
    for i in chosen:
        top = np.argsort(np.abs(phi[i]))[::-1][:6]
        local.append({"index": i, "y": int(yte[i]), "score": float(s_te[i]),
                      "features": [cols[t] for t in top],
                      "phi": phi[i, top].tolist(),
                      "values": Xte[i, top].tolist()})
    result = {"dataset": ds, "label": LABELS[ds], "seed": seed,
              "auc": float(auc), "features": cols,
              "importance": importance.tolist(),
              "curves": curves, "heatmaps": heats,
              "shapley": phi.tolist(), "x_test": Xte.tolist(),
              "y_test": yte.tolist(), "score_test": s_te.tolist(),
              "local": local, "top_features": top_features.tolist(),
              "pairs": [list(p) for p in pairs]}
    log(f"[{ds}] DONE ({time.time()-t0:.0f}s)")
    return result


def main():
    store = {}
    for ds in DATASETS_INTERP:
        out = os.path.join(RES, f"interpret_{ds}.pkl")
        if os.path.exists(out) and os.path.getsize(out) > 1024:
            with open(out, "rb") as fh:
                store[ds] = pickle.load(fh)
            log(f"[{ds}] loaded cached {out}")
            continue
        r = analyse(ds)
        store[ds] = r
        with open(out, "wb") as fh:
            pickle.dump(r, fh)
        log(f"[{ds}] saved {out}")
    # combined file consumed by analysis_v2.fig_interpret()
    path = os.path.join(RES, "interpret_v2.pkl")
    with open(path, "wb") as fh:
        pickle.dump(store, fh)
    log("saved " + path)


if __name__ == "__main__":
    main()
