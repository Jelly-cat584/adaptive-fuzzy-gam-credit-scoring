"""Paired Wilcoxon (with Holm/Bonferroni), Friedman and Nemenyi statistics."""
from __future__ import annotations

import os
import pickle
import warnings

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon, studentized_range

from config import (ALL_METHODS, BENCHMARKS, DATASETS, METHODS,
                    METRICS, SEEDS, FOLDS)
from analysis_v2 import load_results, to_frame

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results_v2")


def holm(pvals):
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def main():
    res = load_results()
    df = to_frame(res)
    df = df[df.protocol == "tau"]
    target = "FuzzyGA2M"
    rows = []
    comps = [m for m in BENCHMARKS + ["LR_balanced", "RF_balanced",
                                      "XGB_balanced"] if m in df.model.unique()]
    for metric in ["AUC", "MCC", "F1", "Brier"]:
        pv = []
        for m in comps:
            wide = df[df.model.isin([target, m])].pivot_table(
                index=["dataset", "seed", "fold"], columns="model",
                values=metric)
            a, b = wide[target].values, wide[m].values
            keep = np.isfinite(a) & np.isfinite(b)
            try:
                _, p = wilcoxon(a[keep], b[keep])
            except Exception:
                p = 1.0
            pv.append(p)
            rows.append({"metric": metric, "compared": m, "p_raw": float(p),
                         "mean_diff": float(np.mean(a[keep] - b[keep])),
                         "n_pairs": int(keep.sum())})
        adjusted = holm(pv)
        for r, adj in zip([r for r in rows if r["metric"] == metric], adjusted):
            r["p_holm"] = float(adj)
            r["p_bonf"] = float(min(1.0, r["p_raw"] * len(pv)))
    wt = pd.DataFrame(rows)

    # Friedman on 125 paired runs, AUC under the common tau* protocol.
    wide = df[df.model.isin(ALL_METHODS)].pivot_table(
        index=["dataset", "seed", "fold"], columns="model", values="AUC")
    wide = wide.dropna(axis=1)
    models = list(wide.columns)
    stat, pval = friedmanchisquare(*[wide[m].values for m in models])
    ranks = wide.rank(axis=1, ascending=False).mean().sort_values()
    n, k = len(wide), len(models)
    q = float(studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2.0))
    cd = q * np.sqrt(k * (k + 1) / (6.0 * n))
    summary = {"friedman_stat": float(stat), "friedman_p": float(pval),
               "n_runs": int(n), "n_models": int(k), "nemenyi_cd": float(cd),
               "models": models, "mean_ranks": ranks.to_dict(),
               "target": target}
    path = os.path.join(RES, "stats_v2.pkl")
    with open(path, "wb") as fh:
        pickle.dump({"wilcoxon": wt, "summary": summary}, fh)
    print("saved", path, flush=True)
    print(wt.head(12).to_string())
    print(summary)


if __name__ == "__main__":
    main()
