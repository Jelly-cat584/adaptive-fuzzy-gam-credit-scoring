"""Print M0 headline statistics from the exported v3 summary (read-only)."""
from __future__ import annotations

import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

with open(os.path.join(ROOT, "results_v3", "summary.json"),
          encoding="utf-8") as fh:
    s = json.load(fh)

g = s["per_dataset"]["gmsc"]
order = ["RF", "GBDT", "XGBoost", "XGB_balanced", "RF_balanced",
         "FuzzyGAM", "FuzzyAdaptive", "FuzzyGA2M", "FuzzySynergy",
         "FuzzyLogit", "LR", "LDA", "DT", "BP", "LR_balanced", "KNN",
         "SVM", "AdaBoost"]
print("gmsc 25 folds (AUC / MCC_tau):")
for m in order:
    v = g[m]
    print(f"  {m:14s} {v['auc_mean']:.4f}  {v['mcc_tau_mean']:.4f}")

print("\nGAM - Logit, per dataset (fold-level, seeds averaged):")
for t in s["paired_tests"]:
    if t["metric"] == "auc" and t["pair"] == "FuzzyGAM-FuzzyLogit" \
            and t.get("unit") == "fold_within_dataset":
        print(f"  {t['scope']:12s} {t['mean_diff']:+.4f} "
              f"[{t['ci_low']:+.4f}, {t['ci_high']:+.4f}] "
              f"p={t['p_raw']:.4g} n={t['n_blocks']}")

print("\nGAM - Logit, all datasets (25 dataset-fold blocks):")
for t in s["paired_tests"]:
    if t["metric"] == "auc" and t["pair"] == "FuzzyGAM-FuzzyLogit" \
            and t.get("unit") == "dataset_fold":
        print(f"  {t['mean_diff']:+.4f} [{t['ci_low']:+.4f}, "
              f"{t['ci_high']:+.4f}] p={t['p_raw']:.4g} n={t['n_blocks']} "
              f"p_holm={t['p_holm']:.4g}")

print("\nranks: friedman p=%.4g  nemenyi CD=%.2f  n_blocks=%d"
      % (s["ranks"]["friedman_p"], s["ranks"]["nemenyi_cd"],
         s["ranks"]["n_blocks"]))
print("top ranks:",
      [(m, round(v, 2)) for m, v in
       sorted(s["ranks"]["avg_rank"].items(), key=lambda kv: kv[1])[:6]])
