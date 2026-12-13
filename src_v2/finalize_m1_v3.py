"""M1 finalisation: assemble arms, export, verify and print the frozen gates."""
from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src_v2")
sys.path.insert(0, SRC)

from arms_v3 import ARM_MODELS  # noqa: E402
from run_ablations_v3 import assemble as assemble_abl  # noqa: E402
from run_arms_v3 import assemble as assemble_arms  # noqa: E402


def main():
    print("[finalize-m1] assembling arms", flush=True)
    arms = assemble_arms(["A", "B"], ["australian", "lending",
                                     "chinese", "default", "gmsc"],
                         [0, 1, 2, 3, 4], [0, 1, 2, 3, 4])
    print(arms, flush=True)
    print("[finalize-m1] assembling ablation tables", flush=True)
    for mode in ("k", "m", "M"):
        s = assemble_abl(mode)
        print(f"  {mode}: {s['tasks_assembled']}/{s['expected_tasks']}",
              flush=True)

    import export_v3
    export_v3.main()

    with open(os.path.join(ROOT, "results_v3", "summary.json"),
              encoding="utf-8") as fh:
        summary = json.load(fh)
    print("\n[finalize-m1] per-dataset A/B effects (AUC):", flush=True)
    for ds in ("australian", "lending", "chinese", "default", "gmsc"):
        row = summary["per_dataset"][ds]
        a = row["V3A"]["auc_mean"] - row["FuzzyGAM"]["auc_mean"]
        b = row["V3B"]["auc_mean"] - row["FuzzyLogit"]["auc_mean"]
        a_m = row["V3A"]["mcc_tau_mean"] - row["FuzzyGAM"]["mcc_tau_mean"]
        b_m = row["V3B"]["mcc_tau_mean"] - row["FuzzyLogit"]["mcc_tau_mean"]
        print(f"  {ds:10s} A-GAM {a:+.4f} (MCCtau {a_m:+.4f})   "
              f"B-Logit {b:+.4f} (MCCtau {b_m:+.4f})", flush=True)
    print("\n[finalize-m1] cross-dataset (dataset bootstrap):", flush=True)
    for t in summary["cross_dataset"]:
        if t["pair"] in ("V3A-FuzzyGAM", "V3B-FuzzyLogit"):
            print(f"  {t['pair']:18s} {t['metric']:7s} "
                  f"{t['mean_diff']:+.4f} [{t['ci_low']:+.4f}, "
                  f"{t['ci_high']:+.4f}] n_datasets={t['n_datasets']}",
                  flush=True)
    print("\n[finalize-m1] DONE", flush=True)


if __name__ == "__main__":
    main()
