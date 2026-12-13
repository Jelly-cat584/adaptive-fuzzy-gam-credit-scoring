"""M0 finalisation: assemble ablations, run the integrity gate, export v3.

Run only after the gmsc main run and all three ablation modes are complete::

    set PYTHONPATH=src_v2
    python src_v2/finalize_m0_v3.py

The exporter itself refuses to write anything when a checkpoint, model row or
ablation value is missing (``integrity_v3.run('checkpoints')``), so a partial
run cannot be published by accident.
"""
from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src_v2")
sys.path.insert(0, SRC)

from run_ablations_v3 import assemble  # noqa: E402


def main():
    print("[finalize-m0] assembling full ablation tables from checkpoints",
          flush=True)
    for mode in ("k", "m", "M"):
        summary = assemble(mode)
        print(f"  {mode}: {summary['tasks_assembled']}/"
              f"{summary['expected_tasks']} tasks, "
              f"missing={len(summary['missing'])}", flush=True)

    import export_v3
    export_v3.main()

    with open(os.path.join(ROOT, "results_v3", "summary.json"),
              encoding="utf-8") as fh:
        summary = json.load(fh)
    gmsc = summary["per_dataset"]["gmsc"]
    gam, logit = gmsc["FuzzyGAM"], gmsc["FuzzyLogit"]
    print("\n[finalize-m0] gmsc headline:", flush=True)
    print(f"  FuzzyGAM  AUC {gam['auc_mean']:.4f} "
          f"(MCCtau {gam['mcc_tau_mean']:.4f})", flush=True)
    print(f"  FuzzyLogit AUC {logit['auc_mean']:.4f} "
          f"(MCCtau {logit['mcc_tau_mean']:.4f})", flush=True)
    print(f"  GAM - Logit AUC {gam['auc_mean']-logit['auc_mean']:+.4f}",
          flush=True)
    for t in summary["paired_tests"]:
        if t.get("scope") == "gmsc" and t["pair"] == "FuzzyGAM-FuzzyLogit":
            print(f"  paired {t['metric']}: {t['mean_diff']:+.4f} "
                  f"[{t['ci_low']:+.4f}, {t['ci_high']:+.4f}] "
                  f"p={t['p_raw']:.4g} n={t['n_blocks']}", flush=True)
    print("[finalize-m0] DONE", flush=True)


if __name__ == "__main__":
    main()
