"""Fill V3-A gmsc checkpoints from M0 FuzzyGAM (no-category control).

V3-A on gmsc has no nominal field, so its fitted model is bitwise identical to
the M0 FuzzyGAM arm (verified on completed folds and on lending/australian).
Reusing the M0 record avoids recomputing 25 identical gmsc tasks; the arm
fingerprint is still written and checked.
"""
from __future__ import annotations

import os
import sys

import numpy as np
from sklearn.metrics import average_precision_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src_v2"))

from arms_v3 import arm_ckpt_path, arm_fingerprint  # noqa: E402
from protocol_v3 import inspect_checkpoint, write_checkpoint  # noqa: E402


def main():
    import pickle
    with open(os.path.join(ROOT, "results_v3", "main_gmsc_v3.pkl"),
              "rb") as fh:
        rows = pickle.load(fh)
    done = 0
    for r in rows:
        s, f = int(r["seed"]), int(r["fold"])
        fp = arm_fingerprint("A", "gmsc", s, f)
        path = arm_ckpt_path("A", "gmsc", s, f)
        if inspect_checkpoint(path, fp["digest"])["status"] == "ok":
            continue
        d = r["FuzzyGAM"]
        y = r["score_test_truth"]
        sc = d["score_test"]
        rec = {k: d[k] for k in ("AUC", "default", "tuned", "val_tau",
                                 "kinds", "lambda", "n_epochs", "n_sweeps",
                                 "runtime_s") if k in d}
        rec["ap"] = float(average_precision_score(y, sc))
        rec["score_val"] = d.get("score_val")
        rec["score_test"] = sc
        row = {
            "dataset": "gmsc", "seed": s, "fold": f,
            "n_train": r["n_train"], "n_val": r["n_val"],
            "n_test": r["n_test"], "arm": "A",
            "arm_config": {"kind": "categorical",
                           "lam": float(d["lambda"]),
                           "categorical_names": [], "categorical_idx": [],
                           "reuse": "M0 FuzzyGAM no-category control"},
            "V3A": rec,
            "score_val_truth": r["score_val_truth"],
            "score_test_truth": y,
        }
        write_checkpoint(path, fp, "ok", result=row, attempts=1,
                         runtime_s=0.0)
        done += 1
    print("wrote", done)


if __name__ == "__main__":
    main()
