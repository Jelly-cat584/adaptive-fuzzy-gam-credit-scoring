"""Task-level tau_w ablation: fit the ensemble once per split, then write one
checkpoint per tau_w value.  Same fingerprints/checkpoint paths as
``run_ablations_v3.py --mode tauw``, so existing values are reused."""
from __future__ import annotations

import os
import time

import numpy as np
from joblib import Parallel, delayed
from sklearn.metrics import average_precision_score

from config import ABLATION
from data_v2 import make_splits
from fuzzy_lib_v2 import defuzzify, fwe_aggregate
from models_v2 import FuzzyEnsemble, metrics, tune_threshold
from protocol_v3 import (ablation_ckpt_path, ablation_fingerprint,
                         inspect_checkpoint, write_checkpoint)


def run_task(ds, seed, fold):
    Xtr, ytr, Xv, yv, Xte, yte, _ = list(make_splits(ds, seed))[fold]
    model = FuzzyEnsemble("gam", k=8, seed=seed * 10 + fold).fit(
        Xtr, ytr, Xv, yv)
    pv = np.stack([m.predict_fuzzy(Xv) for m in model.models_], axis=1)
    pt = np.stack([m.predict_fuzzy(Xte) for m in model.models_], axis=1)
    written = 0
    for value in ABLATION["tauw"]:
        value = float(value)
        fp = ablation_fingerprint(ds, seed, fold, "tauw", value)
        path = ablation_ckpt_path("tauw", ds, seed, fold, value)
        info = inspect_checkpoint(path, fp["digest"])
        if info["status"] == "ok":
            continue
        av = fwe_aggregate(pv, model.sens_, model.spec_, value)
        at = fwe_aggregate(pt, model.sens_, model.spec_, value)
        sv, st = defuzzify(av), defuzzify(at)
        dflt = metrics(yte, st, 0.5)
        tau = tune_threshold(yv, sv)
        tuned = metrics(yte, st, tau)
        result = {
            "mode": "tauw", "dataset": ds, "seed": int(seed),
            "fold": int(fold), "param_name": "tau_w",
            "param_value": value, "model": "FuzzyGAM",
            "AUC": float(dflt["AUC"]),
            "ap": float(average_precision_score(yte, st)),
            "default": dflt, "tuned": tuned, "val_tau": float(tau),
            "n_sweeps": int(len(model.models_[0].history_["sweep"])),
        }
        write_checkpoint(path, fp, "ok", result=result, attempts=1)
        written += 1
    return {"dataset": ds, "seed": seed, "fold": fold, "written": written}


def main():
    tasks = [("gmsc", s, f) for s in (0, 1) for f in (0, 2)]
    t0 = time.time()
    out = Parallel(n_jobs=4, verbose=5)(
        delayed(run_task)(*t) for t in tasks)
    print("done", out, "in", round((time.time() - t0) / 60, 1), "min",
          flush=True)


if __name__ == "__main__":
    main()
