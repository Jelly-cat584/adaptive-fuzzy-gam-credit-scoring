"""Dry-run the v3 exporter with synthetic checkpoints (no real fits).

This exercises runs.csv / predictions / curves / ablations / summary / manifest
and the delivery integrity gate before the real gmsc run finishes.  It writes
only under ``results_v3/verification/_export_dryrun``.

Run::

    set PYTHONPATH=src_v2
    python src_v2/dryrun_export_v3.py
"""
from __future__ import annotations

import json
import os
import pickle
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src_v2")
VER = os.path.join(ROOT, "results_v3", "verification")
ROOT_DRY = os.path.join(VER, "_export_dryrun")
# Must be set before protocol_v3 is imported: it resolves RES_V3 at import time.
os.environ["V3_RESULTS_ROOT"] = ROOT_DRY
sys.path.insert(0, SRC)

from config import ABLATION, ALL_METHODS, DATASETS  # noqa: E402
from data_v2 import split_indices  # noqa: E402
from models_v2 import metrics, tune_threshold  # noqa: E402
from protocol_v3 import (ablation_ckpt_path, ablation_fingerprint,  # noqa: E402
                         atomic_json_dump, main_ckpt_path, task_fingerprint,
                         write_checkpoint)


def synth_row(ds, seed, fold, rng):
    tr, val, te = split_indices(ds, seed)[fold]
    yv = rng.integers(0, 2, len(val))
    yte = rng.integers(0, 2, len(te))
    row = {"dataset": ds, "seed": seed, "fold": fold,
           "n_train": len(tr), "n_val": len(val), "n_test": len(te),
           "lambda_selected": 1.0, "runtime": 1.0,
           "score_val_truth": yv.tolist(), "score_test_truth": yte.tolist()}
    for model in ALL_METHODS:
        sv = rng.random(len(val))
        st = rng.random(len(te))
        tau = tune_threshold(yv, sv)
        d = {"AUC": metrics(yte, st, 0.5)["AUC"],
             "default": metrics(yte, st, 0.5),
             "tuned": metrics(yte, st, tau),
             "val_tau": float(tau), "runtime_s": 1.0,
             "score_val": sv.tolist(), "score_test": st.tolist(),
             "n_epochs": 400 if model == "FuzzyLogit" else 0,
             "n_sweeps": 20 if model.startswith("Fuzzy") else 0,
             "lambda": 1.0}
        if model in ("FuzzyGAM", "FuzzyAdaptive", "FuzzyGA2M",
                     "FuzzySynergy"):
            d["curve"] = {"sweep": list(range(1, 21)),
                          "train_loss": [1.0 - 0.01 * i for i in range(20)],
                          "val_loss": [1.05 - 0.01 * i for i in range(20)],
                          "val_auc": [0.7 + 0.005 * i for i in range(20)]}
        if model == "FuzzyLogit":
            d["curve"] = {"epoch": list(range(10, 401, 10)),
                          "train_loss": [1.0 - 0.001 * i for i in range(40)],
                          "val_loss": [1.05 - 0.001 * i for i in range(40)],
                          "val_auc": [0.7 + 0.002 * i for i in range(40)]}
        row[model] = d
    return row


def main():
    os.makedirs(ROOT_DRY, exist_ok=True)
    rng = np.random.default_rng(7)
    print("[dryrun] writing synthetic gmsc checkpoints ...", flush=True)
    for seed in range(5):
        for fold in range(5):
            fp = task_fingerprint("gmsc", seed, fold)
            row = synth_row("gmsc", seed, fold, rng)
            write_checkpoint(main_ckpt_path("gmsc", seed, fold), fp, "ok",
                             result=row, attempts=1, runtime_s=1.0)
    print("[dryrun] writing synthetic ablation checkpoints ...", flush=True)
    for mode in ("k", "m", "M"):
        for ds in DATASETS:
            for seed in (0, 1):
                for fold in (0, 2):
                    for value in ABLATION[mode]:
                        fp = ablation_fingerprint(ds, seed, fold, mode, value)
                        tau = 0.4
                        dflt = {"AUC": 0.7, "Sensitivity": 0.5,
                                "Specificity": 0.8, "F1": 0.4, "MCC": 0.3,
                                "Brier": 0.15, "ECE": 0.05}
                        tuned = dict(dflt, MCC=0.35, F1=0.45)
                        res = {"mode": mode, "dataset": ds, "seed": seed,
                               "fold": fold, "param_name": mode,
                               "param_value": float(value),
                               "model": "FuzzyGAM", "AUC": 0.7, "ap": 0.6,
                               "default": dflt, "tuned": tuned,
                               "val_tau": tau, "n_sweeps": 20,
                               "runtime_s": 1.0}
                        write_checkpoint(ablation_ckpt_path(
                            mode, ds, seed, fold, value), fp, "ok",
                            result=res, attempts=1, runtime_s=1.0)
    print("[dryrun] running exporter ...", flush=True)
    from run_experiments_v3 import assemble
    asm = assemble("gmsc")
    print(f"[dryrun] assembled {asm['rows']}/25 gmsc rows", flush=True)
    import shutil
    os.makedirs(os.path.join(ROOT_DRY, "verification"), exist_ok=True)
    shutil.copy2(os.path.join(VER, "preprocessing_equivalence.json"),
                 os.path.join(ROOT_DRY, "verification",
                              "preprocessing_equivalence.json"))
    env = dict(os.environ)
    env.update({"PYTHONPATH": SRC, "V3_RESULTS_ROOT": ROOT_DRY,
                "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1"})
    r = subprocess.run([sys.executable, "-u",
                        os.path.join(SRC, "export_v3.py")],
                       cwd=ROOT, env=env, capture_output=True, text=True)
    print((r.stdout or "")[-4000:])
    print((r.stderr or "")[-2000:])
    ok = r.returncode == 0
    produced = {name: os.path.exists(os.path.join(ROOT_DRY, name))
                for name in ("runs.csv", "summary.json", "manifest.json",
                             "README_data_dictionary.md")}
    if produced["runs.csv"]:
        import pandas as pd
        df = pd.read_csv(os.path.join(ROOT_DRY, "runs.csv"))
        produced["runs_rows"] = int(len(df))
    rep = {"pass": ok and all(produced.get(k) for k in
                              ("runs.csv", "summary.json", "manifest.json")),
           "returncode": r.returncode, "produced": produced,
           "stdout_tail": (r.stdout or "")[-1500:]}
    atomic_json_dump(rep, os.path.join(VER, "export_dryrun.json"))
    print(json.dumps(rep, indent=2), flush=True)
    if not rep["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
