"""Emit every LaTeX macro used in the report from results/config only."""
from __future__ import annotations

import json
import os
import pickle

import numpy as np

from analysis_v2 import load_results, to_frame
from config import (ADAPTIVE_GAIN, BENCH_CAPS, COST_RATIO_FN_FP, DATASETS,
                    K_ENSEMBLE, LAM_GRID, M_FUZZ, SEEDS, FOLDS, TAU_GRID)
from data_v2 import LABELS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results_v2")


def main():
    df = to_frame(load_results())
    tau = df[df.protocol == "tau"]
    default = df[df.protocol == "default"]
    mac = {}

    def add(name, value, fmt="{:.4f}"):
        mac[name] = fmt.format(value if fmt in ("{:d}", "{:g}") else float(value))

    def g(model, metric, frame=tau):
        return frame[frame.model == model][metric].mean()

    for key, model in [("FL", "FuzzyLogit"), ("FG", "FuzzyGAM"),
                       ("FAD", "FuzzyAdaptive"), ("FGA2M", "FuzzyGA2M"),
                       ("FSYN", "FuzzySynergy"), ("FCOST", "FuzzyCost"),
                       ("XGB", "XGBoost"), ("RF", "RF"), ("LR", "LR")]:
        add(key + "AUC", g(model, "AUC"))
        add(key + "MCC", g(model, "MCC"))
        add(key + "SENS", g(model, "Sensitivity"))
        add(key + "F1", g(model, "F1"))
        add(key + "BRIER", g(model, "Brier"))
        add(key + "ECE", g(model, "ECE"))
        add(key + "MCC0", g(model, "MCC", default))

    add("DELTA_FGA2M_FL", g("FuzzyGA2M", "AUC") - g("FuzzyLogit", "AUC"), "{:+.4f}")
    add("DELTA_FGA2M_XGB", g("FuzzyGA2M", "AUC") - g("XGBoost", "AUC"), "{:+.4f}")
    add("DELTA_FAD_FL", g("FuzzyAdaptive", "AUC") - g("FuzzyLogit", "AUC"), "{:+.4f}")
    add("DELTA_FAD_FG", g("FuzzyAdaptive", "AUC") - g("FuzzyGAM", "AUC"), "{:+.4f}")
    add("DELTA_GAIN_TAU", g("FuzzyGA2M", "MCC") - g("FuzzyGA2M", "MCC", default),
        "{:+.4f}")
    add("NRUNS", len(SEEDS) * len(FOLDS) * len(DATASETS), "{:d}")
    add("KENS", K_ENSEMBLE, "{:d}")
    add("MFEAT", M_FUZZ, "{:g}")
    add("ADAPTIVEGAIN", ADAPTIVE_GAIN, "{:g}")
    add("COSTRATIO", COST_RATIO_FN_FP, "{:g}")
    add("TAUMIN", TAU_GRID[0], "{:.2f}")
    add("TAUMAX", TAU_GRID[-1], "{:.2f}")
    add("LAMMAX", max(LAM_GRID), "{:g}")
    mac["LAMGRID"] = ", ".join(f"{x:g}" for x in LAM_GRID)
    mac["CAPSVM"] = str(BENCH_CAPS["SVM"])
    mac["CAPBP"] = str(BENCH_CAPS["BP"])
    mac["CAPKNN"] = str(BENCH_CAPS["KNN"])

    for ds in DATASETS:
        key = {"australian": "AUS", "lending": "LEN", "chinese": "CHN",
               "default": "DEF", "gmsc": "GMS"}[ds]
        sub = tau[tau.dataset == ds]
        for short, model in [("FL", "FuzzyLogit"), ("FG", "FuzzyGAM"),
                             ("FGA2M", "FuzzyGA2M"), ("XGB", "XGBoost")]:
            s = sub[sub.model == model]
            add(f"{key}{short}AUC", s.AUC.mean())
            add(f"{key}{short}MCC", s.MCC.mean())

    p = os.path.join(RES, "unit_linear_limit.json")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as fh:
            u = json.load(fh)
        add("MAX_LIN_DELTA", max(abs(r["delta_test"]) for r in u["rows"]), "{:.4f}")
        add("MAX_LIN_DELTA_VAL", max(abs(r["delta_val"]) for r in u["rows"]), "{:.4f}")
        add("LIN_WARNINGS", sum(r["linalg_warnings"] +
                                r["ill_conditioned_fallbacks"]
                                for r in u["rows"]), "{:d}")
        add("LAMBDA_SCORE_SPREAD", u["lending_score_spread"], "{:.6f}")

    p = os.path.join(RES, "stats_v2.pkl")
    if os.path.exists(p):
        with open(p, "rb") as fh:
            st = pickle.load(fh)
        s = st["summary"]
        add("FRIEDMAN_P", s["friedman_p"], "{:.3g}")
        add("NEMENYI_CD", s["nemenyi_cd"], "{:.3f}")
        w = st["wilcoxon"]
        sub = w[(w.metric == "MCC") & (w.compared == "XGBoost")]
        if len(sub):
            add("WILCOX_XGB_P", sub.iloc[0]["p_holm"], "{:.3g}")

    with open(os.path.join(ROOT, "report_v2", "numbers.tex"), "w",
              encoding="utf-8") as fh:
        for k, v in mac.items():
            fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    print("emitted", len(mac), "macros")
    print(mac)


if __name__ == "__main__":
    main()
