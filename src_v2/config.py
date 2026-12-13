"""Single source of truth for every experimental hyper-parameter.

All numbers used in the report are emitted from this module or from the
result pickles; never type an experimental number into a .tex file.
"""
from __future__ import annotations

import numpy as np

DATASETS = ["australian", "lending", "chinese", "default", "gmsc"]
SEEDS = [0, 1, 2, 3, 4]
FOLDS = [0, 1, 2, 3, 4]
N_FOLDS = 5

WINSOR_Q = (0.005, 0.995)      # fitted on training fold only
LOW_CARD_MAX_UNIQUE = 5        # <= this many unique values -> linear term
SPLINE_KNOTS = 5
SPLINE_DEGREE = 3

K_ENSEMBLE = 10
M_FUZZ = 0.2
A_LEFT = 0.5
A_RIGHT = 0.5
U_RANGE = (0.01, 1.0)
EPOCHS_LINEAR = 400
LR_LINEAR = 0.05
L2_LINEAR = 1e-4

LAM_GRID = (0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 1e6)
LAM_LINEAR_LIMIT = 1e6
N_SWEEPS = 20
CONV_TOL = 1e-9
ADAPTIVE_GAIN = 0.0005         # min validation AUC gain to keep a nonlinear block

TAU_GRID = tuple(float(x) for x in np.round(np.arange(0.20, 0.801, 0.05), 2))
TAU_W = 0.5
COST_RATIO_FN_FP = 5.0         # one missed default costs 5 false alarms

TOP_M_INTERACTIONS = 6
INTERACTION_BINS = 4

BENCH_CAPS = {"SVM": 4000, "BP": 20000, "KNN": 30000}
BENCH_CAPS_LARGE = {"SVM": 6000, "BP": 30000, "KNN": 40000}

ABLATION = {
    "k": (2, 4, 6, 8, 10, 12),
    "m": (0.1, 0.2, 0.6, 1.0, 1.4, 2.0),
    "tauw": (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8),
    "lam": LAM_GRID,
    "M": (0, 2, 4, 6, 8, 10),
}

# Result filenames per ablation mode. Windows filesystems are
# case-insensitive, so "m" (fuzziness) and "M" (interaction count) would
# otherwise both resolve to abl_m_v2.pkl and overwrite each other.
# Keep them distinct; all producers/consumers must use this mapping.
ABLATION_FILES = {
    "k": "abl_k_v2.pkl",
    "m": "abl_m_v2.pkl",
    "tauw": "abl_tauw_v2.pkl",
    "lam": "abl_lam_v2.pkl",
    "M": "abl_Mint_v2.pkl",
}

METHODS = ["FuzzyLogit", "FuzzyGAM", "FuzzyAdaptive", "FuzzyGA2M",
           "FuzzySynergy", "FuzzyCost"]
METHOD_LABELS = {
    "FuzzyLogit": "Fuzzy logistic-FWE (复现)",
    "FuzzyGAM": "Fuzzy-GAM-FWE",
    "FuzzyAdaptive": "Sparse-Adaptive Fuzzy-GAM-FWE",
    "FuzzyGA2M": "Fuzzy-GA$^2$M-FWE",
    "FuzzySynergy": "采样-结构协同 Fuzzy-GAM-FWE",
    "FuzzyCost": "代价敏感 Fuzzy-GAM-FWE",
}
BENCHMARKS = ["LR", "LDA", "KNN", "DT", "SVM", "BP", "RF", "AdaBoost",
              "GBDT", "XGBoost"]
BALANCED = ["LR_balanced", "RF_balanced", "XGB_balanced"]
ALL_METHODS = BENCHMARKS + BALANCED + METHODS

METRICS = ["AUC", "Sensitivity", "Specificity", "F1", "MCC", "Brier", "ECE"]
METRIC_FMT = {"AUC": 4, "Sensitivity": 4, "Specificity": 4, "F1": 4,
              "MCC": 4, "Brier": 4, "ECE": 4}
