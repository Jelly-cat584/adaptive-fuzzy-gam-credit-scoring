"""Shared display names, ordering and formatting for tables and figures."""
from __future__ import annotations

DS = ["australian", "lending", "chinese", "default", "gmsc"]
DS_LABEL = {"australian": "Australian", "lending": "Lending",
            "chinese": "Chinese", "default": "Default", "gmsc": "GMSC"}
SUF = {"australian": "Aus", "lending": "Lend", "chinese": "China",
       "default": "Def", "gmsc": "Gmsc"}

# table order: benchmarks first, then balanced, then the fuzzy family
BENCH = ["LR", "LDA", "KNN", "DT", "SVM", "BP", "RF", "AdaBoost", "GBDT",
         "XGBoost"]
BAL = ["LR_balanced", "RF_balanced", "XGB_balanced"]
OURS = ["FuzzyLogit", "FuzzyGAM", "FuzzyAdaptive", "FuzzyGA2M", "FuzzyCost",
        "FuzzySynergy", "V3A", "V3B", "CAL"]
ORDER = BENCH + BAL + OURS

LABEL = {
    "LR": "LR", "LDA": "LDA", "KNN": "KNN", "DT": "DT", "SVM": "SVM",
    "BP": "MLP", "RF": "RF", "AdaBoost": "AdaBoost", "GBDT": "GBDT",
    "XGBoost": "HistGB", "LR_balanced": "LR-bal",
    "RF_balanced": "RF-bal", "XGB_balanced": "HistGB-bal",
    "FuzzyLogit": "FL-FWE", "FuzzyGAM": "FGAM-FWE",
    "FuzzyAdaptive": "SA-FGAM-FWE", "FuzzyGA2M": "GA$^2$M-FGAM-FWE",
    "FuzzyCost": "CS-FGAM-FWE", "FuzzySynergy": "FS-FGAM-FWE",
    "V3A": "Cat-FGAM-FWE", "V3B": "A-FGAM-FWE",
    "CAL": r"\textbf{CA-FGAM-FWE（本文）}",
}

FORMAL = {
    "LR": "Logistic Regression",
    "LDA": "Linear Discriminant Analysis",
    "KNN": "k-Nearest Neighbours (25)",
    "DT": "Decision Tree",
    "SVM": "RBF Support Vector Machine",
    "BP": "Multi-layer Perceptron",
    "RF": "Random Forest",
    "AdaBoost": "AdaBoost",
    "GBDT": "Gradient Boosting",
    "XGBoost": "Histogram Gradient Boosting",
    "LR_balanced": "Logistic Regression (balanced)",
    "RF_balanced": "Random Forest (balanced)",
    "XGB_balanced": "Hist. Gradient Boosting (balanced)",
    "FuzzyLogit": "Fuzzy logistic-FWE (reference)",
    "FuzzyGAM": "Fuzzy-GAM-FWE",
    "FuzzyAdaptive": "Sparse-adaptive Fuzzy-GAM-FWE",
    "FuzzyGA2M": "Fuzzy-GA$^2$M-FWE",
    "FuzzyCost": "Cost-sensitive Fuzzy-GAM-FWE",
    "FuzzySynergy": "Sampling-structure Fuzzy-GAM-FWE (FuzzySynergy)",
    "V3A": "Category-aware Fuzzy-GAM-FWE",
    "V3B": "Adaptive Fuzzy-GAM-FWE",
    "CAL": "Calibrated Adaptive Fuzzy-GAM-FWE",
}

# colours: ours in deep blue / deep red, baselines in muted blue-grey / green
COLOR = {
    "LR": "#8C9BAA", "LDA": "#8C9BAA", "KNN": "#8C9BAA", "DT": "#8C9BAA",
    "SVM": "#8C9BAA", "BP": "#9AA7B4", "RF": "#4E8C7B", "AdaBoost": "#7FA08F",
    "GBDT": "#2E6F5E", "XGBoost": "#A8C2B4",
    "LR_balanced": "#B3A78C", "RF_balanced": "#B3A78C",
    "XGB_balanced": "#B3A78C",
    "FuzzyLogit": "#7FA8C9", "FuzzyGAM": "#6E93B5",
    "FuzzyAdaptive": "#5E7FA3", "FuzzyGA2M": "#4F6B91",
    "FuzzyCost": "#476080", "FuzzySynergy": "#B4544A",
    "V3A": "#8E3B36", "V3B": "#1F3A5F", "CAL": "#9B2226",
}
OURS_SET = set(OURS)
