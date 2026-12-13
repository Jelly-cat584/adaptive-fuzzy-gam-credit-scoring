"""End-to-end code/data/report consistency audit."""
from __future__ import annotations

import json
import os
import pickle
import re

from config import DATASETS, FOLDS, SEEDS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results_v2")
TAB = os.path.join(ROOT, "tables_v2")
REP = os.path.join(ROOT, "report_v2")

ALLOWED_LITERALS = {
    "0.005", "0.995", "0.5", "0.05", "0.2", "0.8", "1.0", "0.0005",
    "0.95", "0.92", "1.12", "0.3", "0.7", "3.314",
}


def main():
    issues = []
    checks = {}

    # 1. 125 runs, no model errors
    n = 0
    errors = []
    for ds in DATASETS:
        p = os.path.join(RES, f"main_{ds}_v2.pkl")
        if not os.path.exists(p):
            issues.append(f"missing main result: {p}")
            continue
        with open(p, "rb") as fh:
            rows = pickle.load(fh)
        n += len(rows)
        for r in rows:
            for k, v in r.items():
                if isinstance(v, dict) and "error" in v:
                    errors.append(f"{ds}/{r['seed']}/{r['fold']}/{k}: {v['error'][:80]}")
    checks["n_runs"] = n
    checks["model_errors"] = len(errors)
    if n != len(DATASETS) * len(SEEDS) * len(FOLDS):
        issues.append(f"expected 125 runs, found {n}")
    if errors:
        issues.extend(errors[:10])

    # 2. required tables and figures
    required_tables = ["data", "hparam", "linear", "main_all", "wilcoxon",
                       "ranks", "calib", "synergy", "caps"] + \
                      [f"main_{d}" for d in DATASETS]
    for t in required_tables:
        p = os.path.join(TAB, t + ".tex")
        if not os.path.exists(p) or os.path.getsize(p) < 40:
            issues.append(f"missing/empty table: {t}.tex")
    figs = ["fig_scheme_v2.png", "fig_heatmap_auc_v2.png",
            "fig_delta_auc_v2.png", "fig_roc_pr_v2.png",
            "fig_calibration_cost_v2.png", "fig_partial_gmsc_v2.png",
            "fig_partial_default_v2.png", "fig_ablation_v2.png",
            "fig_nemenyi_v2.png", "fig_interaction_gmsc_v2.png",
            "fig_interaction_default_v2.png", "fig_shap_gmsc_v2.png",
            "fig_shap_default_v2.png", "fig_waterfall_gmsc_v2.png",
            "fig_waterfall_default_v2.png"]
    for f in figs:
        if not os.path.exists(os.path.join(ROOT, "figures_v2", f)):
            issues.append(f"missing figure: {f}")

    # 3. macros defined and no hardcoded experimental numbers in prose
    macro_file = os.path.join(REP, "numbers.tex")
    defined = set()
    if os.path.exists(macro_file):
        text = open(macro_file, encoding="utf-8").read()
        defined = set(re.findall(r"\\newcommand\{\\(\w+)\}", text))
    checks["n_macros"] = len(defined)
    if not defined:
        issues.append("numbers.tex missing or empty")
    expected = {"NRUNS", "FGA2MAUC", "FGA2MMCC", "FLAUC", "XGBAUC",
                "FRIEDMAN_P", "NEMENYI_CD", "MAX_LIN_DELTA", "LIN_WARNINGS"}
    missing = sorted(expected - defined)
    if missing:
        issues.append("missing macros: " + ", ".join(missing))

    prose = []
    for name in ["main.tex", "sec_intro.tex", "sec_related.tex",
                 "sec_method.tex", "sec_setup.tex", "sec_results.tex",
                 "sec_discussion.tex", "sec_appendix.tex"]:
        p = os.path.join(REP, name)
        if os.path.exists(p):
            prose.append(open(p, encoding="utf-8").read())
    blob = "\n".join(prose)
    used = set(re.findall(r"\\([A-Z][A-Z0-9]{2,})\b", blob))
    undefined = sorted(u for u in used if u not in defined and u not in {
        "R", "E", "Se", "Sp"})
    if undefined:
        issues.append("undefined uppercase macros: " + ", ".join(undefined))
    literals = set(re.findall(r"\b\d+\.\d{3,}\b", blob))
    bad = sorted(v for v in literals if v not in ALLOWED_LITERALS)
    checks["numeric_literals"] = sorted(literals)
    checks["suspicious_literals"] = bad
    if bad:
        issues.append("possible hardcoded experimental numbers: " + ", ".join(bad))

    report = {"pass": not issues, "checks": checks, "issues": issues}
    with open(os.path.join(RES, "audit.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if issues:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
