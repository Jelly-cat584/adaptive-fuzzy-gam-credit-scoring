"""Typed feature dictionary for V3-A (provenance-aware, prereg v3 §3).

Only fields declared ``nominal`` receive a category-effect basis.  Every other
field keeps the V2 numeric path (spline / linear).  The dictionary records the
source of each typing decision so the report can cite it; fields whose codebook
is unavailable are marked as such rather than silently assumed.

Provenance
----------
* australian: UCI Statlog (Australian Credit Approval), attributes A1-A14.
  Local file ``data/australian.dat`` stores the numeric encoding of the
  original nominal codes; A1/A4/A5/A6/A8/A9/A11/A12 are nominal, A2/A3/A7/A13
  continuous, A10/A14 counts/amounts.
* default: UCI "Default of Credit Card Clients" codebook.
  SEX (1,2), EDUCATION (0-6; 0/5/6 undocumented), MARRIAGE (0-3; 0
  undocumented) are nominal; PAY_0..PAY_6 are ordinal delinquency codes;
  BILL_AMT*/PAY_AMT*/LIMIT_BAL are continuous, AGE a count.
* chinese: ``work/paper_repo/Dataset/Chinese_imputed.csv``.  The repository
  ships no codebook and the file was imputed upstream.  Types are assigned from
  value semantics and documented as such; house_exist/censor_status/use/
  region/title/post_code/app_type/f1/initial_list_status are nominal,
  year_of_loan/early_return/del_in_18month/known_* are counts/ordinals,
  the rest continuous.  This provenance limitation is recorded.
* lending: ``work/paper_repo/Dataset/loan_data.csv`` is already numeric; it has
  no applicable nominal field, so V3-A is a no-category-change control there
  (prereg v3 §3).
* gmsc: Kaggle "Give Me Some Credit", all numeric.  96/98 in the delinquency
  counts are documented special codes, not true counts; they stay numeric and
  are not turned into categories.
"""
from __future__ import annotations

import numpy as np

from data_v2 import load_raw

#: minimum training-fold frequency for a category to keep its own effect;
#: rarer levels are grouped into a single "other" level.
MIN_CATEGORY_COUNT = 20
#: fields with more observed levels than this are grouped by frequency.
HIGH_CARDINALITY = 50

_DICT = {
    "australian": {
        "source": "UCI Statlog Australian Credit Approval; data/australian.dat",
        "nominal": {"A1": [0, 1], "A4": [1, 2, 3], "A5": list(range(1, 15)),
                    "A6": [1, 2, 3, 4, 5, 7, 8, 9], "A8": [0, 1],
                    "A9": [0, 1], "A11": [0, 1], "A12": [1, 2, 3]},
        "types": {"A1": "nominal", "A2": "continuous", "A3": "continuous",
                  "A4": "nominal", "A5": "nominal", "A6": "nominal",
                  "A7": "continuous", "A8": "nominal", "A9": "nominal",
                  "A10": "count", "A11": "nominal", "A12": "nominal",
                  "A13": "continuous", "A14": "continuous"},
        "notes": "nominal codes follow the UCI attribute listing",
    },
    "lending": {
        "source": "Lending Club 2007-2011 subset, paper_repo loan_data.csv",
        "nominal": {},
        "types": {"credit.policy": "binary", "int.rate": "continuous",
                  "installment": "continuous", "log.annual.inc": "continuous",
                  "dti": "continuous", "fico": "continuous",
                  "days.with.cr.line": "continuous", "revol.bal": "continuous",
                  "revol.util": "continuous", "inq.last.6mths": "count",
                  "delinq.2yrs": "count", "pub.rec": "count"},
        "notes": "already numeric; no applicable nominal field -> "
                 "no-category-change control",
    },
    "chinese": {
        "source": "paper_repo Chinese_imputed.csv (upstream imputed, no "
                  "codebook in repository)",
        "nominal": {"house_exist": [0, 1, 2, 3, 4],
                    "censor_status": [0, 1, 2],
                    "use": list(range(14)),
                    "region": list(range(50)),
                    "initial_list_status": [0, 1],
                    "app_type": [0, 1],
                    "f1": [0.0, 0.001422008313279, 1.0]},
        "high_cardinality": ["title", "post_code"],
        "types": {"total_loan": "continuous", "year_of_loan": "ordinal",
                  "interest": "continuous", "monthly_payment": "continuous",
                  "house_exist": "nominal", "censor_status": "nominal",
                  "use": "nominal", "post_code": "nominal_high_card",
                  "region": "nominal", "debt_loan_ratio": "continuous",
                  "del_in_18month": "count", "scoring_low": "continuous",
                  "scoring_high": "continuous",
                  "known_outstanding_loan": "count", "known_dero": "count",
                  "pub_dero_bankrup": "continuous", "recircle_b": "continuous",
                  "recircle_u": "continuous",
                  "initial_list_status": "nominal", "app_type": "nominal",
                  "title": "nominal_high_card", "policy_code": "constant",
                  "f0": "continuous", "f1": "nominal", "f2": "count",
                  "f3": "count", "f4": "count", "early_return": "ordinal",
                  "early_return_amount": "continuous",
                  "early_return_amount_3mon": "continuous"},
        "notes": "upstream imputation; types inferred from value semantics, "
                 "not an official codebook",
    },
    "default": {
        "source": "UCI Default of Credit Card Clients codebook",
        "nominal": {"SEX": [1, 2], "EDUCATION": [0, 1, 2, 3, 4, 5, 6],
                    "MARRIAGE": [0, 1, 2, 3]},
        "types": {"LIMIT_BAL": "continuous", "SEX": "nominal",
                  "EDUCATION": "nominal", "MARRIAGE": "nominal",
                  "AGE": "count", "PAY_0": "ordinal", "PAY_2": "ordinal",
                  "PAY_3": "ordinal", "PAY_4": "ordinal", "PAY_5": "ordinal",
                  "PAY_6": "ordinal", "BILL_AMT1": "continuous",
                  "BILL_AMT2": "continuous", "BILL_AMT3": "continuous",
                  "BILL_AMT4": "continuous", "BILL_AMT5": "continuous",
                  "BILL_AMT6": "continuous", "PAY_AMT1": "continuous",
                  "PAY_AMT2": "continuous", "PAY_AMT3": "continuous",
                  "PAY_AMT4": "continuous", "PAY_AMT5": "continuous",
                  "PAY_AMT6": "continuous"},
        "notes": "EDUCATION 0/5/6 and MARRIAGE 0 are undocumented but present "
                 "in the file; kept as observed levels",
    },
    "gmsc": {
        "source": "Kaggle Give Me Some Credit; delinquency 96/98 are special "
                  "codes documented by the competition",
        "nominal": {},
        "types": {"RevolvingUtilizationOfUnsecuredLines": "continuous",
                  "age": "count",
                  "NumberOfTime30-59DaysPastDueNotWorse": "ordinal",
                  "DebtRatio": "continuous", "MonthlyIncome": "continuous",
                  "NumberOfOpenCreditLinesAndLoans": "count",
                  "NumberOfTimes90DaysLate": "ordinal",
                  "NumberRealEstateLoansOrLines": "count",
                  "NumberOfTime60-89DaysPastDueNotWorse": "ordinal",
                  "NumberOfDependents": "count"},
        "notes": "all numeric; no nominal field",
    },
}


def dataset_spec(ds: str) -> dict:
    if ds not in _DICT:
        raise KeyError(ds)
    X, y, cols = load_raw(ds, global_impute=False)
    spec = dict(_DICT[ds])
    spec["columns"] = cols
    spec["categorical_idx"] = [j for j, c in enumerate(cols)
                               if spec["types"].get(c) == "nominal"
                               or c in spec.get("high_cardinality", [])]
    spec["categorical_names"] = [cols[j] for j in spec["categorical_idx"]]
    spec["n"] = len(y)
    spec["d"] = len(cols)
    return spec


def categorical_indices(ds: str) -> list[int]:
    return dataset_spec(ds)["categorical_idx"]


def declared_levels(ds: str, col: str):
    return _DICT[ds]["nominal"].get(col)


def validate_field_dictionary(ds: str) -> dict:
    """Check that every observed value is covered by the declared typing.

    Nominal low-cardinality fields must match their declared level set exactly
    (on the full observed data).  High-cardinality fields are only required to
    be integer-valued.  Returns a small report; raises on a real mismatch.
    """
    X, y, cols = load_raw(ds, global_impute=False)
    spec = dataset_spec(ds)
    issues, checked = [], {}
    for j, col in enumerate(cols):
        typ = spec["types"].get(col, "unknown")
        x = X[:, j]
        uniq = np.unique(x[np.isfinite(x)])
        checked[col] = {"type": typ, "n_unique": int(len(uniq))}
        if typ == "nominal":
            declared = spec["nominal"].get(col)
            if declared is None:
                issues.append(f"{ds}/{col}: nominal without declared levels")
                continue
            extra = sorted(set(np.round(uniq, 9)) - set(np.round(declared, 9)))
            if extra:
                issues.append(f"{ds}/{col}: undeclared levels {extra[:5]}")
        elif typ == "nominal_high_card":
            if not np.all(np.isclose(uniq, np.round(uniq))):
                issues.append(f"{ds}/{col}: non-integer high-card codes")
        elif typ == "constant":
            if len(uniq) != 1:
                issues.append(f"{ds}/{col}: declared constant but "
                              f"{len(uniq)} levels")
    if issues:
        raise AssertionError("; ".join(issues))
    return {"dataset": ds, "pass": True, "fields": checked,
            "source": spec["source"], "notes": spec["notes"]}


def nominal_indices_for_basis(ds: str) -> list[int]:
    """Indices that V3-A encodes with a category basis (nominal fields)."""
    return categorical_indices(ds)
