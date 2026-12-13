"""Phase-1 unit tests: numerical stability, order constraints, adaptivity.

Run:  PYTHONPATH=src_v2 python src_v2/tests_core_v2.py
"""
from __future__ import annotations

import sys
import warnings

import numpy as np
from scipy.linalg import LinAlgWarning

from fuzzy_lib_v2 import (FuzzyAdditiveLogit, FuzzyLogitGD, fuzzify_labels,
                          defuzzify)


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)
    print("  PASS", msg)


def test_low_cardinality_and_no_ill_conditioning():
    rng = np.random.default_rng(12)
    n = 400
    x0 = rng.normal(size=n)
    x1 = rng.integers(0, 2, n)        # binary
    x2 = rng.integers(0, 4, n)        # 4-level ordinal
    x3 = np.clip(rng.normal(size=n) * 8, -20, 20)
    X = np.column_stack([x0, x1, x2, x3])
    p = 1 / (1 + np.exp(-(0.7 * x0 + 0.5 * x1 - 0.3 * x2)))
    y = rng.binomial(1, p)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", LinAlgWarning)
        m = FuzzyAdditiveLogit(lam=1.0, n_sweeps=15).fit(
            X, fuzzify_labels(y, rng=rng))
    warns = [w for w in caught if issubclass(w.category, LinAlgWarning)]
    check(not warns, "no LinAlgWarning for mixed low-cardinality design")
    check(m.n_ill_conditioned_ == 0, "no ill-conditioned solve fallback")
    check(m.kind_[1] == "linear" and m.kind_[2] == "linear",
          "binary / 4-level features fall back to linear basis")
    check(m.kind_[0] == "spline", "continuous feature keeps spline basis")
    pf = m.predict_fuzzy(X)
    check(np.all(np.isfinite(pf)), "all fuzzy predictions finite")


def test_full_objective_monotone_and_order():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(500, 6))
    X[:, 0] = np.clip(X[:, 0] * 12, -30, 30)
    y = rng.binomial(1, 1 / (1 + np.exp(-((X[:, 0] > 2).astype(float)) - 0.6 * X[:, 1])))
    m = FuzzyAdditiveLogit(lam=0.3, n_sweeps=20).fit(X, fuzzify_labels(y, rng=rng))
    obj = np.asarray(m.history_["objective"])
    check(len(obj) > 1 and np.all(np.diff(obj) <= 1e-8),
          "full penalised objective decreases monotonically")
    pf = m.predict_fuzzy(X)
    check(np.all(pf[:, 0] <= pf[:, 1] + 1e-10), "p_L <= p_V by construction")
    check(np.all(pf[:, 1] <= pf[:, 2] + 1e-10), "p_V <= p_R by construction")
    for pos in range(len(m.coef_)):
        check(np.all(m.ul_[pos] >= -1e-12) and np.all(m.ur_[pos] >= -1e-12),
              f"non-negative width increments hold for block {pos}")


def test_winsorised_extreme_test_values():
    from data_v2 import FoldPreprocessor
    rng = np.random.default_rng(7)
    Xtr = np.column_stack([rng.normal(size=300) * 3, rng.integers(0, 2, 300)])
    pp = FoldPreprocessor().fit(Xtr)
    Xte = Xtr.copy()
    Xte[0, 0] = 1e9
    Xte[1, 0] = -1e9
    Xp = pp.transform(Xte)
    check(np.all(np.isfinite(Xp)) and np.abs(Xp[:, 0]).max() < 100,
          "test outliers are clipped at training Winsor bounds")
    y = rng.binomial(1, 1 / (1 + np.exp(-0.5 * Xp[:, 0])))
    m = FuzzyAdditiveLogit(lam=1.0, n_sweeps=10).fit(
        Xp, fuzzify_labels(y, rng=rng))
    check(np.all(np.isfinite(m.predict_fuzzy(Xp))),
          "predictions remain finite with extreme test values")


def test_adaptive_selection_internal():
    rng = np.random.default_rng(21)
    n = 500
    X = rng.normal(size=(n, 5))
    lin_sig = 1.2 * X[:, 0]
    y = rng.binomial(1, 1 / (1 + np.exp(-lin_sig)))
    yf = fuzzify_labels(y, rng=rng)
    Xv = rng.normal(size=(200, 5))
    yv = rng.binomial(1, 1 / (1 + np.exp(-1.2 * Xv[:, 0])))
    yfv = fuzzify_labels(yv, rng=rng)
    m = FuzzyAdditiveLogit(lam=0.3, n_sweeps=12, adaptive=True,
                           adaptive_gain=1e-4).fit(X, yf, Xv, yfv)
    check(np.any(m.perf_mult_ > 1), "weak nonlinear blocks forced to linear inside fit()")
    check(np.all(np.isfinite(m.predict_fuzzy(X))), "adaptive model predictions finite")


def main():
    print("Phase-1 unit tests")
    test_low_cardinality_and_no_ill_conditioning()
    test_full_objective_monotone_and_order()
    test_winsorised_extreme_test_values()
    test_adaptive_selection_internal()
    print("ALL UNIT TESTS PASSED")


if __name__ == "__main__":
    main()
