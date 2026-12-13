"""V3-A (categorical-aware) and V3-B (EPV-aware) estimators.

This module deliberately does **not** modify the frozen M0 implementation files
(``config.py``, ``data_v2.py``, ``fuzzy_lib_v2.py``, ``models_v2.py``,
``run_experiments_v2.py``): those participate in the M0 checkpoint
fingerprints.  V3-A/B are implemented as subclasses in a new module and get
their own arm fingerprints.

V3-A
----
Nominal fields declared in ``field_dictionary_v3`` receive a train-fold
centred one-hot basis with a ridge penalty; rare training levels are grouped
into one "other" level; unseen validation/test levels have exactly zero effect.
SMOTE-DSR resamples the numeric part only and copies a legal donor category
vector for each synthetic row, so no interpolated (illegal) category can occur.

V3-B
----
Every numeric block keeps an explicit linear term ``[1, u]``; the spline
columns are projected onto the orthogonal complement of ``[1, u]``, zero-rank
columns are removed, and the remaining columns are rotated to the eigenbasis of
the training-fold second-difference penalty and ordered from smoothest to
roughest.  The number of retained nonlinear columns is capped by
``floor(E / 10)`` in total and ``floor(E / (10 d))`` per feature, where ``E`` is
the number of positive events in the *pre-resampling* training fold.  The exact
linear endpoint calls the same ``FuzzyLogitGD`` estimator as the M0
``FuzzyLogit`` arm, so the infinite-penalty candidate is not an approximation.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import eigh
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import SplineTransformer

from config import (A_LEFT, A_RIGHT, LAM_GRID, LAM_LINEAR_LIMIT,
                    LOW_CARD_MAX_UNIQUE, M_FUZZ, N_SWEEPS, SPLINE_DEGREE,
                    SPLINE_KNOTS, TAU_W, U_RANGE)
from fuzzy_lib_v2 import (FuzzyAdditiveLogit, FuzzyLogitGD, defuzzify,
                          fuzzify_labels, fwe_aggregate, sens_spec,
                          smote_dsr)


# ---------------------------------------------------------------------------
# categorical-safe SMOTE-DSR
# ---------------------------------------------------------------------------
def smote_dsr_safe(X, y, k, rng, categorical_idx=()):
    """SMOTE-DSR that never creates an illegal nominal category.

    The categorical columns are zeroed while SMOTE builds its neighbours (so
    integer codes do not bias the distance), then every synthetic row copies
    the category vector of a randomly chosen original row of the same class.
    """
    X, y = np.asarray(X, float), np.asarray(y, int)
    cats = list(categorical_idx)
    if not cats:
        return smote_dsr(X, y, k, rng)
    X_num = X.copy()
    X_num[:, cats] = 0.0
    sets = smote_dsr(X_num, y, k, rng)
    out = []
    for Xs, ys in sets:
        Xs = np.asarray(Xs, float).copy()
        n_orig = len(X)
        if len(Xs) > n_orig:
            syn_y = np.asarray(ys[n_orig:], int)
            donors = np.empty(len(syn_y), dtype=int)
            for cls in (0, 1):
                pool = np.flatnonzero(y == cls)
                mask = syn_y == cls
                if mask.any():
                    if len(pool) == 0:
                        pool = np.arange(n_orig)
                    donors[mask] = rng.choice(pool, int(mask.sum()),
                                              replace=True)
            Xs[n_orig:, cats] = X[donors][:, cats]
        # restore original category vectors for the original rows too
        Xs[:n_orig, cats] = X[:, cats]
        out.append((Xs, ys))
    return out


# ---------------------------------------------------------------------------
# shared basis helpers
# ---------------------------------------------------------------------------
def _span_linear(x):
    lo, hi = float(np.min(x)), float(np.max(x))
    span = hi - lo
    u = np.clip((x - lo) / span, 0, 1) if span > 1e-12 else np.zeros_like(x)
    return np.ones_like(x), u, lo, hi


def _orthogonal_spline(x, n_knots, degree, min_rank=0):
    """Return (Q, eigenvalues, info) orthogonal to [1, u], smoothest first."""
    if len(np.unique(x)) <= LOW_CARD_MAX_UNIQUE or min_rank <= 0:
        return None, None, None
    ones, u, lo, hi = _span_linear(x)
    probs = np.linspace(0, 1, n_knots + 2)[1:-1]
    knots = np.unique(np.round(np.quantile(x, probs), 12))
    if len(knots) < 2:
        return None, None, None
    st = SplineTransformer(knots=knots.reshape(-1, 1), degree=degree,
                           extrapolation="constant", include_bias=False)
    S = st.fit_transform(x.reshape(-1, 1))
    if not np.all(np.isfinite(S)) or S.shape[1] < 2:
        return None, None, None
    A = np.column_stack([ones, u])
    coef, *_ = np.linalg.lstsq(A, S, rcond=None)
    Sr = S - A @ coef
    Q, R = np.linalg.qr(Sr, mode="reduced")
    diag = np.abs(np.diag(R))
    keep = diag > 1e-9 * max(1.0, float(diag.max() if len(diag) else 1.0))
    if keep.sum() == 0:
        return None, None, None
    m = S.shape[1]
    D2 = np.diff(np.eye(m), n=2, axis=0)
    P_s = D2.T @ D2
    try:
        Rinv = np.linalg.inv(R)
    except np.linalg.LinAlgError:
        Rinv = np.linalg.pinv(R)
    T = Rinv[:, keep]
    P_theta = T.T @ P_s @ T
    P_theta = 0.5 * (P_theta + P_theta.T)
    w, V = eigh(P_theta)
    order = np.argsort(w)
    w, V = w[order], V[:, order]
    Q = Q[:, keep] @ V
    info = {"st": st, "coef": coef, "T": T, "V": V, "lo": lo, "hi": hi,
            "w": w, "rank": int(len(w))}
    return Q, w, info


def _v3b_available_rank(x, n_knots, degree):
    Q, w, _ = _orthogonal_spline(x, n_knots, degree, min_rank=1)
    return 0 if Q is None else int(Q.shape[1])


# ---------------------------------------------------------------------------
# V3-A estimator: nominal category basis
# ---------------------------------------------------------------------------
class FuzzyAdditiveLogitV3A(FuzzyAdditiveLogit):
    def __init__(self, *args, categorical_idx=(), min_category_count=20,
                 max_category_levels=25, **kwargs):
        super().__init__(*args, **kwargs)
        self.categorical_idx = tuple(int(j) for j in categorical_idx)
        self.min_category_count = int(min_category_count)
        self.max_category_levels = int(max_category_levels)

    def _category_block(self, x):
        vals, counts = np.unique(x, return_counts=True)
        order = np.argsort(-counts)
        keep_idx = [i for i in order
                    if counts[i] >= self.min_category_count]
        if not keep_idx:
            keep_idx = [int(order[0])]
        keep_idx = keep_idx[:self.max_category_levels]
        keep = vals[keep_idx]
        keep_set = set(float(v) for v in keep)
        has_other = len(keep) < len(vals)
        ncol = len(keep) + (1 if has_other else 0)
        values = vals.copy()
        col_for_value = np.empty(len(values), dtype=int)
        pos = {float(v): i for i, v in enumerate(keep)}
        for i, v in enumerate(values):
            col_for_value[i] = pos.get(float(v),
                                       len(keep) if has_other else 0)
        rows = np.arange(len(x))
        idx = np.searchsorted(values, x)
        idx_clip = np.clip(idx, 0, len(values) - 1)
        valid = idx < len(values)
        valid[valid] &= values[idx_clip[valid]] == x[valid]
        B = np.zeros((len(x), ncol))
        B[rows[valid], col_for_value[idx_clip[valid]]] = 1.0
        center = B.mean(axis=0)
        obj = ("category", (values, col_for_value, center, ncol))
        return B, center, obj

    def _v3b_block(self, x, rank_cap):
        if rank_cap is None or rank_cap <= 0:
            ones, u, lo, hi = _span_linear(x)
            return (np.column_stack([ones, u]), np.ones_like(x) * 0.5,
                    ("v3b_linear", (lo, hi)))
        Q, w, info = _orthogonal_spline(x, self.n_knots, self.degree,
                                        min_rank=1)
        if Q is None:
            ones, u, lo, hi = _span_linear(x)
            return (np.column_stack([ones, u]), np.ones_like(x) * 0.5,
                    ("v3b_linear", (lo, hi)))
        rank = int(min(rank_cap, Q.shape[1]))
        Q = Q[:, :rank]
        w = w[:rank]
        info = dict(info)
        info["rank"] = rank
        info["w"] = w
        ones, u = _span_linear(x)[:2]
        B = np.column_stack([ones, u, Q])
        obj = ("v3b", info)
        return B, None, obj

    def _make_basis(self, X):
        X = np.asarray(X, float)
        n, d = X.shape
        self.keep_, self.raw_idx_ = [], []
        self.min_ = np.empty(d)
        self.max_ = np.empty(d)
        self.bases_, self.penalties_, self.width_penalties_ = [], [], []
        self.kind_, self.rank_used_ = [], []
        self.cat_means_ = []
        caps = getattr(self, "rank_caps", None) or {}
        for j in range(d):
            x = X[:, j]
            if np.std(x) < 1e-10:
                self.min_[j], self.max_[j] = x.min(), x.max()
                continue
            self.keep_.append(len(self.keep_))
            self.raw_idx_.append(j)
            self.min_[j], self.max_[j] = x.min(), x.max()
            if j in self.categorical_idx:
                B, center, obj = self._category_block(x)
                kind = "category"
                k = B.shape[1]
                P = np.eye(k)
                Qw = np.eye(k)
                rank = 0
            else:
                B, center, obj = self._v3b_block(
                    x, caps.get(j) if getattr(self, "explicit_linear", False)
                    else None) if getattr(self, "explicit_linear", False) \
                    else self._legacy_block(x)
                if getattr(self, "explicit_linear", False):
                    kind = "v3b"
                    k = B.shape[1]
                    rank = k - 2
                    w = np.zeros(k)
                    if rank > 0:
                        # recover eigenvalues from the stored Q via the same
                        # construction; recompute once (cheap relative to fit)
                        _, ww, _ = _orthogonal_spline(
                            x, self.n_knots, self.degree, min_rank=1)
                        w[2:2 + rank] = ww[:rank]
                    P = np.diag(w)
                    Qw = np.diag([0.0, 1.0] + [1e6] * rank)
                else:
                    kind = self._legacy_kind_
                    k = B.shape[1]
                    P = self._legacy_P_
                    Qw = self._legacy_Q_
                    rank = 0
            self.bases_.append(obj)
            self.cat_means_.append(center if kind == "category" else None)
            self.penalties_.append(P)
            self.width_penalties_.append(Qw)
            self.kind_.append(kind)
            self.rank_used_.append(rank)
        self.min_ = self.min_.copy()
        self.max_ = self.max_.copy()
        self.perf_mult_ = np.ones(len(self.keep_))
        return self._transform(X)

    # -- legacy block builder (same as FuzzyAdditiveLogit._make_basis) -----
    def _legacy_block(self, x):
        uniq = len(np.unique(x))
        B = None
        kind = "linear"
        if uniq > LOW_CARD_MAX_UNIQUE:
            try:
                probs = np.linspace(0, 1, self.n_knots + 2)[1:-1]
                knots = np.unique(np.round(np.quantile(x, probs), 12))
                if len(knots) >= 1:
                    st = SplineTransformer(
                        knots=knots.reshape(-1, 1), degree=self.degree,
                        extrapolation="constant", include_bias=False)
                    B = st.fit_transform(x.reshape(-1, 1))
                    if (not np.all(np.isfinite(B))) or B.min() < -1e-9 \
                            or B.shape[1] < 2:
                        B = None
                    else:
                        self._legacy_st_ = st
                        kind = "spline"
            except Exception:
                B = None
        if B is None:
            lo, hi = float(x.min()), float(x.max())
            B = np.column_stack([
                np.ones_like(x),
                np.clip((x - lo) / (hi - lo), 0, 1) if hi > lo
                else np.zeros_like(x)])
            obj = ("linear_v2", (lo, hi))
            kind = "linear"
            k = B.shape[1]
            P = np.zeros((k, k))
            Qw = np.diag([0.0] + [1.0] * (k - 1))
        else:
            obj = ("spline", self._legacy_st_)
            k = B.shape[1]
            D2 = np.diff(np.eye(k), n=2, axis=0)
            P = D2.T @ D2
            D1 = np.diff(np.eye(k), n=1, axis=0)
            Qw = D1.T @ D1
        center = B.mean(axis=0)
        self._legacy_kind_ = kind
        self._legacy_P_ = P
        self._legacy_Q_ = Qw
        return B, center, obj

    def _transform(self, X):
        X = np.asarray(X, float)
        out = []
        for pos, j in enumerate(self.raw_idx_):
            kind, obj = self.bases_[pos]
            if kind == "category":
                # do NOT clip: an unseen level must stay unseen (effect 0)
                x = np.asarray(X[:, j], float)
            else:
                x = np.clip(X[:, j], self.min_[j], self.max_[j])
            if kind == "category":
                values, col_for_value, center, ncol = obj
                B = np.zeros((len(x), ncol))
                idx = np.searchsorted(values, x)
                idx_clip = np.clip(idx, 0, len(values) - 1)
                valid = idx < len(values)
                valid[valid] &= values[idx_clip[valid]] == x[valid]
                rows = np.arange(len(x))
                B[rows[valid], col_for_value[idx_clip[valid]]] = 1.0
                B[valid] = B[valid] - center
                B[~valid] = 0.0
                out.append(B)
            elif kind == "v3b":
                info = obj
                lo, hi = info["lo"], info["hi"]
                span = hi - lo
                u = np.clip((x - lo) / span, 0, 1) if span > 1e-12 \
                    else np.zeros_like(x)
                S = info["st"].transform(x.reshape(-1, 1))
                A = np.column_stack([np.ones_like(x), u])
                Sr = S - A @ info["coef"]
                Q = Sr @ info["T"] @ info["V"]
                Q = Q[:, :info["rank"]]
                out.append(np.column_stack([np.ones_like(x), u, Q]))
            elif kind == "v3b_linear":
                lo, hi = obj
                span = hi - lo
                u = np.clip((x - lo) / span, 0, 1) if span > 1e-12 \
                    else np.zeros_like(x)
                out.append(np.column_stack([np.ones_like(x), u]))
            elif kind == "spline":
                out.append(obj.transform(x.reshape(-1, 1)))
            elif kind == "linear_v2":
                lo, hi = obj
                span = hi - lo
                u = np.clip((x - lo) / span, 0, 1) if span > 1e-12 \
                    else np.zeros_like(x)
                out.append(np.column_stack([np.ones_like(x), u]))
            else:
                raise ValueError(f"unknown basis {kind}")
        return out

    def _fit_state(self, blocks, yf, b0, coef, ul, ur, n):
        # The width-aware implementation lives on V3B (which subclasses this
        # class); resolving it here keeps one copy of the optimiser.
        return FuzzyAdditiveLogitV3B._fit_state(
            self, blocks, yf, b0, coef, ul, ur, n)

    # -- widths: keep the vertex basis signed, use a non-negative width basis -
    def _width_of(self, B, kind, pos):
        if kind == "category":
            c = self.cat_means_[pos]
            return B + c if c is not None else B
        return B

    def _etas(self, X_blocks, b0, coef, ul, ur, extra=None):
        n = len(X_blocks[0]) if X_blocks else 1
        eta_v = np.full(n, b0)
        delta_l = np.zeros(n)
        delta_r = np.zeros(n)
        for pos, B in enumerate(X_blocks):
            kind = self.kind_[pos] if pos < len(self.kind_) else ""
            eta_v = eta_v + (B - self.center_[pos]) @ coef[pos]
            W = self._width_of(B, kind, pos)
            delta_l = delta_l + W @ ul[pos]
            delta_r = delta_r + W @ ur[pos]
        etas = [eta_v - delta_l, eta_v, eta_v + delta_r]
        if extra is not None:
            etas = [e + extra for e in etas]
        return etas


# ---------------------------------------------------------------------------
# V3-B estimator: explicit linear + orthogonal spline + rank caps
# ---------------------------------------------------------------------------
class FuzzyAdditiveLogitV3B(FuzzyAdditiveLogitV3A):
    def __init__(self, *args, rank_caps=None, **kwargs):
        super().__init__(*args, categorical_idx=(), **kwargs)
        self.rank_caps = dict(rank_caps or {})
        self.explicit_linear = True

    def _width_of(self, B, kind, pos):
        """Non-negative width basis: keep [1, u], zero the signed spline part."""
        if kind != "v3b" or B.shape[1] <= 2:
            return B
        W = B.copy()
        W[:, 2:] = 0.0
        return W

    def _fit_state(self, blocks, yf, b0, coef, ul, ur, n):
        hist = []
        curve = None
        if self.record_curve and self._curve_blocks_ is not None:
            curve = {"sweep": [], "train_loss": [], "val_loss": [],
                     "val_auc": []}
            yv = self._curve_y_
            yf_val = np.column_stack([yv, yv, yv])
            from sklearn.metrics import roc_auc_score
        etas = self._etas(blocks, b0, coef, ul, ur)
        obj = self._objective(blocks, yf, b0, coef, ul, ur, etas)
        for sweep in range(self.n_sweeps):
            grad = 0.0
            hess = 0.0
            for s in range(3):
                p = 1.0 / (1.0 + np.exp(-np.clip(etas[s], -40, 40)))
                d = np.clip(p * (1 - p), 1e-6, None)
                grad += 2.0 * np.mean((p - yf[:, s]) * d)
                hess += 2.0 * np.mean(d * d)
            b0, coef, ul, ur, etas, obj = self._line_search(
                blocks, yf, b0, coef, ul, ur, etas, obj,
                db0=-grad / (hess + 1e-10))
            for pos, B in enumerate(blocks):
                kind = self.kind_[pos]
                center = np.zeros(B.shape[1]) if kind == "category" \
                    else self.center_[pos]
                Bc = B - center
                W = self._width_of(B, kind, pos)
                lam_j = self.lam * self.perf_mult_[pos]
                P, Q = self.penalties_[pos], self.width_penalties_[pos]
                p = [1.0 / (1.0 + np.exp(-np.clip(e, -40, 40))) for e in etas]
                d = [np.clip(v * (1 - v), 1e-6, None) for v in p]

                grad_v = lam_j * (P @ coef[pos])
                A_v = lam_j * P
                for s in range(3):
                    grad_v += (2.0 / n) * Bc.T @ ((p[s] - yf[:, s]) * d[s])
                    A_v += (2.0 / n) * Bc.T @ (d[s][:, None] * Bc)
                dv = -self._safe_solve(A_v, grad_v)
                b0, coef, ul, ur, etas, obj = self._line_search(
                    blocks, yf, b0, coef, ul, ur, etas, obj,
                    dcoef={pos: dv})

                p = [1.0 / (1.0 + np.exp(-np.clip(e, -40, 40))) for e in etas]
                d = [np.clip(v * (1 - v), 1e-6, None) for v in p]
                grad_l = -(2.0 / n) * W.T @ ((p[0] - yf[:, 0]) * d[0]) \
                    + lam_j * (Q @ ul[pos])
                A_l = (2.0 / n) * W.T @ (d[0][:, None] * W) + lam_j * Q
                dl = -self._safe_solve(A_l, grad_l)
                b0, coef, ul, ur, etas, obj = self._line_search(
                    blocks, yf, b0, coef, ul, ur, etas, obj,
                    dul={pos: dl})

                p = [1.0 / (1.0 + np.exp(-np.clip(e, -40, 40))) for e in etas]
                d = [np.clip(v * (1 - v), 1e-6, None) for v in p]
                grad_r = (2.0 / n) * W.T @ ((p[2] - yf[:, 2]) * d[2]) \
                    + lam_j * (Q @ ur[pos])
                A_r = (2.0 / n) * W.T @ (d[2][:, None] * W) + lam_j * Q
                dr = -self._safe_solve(A_r, grad_r)
                b0, coef, ul, ur, etas, obj = self._line_search(
                    blocks, yf, b0, coef, ul, ur, etas, obj,
                    dur={pos: dr})
            hist.append(obj)
            if curve is not None:
                etas_v = self._etas(self._curve_blocks_, b0, coef, ul, ur)
                val_obj = self._objective(self._curve_blocks_, yf_val, b0,
                                          coef, ul, ur, etas_v)
                pv = defuzzify(np.column_stack(
                    [1.0 / (1.0 + np.exp(-np.clip(e, -40, 40)))
                     for e in etas_v]))
                try:
                    from sklearn.metrics import roc_auc_score
                    val_auc = float(roc_auc_score(self._curve_y_, pv))
                except Exception:
                    val_auc = float("nan")
                curve["sweep"].append(len(hist))
                curve["train_loss"].append(float(obj))
                curve["val_loss"].append(float(val_obj))
                curve["val_auc"].append(val_auc)
            if sweep >= 5 and abs(hist[-2] - hist[-1]) < self.tol * max(
                    1.0, abs(hist[-2])):
                break
        self.history_ = {"sweep": list(range(1, len(hist) + 1)),
                         "objective": hist,
                         "loss": [float(v) for v in hist]}
        self.curve_ = curve
        return b0, coef, ul, ur


# ---------------------------------------------------------------------------
# V3 ensemble: one GAM-family arm, no adaptive/GA2M/synergy sub-variants
# ---------------------------------------------------------------------------
class FuzzyEnsembleV3:
    """Minimal ensemble wrapper for one V3 arm.

    For A the base learner is ``FuzzyAdditiveLogitV3A`` with a category basis;
    for B it is ``FuzzyAdditiveLogitV3B`` with explicit linear terms and
    per-feature rank caps.  The exact-linear endpoint (B with rank 0) is fitted
    by the same ``FuzzyLogitGD`` class used by the M0 FuzzyLogit arm.
    """

    def __init__(self, arm="A", k=10, seed=0, m=M_FUZZ,
                 lam_grid=LAM_GRID, tau_w=TAU_W, n_sweeps=N_SWEEPS,
                 lam=None, categorical_idx=(), rank_caps=None,
                 exact_linear=False, record_curve=False,
                 n_knots=SPLINE_KNOTS):
        if arm not in ("A", "B"):
            raise ValueError(arm)
        self.arm, self.k, self.seed = arm, k, seed
        self.m, self.lam_grid, self.tau_w = m, lam_grid, tau_w
        self.n_sweeps = n_sweeps
        self.n_knots = int(n_knots)
        self.lam_ = lam
        self.categorical_idx = tuple(categorical_idx)
        self.rank_caps = dict(rank_caps or {})
        self.exact_linear = bool(exact_linear)
        self.record_curve = record_curve
        self.rng = np.random.default_rng(seed)
        self.models_, self.kinds_, self.sens_, self.spec_ = [], [], [], []

    def _fuzzy(self, y):
        from config import A_LEFT, A_RIGHT, U_RANGE
        return fuzzify_labels(y, self.m, A_LEFT, A_RIGHT,
                              U_RANGE[0], U_RANGE[1], self.rng)

    def _new_model(self, curve=False):
        if self.arm == "A":
            return FuzzyAdditiveLogitV3A(
                lam=self.lam_, n_sweeps=self.n_sweeps,
                n_knots=self.n_knots,
                categorical_idx=self.categorical_idx, record_curve=curve)
        if self.exact_linear:
            raise RuntimeError("exact linear endpoint uses _new_linear")
        return FuzzyAdditiveLogitV3B(
            lam=self.lam_, n_sweeps=self.n_sweeps,
            n_knots=self.n_knots,
            rank_caps=self.rank_caps, record_curve=curve)

    def _new_linear(self):
        from config import EPOCHS_LINEAR, LR_LINEAR
        return FuzzyLogitGD(learning_rate=LR_LINEAR, epochs=EPOCHS_LINEAR,
                            seed=int(self.rng.integers(1e6)),
                            record_every=max(1, EPOCHS_LINEAR // 40))

    def _select_lam(self, Xtr, ytr, Xv, yv):
        if self.lam_ is not None:
            return self.lam_
        if self.exact_linear:
            self.lam_ = LAM_LINEAR_LIMIT
            return self.lam_
        # Match M0: lambda is selected by a *separate* selector object, so the
        # ensemble RNG is untouched before SMOTE-DSR (bitwise no-category
        # control against the archived FuzzyGAM).
        sel_rng = np.random.default_rng(self.seed)
        yf = fuzzify_labels(ytr, self.m, A_LEFT, A_RIGHT, U_RANGE[0],
                            U_RANGE[1], sel_rng)
        best, best_lam = -1.0, self.lam_grid[0]
        for lam in self.lam_grid:
            self.lam_ = float(lam)
            mdl = self._new_model().fit(Xtr, yf)
            auc = roc_auc_score(yv, defuzzify(mdl.predict_fuzzy(Xv)))
            if auc > best:
                best, best_lam = auc, float(lam)
        self.lam_ = best_lam
        return self.lam_

    def fit(self, Xtr, ytr, Xv, yv):
        Xtr, Xv = np.asarray(Xtr, float), np.asarray(Xv, float)
        self._select_lam(Xtr, ytr, Xv, yv)
        subsets = smote_dsr_safe(Xtr, ytr, self.k, self.rng,
                                 self.categorical_idx) \
            if self.arm == "A" and self.categorical_idx \
            else smote_dsr(Xtr, ytr, self.k, self.rng)
        self.models_, self.kinds_, self.sens_, self.spec_ = [], [], [], []
        for si, (Xs, ys) in enumerate(subsets):
            yf = self._fuzzy(ys)
            curve = bool(self.record_curve and si == 0)
            if self.exact_linear:
                mdl = self._new_linear().fit(Xs, yf)
                kind = "linear"
            else:
                mdl = self._new_model(curve=curve).fit(Xs, yf)
                kind = "v3a" if self.arm == "A" else "v3b"
            self.models_.append(mdl)
            self.kinds_.append(kind)
            pf = mdl.predict_fuzzy(Xv)
            s, p = sens_spec(yv, defuzzify(pf), self.tau_w)
            self.sens_.append(s)
            self.spec_.append(p)
            if hasattr(mdl, "release_training_cache"):
                mdl.release_training_cache()
        return self._finalize_aggregation(Xv, yv)

    def _finalize_aggregation(self, Xv, yv):
        from config import COST_RATIO_FN_FP
        val_preds = np.stack([m.predict_fuzzy(Xv) for m in self.models_],
                             axis=1)
        agg = fwe_aggregate(val_preds, self.sens_, self.spec_, self.tau_w,
                            mode="original", cost_ratio=COST_RATIO_FN_FP)
        from models_v2 import tune_threshold
        self.tau_ = tune_threshold(yv, defuzzify(agg))
        return self

    def predict_fuzzy(self, X):
        preds = np.stack([m.predict_fuzzy(X) for m in self.models_], axis=1)
        from config import COST_RATIO_FN_FP
        return fwe_aggregate(preds, self.sens_, self.spec_, self.tau_w,
                             mode="original", cost_ratio=COST_RATIO_FN_FP)

    def predict_score(self, X):
        return defuzzify(self.predict_fuzzy(X))


# ---------------------------------------------------------------------------
# V3-B rank plan and configuration selection
# ---------------------------------------------------------------------------
def v3b_rank_plan(Xtr, ytr, n_knots, degree=SPLINE_DEGREE):
    """Rank budget from the pre-resampling positive count E (prereg §4)."""
    Xtr = np.asarray(Xtr, float)
    E = int(np.asarray(ytr).sum())
    d = int(sum(len(np.unique(Xtr[:, j])) > LOW_CARD_MAX_UNIQUE
                for j in range(Xtr.shape[1])))
    total_cap = int(np.floor(E / 10.0))
    per_cap = int(np.floor(E / (10.0 * d))) if d > 0 else 0
    avail, cand = {}, []
    for j in range(Xtr.shape[1]):
        a = _v3b_available_rank(Xtr[:, j], n_knots, degree)
        if a > 0:
            cand.append(j)
            avail[j] = a
    full = {j: int(min(avail[j], per_cap)) for j in cand}
    total_full = int(sum(full.values()))
    budgets = {0: {}}
    if total_full > 0:
        budgets[total_full] = dict(full)
        if total_cap < sum(avail.values()) and total_full > 1:
            mid = total_full // 2
            if mid not in budgets:
                base, rem = divmod(mid, max(1, d))
                caps = {j: int(min(full[j], base + (1 if idx < rem else 0)))
                        for idx, j in enumerate(cand)}
                budgets[mid] = caps
    return {
        "E": E, "d": d, "total_cap": total_cap, "per_feature_cap": per_cap,
        "available": avail, "full_caps": full, "budgets": budgets,
        "n_knots": int(n_knots),
    }


def _stratified_bootstrap_auc(y, score, rng, n_boot=500):
    y = np.asarray(y, int)
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    aucs = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(pos, len(pos), replace=True),
                              rng.choice(neg, len(neg), replace=True)])
        try:
            aucs.append(roc_auc_score(y[idx], np.asarray(score)[idx]))
        except Exception:
            pass
    return float(np.std(aucs, ddof=1)) if len(aucs) > 1 else float("nan")


def select_v3b(Xtr, ytr, Xv, yv, seed, m=M_FUZZ, n_sweeps=N_SWEEPS,
               lam_grid=LAM_GRID, degree=SPLINE_DEGREE, n_boot=500):
    """Select K, lambda and nonlinear rank under the one-SE rule.

    Candidates are evaluated with a single base learner (the M0 lambda
    selection uses a single learner too; the final arm is the 10-learner
    ensemble).  The exact-linear candidate is fitted by ``FuzzyLogitGD``.
    """
    Xtr, Xv = np.asarray(Xtr, float), np.asarray(Xv, float)
    ytr, yv = np.asarray(ytr, int), np.asarray(yv, int)
    yf = fuzzify_labels(ytr, m, A_LEFT, A_RIGHT, U_RANGE[0], U_RANGE[1],
                        np.random.default_rng(seed))
    candidates = []
    lam_valid = [float(l) for l in lam_grid if float(l) < LAM_LINEAR_LIMIT]

    lin = FuzzyLogitGD(seed=int(seed) % (2 ** 31 - 1))
    lin.fit(Xtr, yf)
    lin_score = defuzzify(lin.predict_fuzzy(Xv))
    candidates.append({"kind": "linear", "K": 0, "lam": LAM_LINEAR_LIMIT,
                       "rank_caps": {}, "total_rank": 0,
                       "val_auc": float(roc_auc_score(yv, lin_score)),
                       "score": lin_score})

    for K in (3, 5):
        plan = v3b_rank_plan(Xtr, ytr, K, degree)
        for budget, caps in plan["budgets"].items():
            if budget == 0:
                continue
            for lam in lam_valid:
                mdl = FuzzyAdditiveLogitV3B(
                    n_knots=K, degree=degree, lam=lam,
                    n_sweeps=n_sweeps, rank_caps=caps).fit(Xtr, yf)
                score = defuzzify(mdl.predict_fuzzy(Xv))
                candidates.append({
                    "kind": "gam", "K": int(K), "lam": float(lam),
                    "rank_caps": {int(j): int(r) for j, r in caps.items()},
                    "total_rank": int(sum(caps.values())),
                    "val_auc": float(roc_auc_score(yv, score)),
                    "score": score})

    best = max(candidates, key=lambda c: c["val_auc"])
    se = _stratified_bootstrap_auc(yv, best["score"],
                                   np.random.default_rng(seed + 17),
                                   n_boot=n_boot)
    threshold = best["val_auc"] - (se if np.isfinite(se) else 0.0)
    eligible = [c for c in candidates if c["val_auc"] >= threshold]
    # smallest total rank, then largest lambda, then smaller K
    chosen = sorted(eligible, key=lambda c: (
        c["total_rank"], -float(c["lam"]), int(c["K"])))[0]
    chosen = {k: v for k, v in chosen.items() if k != "score"}
    chosen["selection"] = {
        "best_val_auc": float(best["val_auc"]),
        "se": float(se) if np.isfinite(se) else None,
        "threshold": float(threshold),
        "n_boot": int(n_boot),
        "n_candidates": len(candidates),
        "eligible": len(eligible),
    }
    return chosen


def exact_linear_ensemble(seed, k=10, m=M_FUZZ, tau_w=TAU_W):
    """Reference exact-linear endpoint, identical to the M0 FuzzyLogit arm."""
    return FuzzyEnsembleV3(arm="B", k=k, seed=seed, m=m, tau_w=tau_w,
                           exact_linear=True)
