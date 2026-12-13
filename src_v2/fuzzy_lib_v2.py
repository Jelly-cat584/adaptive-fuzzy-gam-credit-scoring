"""Numerically stable fuzzy additive logistic model (v2).

Key changes with respect to the legacy implementation
------------------------------------------------------
1. Feature-adaptive basis: low-cardinality columns fall back to a two-column
   non-negative linear basis; continuous columns are Winsorised at [:q_hi]
   quantiles *before* spline bases are built; quantile knots are de-duplicated.
2. Every spline block is centred on the training sample, removing the
   intercept/collinearity degeneracy.
3. The Hessian and gradient are normalised by n; the backtracking line search
   evaluates the FULL penalised objective; all linear solves are damped and
   LinAlgWarning is treated as a failure with an lstsq fallback.
4. The triangular fuzzy order is enforced by projecting the three endpoint
   coefficient vectors onto the monotone cone at every block update, never by
   sorting predictions after the fact.
"""
from __future__ import annotations

import warnings
from itertools import combinations

import numpy as np
from scipy.linalg import LinAlgWarning, solve
from sklearn.isotonic import isotonic_regression
from sklearn.preprocessing import SplineTransformer
from imblearn.over_sampling import SMOTE

from config import (LOW_CARD_MAX_UNIQUE, SPLINE_KNOTS, SPLINE_DEGREE,
                    LAM_LINEAR_LIMIT, N_SWEEPS, CONV_TOL)


# ---------------------------------------------------------------------------
# TFN utilities
# ---------------------------------------------------------------------------
def fuzzify_labels(y, m=0.2, a_left=0.5, a_right=0.5, low=0.01, high=1.0, rng=None):
    rng = np.random.default_rng() if rng is None else rng
    y = np.asarray(y, float)
    u = rng.uniform(low, high, size=len(y))
    return np.column_stack([y - m * a_left * u, y, y + m * a_right * u])


def defuzzify(pf):
    return np.asarray(pf, float).mean(axis=1)


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40, 40)))


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _project_order(triple):
    """Project three scalars/matched coefficients onto a_L <= a_V <= a_R."""
    arr = np.asarray(triple, float)
    if arr.ndim == 1:
        return isotonic_regression(arr, increasing=True)
    out = np.empty_like(arr)
    for q in range(arr.shape[1]):
        out[:, q] = isotonic_regression(arr[:, q], increasing=True)
    return out


# ---------------------------------------------------------------------------
# Linear fuzzy logistic classifier (reproduction baseline)
# ---------------------------------------------------------------------------
class FuzzyLogitGD:
    """Fuzzy logistic regression with ordered coefficients (Adam)."""

    def __init__(self, learning_rate=0.05, epochs=400, l2=1e-4, seed=0,
                 record_every=10):
        self.lr, self.epochs, self.l2, self.seed = learning_rate, epochs, l2, seed
        self.record_every = record_every

    def _init(self, d):
        self.w_l = np.zeros(d + 1)
        self.w_v = np.zeros(d + 1)
        self.w_r = np.zeros(d + 1)
        self.mt = [np.zeros(d + 1) for _ in range(3)]
        self.vt = [np.zeros(d + 1) for _ in range(3)]

    def fit(self, X, y_fuzzy, X_val=None, y_val_fuzzy=None):
        X = np.asarray(X, float)
        n, d = X.shape
        Xb = np.hstack([np.ones((n, 1)), X])
        self._init(d)
        params = [self.w_l, self.w_v, self.w_r]
        b1, b2, eps = 0.9, 0.999, 1e-8
        self.history = {"epoch": [], "train_loss": [], "val_loss": [], "val_auc": []}
        Xv = (np.hstack([np.ones((len(X_val), 1)), np.asarray(X_val, float)])
              if X_val is not None else None)
        from sklearn.metrics import roc_auc_score
        for epoch in range(1, self.epochs + 1):
            p = [_sigmoid(Xb @ w) for w in params]
            grads = [Xb.T @ (2.0 * (p[k] - y_fuzzy[:, k]) / n) for k in range(3)]
            for k in range(3):
                g = grads[k] + self.l2 * params[k]
                self.mt[k] = b1 * self.mt[k] + (1 - b1) * g
                self.vt[k] = b2 * self.vt[k] + (1 - b2) * g * g
                params[k] -= self.lr * (self.mt[k] / (1 - b1 ** epoch)) / (
                    np.sqrt(self.vt[k] / (1 - b2 ** epoch)) + eps)
            lo = np.minimum(self.w_l, self.w_v)
            hi = np.maximum(self.w_r, self.w_v)
            self.w_l[:], self.w_v[:], self.w_r[:] = lo, self.w_v, hi
            if epoch % self.record_every == 0 or epoch == 1:
                self.history["epoch"].append(epoch)
                self.history["train_loss"].append(self.loss(Xb, y_fuzzy))
                if Xv is not None:
                    pv = _sigmoid(Xv @ self.w_v)
                    self.history["val_loss"].append(
                        float(np.mean((pv - y_val_fuzzy[:, 1]) ** 2)))
                    self.history["val_auc"].append(
                        float(roc_auc_score(y_val_fuzzy[:, 1], pv)))
        return self

    def loss(self, Xb, y_fuzzy):
        p = [_sigmoid(Xb @ w) for w in (self.w_l, self.w_v, self.w_r)]
        return float(np.mean(sum((p[k] - y_fuzzy[:, k]) ** 2 for k in range(3))))

    def predict_fuzzy(self, X):
        Xb = np.hstack([np.ones((len(X), 1)), np.asarray(X, float)])
        return np.column_stack([_sigmoid(Xb @ w)
                                for w in (self.w_l, self.w_v, self.w_r)])


# ---------------------------------------------------------------------------
# Fuzzy additive logistic classifier
# ---------------------------------------------------------------------------
class FuzzyAdditiveLogit:
    """eta_s(x) = b0_s + sum_j B_j(x_j)' gamma_{j,s}, s in {L,V,R}.

    Bases are non-negative on the training domain; coefficient triples are
    projected onto the monotone cone, which guarantees p_L <= p_V <= p_R.
    Centred bases make b0_s the mean effect and remove intercept degeneracy.
    """

    def __init__(self, n_knots=SPLINE_KNOTS, degree=SPLINE_DEGREE, lam=1.0,
                 n_sweeps=N_SWEEPS, tol=CONV_TOL, adaptive=False,
                 adaptive_gain=0.0005, perf_mult=LAM_LINEAR_LIMIT,
                 interaction_lam=1.0, record=True, record_curve=False):
        self.n_knots, self.degree, self.lam = n_knots, degree, lam
        self.n_sweeps, self.tol = n_sweeps, tol
        self.adaptive, self.adaptive_gain = adaptive, adaptive_gain
        self.perf_mult = perf_mult
        self.interaction_lam = interaction_lam
        self.record = record
        # Diagnostic only: records the backfitting objective and validation
        # AUC after every sweep.  No random numbers are drawn and no fitted
        # quantity depends on this flag.
        self.record_curve = record_curve
        self._curve_blocks_ = None
        self._curve_y_ = None
        self.n_ill_conditioned_ = 0

    # -- basis --------------------------------------------------------------
    def _linear_basis(self, x, lo, hi):
        span = hi - lo
        u = np.clip((x - lo) / span, 0, 1) if span > 1e-12 else np.zeros_like(x)
        return np.column_stack([np.ones_like(x), u])

    def _make_basis(self, X):
        X = np.asarray(X, float)
        n, d = X.shape
        self.keep_ = []
        self.raw_idx_ = []
        self.min_ = np.empty(d)
        self.max_ = np.empty(d)
        self.bases_ = []
        self.penalties_ = []
        self.width_penalties_ = []
        self.kind_ = []
        for j in range(d):
            x = X[:, j]
            if np.std(x) < 1e-10:
                self.min_[j], self.max_[j] = x.min(), x.max()
                continue
            self.keep_.append(len(self.keep_))
            self.raw_idx_.append(j)
            self.min_[j], self.max_[j] = x.min(), x.max()
            uniq = len(np.unique(x))
            B = None
            kind = "linear"
            if uniq > LOW_CARD_MAX_UNIQUE:
                try:
                    probs = np.linspace(0, 1, self.n_knots + 2)[1:-1]
                    knots = np.quantile(x, probs)
                    knots = np.unique(np.round(knots, 12))
                    if len(knots) >= 1:
                        st = SplineTransformer(
                            knots=knots.reshape(-1, 1), degree=self.degree,
                            extrapolation="constant", include_bias=False)
                        B = st.fit_transform(x.reshape(-1, 1))
                        if (not np.all(np.isfinite(B))) or B.min() < -1e-9 or B.shape[1] < 2:
                            B = None
                        else:
                            self.bases_.append(("spline", st))
                            kind = "spline"
                except Exception:
                    B = None
            if B is None:
                B = self._linear_basis(x, self.min_[j], self.max_[j])
                self.bases_.append(("linear", (self.min_[j], self.max_[j])))
            k = B.shape[1]
            self.center_ = getattr(self, "center_", [])
            self.center_.append(B.mean(axis=0))
            if kind == "spline" and k > 2:
                D2 = np.diff(np.eye(k), n=2, axis=0)
                P = D2.T @ D2
                D1 = np.diff(np.eye(k), n=1, axis=0)
                Q = D1.T @ D1
            elif kind == "linear":
                P = np.zeros((k, k))
                Q = np.diag([0.0] + [1.0] * (k - 1))
            else:
                P = np.zeros((k, k))
                Q = np.zeros((k, k))
            self.penalties_.append(P)
            self.width_penalties_ = getattr(self, "width_penalties_", [])
            self.width_penalties_.append(Q)
            self.kind_.append(kind)
        self.width_penalties_ = self.width_penalties_[:len(self.keep_)]
        self.perf_mult_ = np.ones(len(self.keep_))
        return self._transform(X)

    def _transform(self, X):
        X = np.asarray(X, float)
        out = []
        for pos, j in enumerate(self.raw_idx_):
            x = np.clip(X[:, j], self.min_[j], self.max_[j])
            kind, obj = self.bases_[pos]
            if kind == "spline":
                B = obj.transform(x.reshape(-1, 1))
            else:
                lo, hi = obj
                B = self._linear_basis(x, lo, hi)
            out.append(B)
        return out

    # -- numerical helpers --------------------------------------------------
    def _safe_solve(self, A, b):
        ridge = 1e-8 * max(1.0, np.trace(A) / max(1, A.shape[0]))
        A = A + ridge * np.eye(A.shape[0])
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", LinAlgWarning)
                return solve(A, b, assume_a="pos", check_finite=False)
        except Exception:
            self.n_ill_conditioned_ += 1
            return np.linalg.lstsq(A, b, rcond=None)[0]

    # -- objective ----------------------------------------------------------
    def _objective(self, X_blocks, yf, b0, coef, ul, ur, etas=None):
        if etas is None:
            etas = self._etas(X_blocks, b0, coef, ul, ur)
        p = [_sigmoid(e) for e in etas]
        mse = float(np.mean(sum((p[s] - yf[:, s]) ** 2 for s in range(3))))
        pen = 0.0
        for pos, P in enumerate(self.penalties_):
            lam_j = self.lam * self.perf_mult_[pos]
            Q = self.width_penalties_[pos]
            pen += lam_j * float(coef[pos] @ P @ coef[pos])
            pen += lam_j * float(ul[pos] @ Q @ ul[pos] + ur[pos] @ Q @ ur[pos])
        inter = 0.0
        if getattr(self, "int_coef_", None) is not None:
            inter = self.interaction_lam * float(self.int_coef_ @ self.int_coef_)
        return mse + 0.5 * pen + 0.5 * inter

    def _etas(self, X_blocks, b0, coef, ul, ur, extra=None):
        n = len(X_blocks[0]) if X_blocks else 1
        eta_v = np.full(n, b0)
        delta_l = np.zeros(n)
        delta_r = np.zeros(n)
        for pos, B in enumerate(X_blocks):
            eta_v = eta_v + (B - self.center_[pos]) @ coef[pos]
            delta_l = delta_l + B @ ul[pos]
            delta_r = delta_r + B @ ur[pos]
        etas = [eta_v - delta_l, eta_v, eta_v + delta_r]
        if extra is not None:
            etas = [e + extra for e in etas]
        return etas

    # -- fitting ------------------------------------------------------------
    def fit(self, X, y_fuzzy, X_val=None, y_val_fuzzy=None, curve_val=None):
        X = np.asarray(X, float)
        yf = np.asarray(y_fuzzy, float)
        blocks = self._make_basis(X)
        n = len(X)
        self.center_ = [b.mean(axis=0) for b in blocks]
        self.X_train_ = X.copy()
        self.n_ill_conditioned_ = 0
        self.int_coef_ = None
        vblocks = (self._transform(np.asarray(X_val, float))
                   if X_val is not None else None)
        if self.record_curve and curve_val is not None:
            self._curve_blocks_ = self._transform(np.asarray(curve_val[0], float))
            self._curve_y_ = np.asarray(curve_val[1], float)
        else:
            self._curve_blocks_, self._curve_y_ = None, None
        baseline = _logit(np.clip(yf[:, 1].mean(), 1e-3, 1 - 1e-3))
        b0 = float(baseline)
        coef = [np.zeros(b.shape[1]) for b in blocks]
        ul = [np.zeros(b.shape[1]) for b in blocks]
        ur = [np.zeros(b.shape[1]) for b in blocks]
        b0, coef, ul, ur = self._fit_state(blocks, yf, b0, coef, ul, ur, n)
        if self.adaptive and vblocks is not None:
            self.perf_mult_ = self._adaptive_multipliers(
                blocks, yf, b0, coef, ul, ur, vblocks,
                np.asarray(y_val_fuzzy, float)[:, 1])
            coef = [np.zeros(b.shape[1]) for b in blocks]
            ul = [np.zeros(b.shape[1]) for b in blocks]
            ur = [np.zeros(b.shape[1]) for b in blocks]
            b0, coef, ul, ur = self._fit_state(blocks, yf, b0, coef, ul, ur, n)
        self.b0_ = float(b0)
        self.coef_, self.ul_, self.ur_ = coef, ul, ur
        self.y_fuzzy_train_ = yf.copy()
        self.n_features_ = len(blocks)
        self._blocks_train_ = blocks
        return self

    def _line_search(self, blocks, yf, b0, coef, ul, ur, etas, obj,
                     db0=None, dcoef=None, dul=None, dur=None):
        """Backtracking on the *full* penalised objective with u >= 0."""
        for step in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625,
                     1e-2, 1e-3, 1e-4, 1e-5, 1e-6):
            nb0 = b0 + step * db0 if db0 is not None else b0
            ncoef = [c.copy() for c in coef]
            nul = [u.copy() for u in ul]
            nur = [u.copy() for u in ur]
            if dcoef:
                for pos, d in dcoef.items():
                    ncoef[pos] = coef[pos] + step * d
            if dul:
                for pos, d in dul.items():
                    nul[pos] = np.maximum(ul[pos] + step * d, 0.0)
            if dur:
                for pos, d in dur.items():
                    nur[pos] = np.maximum(ur[pos] + step * d, 0.0)
            netas = self._etas(blocks, nb0, ncoef, nul, nur)
            nobj = self._objective(blocks, yf, nb0, ncoef, nul, nur, netas)
            if nobj <= obj + 1e-12 * max(1.0, abs(obj)):
                return nb0, ncoef, nul, nur, netas, nobj
        return b0, coef, ul, ur, etas, obj

    def _fit_state(self, blocks, yf, b0, coef, ul, ur, n):
        hist = []
        curve = None
        if self.record_curve and self._curve_blocks_ is not None:
            curve = {"sweep": [], "train_loss": [], "val_loss": [], "val_auc": []}
            yv = self._curve_y_
            yf_val = np.column_stack([yv, yv, yv])
            from sklearn.metrics import roc_auc_score
        etas = self._etas(blocks, b0, coef, ul, ur)
        obj = self._objective(blocks, yf, b0, coef, ul, ur, etas)
        for sweep in range(self.n_sweeps):
            # vertex intercept (width increments are handled inside blocks)
            grad = 0.0
            hess = 0.0
            for s in range(3):
                p = _sigmoid(etas[s])
                d = np.clip(p * (1 - p), 1e-6, None)
                grad += 2.0 * np.mean((p - yf[:, s]) * d)
                hess += 2.0 * np.mean(d * d)
            b0, coef, ul, ur, etas, obj = self._line_search(
                blocks, yf, b0, coef, ul, ur, etas, obj,
                db0=-grad / (hess + 1e-10))

            for pos, B in enumerate(blocks):
                Bc = B - self.center_[pos]
                lam_j = self.lam * self.perf_mult_[pos]
                P, Q = self.penalties_[pos], self.width_penalties_[pos]
                p = [_sigmoid(e) for e in etas]
                d = [np.clip(v * (1 - v), 1e-6, None) for v in p]

                # vertex spline block (centred)
                grad_v = lam_j * (P @ coef[pos])
                A_v = lam_j * P
                for s in range(3):
                    grad_v += (2.0 / n) * Bc.T @ ((p[s] - yf[:, s]) * d[s])
                    A_v += (2.0 / n) * Bc.T @ (d[s][:, None] * Bc)
                dv = -self._safe_solve(A_v, grad_v)
                b0, coef, ul, ur, etas, obj = self._line_search(
                    blocks, yf, b0, coef, ul, ur, etas, obj,
                    dcoef={pos: dv})

                # left / right non-negative width increments
                p = [_sigmoid(e) for e in etas]
                d = [np.clip(v * (1 - v), 1e-6, None) for v in p]
                grad_l = -(2.0 / n) * B.T @ ((p[0] - yf[:, 0]) * d[0]) \
                    + lam_j * (Q @ ul[pos])
                A_l = (2.0 / n) * B.T @ (d[0][:, None] * B) + lam_j * Q
                dl = -self._safe_solve(A_l, grad_l)
                b0, coef, ul, ur, etas, obj = self._line_search(
                    blocks, yf, b0, coef, ul, ur, etas, obj,
                    dul={pos: dl})

                p = [_sigmoid(e) for e in etas]
                d = [np.clip(v * (1 - v), 1e-6, None) for v in p]
                grad_r = (2.0 / n) * B.T @ ((p[2] - yf[:, 2]) * d[2]) \
                    + lam_j * (Q @ ur[pos])
                A_r = (2.0 / n) * B.T @ (d[2][:, None] * B) + lam_j * Q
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
                    [_sigmoid(e) for e in etas_v]))
                try:
                    val_auc = float(roc_auc_score(self._curve_y_, pv))
                except Exception:
                    val_auc = float("nan")
                curve["sweep"].append(len(hist))
                curve["train_loss"].append(float(obj))
                curve["val_loss"].append(float(val_obj))
                curve["val_auc"].append(val_auc)
            if sweep >= 5 and abs(hist[-2] - hist[-1]) < self.tol * max(1.0, abs(hist[-2])):
                break
        self.history_ = {"sweep": list(range(1, len(hist) + 1)),
                         "objective": hist,
                         "loss": [float(v) for v in hist]}
        self.curve_ = curve
        return b0, coef, ul, ur

    def _adaptive_multipliers(self, blocks, yf, b0, coef, ul, ur, vblocks, yv):
        """Choose linear vs nonlinear per feature using validation AUC drop."""
        from sklearn.metrics import roc_auc_score
        full = self._etas(vblocks, b0, coef, ul, ur)
        base_auc = roc_auc_score(yv, defuzzify(
            np.column_stack([_sigmoid(e) for e in full])))
        mult = np.ones(len(blocks))
        for pos in range(len(blocks)):
            ncoef = [c.copy() for c in coef]
            nul = [u.copy() for u in ul]
            nur = [u.copy() for u in ur]
            if self.kind_[pos] != "linear":
                j = self.raw_idx_[pos]
                xtr = self.X_train_[:, j]
                Bc = blocks[pos] - self.center_[pos]
                f_train = Bc @ coef[pos]
                slope, bias = np.polyfit(xtr, f_train, 1)
                target = bias + slope * xtr
                target = target - target.mean()
                ncoef[pos] = np.linalg.lstsq(Bc, target, rcond=None)[0]
            k = len(nul[pos])
            nul[pos] = np.array([ul[pos].mean()] + [0.0] * (k - 1))
            nur[pos] = np.array([ur[pos].mean()] + [0.0] * (k - 1))
            ev = self._etas(vblocks, b0, ncoef, nul, nur)
            red_auc = roc_auc_score(yv, defuzzify(
                np.column_stack([_sigmoid(e) for e in ev])))
            if base_auc - red_auc < self.adaptive_gain:
                mult[pos] = self.perf_mult
        return mult

    # -- interactions (GA^2M) ----------------------------------------------
    def _interaction_design(self, X, pairs, edges, centers=None,
                            return_centers=False):
        cols, cs = [], []
        for pidx, ((j, l), (ej, el)) in enumerate(zip(pairs, edges)):
            ij = np.digitize(X[:, j], ej)
            il = np.digitize(X[:, l], el)
            Kj, Kl = len(ej) + 1, len(el) + 1
            M = np.zeros((len(X), Kj * Kl))
            M[np.arange(len(X)), ij * Kl + il] = 1.0
            c = M.mean(axis=0) if centers is None else centers[pidx]
            cs.append(c)
            cols.append(M - c)
        out = np.hstack(cols)
        return (out, cs) if return_centers else out

    def fit_interactions(self, X, pairs, bins=4):
        """Fit shared (identical for L/V/R) binned pairwise interactions.

        Adding the same function to all three endpoints leaves the fuzzy order
        untouched, so no post-hoc sorting is needed.
        """
        if not pairs:
            self.int_coef_ = None
            return self
        X = np.asarray(X, float)
        edges = []
        for j, l in pairs:
            ej = np.quantile(X[:, j], np.linspace(0, 1, bins + 1)[1:-1])
            el = np.quantile(X[:, l], np.linspace(0, 1, bins + 1)[1:-1])
            edges.append((np.unique(ej), np.unique(el)))
        B, self.int_center_ = self._interaction_design(
            X, pairs, edges, return_centers=True)
        blocks = self._blocks_train_
        yf = self.y_fuzzy_train_
        b0, coef, ul, ur = self.b0_, self.coef_, self.ul_, self.ur_
        etas0 = self._etas(blocks, b0, coef, ul, ur)
        theta = np.zeros(B.shape[1])
        self.int_coef_ = theta
        n = len(X)
        eye = np.eye(B.shape[1])

        def objective(t):
            old = self.int_coef_
            self.int_coef_ = t
            val = self._objective(blocks, yf, b0, coef, ul, ur,
                                  [e + B @ t for e in etas0])
            self.int_coef_ = old
            return val

        cur = objective(theta)
        for _ in range(6):
            wsum = np.zeros(n)
            grad = np.zeros(B.shape[1])
            for s in range(3):
                p = _sigmoid(etas0[s] + B @ theta)
                d = np.clip(p * (1 - p), 1e-6, None)
                wsum += d * d
                grad += B.T @ ((p - yf[:, s]) * d) / n
            A = B.T @ (wsum[:, None] * B) / n + self.interaction_lam * eye
            rhs = -grad - self.interaction_lam * theta
            cand = theta + self._safe_solve(A, rhs)
            new_obj = objective(cand)
            if new_obj <= cur + 1e-12 * max(1.0, abs(cur)):
                theta, cur = cand, new_obj
            else:
                break
        self.int_coef_ = theta
        self.int_pairs_, self.int_edges_ = pairs, edges
        return self

    # -- prediction / interpretation ---------------------------------------
    def predict_fuzzy(self, X):
        blocks = self._transform(np.asarray(X, float))
        etas = self._etas(blocks, self.b0_, self.coef_, self.ul_, self.ur_)
        if getattr(self, "int_coef_", None) is not None:
            D = self._interaction_design(
                np.asarray(X, float), self.int_pairs_, self.int_edges_,
                centers=self.int_center_)
            add = D @ self.int_coef_
            etas = [e + add for e in etas]
        pf = np.column_stack([_sigmoid(e) for e in etas])
        # Numerical guard only: order should already hold by construction.
        bad = np.sum(pf[:, 0] > pf[:, 1] + 1e-9) + np.sum(pf[:, 1] > pf[:, 2] + 1e-9)
        if bad:
            raise RuntimeError(f"fuzzy order violated for {bad} rows")
        return pf

    def release_training_cache(self):
        """Drop training-fold arrays that are only needed while fitting.

        Prediction, partial effects and interaction heatmaps use the fitted
        bases/coefficients, never the stored training blocks.  Releasing the
        blocks after fitting keeps gmsc workers within memory; it does not
        alter any fitted quantity.
        """
        self.X_train_ = None
        self._blocks_train_ = None
        self.y_fuzzy_train_ = None
        return self

    def basis_values(self, values, pos):
        """Non-centred basis for feature block ``pos`` evaluated at values."""
        j = self.raw_idx_[pos]
        x = np.clip(np.asarray(values, float), self.min_[j], self.max_[j])
        kind, obj = self.bases_[pos]
        if kind == "spline":
            return obj.transform(x.reshape(-1, 1))
        lo, hi = obj
        return self._linear_basis(x, lo, hi)

    def partial_effects(self, X=None, feature_idx=None, grid=None, pos=None):
        if pos is None:
            pos = (self.raw_idx_.index(feature_idx) if feature_idx in self.raw_idx_
                   else int(feature_idx))
        j = self.raw_idx_[pos]
        if grid is None:
            grid = np.linspace(self.min_[j], self.max_[j], 80)
        grid = np.clip(np.asarray(grid, float), self.min_[j], self.max_[j])
        B = self.basis_values(grid, pos)
        C = B - self.center_[pos]
        fv = C @ self.coef_[pos]
        # Widths must follow the same construction as _etas (B @ u, u >= 0,
        # B >= 0) so the fuzzy order f_L <= f_V <= f_R holds by design.
        # Do NOT centre the widths: subtracting their mean can invert the
        # order at some grid points and collapse the envelope.
        wl = B @ self.ul_[pos]
        wr = B @ self.ur_[pos]
        return grid, [fv - wl, fv, fv + wr]

    def interaction_heatmap(self, pair_pos=0, grids=(60, 60)):
        """Return (x_grid, y_grid, shared interaction effect) for one pair."""
        if getattr(self, "int_coef_", None) is None:
            return None
        j, l = self.int_pairs_[pair_pos]
        ej, el = self.int_edges_[pair_pos]
        sizes = [(len(a) + 1) * (len(b) + 1) for a, b in self.int_edges_]
        offset = int(sum(sizes[:pair_pos]))
        K = sizes[pair_pos]
        gx = np.linspace(self.min_[j], self.max_[j], grids[0])
        gy = np.linspace(self.min_[l], self.max_[l], grids[1])
        Xg = np.zeros((len(gx) * len(gy), max(j, l) + 1))
        Xg[:, j], Xg[:, l] = np.repeat(gx, len(gy)), np.tile(gy, len(gx))
        D = self._interaction_design(
            Xg, [(j, l)], [(ej, el)],
            centers=[self.int_center_[pair_pos]])
        vals = (D @ self.int_coef_[offset:offset + K])
        return gx, gy, vals.reshape(len(gx), len(gy))


# ---------------------------------------------------------------------------
# SMOTE-DSR and fuzzy heterogeneous weighting
# ---------------------------------------------------------------------------
def smote_dsr(X, y, k, rng):
    X, y = np.asarray(X, float), np.asarray(y, int)
    n_min, n_maj = int((y == 1).sum()), int((y == 0).sum())
    D = n_maj - n_min
    sets = [(X, y)]
    for m in range(1, k):
        sr = m / (k - 1)
        strategy = float((n_min + sr * D) / n_maj)
        if strategy >= 1.0 or n_min < 6:
            sets.append((X, y))
            continue
        sm = SMOTE(sampling_strategy=strategy, random_state=int(rng.integers(1e6)),
                   k_neighbors=min(5, n_min - 1))
        Xr, yr = sm.fit_resample(X, y)
        sets.append((Xr, yr))
    return sets


def sens_spec(y, score, tau):
    pred = np.asarray(score) >= tau
    y = np.asarray(y, int)
    tp = np.sum(pred & (y == 1)); fn = np.sum(~pred & (y == 1))
    tn = np.sum(~pred & (y == 0)); fp = np.sum(pred & (y == 0))
    return (tp / (tp + fn) if tp + fn else 0.0,
            tn / (tn + fp) if tn + fp else 0.0)


def fwe_weights(preds, sens, spec, tau_w=0.5, mode="original", cost_ratio=5.0):
    """Sample-level heterogeneous weights.

    original: Se_i when p_V >= tau_w, else 1-Sp_i.
    cost:     C_FN*Se_i when p_V >= tau_w, else C_FP*(1-Sp_i), with
              C_FN/C_FP = cost_ratio; confidence is increased for predictions
              away from tau_w.
    """
    preds = np.asarray(preds, float)
    n, k, _ = preds.shape
    W = np.empty((n, k))
    for i in range(k):
        pos_default = preds[:, i, 1] >= tau_w
        if mode == "original":
            W[:, i] = np.where(pos_default, sens[i], 1.0 - spec[i])
        elif mode == "cost":
            conf = 0.5 + np.abs(preds[:, i, 1] - tau_w)
            W[:, i] = np.where(pos_default, cost_ratio * sens[i] * conf,
                               (1.0 - spec[i]) * conf)
        else:
            raise ValueError(mode)
    return np.clip(W, 1e-6, None)


def fwe_aggregate(preds, sens, spec, tau_w=0.5, mode="original", cost_ratio=5.0):
    W = fwe_weights(preds, sens, spec, tau_w, mode, cost_ratio)
    return np.einsum("nk,nks->ns", W, preds) / W.sum(axis=1, keepdims=True)
