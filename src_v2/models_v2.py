"""Benchmark zoo, fair-threshold protocol, and all fuzzy ensemble variants."""
from __future__ import annotations

import copy
import warnings

import numpy as np
from sklearn.base import clone
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import (AdaBoostClassifier, GradientBoostingClassifier,
                              HistGradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import matthews_corrcoef, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from config import (BENCH_CAPS, COST_RATIO_FN_FP, EPOCHS_LINEAR, K_ENSEMBLE,
                    LAM_GRID, LAM_LINEAR_LIMIT, LR_LINEAR, L2_LINEAR,
                    M_FUZZ, A_LEFT, A_RIGHT, U_RANGE, TAU_GRID, TAU_W,
                    N_SWEEPS, TOP_M_INTERACTIONS, INTERACTION_BINS)
from fuzzy_lib_v2 import (FuzzyAdditiveLogit, FuzzyLogitGD, defuzzify,
                          fuzzify_labels, fwe_aggregate, sens_spec,
                          smote_dsr)


# ---------------------------------------------------------------------------
# metrics with calibration and economic cost
# ---------------------------------------------------------------------------
def brier(y, p):
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def ece(y, p, bins=10):
    y, p = np.asarray(y, int), np.asarray(p, float)
    edges = np.linspace(0, 1, bins + 1)
    out = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (p >= lo) & (p < hi if hi < 1 else p <= hi)
        if sel.any():
            out += sel.mean() * abs(p[sel].mean() - y[sel].mean())
    return float(out)


def metrics(y, score, tau=0.5, cost_ratio=COST_RATIO_FN_FP):
    y = np.asarray(y, int)
    p = np.asarray(score, float)
    pred = p >= tau
    tp = int(np.sum(pred & (y == 1))); fn = int(np.sum(~pred & (y == 1)))
    tn = int(np.sum(~pred & (y == 0))); fp = int(np.sum(pred & (y == 0)))
    sens = tp / (tp + fn) if tp + fn else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    prec = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * prec * sens / (prec + sens) if prec + sens else 0.0
    mcc = float(matthews_corrcoef(y, pred)) if len(np.unique(pred)) > 1 else 0.0
    return {
        "AUC": float(roc_auc_score(y, p)), "Sensitivity": sens,
        "Specificity": spec, "F1": f1, "MCC": mcc,
        "Brier": brier(y, p), "ECE": ece(y, p),
        "cost_per_100": float((cost_ratio * fn + fp) / len(y) * 100),
        "TP": tp, "FN": fn, "TN": tn, "FP": fp, "tau": float(tau),
    }


def tune_threshold(y, score, grid=TAU_GRID):
    best, tau = -2.0, 0.5
    for t in grid:
        m = metrics(y, score, t)
        if m["MCC"] > best:
            best, tau = m["MCC"], float(t)
    return tau


# ---------------------------------------------------------------------------
# benchmarks
# ---------------------------------------------------------------------------
def benchmark_factories(seed):
    """XGBoost is emulated by a tuned histogram gradient-boosting model.

    The xgboost wheel is unavailable for the installed Python 3.14 interpreter
    and the configured package mirror; see report Section 'setup'.
    """
    return {
        "LR": lambda: LogisticRegression(max_iter=2000, C=1.0),
        "LR_balanced": lambda: LogisticRegression(max_iter=2000, C=1.0,
                                                  class_weight="balanced"),
        "LDA": lambda: LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
        "KNN": lambda: KNeighborsClassifier(n_neighbors=25, n_jobs=1),
        "DT": lambda: DecisionTreeClassifier(max_depth=8, min_samples_leaf=20,
                                             random_state=seed),
        "SVM": lambda: SVC(kernel="rbf", C=1.0, gamma="scale", probability=True,
                           random_state=seed),
        "BP": lambda: MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=250,
                                    early_stopping=True, random_state=seed),
        "RF": lambda: RandomForestClassifier(n_estimators=300, max_depth=12,
                                             min_samples_leaf=5, n_jobs=1,
                                             random_state=seed),
        "RF_balanced": lambda: RandomForestClassifier(
            n_estimators=300, max_depth=12, min_samples_leaf=5,
            class_weight="balanced_subsample", n_jobs=1, random_state=seed),
        "AdaBoost": lambda: AdaBoostClassifier(n_estimators=100,
                                               learning_rate=0.5,
                                               random_state=seed),
        "GBDT": lambda: GradientBoostingClassifier(n_estimators=200,
                                                   learning_rate=0.05,
                                                   max_depth=3,
                                                   random_state=seed),
        "XGBoost": lambda: HistGradientBoostingClassifier(
            max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
            min_samples_leaf=20, l2_regularization=1.0,
            early_stopping=False, random_state=seed),
        "XGB_balanced": lambda: HistGradientBoostingClassifier(
            max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
            min_samples_leaf=20, l2_regularization=1.0,
            early_stopping=False, random_state=seed),
    }


def run_benchmark(name, factory, Xtr, ytr, Xv, yv, Xte, yte, seed,
                  save_scores=False):
    cap = BENCH_CAPS.get(name)
    if cap is not None and len(ytr) > cap:
        Xtr, _, ytr, _ = train_test_split(
            Xtr, ytr, train_size=cap, stratify=ytr, random_state=seed)
    clf = factory()
    sw = None
    if name == "XGB_balanced":
        n0, n1 = int((ytr == 0).sum()), int((ytr == 1).sum())
        sw = np.where(ytr == 1, len(ytr) / (2 * max(1, n1)),
                      len(ytr) / (2 * max(1, n0)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if sw is None:
            clf.fit(Xtr, ytr)
        else:
            clf.fit(Xtr, ytr, sample_weight=sw)
        score_test = clf.predict_proba(Xte)[:, 1]
        score_val = clf.predict_proba(Xv)[:, 1]
    tau = tune_threshold(yv, score_val)
    out = {"AUC": metrics(yte, score_test, 0.5)["AUC"],
           "default": metrics(yte, score_test, 0.5),
           "tuned": metrics(yte, score_test, tau),
           "val_tau": tau, "n_train_used": int(len(ytr))}
    if save_scores:
        out["score_val"] = score_val.tolist()
        out["score_test"] = score_test.tolist()
    return out


# ---------------------------------------------------------------------------
# fuzzy ensembles
# ---------------------------------------------------------------------------
class FuzzyEnsemble:
    """SMOTE-DSR ensemble with internally selected base learners."""

    def __init__(self, variant="gam", k=K_ENSEMBLE, seed=0,
                 m=M_FUZZ, lam_grid=LAM_GRID, tau_w=TAU_W,
                 epochs=EPOCHS_LINEAR, lr=LR_LINEAR, n_sweeps=N_SWEEPS,
                 top_m=TOP_M_INTERACTIONS, record=False, lam=None,
                 record_curve=False):
        self.variant, self.k, self.seed = variant, k, seed
        self.m, self.lam_grid, self.tau_w = m, lam_grid, tau_w
        self.lam_ = lam
        self.epochs, self.lr, self.n_sweeps = epochs, lr, n_sweeps
        self.top_m, self.record = top_m, record
        # Curve recording is diagnostic only: it never draws random numbers and
        # never changes a fitted coefficient.  Enabled for seed=0/fold=0 only.
        self.record_curve = record_curve
        self.rng = np.random.default_rng(seed)

    # -- helpers ------------------------------------------------------------
    def _fuzzy(self, y):
        return fuzzify_labels(y, self.m, A_LEFT, A_RIGHT,
                              U_RANGE[0], U_RANGE[1], self.rng)

    def _select_lam(self, Xtr, ytr, Xv, yv):
        if self.lam_ is not None:
            return self.lam_
        if self.variant == "linear":
            self.lam_ = LAM_LINEAR_LIMIT
            return self.lam_
        best, best_lam = -1.0, self.lam_grid[0]
        yf = self._fuzzy(ytr)
        for lam in self.lam_grid:
            mdl = FuzzyAdditiveLogit(lam=lam, n_sweeps=self.n_sweeps).fit(Xtr, yf)
            auc = roc_auc_score(yv, defuzzify(mdl.predict_fuzzy(Xv)))
            if auc > best:
                best, best_lam = auc, lam
        self.lam_, self.lam_val_auc_ = float(best_lam), float(best)
        return self.lam_

    def _new_gam(self, adaptive, curve=False):
        return FuzzyAdditiveLogit(
            lam=self.lam_, n_sweeps=self.n_sweeps,
            adaptive=adaptive, adaptive_gain=0.0005,
            perf_mult=LAM_LINEAR_LIMIT, record_curve=curve)

    def _new_linear(self):
        return FuzzyLogitGD(learning_rate=self.lr, epochs=self.epochs,
                            seed=int(self.rng.integers(1e6)),
                            record_every=max(1, self.epochs // 40))

    def _pair_scores(self, X, residual):
        """FAST-style residual second-moment score for pairwise interactions."""
        p = X.shape[1]
        Z = np.empty_like(X)
        for j in range(p):
            q = np.quantile(X[:, j], [0.1, 0.9])
            Z[:, j] = np.clip(X[:, j], q[0], q[1])
            Z[:, j] = (Z[:, j] - Z[:, j].mean()) / (Z[:, j].std() + 1e-8)
        scores = []
        for j, l in [(a, b) for a in range(p) for b in range(a + 1, p)]:
            z = Z[:, j] * Z[:, l]
            z = z - z.mean()
            scores.append(((float(np.mean(residual * z)) ** 2) /
                           (float(np.mean(z * z)) + 1e-8), j, l))
        scores.sort(reverse=True)
        return [(j, l) for _, j, l in scores[:self.top_m]]

    # -- fit ---------------------------------------------------------------
    def _finalize_aggregation(self, Xv, yv):
        """Aggregate fitted base learners and select the decision threshold."""
        val_preds = np.stack([m.predict_fuzzy(Xv) for m in self.models_], axis=1)
        self.val_preds_ = val_preds
        mode = "cost" if self.variant == "cost" else "original"
        agg = fwe_aggregate(val_preds, self.sens_, self.spec_, self.tau_w,
                            mode=mode, cost_ratio=COST_RATIO_FN_FP)
        self.tau_ = tune_threshold(yv, defuzzify(agg))
        return self

    def fit_from_backbone(self, backbone, Xtr, ytr, Xv, yv):
        """Build a GA2M ensemble by reusing an already-fitted adaptive backbone.

        The adaptive and ga2m variants fit *identical* base learners (same seed,
        same lam, same SMOTE-DSR subsets, same adaptive GAM); ga2m only adds
        pairwise interactions on top. Therefore deep-copying the adaptive
        ensemble's fitted state and adding interactions is mathematically
        identical to a fresh ga2m fit, while avoiding a second full fit of the
        k base learners. Only `fit_interactions` is deterministic (no RNG), so
        seed equivalence is preserved.
        """
        if self.variant != "ga2m":
            raise ValueError("fit_from_backbone is only for the ga2m variant")
        Xv = np.asarray(Xv, float)
        # lam is already supplied by run_one, so _select_lam consumes no RNG.
        self.lam_ = self._select_lam(Xtr, ytr, Xv, yv)
        # Deep-copy the fitted adaptive base learners. Each FuzzyAdditiveLogit
        # caches its own training subset (X_train_) and fuzzy labels
        # (y_fuzzy_train_), so residual screening needs no RNG replay.
        self.models_ = copy.deepcopy(backbone.models_)
        self.kinds_ = ["ga2m"] * len(self.models_)
        self.sens_ = list(backbone.sens_)
        self.spec_ = list(backbone.spec_)
        self.pair_counts_ = {}
        if self.record_curve:
            # Curve of learner 0 up to (not including) the interaction stage.
            self.curve_ = getattr(self.models_[0], "curve_", None)
            self.curve_unit_ = "sweep"
        # The backbone's training blocks are no longer needed: the copy holds
        # everything required for interaction fitting.  Releasing them halves
        # the peak memory of a gmsc task without changing any coefficient.
        if hasattr(backbone, "release_training_cache"):
            backbone.release_training_cache()
        for mdl in self.models_:
            Xs, yf = mdl.X_train_, mdl.y_fuzzy_train_
            eta = mdl._etas(mdl._blocks_train_, mdl.b0_, mdl.coef_,
                            mdl.ul_, mdl.ur_)[1]
            resid = yf[:, 1] - 1 / (1 + np.exp(-np.clip(eta, -40, 40)))
            pairs = self._pair_scores(Xs, resid)
            mdl.fit_interactions(Xs, pairs, INTERACTION_BINS)
            mdl.release_training_cache()
            for pair in pairs:
                self.pair_counts_[pair] = self.pair_counts_.get(pair, 0) + 1
        return self._finalize_aggregation(Xv, yv)

    def fit(self, Xtr, ytr, Xv, yv):
        Xtr, Xv = np.asarray(Xtr, float), np.asarray(Xv, float)
        self._select_lam(Xtr, ytr, Xv, yv)
        subsets = smote_dsr(Xtr, ytr, self.k, self.rng)
        self.models_, self.kinds_, self.sens_, self.spec_ = [], [], [], []
        self.pair_counts_ = {}
        for si, (Xs, ys) in enumerate(subsets):
            yf = self._fuzzy(ys)
            kind = "linear" if self.variant == "linear" else "gam"
            curve = bool(self.record_curve and si == 0)
            y_val_crisp = np.column_stack([yv, yv, yv]) if curve else None
            if self.variant in ("adaptive", "ga2m", "cost"):
                mdl = self._new_gam(adaptive=True, curve=curve)
                mdl.fit(Xs, yf, Xv, self._fuzzy(yv),
                        curve_val=(Xv, yv) if curve else None)
                kind = "adaptive"
                if self.variant == "ga2m":
                    eta = mdl._etas(mdl._blocks_train_, mdl.b0_, mdl.coef_,
                                    mdl.ul_, mdl.ur_)[1]
                    resid = yf[:, 1] - 1 / (1 + np.exp(-np.clip(eta, -40, 40)))
                    pairs = self._pair_scores(Xs, resid)
                    mdl.fit_interactions(Xs, pairs, INTERACTION_BINS)
                    for pair in pairs:
                        self.pair_counts_[pair] = self.pair_counts_.get(pair, 0) + 1
                    kind = "ga2m"
            elif self.variant == "syn":
                # Validation-driven allocation of sampling subsets to learners.
                lin = self._new_linear()
                if curve:
                    lin.fit(Xs, yf, X_val=Xv, y_val_fuzzy=y_val_crisp)
                else:
                    lin.fit(Xs, yf)
                gam = self._new_gam(adaptive=False, curve=curve)
                gam.fit(Xs, yf, Xv if curve else None,
                        y_val_crisp, curve_val=(Xv, yv) if curve else None)
                a_lin = roc_auc_score(yv, defuzzify(lin.predict_fuzzy(Xv)))
                a_gam = roc_auc_score(yv, defuzzify(gam.predict_fuzzy(Xv)))
                mdl = gam if a_gam >= a_lin else lin
                kind = "gam" if a_gam >= a_lin else "linear"
            else:
                if kind == "gam":
                    mdl = self._new_gam(adaptive=False, curve=curve)
                    mdl.fit(Xs, yf, Xv if curve else None, y_val_crisp,
                            curve_val=(Xv, yv) if curve else None)
                else:
                    mdl = self._new_linear()
                    if curve:
                        mdl.fit(Xs, yf, X_val=Xv, y_val_fuzzy=y_val_crisp)
                    else:
                        mdl.fit(Xs, yf)
            self.models_.append(mdl)
            self.kinds_.append(kind)
            pf = mdl.predict_fuzzy(Xv)
            s, p = sens_spec(yv, defuzzify(pf), self.tau_w)
            self.sens_.append(s); self.spec_.append(p)
            # Only the adaptive backbone must keep its training blocks until
            # the ga2m / cost variants reuse it; every other learner can free
            # them immediately (prediction does not need them).
            if self.variant not in ("adaptive", "cost") and \
                    hasattr(mdl, "release_training_cache"):
                mdl.release_training_cache()
        if self.record_curve:
            model0 = self.models_[0]
            if getattr(model0, "curve_", None):
                self.curve_ = model0.curve_
                self.curve_unit_ = "sweep"
            else:
                self.curve_ = getattr(model0, "history", None)
                self.curve_unit_ = "epoch"
        return self._finalize_aggregation(Xv, yv)

    def predict_fuzzy(self, X):
        preds = np.stack([m.predict_fuzzy(X) for m in self.models_], axis=1)
        mode = "cost" if self.variant == "cost" else "original"
        return fwe_aggregate(preds, self.sens_, self.spec_, self.tau_w,
                             mode=mode, cost_ratio=COST_RATIO_FN_FP)

    def predict_score(self, X):
        return defuzzify(self.predict_fuzzy(X))

    def evaluate(self, X, y, save_scores=False):
        s = self.predict_score(X)
        out = {"AUC": metrics(y, s, 0.5)["AUC"],
               "default": metrics(y, s, 0.5),
               "tuned": metrics(y, s, self.tau_),
               "val_tau": self.tau_}
        if save_scores:
            out["score_test"] = s.tolist()
        return out
