"""Data loading and leak-free fold preprocessing for the v2/v3 experiments.

Protocol history
----------------
v2 (archived, ``results_v2/``) filled missing values with the *global* column
mean before splitting.  That leaks held-out information into training and is
not acceptable for the v3 reruns.  The v3 protocol fits the column means on the
training fold only (``FoldPreprocessor.fit``) and applies those means to the
validation/test parts (``transform``).

For the four archived datasets (australian, lending, chinese, default) the raw
inputs contain **no** missing values, so the two protocols produce element-wise
identical fold arrays.  ``protocol_v3.verify_archived_equivalence`` proves this
for every one of the 100 archived splits before the archived metrics are
reused.  gmsc is the only dataset with missing inputs (MonthlyIncome,
NumberOfDependents) and is therefore recomputed under the train-fold protocol.
"""
from __future__ import annotations

import os
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from config import WINSOR_Q

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PATHS = {
    "australian": os.path.join(ROOT, "data", "australian.dat"),
    "lending": os.path.join(ROOT, "work", "paper_repo", "Dataset", "loan_data.csv"),
    "chinese": os.path.join(ROOT, "work", "paper_repo", "Dataset", "Chinese_imputed.csv"),
    "default": os.path.join(ROOT, "data", "uci_default", "default of credit card clients.xls"),
    "gmsc": os.path.join(ROOT, "work", "gmsc_repo", "Give me some credit",
                         "data", "cs-training.csv"),
}
LABELS = {
    "australian": "Australian", "lending": "Lending Club",
    "chinese": "Chinese Personal Loan", "default": "Default of Credit Card",
    "gmsc": "Give Me Some Credit",
}

#: preprocessing protocol identifiers (stored in every v3 checkpoint fingerprint)
PROTOCOL_TRAINFOLD = "trainfold_mean_winsor_z_v1"
PROTOCOL_LEGACY = "legacy_global_mean_winsor_z_v0"


@lru_cache(maxsize=16)
def _load_raw_cached(name: str, global_impute: bool):
    """Return (X, y, column_names) with NaNs preserved or globally imputed.

    ``global_impute=True`` reproduces the archived v2 behaviour and must only be
    used by verification code, never by a v3 experiment.
    """
    if name == "australian":
        a = np.loadtxt(PATHS[name])
        X, y = a[:, :-1], a[:, -1].astype(int)
        cols = [f"A{i+1}" for i in range(X.shape[1])]
    elif name == "lending":
        d = pd.read_csv(PATHS[name])
        y = d["not.fully.paid"].to_numpy().astype(int)
        X = d.drop(columns=["not.fully.paid"]).to_numpy(float)
        cols = [c for c in d.columns if c != "not.fully.paid"]
    elif name == "chinese":
        d = pd.read_csv(PATHS[name])
        y = d["isDefault"].to_numpy().astype(int)
        X = d.drop(columns=["isDefault"]).to_numpy(float)
        cols = [c for c in d.columns if c != "isDefault"]
    elif name == "default":
        d = pd.read_excel(PATHS[name], header=1, engine="xlrd").drop(columns=["ID"])
        y = d["default payment next month"].to_numpy().astype(int)
        X = d.drop(columns=["default payment next month"]).to_numpy(float)
        cols = [c for c in d.columns if c != "default payment next month"]
    elif name == "gmsc":
        d = pd.read_csv(PATHS[name]).drop(columns=["Unnamed: 0"])
        y = d["SeriousDlqin2yrs"].to_numpy().astype(int)
        X = d.drop(columns=["SeriousDlqin2yrs"]).to_numpy(float)
        cols = [c for c in d.columns if c != "SeriousDlqin2yrs"]
    else:
        raise ValueError(f"unknown dataset {name}")
    X = np.asarray(X, dtype=float).copy()
    X[~np.isfinite(X)] = np.nan
    if global_impute:
        mu = np.nanmean(X, axis=0)
        inds = np.where(np.isnan(X))
        X[inds] = np.take(mu, inds[1])
    return X, y, tuple(cols)


def load_raw(name: str, global_impute: bool = True):
    """Return (X, y, column_names).

    The default keeps the historical v2 behaviour (global mean imputation) so
    that archived analysis scripts are unaffected.  v3 experiments call this
    with ``global_impute=False`` and let ``FoldPreprocessor`` impute from the
    training fold only.
    """
    X, y, cols = _load_raw_cached(name, bool(global_impute))
    return X.copy(), y.copy(), list(cols)


def _fill_nan(X, impute):
    X = np.asarray(X, float).copy()
    inds = np.where(~np.isfinite(X))
    if len(inds[0]):
        X[inds] = np.take(impute, inds[1])
    return X


class FoldPreprocessor:
    """Impute (train mean), winsorise and standardise using training-fold stats.

    ``fit`` learns one imputation mean per column from the training part.  All
    later statistics (Winsor bounds, mean, sd, unique counts) are computed on
    the imputed training part, and the same imputation means are applied to
    validation/test rows.  When the input has no missing values this reduces
    exactly to the archived v2 transform.
    """

    def fit(self, X):
        X = np.asarray(X, float)
        self.impute_ = np.zeros(X.shape[1])
        with np.errstate(invalid="ignore", divide="ignore"):
            mu = np.nanmean(X, axis=0)
        self.impute_ = np.where(np.isfinite(mu), mu, 0.0)
        Xf = _fill_nan(X, self.impute_)
        self.lo_, self.hi_ = np.quantile(Xf, WINSOR_Q, axis=0)
        # Guard against degenerate quantiles on low-cardinality columns.
        self.lo_ = np.where(self.hi_ <= self.lo_, Xf.min(axis=0), self.lo_)
        self.hi_ = np.where(self.hi_ <= self.lo_, Xf.max(axis=0), self.hi_)
        Xw = np.clip(Xf, self.lo_, self.hi_)
        self.min_, self.max_ = Xw.min(axis=0), Xw.max(axis=0)
        self.mu_, self.sd_ = Xw.mean(axis=0), Xw.std(axis=0)
        self.sd_ = np.where(self.sd_ < 1e-12, 1.0, self.sd_)
        self.n_unique_ = np.array([len(np.unique(Xf[:, j]))
                                   for j in range(X.shape[1])])
        self.n_imputed_train_ = int(np.sum(~np.isfinite(X)))
        return self

    def transform(self, X):
        Xf = _fill_nan(np.asarray(X, float), self.impute_)
        Xw = np.clip(Xf, self.lo_, self.hi_)
        return (Xw - self.mu_) / self.sd_

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    def n_imputed(self, X):
        """Number of non-finite entries that ``transform`` would impute."""
        return int(np.sum(~np.isfinite(np.asarray(X, float))))


def split_indices(name: str, seed: int, n_folds: int = 5):
    """Return the deterministic [(train, val, test)] index triples.

    These are the indices of the 8:1:1 stratified partition used by every v2
    run.  They depend only on (name, seed), never on preprocessing, and are
    hashed into each v3 task fingerprint (prereg: fingerprint includes the
    split indices).
    """
    X, y, _ = load_raw(name, global_impute=False)
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    out = []
    for tr_idx, te_idx in skf.split(X, y):
        val_idx, test_idx = train_test_split(
            te_idx, test_size=0.5, stratify=y[te_idx], random_state=seed)
        out.append((np.asarray(tr_idx), np.asarray(val_idx),
                    np.asarray(test_idx)))
    return out


def make_splits(name: str, seed: int, n_folds: int = 5,
                protocol: str = PROTOCOL_TRAINFOLD):
    """Yield five (Xtr, ytr, Xval, yval, Xte, yte, preprocessor) tuples.

    Each fold is an 8:1:1 stratified partition: StratifiedKFold keeps 4/5 for
    training, and the held-out 1/5 is split in half (stratified) into validation
    and test.  Under ``PROTOCOL_TRAINFOLD`` every preprocessing statistic
    (imputation mean, Winsor bounds, mean, sd) is estimated on the training part
    only.  ``PROTOCOL_LEGACY`` exists solely for the archived-equivalence check.
    """
    if protocol not in (PROTOCOL_TRAINFOLD, PROTOCOL_LEGACY):
        raise ValueError(f"unknown preprocessing protocol {protocol!r}")
    global_impute = protocol == PROTOCOL_LEGACY
    X, y, cols = load_raw(name, global_impute=global_impute)
    for tr_idx, val_idx, test_idx in split_indices(name, seed, n_folds):
        pp = FoldPreprocessor().fit(X[tr_idx])
        yield (pp.transform(X[tr_idx]), y[tr_idx],
               pp.transform(X[val_idx]), y[val_idx],
               pp.transform(X[test_idx]), y[test_idx], pp)


def dataset_info(name: str):
    X, y, cols = load_raw(name, global_impute=False)
    return {"name": name, "label": LABELS[name], "n": len(y), "d": X.shape[1],
            "pos": int(y.sum()), "neg": int((1 - y).sum()),
            "ir": float((1 - y).sum() / max(1, y.sum())), "cols": cols,
            "n_missing": int(np.sum(~np.isfinite(X))),
            "n_rows_with_missing": int(
                np.sum(~np.isfinite(X).all(axis=1)))}
