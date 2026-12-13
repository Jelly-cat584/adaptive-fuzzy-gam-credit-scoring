"""数据加载：本轮对 A/B/C 统一采用「训练折估计填补值」。

与首版 src/data.py 的关键区别（见用户第四条）：
- 首版 load_raw 在切分前用**全数据列均值**填补缺失；本轮改为在**切分后**，
  仅用训练折列均值估计填补值，再应用到验证集与测试集。
- 切分本身（StratifiedKFold(5, shuffle, seed) + 内部 50/50 分层）与首版逐位一致，
  因此 A/B/C 三组共享完全相同的样本索引。

对上游已填补的输入文件（lending/loan_data.csv、chinese/Chinese_imputed.csv），
其本身 0 缺失，训练折填补退化为恒等（无 NaN 可填），来源与可核验范围在
load_raw 的 source 字段注明。
"""
from __future__ import annotations

import hashlib
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

import config

ROOT = config.PROJ

PATHS = {
    "australian": os.path.join(ROOT, "data", "australian.dat"),
    "lending": os.path.join(ROOT, "work", "paper_repo", "Dataset", "loan_data.csv"),
    "chinese": os.path.join(ROOT, "work", "paper_repo", "Dataset", "Chinese_imputed.csv"),
    "default": os.path.join(ROOT, "data", "uci_default",
                            "default of credit card clients.xls"),
    "gmsc": os.path.join(ROOT, "work", "gmsc_repo", "Give me some credit",
                         "data", "cs-training.csv"),
}

LABELS = {
    "australian": "Australian",
    "lending": "Lending Club",
    "chinese": "Chinese Personal Loan",
    "default": "Default of Credit Card",
    "gmsc": "Give Me Some Credit",
}

# 上游已填补说明（供报告与可核验范围）
SOURCE_NOTE = {
    "australian": "australian.dat（Statlog 原始数值版，0 缺失）",
    "lending": "loan_data.csv（Lending Club，purpose 已在上游丢弃，0 缺失，视为上游已清理）",
    "chinese": "Chinese_imputed.csv（文件名为 imputed，0 缺失，视为上游已填补）",
    "default": "default of credit card clients.xls（UCI 原始，0 缺失）",
    "gmsc": "cs-training.csv（Kaggle 原始，MonthlyIncome/NumberOfDependents 含缺失，本轮训练折均值填补）",
}


def load_raw(name: str):
    """返回 (X, y, cols)，X 保留 NaN（不在本函数内做全数据填补）。"""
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
        d = pd.read_excel(PATHS[name], header=1).drop(columns=["ID"])
        y = d["default payment next month"].to_numpy().astype(int)
        X = d.drop(columns=["default payment next month"]).to_numpy(float)
        cols = [c for c in d.columns if c != "default payment next month"]
    elif name == "gmsc":
        d = pd.read_csv(PATHS[name]).drop(columns=["Unnamed: 0"])
        y = d["SeriousDlqin2yrs"].to_numpy().astype(int)
        X = d.drop(columns=["SeriousDlqin2yrs"]).to_numpy(float)
        cols = [c for c in d.columns if c != "SeriousDlqin2yrs"]
    else:
        raise ValueError(name)
    X = np.asarray(X, float)
    X = np.where(np.isfinite(X), X, np.nan)  # inf -> NaN，随后统一填补
    return X, y, list(cols)


def dataset_info(name):
    X, y, cols = load_raw(name)
    return {"name": name, "label": LABELS[name], "n": len(y), "d": X.shape[1],
            "cols": cols, "pos": int(y.sum()), "neg": int((1 - y).sum()),
            "ir": (1 - y).sum() / max(1, y.sum()),
            "n_missing": int(np.isnan(X).sum()),
            "source": SOURCE_NOTE[name],
            "continuous": config.feature_type_index(name)[0],
            "categorical": config.feature_type_index(name)[1]}


def split_indices(name, seed, n_folds=5):
    """与首版 make_splits 逐位一致的索引生成：StratifiedKFold(5) + 内部 50/50 分层。

    返回 [(tr_idx, val_idx, test_idx) for each fold]。8:1:1。
    """
    X, y, _ = load_raw(name)
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    out = []
    for tr_idx, te_idx in skf.split(X, y):
        val_idx, test_idx = train_test_split(
            te_idx, test_size=0.5, stratify=y[te_idx], random_state=seed)
        out.append((tr_idx, val_idx, test_idx))
    return out


def indices_hash(tr_idx, val_idx, test_idx):
    h = hashlib.sha256()
    for arr in (tr_idx, val_idx, test_idx):
        h.update(np.asarray(arr, dtype=np.int64).tobytes())
    return h.hexdigest()[:24]


def scale_fit(X):
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    return mu, sd


def scale_transform(X, mu, sd):
    return (X - mu) / sd


def prepare(name, seed, fold):
    """一个 (dataset, seed, fold) 的完整数据准备。

    返回 dict：
      - tr_idx/val_idx/test_idx: 样本索引（三组共享）
      - split_hash
      - Xtr_imp / Xval_imp / Xte_imp: 训练折均值填补后的**未标准化**矩阵（供选择器）
      - Xtr / Xval / Xte: 标准化后的矩阵（供 Mix；由入选列子集使用）
      - ytr / yval / yte
      - cols / d
      - impute_means: 训练折各列均值（填补值）
    """
    X, y, cols = load_raw(name)
    tr_idx, val_idx, test_idx = split_indices(name, seed)[fold]

    # 训练折估计填补值，应用到验证集与测试集
    impute_means = np.nanmean(X[tr_idx], axis=0)
    impute_means = np.where(np.isfinite(impute_means), impute_means, 0.0)
    X_imp = X.copy()
    for j in range(X_imp.shape[1]):
        col = X_imp[:, j]
        nan_mask = np.isnan(col)
        if np.any(nan_mask):
            col[nan_mask] = impute_means[j]

    mu, sd = scale_fit(X_imp[tr_idx])
    return {
        "name": name, "seed": seed, "fold": fold,
        "tr_idx": tr_idx, "val_idx": val_idx, "test_idx": test_idx,
        "split_hash": indices_hash(tr_idx, val_idx, test_idx),
        "Xtr_imp": X_imp[tr_idx], "Xval_imp": X_imp[val_idx], "Xte_imp": X_imp[test_idx],
        "Xtr": scale_transform(X_imp[tr_idx], mu, sd),
        "Xval": scale_transform(X_imp[val_idx], mu, sd),
        "Xte": scale_transform(X_imp[test_idx], mu, sd),
        "ytr": y[tr_idx], "yval": y[val_idx], "yte": y[test_idx],
        "cols": cols, "d": X.shape[1], "impute_means": impute_means,
    }
