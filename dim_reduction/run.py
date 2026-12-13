"""A/B/C 主运行器：FuzzyFWE(base="mix") 在降维前后三组上的逐任务运行。

用法（在 project-20261206-1 目录，或任意目录下用绝对路径）：
    PYTHONPATH=src D:/vision_comda/python.exe dim_reduction/run.py \
        --method A --datasets australian --seeds 0 --folds 0 --jobs 1

每个 (dataset, seed, fold, method) 原子落盘到 results/tasks/<dataset>__<seed>__<fold>__<method>.pkl，
重启时跳过已存在且配置指纹一致的任务（断点续跑）。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))      # dim_reduction（本目录模块优先）
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))  # v1 FuzzyFWE

from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score, average_precision_score, matthews_corrcoef

import config
import data
import selection
from models import FuzzyFWE

VERSION = "1.0"


def config_fingerprint():
    payload = {
        "version": VERSION,
        "MIX": config.MIX,
        "K_SELECT": config.K_SELECT,
        "N_BINS": config.N_BINS,
        "GA": config.GA,
        "TAU_GRID": list(config.TAU_GRID),
        "RARE_CELL_MIN": config.RARE_CELL_MIN,
        "FEATURE_TYPES": config.FEATURE_TYPES,
        "mix_seed_rule": "seed*10+fold",
        "selector_seed_rule": "seed*100+fold",
        "imputation": "train-fold column mean (applied to val/test)",
        "split": "StratifiedKFold(5) 8:1:1",
    }
    s = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


def threshold_metrics(y, score, tau):
    pred = (score >= tau).astype(int)
    tp = int(np.sum((pred == 1) & (y == 1)))
    fn = int(np.sum((pred == 0) & (y == 1)))
    tn = int(np.sum((pred == 0) & (y == 0)))
    fp = int(np.sum((pred == 1) & (y == 0)))
    sens = tp / (tp + fn) if tp + fn else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    prec = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * prec * sens / (prec + sens) if prec + sens else 0.0
    mcc = float(matthews_corrcoef(y, pred))
    return dict(sens=float(sens), spec=float(spec), prec=float(prec),
                f1=float(f1), mcc=mcc, tp=tp, fn=fn, tn=tn, fp=fp)


def eval_all(y, score, tau):
    return {
        "auc": float(roc_auc_score(y, score)),
        "ap": float(average_precision_score(y, score)),
        "at_05": threshold_metrics(y, score, 0.5),
        "at_tau": threshold_metrics(y, score, tau),
    }


def _task_path(dataset, seed, fold, method):
    return os.path.join(config.TASKS, f"{dataset}__{seed}__{fold}__{method}.pkl")


def run_one(dataset, seed, fold, method):
    import pickle
    out_path = _task_path(dataset, seed, fold, method)
    fp = config_fingerprint()
    if os.path.exists(out_path):
        try:
            with open(out_path, "rb") as f:
                old = pickle.load(f)
            if old.get("config_fingerprint") == fp:
                return {"task": (dataset, seed, fold, method), "status": "skipped"}
        except Exception:
            pass

    t0 = time.time()
    prep = data.prepare(dataset, seed, fold)
    t_data = time.time()
    Xtr_imp, Xval_imp, Xte_imp = prep["Xtr_imp"], prep["Xval_imp"], prep["Xte_imp"]
    ytr, yval, yte = prep["ytr"], prep["yval"], prep["yte"]
    cont_idx, cat_idx = config.feature_type_index(dataset)

    selector_time = 0.0
    if method == "A":
        selected = list(range(prep["d"]))
        selector_meta = None
    elif method == "B":
        disc = selection.Discretizer.fit(Xtr_imp, cont_idx, cat_idx)
        Ztr = disc.transform(Xtr_imp)
        selected, steps = selection.mrmr_mid(Ztr, ytr, k=config.K_SELECT)
        selector_meta = {"algo": "mRMR-MID", "steps": steps}
    elif method == "C":
        disc = selection.Discretizer.fit(Xtr_imp, cont_idx, cat_idx)
        Ztr = disc.transform(Xtr_imp)
        rng = np.random.default_rng(config.selector_seed(seed, fold))
        selected, lam, meta = selection.ga_gk_select(Ztr, ytr, rng)
        # 稀有联合类别比例（训练折）与验证集未见组合比例
        Zd = Ztr[:, selected]
        dims = selection._dims(Zd)
        z = selection._ravel(Zd, dims)
        _, counts = np.unique(z, return_counts=True)
        rare_ratio = float(np.mean(counts < config.RARE_CELL_MIN))
        Zval = disc.transform(Xval_imp)
        zval = selection._ravel(Zval[:, selected], dims)
        seen = set(np.unique(z).tolist())
        unseen_ratio = float(np.mean([0.0 if int(v) in seen else 1.0 for v in zval]))
        meta.update(algo="GA-GK-lambda", rare_joint_ratio=rare_ratio,
                    unseen_val_ratio=unseen_ratio)
        selector_meta = meta
    else:
        raise ValueError(method)
    selector_time = time.time() - t_data

    # 入选字段按原模型处理（标准化）后送入 Mix
    Xtr = prep["Xtr"][:, selected]
    Xval = prep["Xval"][:, selected]
    Xte = prep["Xte"][:, selected]

    t_fit0 = time.time()
    m = FuzzyFWE(seed=config.mix_seed(seed, fold), **config.MIX).fit(Xtr, ytr, Xval, yval)
    score_val = np.asarray(m.predict_score(Xval), float)
    score_test = np.asarray(m.predict_score(Xte), float)
    mix_time = time.time() - t_fit0
    tau = float(getattr(m, "tau_", 0.5))
    lam_sel = float(getattr(m, "lam_", float("nan")))

    result = {
        "dataset": dataset, "seed": seed, "fold": fold, "method": method,
        "n_train": int(len(ytr)), "n_val": int(len(yval)), "n_test": int(len(yte)),
        "split_hash": prep["split_hash"],
        "selected_features": [int(x) for x in selected],
        "selected_names": [prep["cols"][x] for x in selected],
        "selector": selector_meta,
        "lambda_selected": lam_sel,
        "tau": tau,
        "score_val": score_val, "score_test": score_test,
        "yval": yval, "yte": yte,
        "val": eval_all(yval, score_val, tau),
        "test": eval_all(yte, score_test, tau),
        "config_fingerprint": fp,
        "runtime_s": float(time.time() - t0),
        "data_time_s": float(t_data - t0),
        "selector_time_s": float(selector_time),
        "mix_time_s": float(mix_time),
    }

    os.makedirs(config.TASKS, exist_ok=True)
    tmp = out_path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(result, f)
    os.replace(tmp, out_path)
    return {"task": (dataset, seed, fold, method), "status": "done",
            "runtime_s": result["runtime_s"],
            "sel": [prep["cols"][x] for x in selected]}


def ensure_splits(datasets, seeds):
    """把每 (dataset, seed) 的 5 折样本索引一次性落盘（供配对与审计）。"""
    import pickle
    os.makedirs(config.SPLITS, exist_ok=True)
    for ds in datasets:
        for s in seeds:
            p = os.path.join(config.SPLITS, f"{ds}__seed{s}.pkl")
            if os.path.exists(p):
                continue
            folds = data.split_indices(ds, s)
            with open(p, "wb") as f:
                pickle.dump(folds, f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=config.METHODS, required=True)
    ap.add_argument("--datasets", default=",".join(config.DATASETS))
    ap.add_argument("--seeds", default=",".join(map(str, config.SEEDS)))
    ap.add_argument("--folds", default=",".join(map(str, config.FOLDS)))
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()

    datasets = [x for x in args.datasets.split(",") if x]
    seeds = [int(x) for x in args.seeds.split(",") if x != ""]
    folds = [int(x) for x in args.folds.split(",") if x != ""]

    ensure_splits(datasets, seeds)
    tasks = [(d, s, f, args.method) for d in datasets for s in seeds for f in folds]
    print(f"[run] method={args.method} tasks={len(tasks)} jobs={args.jobs} "
          f"fingerprint={config_fingerprint()}", flush=True)

    res = Parallel(n_jobs=args.jobs, verbose=10, batch_size=1)(
        delayed(run_one)(*t) for t in tasks)
    done = sum(1 for r in res if r["status"] == "done")
    skipped = sum(1 for r in res if r["status"] == "skipped")
    print(f"[run] DONE done={done} skipped={skipped}", flush=True)


if __name__ == "__main__":
    main()
