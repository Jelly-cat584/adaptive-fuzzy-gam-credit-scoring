"""后处理：从逐折任务结果生成主表、特征表、图、逐折明细与可复现配置。

所有数字只来自 results/tasks/*.pkl，正文不硬编码实验数字。
"""
from __future__ import annotations

import glob
import json
import os
import pickle

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

# 中文字体（报告图需要中文标签）
for _f in ["C:/Windows/Fonts/simhei.ttf", "C:/Windows/Fonts/msyh.ttc"]:
    try:
        font_manager.fontManager.addfont(_f)
    except Exception:
        pass
plt.rcParams["font.family"] = "SimHei"
plt.rcParams["axes.unicode_minus"] = False

import config
import data as data_loader

THR = ["f1", "mcc", "sens", "spec"]
INDEP = ["auc", "ap"]


def _metric_names():
    names = list(INDEP)
    for t in ("05", "tau"):
        for m in THR:
            names.append(f"{m}_{t}")
    return names


def load_tasks():
    tasks = {}
    for f in glob.glob(os.path.join(config.TASKS, "*.pkl")):
        if f.endswith(".tmp"):
            continue
        with open(f, "rb") as fh:
            t = pickle.load(fh)
        tasks[(t["dataset"], t["seed"], t["fold"], t["method"])] = t
    return tasks


def task_metrics(t):
    d = {"auc": t["test"]["auc"], "ap": t["test"]["ap"]}
    for m in THR:
        d[f"{m}_05"] = t["test"]["at_05"][m]
        d[f"{m}_tau"] = t["test"]["at_tau"][m]
    return d


def summarize(tasks):
    names = _metric_names()
    # per (dataset, method): dict metric -> list of 25 values
    agg = {}
    for (ds, s, f, m), t in sorted(tasks.items()):
        agg.setdefault((ds, m), {n: [] for n in names})
        tm = task_metrics(t)
        for n in names:
            agg[(ds, m)][n].append(tm[n])

    summary = {}
    for (ds, m), vals in agg.items():
        row = {"dataset": ds, "method": m, "n_runs": len(vals["auc"])}
        for n in names:
            a = np.asarray(vals[n], float)
            row[n + "_mean"] = float(a.mean())
            row[n + "_std"] = float(a.std(ddof=1)) if len(a) > 1 else 0.0
        # n_vars
        if m == "A":
            row["n_vars"] = data_loader.dataset_info(ds)["d"]
        else:
            row["n_vars"] = config.K_SELECT
        summary[(ds, m)] = row

    # same-fold diffs B-A, C-A, C-B
    diffs = {}
    for ds in config.DATASETS:
        for pair in [("B", "A"), ("C", "A"), ("C", "B")]:
            m1, m2 = pair
            drow = {"dataset": ds, "pair": f"{m1}-{m2}"}
            for n in names:
                diff = []
                for s in config.SEEDS:
                    for f in config.FOLDS:
                        a = tasks.get((ds, s, f, m1))
                        b = tasks.get((ds, s, f, m2))
                        if a is None or b is None:
                            continue
                        diff.append(task_metrics(a)[n] - task_metrics(b)[n])
                if diff:
                    arr = np.asarray(diff, float)
                    drow[n + "_mean"] = float(arr.mean())
                    drow[n + "_std"] = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
                else:
                    drow[n + "_mean"] = None
                    drow[n + "_std"] = None
            drow["n_pairs"] = len(diff)
            diffs[(ds, pair)] = drow

    # 数据集等权汇总（每数据集先平均，再跨数据集平均）
    eq = {}
    for m in config.METHODS:
        erow = {"method": m}
        for n in names:
            means = [summary[(ds, m)][n + "_mean"] for ds in config.DATASETS
                     if (ds, m) in summary]
            erow[n + "_mean"] = float(np.mean(means)) if means else None
        erow["n_vars"] = "全量" if m == "A" else config.K_SELECT
        eq[m] = erow

    return summary, diffs, eq


def feature_frequency(tasks):
    """每 (dataset, method) 的逐特征入选频率 + B/C 重合度。"""
    info = {}
    for ds in config.DATASETS:
        info[ds] = {}
        for m in ["B", "C"]:
            d = data_loader.dataset_info(ds)["d"]
            freq = {j: 0 for j in range(d)}
            for s in config.SEEDS:
                for f in config.FOLDS:
                    t = tasks.get((ds, s, f, m))
                    if t is None:
                        continue
                    for j in t["selected_features"]:
                        freq[int(j)] += 1
            info[ds][m] = freq
        # overlap
        overlaps = []
        for s in config.SEEDS:
            for f in config.FOLDS:
                tb = tasks.get((ds, s, f, "B"))
                tc = tasks.get((ds, s, f, "C"))
                if tb is None or tc is None:
                    continue
                inter = len(set(tb["selected_features"]) & set(tc["selected_features"]))
                overlaps.append(inter / config.K_SELECT)
        info[ds]["overlap"] = float(np.mean(overlaps)) if overlaps else None
    return info


def timing(tasks):
    """每 (dataset, method) 的筛选耗时 / Mix 拟合耗时均值。"""
    out = {}
    for ds in config.DATASETS:
        for m in config.METHODS:
            sel, mix = [], []
            for s in config.SEEDS:
                for f in config.FOLDS:
                    t = tasks.get((ds, s, f, m))
                    if t is None:
                        continue
                    if "selector_time_s" in t:
                        sel.append(t["selector_time_s"])
                    if "mix_time_s" in t:
                        mix.append(t["mix_time_s"])
            out[(ds, m)] = {
                "selector_mean": float(np.mean(sel)) if sel else None,
                "mix_mean": float(np.mean(mix)) if mix else None,
            }
    return out


def write_per_fold(tasks):
    os.makedirs(config.RESULTS, exist_ok=True)
    rows = []
    for (ds, s, f, m), t in sorted(tasks.items()):
        tm = task_metrics(t)
        row = {
            "dataset": ds, "seed": s, "fold": f, "method": m,
            "n_vars": len(t["selected_features"]),
            "selected_features": ",".join(map(str, t["selected_features"])),
            "selected_names": "|".join(t["selected_names"]),
            "lambda_selected": t.get("lambda_selected"),
            "tau": t.get("tau"),
            "split_hash": t.get("split_hash"),
            "runtime_s": t.get("runtime_s"),
            "data_time_s": t.get("data_time_s"),
            "selector_time_s": t.get("selector_time_s"),
            "mix_time_s": t.get("mix_time_s"),
        }
        row.update(tm)
        rows.append(row)
    import csv
    with open(os.path.join(config.RESULTS, "per_fold.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return rows


def selector_sparsity(tasks):
    """每数据集的 C 组选择器稀疏诊断：训练折 lambda、稀有联合类别比例、
    验证集未见组合比例、联合类别数（均值）。"""
    out = {}
    for ds in config.DATASETS:
        lams, rare, unseen, ncats = [], [], [], []
        for s in config.SEEDS:
            for f in config.FOLDS:
                t = tasks.get((ds, s, f, "C"))
                if t is None:
                    continue
                sel = t["selector"]
                lams.append(sel.get("best_lambda", float("nan")))
                rare.append(sel.get("rare_joint_ratio", float("nan")))
                unseen.append(sel.get("unseen_val_ratio", float("nan")))
                ncats.append(sel.get("n_cats", float("nan")))
        out[ds] = {
            "lambda_mean": float(np.nanmean(lams)) if lams else None,
            "rare_joint_ratio_mean": float(np.nanmean(rare)) if rare else None,
            "unseen_val_ratio_mean": float(np.nanmean(unseen)) if unseen else None,
            "n_cats_mean": float(np.nanmean(ncats)) if ncats else None,
        }
    return out


def write_summary(summary, diffs, eq, freq, tim, spar):
    os.makedirs(os.path.join(config.EXT, "tables"), exist_ok=True)
    out = {"summary": {f"{k[0]}_{k[1]}": v for k, v in summary.items()},
           "diffs": {f"{k[0]}_{k[1][0]}-{k[1][1]}": v for k, v in diffs.items()},
           "equal_weight": eq,
           "feature_frequency": {ds: {m: v for m, v in fi.items() if m != "overlap"}
                                 for ds, fi in freq.items()},
           "overlap": {ds: freq[ds]["overlap"] for ds in freq},
           "selector_sparsity": spar,
           "timing": {f"{k[0]}_{k[1]}": v for k, v in tim.items()},
           "metric_names": _metric_names(),
           "config": {
               "MIX": config.MIX, "K_SELECT": config.K_SELECT, "N_BINS": config.N_BINS,
               "GA": config.GA, "TAU_GRID": list(config.TAU_GRID),
               "RARE_CELL_MIN": config.RARE_CELL_MIN,
               "FEATURE_TYPES": config.FEATURE_TYPES,
           }}
    with open(os.path.join(config.RESULTS, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2, default=str)
    return out


def main_table_csv(summary, diffs, eq):
    import csv
    os.makedirs(os.path.join(config.EXT, "tables"), exist_ok=True)
    names = _metric_names()
    path = os.path.join(config.EXT, "tables", "main_table.csv")
    cols = ["dataset", "method", "n_vars"] + [n + "_mean" for n in names]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for ds in config.DATASETS:
            for m in config.METHODS:
                r = dict(summary[(ds, m)])
                w.writerow(r)
        # 等权汇总行
        for m in config.METHODS:
            r = dict(eq[m])
            r["dataset"] = "EQUAL-WEIGHT"
            w.writerow(r)
    # diffs table
    dpath = os.path.join(config.EXT, "tables", "diff_table.csv")
    dcols = ["dataset", "pair"] + [n + "_mean" for n in names] + ["n_pairs"]
    with open(dpath, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=dcols, extrasaction="ignore")
        w.writeheader()
        for ds in config.DATASETS:
            for pair in [("B", "A"), ("C", "A"), ("C", "B")]:
                w.writerow(dict(diffs[(ds, pair)]))
    return path, dpath


def feature_table_csv(freq, tim):
    import csv
    os.makedirs(os.path.join(config.EXT, "tables"), exist_ok=True)
    path = os.path.join(config.EXT, "tables", "feature_table.csv")
    rows = []
    for ds in config.DATASETS:
        info = data_loader.dataset_info(ds)
        d = info["d"]
        for j in range(d):
            rows.append({
                "dataset": ds, "label": info["label"], "d": d,
                "feature": info["cols"][j], "idx": j,
                "type": "continuous" if j in info["continuous"] else "categorical",
                "B_freq": freq[ds]["B"].get(j, 0),
                "C_freq": freq[ds]["C"].get(j, 0),
            })
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # 汇总：原始维数/保留维数/降维比例/重合度/耗时
    spath = os.path.join(config.EXT, "tables", "feature_summary.csv")
    srows = []
    for ds in config.DATASETS:
        info = data_loader.dataset_info(ds)
        srows.append({
            "dataset": ds, "label": info["label"], "d": info["d"],
            "kept": config.K_SELECT, "reduction_ratio": round(1 - config.K_SELECT / info["d"], 4),
            "B_C_overlap": freq[ds]["overlap"],
            "B_selector_s": tim[(ds, "B")]["selector_mean"],
            "B_mix_s": tim[(ds, "B")]["mix_mean"],
            "C_selector_s": tim[(ds, "C")]["selector_mean"],
            "C_mix_s": tim[(ds, "C")]["mix_mean"],
            "A_mix_s": tim[(ds, "A")]["mix_mean"],
        })
    with open(spath, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(srows[0].keys()))
        w.writeheader()
        w.writerows(srows)
    return path, spath


def selection_frequency_figure(freq):
    os.makedirs(config.FIGURES, exist_ok=True)
    ds_list = config.DATASETS
    fig, axes = plt.subplots(len(ds_list), 1, figsize=(9, 2.6 * len(ds_list)))
    if len(ds_list) == 1:
        axes = [axes]
    for ax, ds in zip(axes, ds_list):
        info = data_loader.dataset_info(ds)
        d = info["d"]
        cols = info["cols"]
        fb = [freq[ds]["B"].get(j, 0) for j in range(d)]
        fc = [freq[ds]["C"].get(j, 0) for j in range(d)]
        y = np.arange(d)[::-1]
        h = 0.38
        ax.barh(y + h / 2, fb, height=h, label="B: mRMR", color="#1f77b4")
        ax.barh(y - h / 2, fc, height=h, label="C: GA-GK-$\\lambda$", color="#d62728")
        ax.set_yticks(y)
        ax.set_yticklabels([f"{cols[j]}" for j in range(d)], fontsize=7)
        ax.set_xlim(0, 25)
        ax.set_title(f"{info['label']} ({ds}) — 25 次运行入选频率", fontsize=9)
        ax.set_xlabel("入选次数", fontsize=8)
        if ds == ds_list[0]:
            ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    out = os.path.join(config.FIGURES, "fig_selection_frequency.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def main():
    tasks = load_tasks()
    n = len(tasks)
    per_method = {m: sum(1 for k in tasks if k[3] == m) for m in config.METHODS}
    print(f"[analysis] loaded {n} tasks: {per_method}")
    missing = [(d, s, f, m) for d in config.DATASETS for s in config.SEEDS
               for f in config.FOLDS for m in config.METHODS if (d, s, f, m) not in tasks]
    print(f"[analysis] missing {len(missing)} tasks")

    summary, diffs, eq = summarize(tasks)
    freq = feature_frequency(tasks)
    tim = timing(tasks)
    spar = selector_sparsity(tasks)
    write_per_fold(tasks)
    write_summary(summary, diffs, eq, freq, tim, spar)
    main_table_csv(summary, diffs, eq)
    feature_table_csv(freq, tim)
    fig = selection_frequency_figure(freq)
    print(f"[analysis] figure: {fig}")
    print("[analysis] DONE")


if __name__ == "__main__":
    main()
