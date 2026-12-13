"""Result aggregation and all figures for the v2 report."""
from __future__ import annotations

import os
import pickle
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from sklearn.metrics import roc_curve, precision_recall_curve, auc

from config import (ABLATION_FILES, ALL_METHODS, BENCHMARKS, DATASETS,
                    METHODS, METRICS, METHOD_LABELS)
from data_v2 import LABELS

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results_v2")
FIG = os.path.join(ROOT, "figures_v2")
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei"],
    "font.family": "sans-serif", "axes.unicode_minus": False,
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 120, "savefig.dpi": 300, "savefig.bbox": "tight",
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5,
})

COLORS = {"LR": "#777777", "LDA": "#AAAAAA", "KNN": "#E69F00",
          "DT": "#56B4E9", "SVM": "#009E73", "BP": "#F0E442",
          "RF": "#8C564B", "AdaBoost": "#CC79A7", "GBDT": "#D55E00",
          "XGBoost": "#0072B2", "FuzzyLogit": "#7B3294",
          "FuzzyGAM": "#C51B7D", "FuzzyAdaptive": "#D81B60",
          "FuzzyGA2M": "#E7298A", "FuzzySynergy": "#984EA3",
          "FuzzyCost": "#FB8072"}


def load_results(with_mix=False):
    out = []
    for ds in DATASETS:
        p = os.path.join(RES, f"main_{ds}_v2.pkl")
        if os.path.exists(p):
            with open(p, "rb") as fh:
                out += pickle.load(fh)
    return out


def to_frame(res):
    rows = []
    for r in res:
        base = {k: r.get(k) for k in ("dataset", "seed", "fold")}
        for model in ALL_METHODS:
            d = r.get(model)
            if not isinstance(d, dict) or "default" not in d:
                continue
            for protocol, key in (("default", "default"), ("tau", "tuned")):
                row = dict(base, model=model, protocol=protocol,
                           val_tau=d.get("val_tau", np.nan))
                row.update(d[key])
                rows.append(row)
    return pd.DataFrame(rows)


def _save(fig, name):
    path = os.path.join(FIG, name)
    fig.savefig(path)
    plt.close(fig)
    print("saved", path, flush=True)


def fig_scheme():
    fig, ax = plt.subplots(figsize=(7.4, 3.3))
    ax.set_axis_off(); ax.set_xlim(0, 10); ax.set_ylim(0, 5)
    boxes = [
        (0.1, 1.7, 1.7, 1.6, "训练折\nWinsorize+标准化", "#E8F1F8"),
        (2.1, 1.7, 1.75, 1.6, "TFN 标签\n$\\tilde y$", "#E8F1F8"),
        (4.15, 1.7, 1.9, 1.6, "SMOTE-DSR\n$k$ 个子集", "#E8F1F8"),
        (6.35, 1.7, 2.0, 1.6, "自适应模糊\nGAM / GA²M", "#FDE7EF"),
        (8.65, 1.7, 1.25, 1.6, "FWE 聚合\n+ $\\tau^*$", "#E8F1F8"),
    ]
    for x, y, w, h, t, c in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                     boxstyle="round,pad=0.04,rounding_size=0.1",
                     fc=c, ec="#444", lw=0.8))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=8)
    for i in range(4):
        x0 = boxes[i][0] + boxes[i][2]
        ax.add_patch(FancyArrowPatch((x0 + 0.02, 2.5), (boxes[i+1][0] - 0.02, 2.5),
                     arrowstyle="-|>", mutation_scale=10, lw=0.9, color="#333"))
    ax.add_patch(FancyBboxPatch((6.35, 0.25), 2.0, 1.0,
                 boxstyle="round,pad=0.03,rounding_size=0.08",
                 fc="#FFF6E5", ec="#444", lw=0.7, ls="--"))
    ax.text(7.35, 0.75, "顶点 + 非负宽度\n$\\eta_R\\!\\geq\\!\\eta_V\\!\\geq\\!\\eta_L$",
            ha="center", va="center", fontsize=7.5)
    ax.add_patch(FancyArrowPatch((7.35, 1.25), (7.35, 1.65),
                 arrowstyle="<|-|>", mutation_scale=8, lw=0.8, color="#333"))
    _save(fig, "fig_scheme_v2.png")


def fig_heatmap(df):
    models = BENCHMARKS + ["FuzzyLogit", "FuzzyGAM", "FuzzyAdaptive",
                           "FuzzyGA2M", "FuzzySynergy", "FuzzyCost"]
    M = np.zeros((len(models), len(DATASETS)))
    for i, m in enumerate(models):
        for j, ds in enumerate(DATASETS):
            s = df[(df.model == m) & (df.dataset == ds) &
                   (df.protocol == "tau")]
            M[i, j] = s.AUC.mean() if len(s) else np.nan
    fig, ax = plt.subplots(figsize=(5.2, 4.8))
    im = ax.imshow(M, cmap="YlGnBu", aspect="auto", vmin=np.nanmin(M) - 0.02)
    ax.set_xticks(range(len(DATASETS)), [LABELS[d] for d in DATASETS],
                  rotation=30, ha="right")
    ax.set_yticks(range(len(models)), models)
    for i in range(len(models)):
        for j in range(len(DATASETS)):
            ax.text(j, i, f"{M[i,j]:.3f}", ha="center", va="center", fontsize=6.4,
                    color="white" if M[i, j] > np.nanmean(M) + 0.02 else "black")
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="AUC")
    _save(fig, "fig_heatmap_auc_v2.png")


def fig_delta(df):
    models = ["LR", "RF", "GBDT", "XGBoost", "FuzzyLogit", "FuzzyGAM"]
    fig, axes = plt.subplots(1, 5, figsize=(7.8, 2.3), sharey=True)
    for ax, ds in zip(axes, DATASETS):
        sub = df[(df.dataset == ds) & (df.protocol == "tau")]
        d = []
        for m in models:
            a = sub[sub.model == "FuzzyGA2M"].set_index(["seed", "fold"])["AUC"]
            b = sub[sub.model == m].set_index(["seed", "fold"])["AUC"]
            d.append(float((a - b).mean()))
        order = np.argsort(d)
        ax.barh(np.arange(len(d)), np.array(d)[order],
                color=["#C51B7D" if v >= 0 else "#4d9221" for v in np.array(d)[order]])
        ax.axvline(0, color="k", lw=0.6)
        ax.set_yticks(np.arange(len(d)))
        ax.set_yticklabels([models[i] for i in order] if ds == DATASETS[0] else [])
        ax.set_title(LABELS[ds], fontsize=8)
        ax.set_xlabel("$\\Delta$AUC")
    fig.tight_layout()
    _save(fig, "fig_delta_auc_v2.png")


def fig_roc_pr(res):
    rows = [r for r in res if r.get("fold") == 0 and "score_test_truth" in r]
    keys = ["FuzzyGAM", "FuzzyGA2M", "XGBoost", "RF"]
    fig, axes = plt.subplots(2, 5, figsize=(8.0, 3.2))
    for j, ds in enumerate(DATASETS):
        rr = [r for r in rows if r["dataset"] == ds]
        if not rr:
            continue
        y = np.array(rr[0]["score_test_truth"])
        for row, col in [(0, 0), (1, 0)]:
            ax = axes[row, j]
            for key in keys:
                tprs, precs, aucs, aps = [], [], [], []
                grid = np.linspace(0, 1, 201)
                for r in rr:
                    if key not in r or "score_test" not in r[key]:
                        continue
                    s = np.array(r[key]["score_test"])
                    fpr, tpr, _ = roc_curve(y, s)
                    tprs.append(np.interp(grid, fpr, tpr))
                    aucs.append(auc(fpr, tpr))
                    pr, rc, _ = precision_recall_curve(y, s)
                    precs.append(np.interp(grid, rc[::-1], pr[::-1]))
                    aps.append(auc(rc, pr))
                if not aucs:
                    continue
                if row == 0:
                    ax.plot(grid, np.mean(tprs, 0), color=COLORS[key], lw=1.2,
                            label=f"{key} {np.mean(aucs):.3f}")
                else:
                    ax.plot(grid, np.mean(precs, 0), color=COLORS[key], lw=1.2,
                            label=f"AUPRC {np.mean(aps):.3f}")
            if row == 0:
                ax.plot([0, 1], [0, 1], "k--", lw=0.5)
                ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
            else:
                ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
            ax.legend(fontsize=5.5, loc="lower right" if row == 0 else "upper right",
                      frameon=False)
            ax.set_title(LABELS[ds], fontsize=8)
    fig.tight_layout()
    _save(fig, "fig_roc_pr_v2.png")


def fig_calibration_cost(res):
    rows = [r for r in res if r.get("fold") == 0 and "score_test_truth" in r]
    keys = ["LR", "RF", "XGBoost", "FuzzyGAM", "FuzzyGA2M"]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.8))
    for r in rows:
        y = np.array(r["score_test_truth"])
        for key in keys:
            if key not in r or "score_test" not in r[key]:
                continue
            s = np.array(r[key]["score_test"])
            axes[0].scatter([key], [np.mean((s - y) ** 2)], alpha=0.25,
                            s=10, color=COLORS[key])
    axes[0].set_xticks(range(len(keys)), keys, rotation=30, ha="right")
    axes[0].set_ylabel("Brier score")
    axes[0].set_title("概率校准（5 个种子 × 数据集）")
    grid = np.arange(0.1, 0.91, 0.05)
    for key in keys:
        costs = []
        for r in rows:
            if key not in r or "score_test" not in r[key]:
                continue
            y = np.array(r["score_test_truth"])
            s = np.array(r[key]["score_test"])
            costs.append([(5 * np.sum((s >= t) & (y == 0)) +
                           np.sum((s < t) & (y == 1))) / len(y) * 100
                          for t in grid])
        if costs:
            axes[1].plot(grid, np.mean(costs, 0), color=COLORS[key],
                         label=key, lw=1.2)
    axes[1].set_xlabel("判定阈值 $\\tau$")
    axes[1].set_ylabel("每 100 户期望成本")
    axes[1].legend(fontsize=7)
    axes[1].set_title("误判经济成本曲线")
    fig.tight_layout()
    _save(fig, "fig_calibration_cost_v2.png")


def fig_interpret():
    path = os.path.join(RES, "interpret_v2.pkl")
    if not os.path.exists(path):
        return
    with open(path, "rb") as fh:
        data = pickle.load(fh)
    for ds in ("gmsc", "default"):
        if ds not in data:
            continue
        d = data[ds]
        keys = list(d["curves"].keys())[:2]
        fig, axes = plt.subplots(1, len(keys), figsize=(7.6, 2.7))
        if len(keys) == 1:
            axes = [axes]
        for ax, key in zip(axes, keys):
            c = d["curves"][key]
            x = np.array(c["grid"]); pl = np.array(c["pL"])
            pv = np.array(c["pV"]); pr = np.array(c["pR"])
            ax.plot(x, pv, color="#C51B7D", lw=1.8, label="顶点 $p_V$")
            ax.fill_between(x, pl, pr, color="#C51B7D", alpha=0.18,
                            label="模糊包络 $[p_L,p_R]$")
            ax.set_xlabel(d["features"][int(key)])
            ax.set_ylabel("违约可能性")
            ax.legend(fontsize=7, frameon=False)
            ax.set_title(LABELS[ds])
        fig.tight_layout()
        _save(fig, f"fig_partial_{ds}_v2.png")

        hm = d["heatmaps"]
        if hm:
            fig, axes = plt.subplots(1, len(hm), figsize=(7.6, 2.8))
            if len(hm) == 1:
                axes = [axes]
            for ax, (key, h) in zip(axes, hm.items()):
                z = np.array(h["z"])
                im = ax.imshow(z, origin="lower", aspect="auto", cmap="RdBu_r",
                               vmin=-np.max(np.abs(z)), vmax=np.max(np.abs(z)))
                j, l = h["pair"]
                ax.set_xlabel(d["features"][l], fontsize=8)
                ax.set_ylabel(d["features"][j], fontsize=8)
                ax.set_title(f"{LABELS[ds]} 交互对 {j}×{l}")
                fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                ax.grid(False)
            fig.tight_layout()
            _save(fig, f"fig_interaction_{ds}_v2.png")

        phi = np.array(d["shapley"])
        X = np.array(d["x_test"])
        feat = d["features"]
        top = d["top_features"][:10]
        fig, ax = plt.subplots(figsize=(7.2, 4.0))
        for t, j in enumerate(top):
            jj = int(j)
            vals = phi[:, jj]
            xs = np.random.default_rng(0).normal(t, 0.16, len(vals))
            v = X[:, jj]
            lo, hi = np.quantile(v, [0.25, 0.75])
            c = np.where(v <= lo, "#2b6cb0", np.where(v >= hi, "#c51b7d", "#999999"))
            ax.scatter(vals, xs, s=5, c=c, alpha=0.55, linewidths=0)
        ax.set_yticks(range(len(top)), [feat[int(j)] for j in top])
        ax.set_xlabel("精确 Shapley 值（顶点 log-odds）")
        ax.set_title(f"{LABELS[ds]}：闭式 Shapley 蜂群图")
        fig.tight_layout()
        _save(fig, f"fig_shap_{ds}_v2.png")

        if d["local"]:
            n = len(d["local"])
            fig, axes = plt.subplots(1, n, figsize=(7.6, 2.7))
            if n == 1:
                axes = [axes]
            for ax, loc in zip(axes, d["local"]):
                ph = np.array(loc["phi"])
                order = np.argsort(np.abs(ph))[::-1]
                names = [loc["features"][i] for i in order]
                vals = ph[order]
                colors = ["#c51b7d" if v > 0 else "#2b6cb0" for v in vals]
                ax.barh(range(len(vals)), vals, color=colors)
                ax.set_yticks(range(len(vals)), names, fontsize=7)
                ax.invert_yaxis()
                ax.axvline(0, color="k", lw=0.6)
                ax.set_title(f"y={loc['y']}, p={loc['score']:.3f}", fontsize=8)
            fig.tight_layout()
            _save(fig, f"fig_waterfall_{ds}_v2.png")


def fig_ablation():
    modes = ["k", "m", "tauw", "lam", "M"]
    fig, axes = plt.subplots(1, 5, figsize=(9.0, 2.4))
    for ax, mode in zip(axes, modes):
        p = os.path.join(RES, ABLATION_FILES[mode])
        if not os.path.exists(p):
            ax.set_title(mode + " (missing)"); continue
        with open(p, "rb") as fh:
            rows = pickle.load(fh)
        values = sorted({float(k) for r in rows for k in r["out"]})
        means = []
        for v in values:
            xs = []
            for r in rows:
                for k, d in r["out"].items():
                    if float(k) == v and "AUC" in d:
                        xs.append(d["AUC"])
            means.append(np.mean(xs) if xs else np.nan)
        ax.plot(values, means, "o-", color="#C51B7D", lw=1.4, ms=4)
        ax.set_xlabel(mode); ax.set_title(mode)
        if mode == "lam":
            ax.set_xscale("log")
    fig.tight_layout()
    _save(fig, "fig_ablation_v2.png")


def fig_nemenyi():
    p = os.path.join(RES, "stats_v2.pkl")
    if not os.path.exists(p):
        return
    with open(p, "rb") as fh:
        st = pickle.load(fh)
    s = st["summary"]
    ranks = s["mean_ranks"]
    names = sorted(ranks, key=ranks.get)
    cd = s["nemenyi_cd"]
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    y = np.arange(len(names))[::-1]
    ax.plot([ranks[n] for n in names], y, "o", color="#C51B7D")
    x0 = min(ranks.values()) - 0.4
    ax.plot([x0, x0 + cd], [-0.7, -0.7], color="#333", lw=1.2)
    ax.plot([x0, x0], [-0.8, -0.6], color="#333", lw=1)
    ax.plot([x0 + cd, x0 + cd], [-0.8, -0.6], color="#333", lw=1)
    ax.text(x0 + cd / 2, -1.0, f"CD={cd:.2f}", ha="center", fontsize=8)
    ax.set_yticks(y, names)
    ax.set_xlabel("Friedman 平均秩（越小越好）")
    ax.set_title("Nemenyi 临界差图（125 次配对运行, AUC）")
    fig.tight_layout()
    _save(fig, "fig_nemenyi_v2.png")


def main():
    res = load_results()
    df = to_frame(res)
    print(df.groupby(["model", "protocol"])["AUC"].mean().round(4))
    fig_scheme()
    fig_heatmap(df)
    fig_delta(df)
    fig_roc_pr(res)
    fig_calibration_cost(res)
    fig_interpret()
    fig_ablation()
    fig_nemenyi()


if __name__ == "__main__":
    main()
