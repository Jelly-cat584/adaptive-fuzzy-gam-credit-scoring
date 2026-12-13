"""Generate the paper figures (vector PDF + editable SVG + PNG preview)."""
from __future__ import annotations

import csv
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib import gridspec
from matplotlib.patches import FancyArrowPatch, Rectangle
from scipy.special import expit, logit
from sklearn.metrics import (roc_curve, precision_recall_curve, roc_auc_score,
                             average_precision_score)

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from style import (BAL, BENCH, COLOR, DS, DS_LABEL, LABEL, OURS, OURS_SET)  # noqa

V3 = os.path.join(ROOT, "results_v3")
CAL = os.path.join(ROOT, "calibration_m1")
FIG = os.path.join(ROOT, "paper_v4", "figures")
os.makedirs(FIG, exist_ok=True)
D = json.load(open(os.path.join(ROOT, "paper_v4", "data", "derived.json"),
                   encoding="utf-8"))
CALIB = None

NAVY, CRIMSON, ORANGE, TEAL = "#1F3A5F", "#9B2226", "#C1663B", "#2E6F5E"
GREY = "#8A8F98"
plt.rcParams.update({
    "font.family": ["Times New Roman", "SimSun"],
    "mathtext.fontset": "stix",
    "font.size": 9.2, "axes.labelsize": 9.8, "axes.titlesize": 9.8,
    "legend.fontsize": 8.2, "xtick.labelsize": 8.6, "ytick.labelsize": 8.6,
    "axes.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "xtick.major.width": 0.7,
    "ytick.major.width": 0.7, "xtick.direction": "out",
    "ytick.direction": "out", "pdf.fonttype": 42, "ps.fonttype": 42,
    "svg.fonttype": "none", "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})


def save(fig, name):
    for ext in ("pdf", "svg", "png"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"), dpi=320)
    plt.close(fig)
    print("wrote", name)


def shade_ours(ax, x0=0.0, x1=1.0):
    ax.axvspan(x0, x1, color="#EAF1F8", zorder=0, lw=0)


# ---------------------------------------------------------------- 1 framework
def fig_framework():
    fig, ax = plt.subplots(figsize=(7.4, 4.55))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 62)
    ax.axis("off")

    def box(x, y, w, h, title, lines, fc="white", ec="#3A3A3A", tc="#111111",
            fs=7.0, tfs=7.8):
        ax.add_patch(Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec,
                               lw=0.8, zorder=2))
        ax.text(x + w / 2, y + h - 2.0, title, ha="center", va="top",
                fontsize=tfs, fontweight="bold", color=tc, zorder=3)
        for i, ln in enumerate(lines):
            ax.text(x + 1.6, y + h - 5.4 - i * 2.55, ln, ha="left", va="top",
                    fontsize=fs, color="#222222", zorder=3)

    def arrow(x0, y0, x1, y1, color="#3A3A3A", lw=0.9):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>",
                                     mutation_scale=9, lw=lw, color=color,
                                     shrinkA=0, shrinkB=0, zorder=4))

    box(2, 30, 21, 26, "输入与预处理",
        ["分层 8:1:1 划分", "训练折 Winsorize", "训练折插补 / 标准化",
         "字段字典：数值 / 名义", "SMOTE-DSR 子集"], fc="#F4F6F8")
    box(27, 30, 21, 26, "模糊基学习器",
        ["三角模糊标签", r"$\tilde y=(y-m\alpha_L u,\,y,\,y+m\alpha_R u)$",
         "线性 / 加性 logit", "单调系数锥投影", "Adam + 后向拟合"],
        fc="#EEF3F8")
    box(52, 30, 21, 26, "结构控制",
        ["类别基（Cat）", "EPV 秩预算（A）", r"$K\in\{0,3,5\}$",
         "修改：低基数走线性", "交互项可选"], fc="#EAF1F8")
    box(77, 30, 21, 26, "聚合与决策",
        ["FWE 异质加权", r"τw 切换敏感度 / 特异度", "三角模糊质心",
         "验证集选 $\\tau^*$", "测试集一次评价"], fc="#F7F1EC")

    ax.add_patch(Rectangle((2, 4), 96, 21, facecolor="#FBF3F2",
                           edgecolor=CRIMSON, lw=1.0, zorder=2))
    ax.text(50, 22.5, "概率校准层（本文新增）", ha="center", va="top",
            fontsize=8.2, fontweight="bold", color=CRIMSON, zorder=3)
    ax.text(50, 17.6,
            "验证折拟合 Platt 映射  q = σ(a + b p)    "
            r"$\mid$    分段线性映射（以 $\tau_w$ 为结点）",
            ha="center", va="top", fontsize=7.6, color="#222222", zorder=3)
    ax.text(50, 11.6,
            "评价：ECE / Brier / Log Loss（概率） · AUC / F1 / MCC（排序与决策）",
            ha="center", va="top", fontsize=7.6, color="#222222", zorder=3)

    for x in (24, 49, 74):
        arrow(x, 43, x + 2.6, 43)
    arrow(87, 29.5, 87, 26.2, color=CRIMSON)
    ax.text(88.4, 27.6, "未校准分数", fontsize=7.0, color=CRIMSON, va="center")

save_marker = None


# ------------------------------------------------------------------- 2 fuzzy
def fig_fuzzy():
    rng = np.random.default_rng(7)
    m, aL, aR = 0.2, 0.5, 0.5
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.5),
                             gridspec_kw={"wspace": 0.28})

    ax = axes[0]
    for y, col, lab in ((1, NAVY, "y = 1"), (0, CRIMSON, "y = 0")):
        u = 1.0
        left, right = y - m * aL * u, y + m * aR * u
        ax.plot([left, y, right, left], [0, 1, 0, 0], color=col, lw=1.4,
                label="模糊标签 " + lab)
    # dimension brackets
    for (x0, x1, y0, col) in ((-0.1, 0.0, -0.10, CRIMSON),
                              (0.0, 0.1, -0.10, CRIMSON),
                              (0.9, 1.0, -0.10, NAVY),
                              (1.0, 1.1, -0.10, NAVY)):
        ax.plot([x0, x0, x1, x1], [y0 + 0.03, y0, y0, y0 + 0.03],
                color=col, lw=0.7)
    ax.text(-0.12, -0.145, "mα$_L$u", ha="right", fontsize=7.2, color=CRIMSON)
    ax.text(0.12, -0.145, "mα$_R$u", ha="left", fontsize=7.2, color=CRIMSON)
    ax.text(0.88, -0.145, "mα$_L$u", ha="right", fontsize=7.2, color=NAVY)
    ax.text(1.12, -0.145, "mα$_R$u", ha="left", fontsize=7.2, color=NAVY)
    ax.set_xlim(-0.16, 1.16)
    ax.set_ylim(-0.24, 1.12)
    ax.set_xlabel("响应变量")
    ax.set_ylabel("隶属度 μ")
    ax.set_title("(a) 三角模糊标签", loc="left")
    ax.legend(loc="upper center", frameon=False, fontsize=7.8, ncol=2,
              bbox_to_anchor=(0.5, 1.02))

    ax = axes[1]
    for y in (0, 1):
        for u in rng.uniform(0.01, 1.0, size=40):
            left, right = y - m * aL * u, y + m * aR * u
            ax.plot([left, y, right], [0, 1, 0],
                    color=NAVY if y else CRIMSON, lw=0.35, alpha=0.30)
    ax.set_xlim(-0.16, 1.16)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("响应变量")
    ax.set_ylabel("隶属度 μ")
    ax.set_title("(b) 40 次随机抬升的模糊标签", loc="left")
    ax.text(0.5, 0.60, "m = 0.2,  α$_L$ = α$_R$ = 0.5,  u ~ U(0.01, 1)",
            transform=ax.transAxes, fontsize=8.0, color="#555555",
            ha="center", va="center")
    save(fig, "fig_fuzzy")


# ------------------------------------------------------------ 3 adaptivity
def fig_adaptive():
    S = D["structure"]
    fig, axes = plt.subplots(1, 2, figsize=(7.3, 2.7),
                             gridspec_kw={"wspace": 0.32})
    ax = axes[0]
    colors = {0: GREY, 3: TEAL, 5: CRIMSON}
    marks = {0: "o", 3: "s", 5: "^"}
    labels = {0: "线性端点", 3: "$K=3$", 5: "$K=5$"}
    for k in (0, 3, 5):
        pts = [r for r in S if r["K"] == k]
        rng1 = np.random.default_rng(k)
        jitter = rng1.uniform(-0.055, 0.055, len(pts))
        yjit = rng1.uniform(-0.13, 0.13, len(pts))
        ax.scatter([np.log10(r["E"]) + j for r, j in zip(pts, jitter)],
                   [r["K"] + y for r, y in zip(pts, yjit)],
                   s=18, color=colors[k], marker=marks[k], alpha=0.85,
                   linewidths=0.3, label=labels[k])
    ax.set_yticks([0, 3, 5])
    ax.set_yticklabels(["线性", "$K=3$", "$K=5$"])
    ax.set_xlabel("训练折阳性事件数 E（log10）")
    ax.set_ylim(-0.8, 5.9)
    ax.set_title("(a) 结构选择与有效事件数", loc="left", pad=8)
    ax.grid(color="#EEEEEE", lw=0.4, axis="x")
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=False, fontsize=7.8)
    for ds, dy in (("lending", 5.55), ("chinese", 4.25), ("default", 5.55)):
        e = np.log10(D["epv"][ds]["E"])
        ax.axvline(e, color="#C8C8C8", lw=0.6, ls="--", zorder=1)
        ax.text(e, dy, DS_LABEL[ds], fontsize=7.2, color="#666666",
                ha="center")

    ax = axes[1]
    xs = np.array([r["E"] for r in S], float)
    ys = np.array([r["total_rank"] for r in S], float)
    colr = np.array([colors[r["K"]] for r in S])
    ax.scatter(xs, ys, s=16, c=colr, alpha=0.8, linewidths=0.3, zorder=3)
    grid = np.logspace(np.log10(xs.min()), np.log10(xs.max()), 200)
    ax.plot(grid, grid / 10.0, color=CRIMSON, lw=1.0, ls="--",
            label="预算上限 floor(E/10)")
    ax.set_xscale("log")
    ax.set_xticks([600, 1000, 2000, 5000, 10000, 20000])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_ylim(-30, 900)
    ax.set_xlabel("训练折阳性事件数 E")
    ax.set_ylabel("选中的非线性总秩")
    ax.set_title("(b) 预算上限与实际使用", loc="left")
    ax.grid(color="#EEEEEE", lw=0.4)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=False, fontsize=7.6)
    save(fig, "fig_adaptive")


# ------------------------------------------------------------ 4 heatmap
def fig_heatmap():
    order = BENCH + BAL + OURS[:-1]
    M = np.array([[D["per_dataset"][ds][m]["auc_mean"] for ds in DS]
                  for m in order])
    rel = M - M.min(axis=0)
    fig, ax = plt.subplots(figsize=(5.3, 5.5))
    im = ax.imshow(rel, cmap="Blues", aspect="auto", vmin=-0.005)
    ax.set_xticks(range(len(DS)))
    ax.set_xticklabels([DS_LABEL[d] for d in DS], rotation=20, ha="right")
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([LABEL[m].replace(r"\textbf{", "").replace("}", "")
                        .replace("（本文）", "") for m in order])
    for i, m in enumerate(order):
        for j, ds in enumerate(DS):
            v = D["per_dataset"][ds][m]["auc_mean"]
            ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=7.0,
                    color="white" if rel[i, j] > rel.max() * 0.55 else "#222222")
    ax.axhline(len(BENCH + BAL) - 0.5, color=CRIMSON, lw=1.0)
    for lbl in ax.get_yticklabels():
        if any(s in lbl.get_text() for s in ("FGAM", "FWE", "GA$^2$")):
            lbl.set_color(NAVY)
            lbl.set_fontweight("bold")
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label("ΔAUC（相对该数据集最低值）", fontsize=8.4)
    save(fig, "fig_heatmap")


# ------------------------------------------------------------- 5/6 ROC & PR
MODELS_ROC = [("RF", "RF"), ("GBDT", "GBDT"), ("FuzzyLogit", "FL-FWE"),
              ("FuzzyGAM", "FGAM-FWE"), ("V3A", "Cat-FGAM-FWE"),
              ("V3B", "A-FGAM-FWE")]


def _curve_figure(kind):
    fig, axes = plt.subplots(3, 2, figsize=(7.2, 5.5),
                             gridspec_kw={"hspace": 0.52, "wspace": 0.20})
    axes = axes.ravel()
    for i, ds in enumerate(DS):
        ax = axes[i]
        z = np.load(os.path.join(V3, "predictions", f"{ds}__s0__f0.npz"))
        y = z["y_test"]
        for key, name in MODELS_ROC:
            if f"score_test__{key}" not in z.files:
                continue
            s = z[f"score_test__{key}"]
            ours = key in ("V3A", "V3B")
            col, lw = COLOR[key], (1.5 if ours else 0.9)
            if kind == "roc":
                fpr, tpr, _ = roc_curve(y, s)
                ax.plot(fpr, tpr, color=col, lw=lw,
                        label=f"{name} ({roc_auc_score(y, s):.3f})")
            else:
                prec, rec, _ = precision_recall_curve(y, s)
                ax.plot(rec, prec, color=col, lw=lw,
                        label=f"{name} ({average_precision_score(y, s):.3f})")
        if kind == "roc":
            ax.plot([0, 1], [0, 1], color="#BBBBBB", lw=0.6, ls=":")
            ax.set_xlabel("FPR")
            ax.set_ylabel("TPR")
        else:
            ax.axhline(float(np.mean(y)), color="#BBBBBB", lw=0.6, ls=":")
            ax.set_xlabel("Recall")
            ax.set_ylabel("Precision")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.grid(color="#EFEFEF", lw=0.4)
        ax.set_axisbelow(True)
        ax.set_title(DS_LABEL[ds], loc="left", fontsize=9.2)
        if i == 0:
            leg_h, leg_l = ax.get_legend_handles_labels()
    axes[-1].axis("off")
    axes[-1].legend(leg_h, leg_l, loc="center", frameon=False,
                    fontsize=8.4, handlelength=1.5, labelspacing=0.45,
                    title=("Australian（seed 0 / fold 0）ROC AUC" if kind == "roc"
                           else "Australian（seed 0 / fold 0）AP"),
                    title_fontsize=8.6)
    save(fig, f"fig_{kind}")


def fig_roc():
    _curve_figure("roc")


def fig_pr():
    _curve_figure("pr")


# ------------------------------------------------------- calibrated scores
def calibrated_scores(ds, seed, fold, model, method):
    global CALIB
    if CALIB is None:
        with open(os.path.join(CAL, "calibrators.json"),encoding="utf-8") as fh:
            CALIB = json.load(fh)
    key = f"{ds}__s{seed}__f{fold}"
    if key not in CALIB or model not in CALIB[key]:
        return None
    par = CALIB[key][model].get(method)
    if par is None:
        return None
    z = np.load(os.path.join(V3, "predictions", f"{key}.npz"))
    if f"score_test__{model}" not in z.files:
        return None
    p = z[f"score_test__{model}"]
    eps = 1e-12
    if method == "raw":
        q = p
    elif method == "platt":
        c = par["coef"]
        q = expit(c[0] + c[1] * p)
    elif method == "isotonic":
        q = np.interp(p, par["x"], par["y"])
    elif method == "logit_scale":
        c = par["coef"]
        q = expit(c[0] + c[1] * logit(np.clip(p, eps, 1 - eps)))
    elif method == "offset":
        q = expit(logit(np.clip(p, eps, 1 - eps)) + par["intercept"])
    elif method == "fwe_piecewise":
        c = par["coef"]
        x = logit(np.clip(p, eps, 1 - eps))
        lo, hi = logit([0.4, 0.6])
        q = expit(c[0] + c[1] * np.minimum(x - lo, 0)
                  + c[2] * np.clip(x, lo, hi) + c[3] * np.maximum(x - hi, 0))
    else:
        return None
    return z["y_test"], q


def reliability(y, p, bins=10, min_n=30):
    """Equal-count (quantile) bins, dropping bins with too few points."""
    q = np.quantile(p, np.linspace(0, 1, bins + 1))
    q[-1] = np.inf
    xs, ys, ns = [], [], []
    for b in range(bins):
        m = (p >= q[b]) & (p < q[b + 1])
        if m.sum() >= min_n:
            xs.append(float(p[m].mean()))
            ys.append(float(y[m].mean()))
            ns.append(int(m.sum()))
    return np.array(xs), np.array(ys), np.array(ns)


def pooled(ds, model, method):
    ys, ps = [], []
    for seed in range(5):
        for fold in range(5):
            out = calibrated_scores(ds, seed, fold, model, method)
            if out is None:
                continue
            y, q = out
            ys.append(y)
            ps.append(q)
    if not ys:
        return None
    return np.concatenate(ys), np.concatenate(ps)


# ------------------------------------------------------------ 7 reliability
def fig_reliability():
    show = ["default", "chinese", "lending", "gmsc"]
    fig, axes = plt.subplots(2, 2, figsize=(6.6, 4.75),
                             gridspec_kw={"wspace": 0.20, "hspace": 0.48})
    for k, (ax, ds) in enumerate(zip(axes.ravel(), show)):
        ax.plot([0, 0.85], [0, 0.85], color="#999999", lw=0.8, ls="--",
                label="理想校准")
        for method, col, lab in (("raw", GREY, "未校准"),
                                 ("platt", CRIMSON, "Platt 校准"),
                                 ("fwe_piecewise", NAVY, "分段线性")):
            out = pooled(ds, "V3B", method)
            if out is None:
                continue
            y, p = out
            xs, ys, _ = reliability(y, p)
            ax.plot(xs, ys, marker="o", ms=3.4, lw=1.2, color=col, label=lab)
        ax.set_xlim(0, 0.85)
        ax.set_ylim(0, 0.85)
        ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8])
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
        ax.set_xlabel("预测违约概率")
        if k % 2 == 0:
            ax.set_ylabel("观测违约率")
        ax.set_title(DS_LABEL[ds], loc="left", fontsize=9.4)
        ax.grid(color="#EFEFEF", lw=0.4)
        ax.set_axisbelow(True)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4,
               bbox_to_anchor=(0.5, -0.055), frameon=False, fontsize=8.6,
               columnspacing=1.2, handlelength=1.6)
    fig.subplots_adjust(bottom=0.15)
    save(fig, "fig_reliability")


# ----------------------------------------------------------------- 8 ECE bars
def fig_ece_bars():
    with open(os.path.join(ROOT,"paper_v4","data","matched_ece.csv"),encoding="utf-8") as fh:
        common = {(r["scope"],r["model"]):r for r in csv.DictReader(fh)}
    models = ["LR", "RF", "GBDT", "V3A", "V3B"]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.95), sharey=True,
                             gridspec_kw={"wspace": 0.07})
    xs = np.arange(len(DS))
    w = 0.164
    for ax, meth, title in ((axes[0], "raw", "(a) 未校准"),
                            (axes[1], "platt", "(b) Platt 校准")):
        for k, m in enumerate(models):
            vals = [float(common[ds,m]["ece10_"+meth])
                    for ds in DS]
            ax.bar(xs + (k - 2) * w, vals, w * 0.9, color=COLOR[m],
                   edgecolor="white", lw=0.35, zorder=3,
                   label=LABEL[m].replace(r"	extbf{", "").replace("}", "")
                   .replace("（本文）", ""))
        ax.set_xticks(xs)
        ax.set_xticklabels([DS_LABEL[d] for d in DS], rotation=15, ha="right")
        ax.set_yscale("log")
        ax.set_ylim(0.0035, 0.45)
        ax.set_title(title, loc="left")
        ax.grid(axis="y", color="#EFEFEF", lw=0.4)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("ECE（10 分箱，对数坐标）")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5,
               bbox_to_anchor=(0.5, -0.14), frameon=False, fontsize=8.4,
               columnspacing=1.1, handlelength=1.2)
    save(fig, "fig_ece_bars")


# ---------------------------------------------------------- 9 improvement
def fig_improvement():
    imp = D["calibration"]["improvement"]
    fig, ax = plt.subplots(figsize=(6.2, 2.75))
    xs = np.arange(len(DS) + 1)
    names = [DS_LABEL[d] for d in DS] + ["等权"]
    w = 0.27
    for i, (k, lab, col) in enumerate((("ece10", "ECE", CRIMSON),
                                        ("brier", "Brier", NAVY),
                                        ("log_loss", "Log Loss", TEAL))):
        vals = [imp[d][k] for d in DS] + [imp["overall"][k]]
        ax.bar(xs + (i - 1) * w, vals, w * 0.92, color=col, label=lab,
               zorder=3)
    ax.text(len(DS) - w, imp["overall"]["ece10"] + 1.8,
            f"{imp['overall']['ece10']:.1f}%", ha="center", va="bottom",
            fontsize=8.6, color="#333333")
    ax.axhline(0, color="#444444", lw=0.8)
    ax.set_xticks(xs)
    ax.set_xticklabels(names)
    ax.set_ylabel("误差下降（%）")
    ax.grid(axis="y", color="#EFEFEF", lw=0.4)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=3, loc="upper left", fontsize=8.4,
              handlelength=1.2)
    ax.set_ylim(-22, 112)
    save(fig, "fig_improvement")


# --------------------------------------------------------------- 10 dumbbell
def fig_dumbbell():
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    ypos = {ds: len(DS) - 1 - i for i, ds in enumerate(DS)}
    for ds in DS:
        y = ypos[ds]
        for model, dy, col, mk in (("V3B", 0.19, CRIMSON, "o"),
                                   ("V3A", -0.19, ORANGE, "s")):
            raw = D["calibration"]["per_dataset"][ds][model]["raw"]["ece10"]
            pl = D["calibration"]["per_dataset"][ds][model]["platt"]["ece10"]
            ax.plot([pl, raw], [y + dy, y + dy], color=col, lw=1.1, zorder=2)
            ax.scatter(raw, y + dy, s=30, facecolor="white", edgecolor=col,
                       lw=1.0, marker=mk, zorder=3)
            ax.scatter(pl, y + dy, s=30, facecolor=col, edgecolor=col,
                       marker=mk, zorder=4)
            if raw / pl > 1.05:
                ax.annotate(f"{raw:.3f}", (raw, y + dy), xytext=(6, 0),
                            textcoords="offset points", va="center", ha="left",
                            fontsize=7.8, color=col)
                ax.annotate(f"{pl:.3f}", (pl, y + dy), xytext=(-6, 0),
                            textcoords="offset points", va="center",
                            ha="right", fontsize=7.8, color=col)
            else:
                ax.annotate(f"{pl:.3f} → {raw:.3f}",
                            ((pl + raw) / 2, y + dy), xytext=(0, 7),
                            textcoords="offset points", va="bottom",
                            ha="center", fontsize=7.2, color=col)
    ax.set_xscale("log")
    ax.set_xlim(0.0021, 0.70)
    ax.set_yticks([ypos[d] for d in DS])
    ax.set_yticklabels([DS_LABEL[d] for d in DS])
    ax.set_ylim(-0.7, len(DS) - 0.3)
    ax.set_xlabel("ECE（对数坐标；实心为校准后，空心为校准前）")
    ax.grid(axis="x", color="#EFEFEF", lw=0.4)
    ax.set_axisbelow(True)
    save(fig, "fig_dumbbell")


# --------------------------------------------------------- 11 matched comparison
def fig_matched():
    mt = D["calibration"]["matched"]
    models = ["LR", "RF", "GBDT", "V3A", "V3B"]
    fig, ax = plt.subplots(figsize=(5.6, 2.85))
    vals = [mt[m]["platt"]["ece10"] for m in models]
    base = vals[-1]
    cols = ["#7D938A" if m in ("LR", "RF", "GBDT") else
            (ORANGE if m == "V3A" else CRIMSON) for m in models]
    ax.bar(range(len(models)), vals, color=cols, width=0.60, zorder=3)
    top = max(vals) * 1.16
    for i, v in enumerate(vals):
        ax.text(i, v + 0.0006, f"{v:.4f}", ha="center", va="bottom",
                fontsize=8.6, color="#222222")
        if i < len(models) - 1:
            ax.text(i, top, f"{(1-base/v)*100:.1f}%", ha="center",
                    va="center", fontsize=8.4, color=CRIMSON)
        else:
            ax.text(i, top, "本文最低", ha="center", va="center",
                    fontsize=8.4, color=CRIMSON, fontweight="bold")
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels(["LR", "RF", "GBDT", "Cat-FGAM", "A-FGAM"])
    ax.set_ylabel("ECE（统一 Platt 校准）")
    ax.set_ylim(0, top * 1.10)
    ax.grid(axis="y", color="#EFEFEF", lw=0.4)
    ax.set_axisbelow(True)
    save(fig, "fig_matched")


# ------------------------------------------------------------- 12 structure
def fig_structure():
    c = D["complexity"]
    fig, ax = plt.subplots(figsize=(5.4, 2.45))
    xs = np.arange(len(DS))
    lin = [c[d]["linear"] for d in DS]
    k3 = [c[d]["k3"] for d in DS]
    k5 = [c[d]["k5"] for d in DS]
    ax.bar(xs, lin, width=0.64, color="#DCDCDC", edgecolor="#8A8A8A", lw=0.5,
           label="线性端点", zorder=3)
    ax.bar(xs, k3, width=0.64, bottom=lin, color=TEAL, label="$K=3$", zorder=3)
    ax.bar(xs, k5, width=0.64, bottom=np.array(lin) + np.array(k3),
           color=CRIMSON, label="$K=5$", zorder=3)
    for i in range(len(DS)):
        if lin[i]:
            ax.text(i, lin[i] / 2, str(lin[i]), ha="center", va="center",
                    fontsize=8.4, color="#333333")
        if k3[i]:
            ax.text(i, lin[i] + k3[i] / 2, str(k3[i]), ha="center",
                    va="center", fontsize=8.0, color="white")
        if k5[i]:
            ax.text(i, lin[i] + k3[i] + k5[i] / 2, str(k5[i]), ha="center",
                    va="center", fontsize=8.0, color="white")
    ax.set_xticks(xs)
    ax.set_xticklabels([DS_LABEL[d] for d in DS])
    ax.set_ylabel("划分数量")
    ax.set_ylim(0, 28)
    ax.legend(frameon=False, ncol=3, loc="upper center",
              bbox_to_anchor=(0.5, 1.18), fontsize=8.2)
    ax.grid(axis="y", color="#EFEFEF", lw=0.4)
    ax.set_axisbelow(True)
    save(fig, "fig_structure")


# ------------------------------------------------------------- 13 retention
def fig_retention():
    fig, ax = plt.subplots(figsize=(5.6, 2.6))
    xs = np.arange(len(DS))
    gam = [D["deltas"][d]["FuzzyGAM-FuzzyLogit"]["auc_mean"] for d in DS]
    vb = [D["deltas"][d]["V3B-FuzzyLogit"]["auc_mean"] for d in DS]
    w = 0.34
    ax.bar(xs - w / 2, gam, w, color="#9FB3C8", label="FGAM-FWE $-$ FL-FWE")
    ax.bar(xs + w / 2, vb, w, color=CRIMSON, label="A-FGAM-FWE $-$ FL-FWE")
    ax.axhline(0, color="#444444", lw=0.7)
    for i, d in enumerate(DS):
        if gam[i] > 0.005:
            pct = 100 * vb[i] / gam[i]
            ax.text(i, max(gam[i], vb[i]) + 0.0022, f"保留 {pct:.0f}%",
                    ha="center", fontsize=7.8, color=CRIMSON)
        elif gam[i] > 0:
            ax.text(i, max(gam[i], vb[i]) + 0.0022, "基本持平",
                    ha="center", fontsize=7.6, color="#666666")
        else:
            ax.text(i, -0.0168, "损失基本消除" if vb[i] < -1e-10 else "损失消除",
                    ha="center", fontsize=7.8, color=NAVY)
    ax.set_xticks(xs)
    ax.set_xticklabels([DS_LABEL[d] for d in DS])
    ax.set_ylabel("ΔAUC（相对 FL-FWE）")
    ax.grid(axis="y", color="#EFEFEF", lw=0.4)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8.2, loc="upper left")
    ax.set_ylim(-0.019, 0.052)
    save(fig, "fig_retention")


# -------------------------------------------------------------- 14 ablation
def fig_ablation():
    A = D["ablations"]
    fig, axes = plt.subplots(1, 4, figsize=(7.4, 2.2),
                             gridspec_kw={"wspace": 0.55})
    panels = [("k", "集成规模 k", "(a)"), ("m", "模糊幅度 m", "(b)"),
              ("M", "交互数 M", "(c)"), ("lam", "光滑参数 λ", "(d)")]
    ds_colors = [NAVY, ORANGE, TEAL, CRIMSON, "#6A4C93"]
    for ax, (key, xlabel, tag) in zip(axes, panels):
        for ds, col in zip(DS, ds_colors):
            rows = sorted(A[key]["data"][ds], key=lambda r: r["value"])
            xs = [r["value"] for r in rows]
            if "delta" in rows[0]:
                ys = [r["delta"] for r in rows]
            else:
                ys = list(np.array([r["auc_mean"] for r in rows])
                          - max(r["auc_mean"] for r in rows))
            if key == "lam":
                keep = [(x, y) for x, y in zip(xs, ys) if x < 1e5]
                xs = [k[0] for k in keep]
                ys = [k[1] for k in keep]
            ax.plot(xs, ys, marker="o", ms=2.4, lw=1.0, color=col,
                    label=DS_LABEL[ds])
        ax.axhline(0, color="#666666", lw=0.6, ls=":")
        if key == "lam":
            ax.set_xscale("log")
        ticks = {"k": [2, 4, 6, 8, 10, 12],
                 "m": [0.5, 1.0, 1.5, 2.0],
                 "M": [0, 2, 4, 6, 8, 10],
                 "lam": [0.1, 1, 10]}[key]
        ax.set_xticks(ticks)
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.set_xlabel(xlabel)
        ax.set_title(tag, loc="left", fontsize=9.2)
        ax.grid(color="#EFEFEF", lw=0.4)
        ax.set_axisbelow(True)
    fig.supylabel("ΔAUC（相对参照取值）", fontsize=9.2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5,
               bbox_to_anchor=(0.5, -0.22), frameon=False, fontsize=8.2,
               columnspacing=1.2, handlelength=1.2)
    save(fig, "fig_ablation")


# --------------------------------------------------------------- 15 curves
def fig_curves():
    c1 = D["curves"].get("FuzzyLogit__gmsc__s0__f0")
    c2 = D["curves"].get("FuzzyGAM__gmsc__s0__f0")
    fig, axes = plt.subplots(2, 2, figsize=(6.4, 4.35),
                             gridspec_kw={"hspace": 0.62, "wspace": 0.33})
    if c1:
        axes[0, 0].plot(c1["x"], c1["train_loss"], color=NAVY, lw=1.1,
                        label="训练损失")
        axes[0, 0].plot(c1["x"], c1["val_loss"], color=NAVY, lw=0.9, ls="--",
                        label="验证损失")
        axes[0, 1].plot(c1["x"], c1["val_auc"], color=CRIMSON, lw=1.1)
        axes[0, 0].set_title("(a) FL-FWE 的平方误差（GMSC）", loc="left")
        axes[0, 1].set_title("(b) FL-FWE 的验证 AUC", loc="left")
        axes[0, 0].legend(frameon=False, fontsize=7.8, loc="center right")
        axes[0, 1].set_xlabel("迭代轮数")
        axes[0, 0].set_ylabel("平方误差")
        axes[0, 1].set_ylabel("验证 AUC")
    if c2:
        axes[1, 0].plot(c2["x"], c2["train_loss"], color=ORANGE, lw=1.1,
                        label="训练目标")
        axes[1, 0].plot(c2["x"], c2["val_loss"], color=ORANGE, lw=0.9, ls="--",
                        label="验证目标")
        axes[1, 1].plot(c2["x"], c2["val_auc"], color=CRIMSON, lw=1.1)
        axes[1, 0].set_title("(c) FGAM-FWE 的惩罚目标（GMSC）", loc="left")
        axes[1, 1].set_title("(d) FGAM-FWE 的验证 AUC", loc="left")
        axes[1, 0].legend(frameon=False, fontsize=7.8, loc="center right")
        axes[1, 1].set_xlabel("后向拟合轮次")
        axes[1, 0].set_ylabel("惩罚目标")
        axes[1, 1].set_ylabel("验证 AUC")
    for ax in axes.ravel():
        ax.grid(color="#EFEFEF", lw=0.4)
        ax.set_axisbelow(True)
    save(fig, "fig_curves")


# ------------------------------------------------------------ 16 compression
def fig_compression():
    C = D["compression"]["per_dataset"]
    fig, ax = plt.subplots(figsize=(4.8, 2.7))
    xs = np.arange(len(DS))
    a = [C[d]["A"]["auc"] for d in DS]
    b = [C[d]["B"]["auc"] for d in DS]
    c = [C[d]["C"]["auc"] for d in DS]
    w = 0.26
    ax.bar(xs - w, a, w, color="#9FB3C8", label="A 全字段")
    ax.bar(xs, b, w, color=TEAL, label="B mRMR-4")
    ax.bar(xs + w, c, w, color=ORANGE, label="C GA-$\\lambda$-4")
    for i in range(len(DS)):
        ax.text(i, max(a[i], b[i], c[i]) + 0.012,
                f"{b[i]-a[i]:+.3f}".replace("-", "−"),
                ha="center", fontsize=8.0, color=TEAL)
    ax.set_xticks(xs)
    ax.set_xticklabels([DS_LABEL[d] for d in DS])
    ax.set_ylim(0.45, 1.02)
    ax.set_ylabel("测试 AUC")
    ax.legend(frameon=False, ncol=3, fontsize=8.4, loc="lower center",
              bbox_to_anchor=(0.5, 1.0))
    ax.grid(axis="y", color="#EFEFEF", lw=0.4)
    ax.set_axisbelow(True)
    save(fig, "fig_compression")


# --------------------------------------------------------------- 17 effects
PRETTY = {
    "RevolvingUtilizationOfUnsecuredLines": "循环额度\n使用率",
    "NumberOfTimes90DaysLate": "90 天逾期\n次数",
    "NumberOfTime30-59DaysPastDueNotWorse": "30–59 天\n逾期次数",
    "NumberOfTime60-89DaysPastDueNotWorse": "60–89 天\n逾期次数",
}


def fig_effects():
    E = D["effects"]
    if not E:
        return
    fig, axes = plt.subplots(2, 4, figsize=(7.4, 3.7),
                             gridspec_kw={"wspace": 0.34, "hspace": 0.60})
    for row, ds in enumerate(["default", "gmsc"]):
        for col, feat in enumerate(E[ds]["features"][:4]):
            ax = axes[row, col]
            cv = E[ds]["curves"].get(feat)
            if cv is None:
                ax.axis("off")
                continue
            g = np.array(cv["grid"])
            pv = np.array(cv["pV"])
            pl = np.array(cv["pL"])
            pr = np.array(cv["pR"])
            ax.fill_between(g, pl, pr, color=NAVY, alpha=0.22, lw=0)
            ax.plot(g, pl, color=NAVY, lw=0.6, ls=(0, (2, 2)), alpha=0.75)
            ax.plot(g, pr, color=NAVY, lw=0.6, ls=(0, (2, 2)), alpha=0.75)
            ax.plot(g, pv, color=NAVY, lw=1.3)
            name = PRETTY.get(feat, feat)
            ax.set_title(name, fontsize=8.2)
            ax.tick_params(labelsize=7.0)
            if col == 0:
                ax.set_ylabel("违约概率", fontsize=8.4)
            if row == 1:
                ax.set_xlabel("特征取值", fontsize=8.4)
    fig.text(0.004, 0.755, "Default", rotation=90, va="center", ha="left",
             fontsize=9.2, fontweight="bold", color="#333333")
    fig.text(0.004, 0.275, "GMSC", rotation=90, va="center", ha="left",
             fontsize=9.2, fontweight="bold", color="#333333")
    fig.subplots_adjust(left=0.10)
    save(fig, "fig_effects")


# ----------------------------------------------------------------- 18 ranks
def fig_ranks():
    rk = D["ranks"]["avg_rank"]
    order = sorted(rk, key=lambda m: rk[m])
    fig, ax = plt.subplots(figsize=(5.2, 3.1))
    ys = np.arange(len(order))
    vals = [rk[m] for m in order]
    cols = [CRIMSON if m == "V3B" else (NAVY if m in OURS_SET else GREY)
            for m in order]
    ax.barh(ys, vals, color=cols, height=0.66, zorder=3)
    for y, v, m in zip(ys, vals, order):
        ax.text(v + 0.12, y, f"{v:.2f}", va="center", fontsize=7.4,
                color="#333333")
    ax.set_yticks(ys)
    ax.set_yticklabels([LABEL[m].replace(r"\textbf{", "").replace("}", "")
                        .replace("（本文）", "") for m in order], fontsize=7.8)
    ax.invert_yaxis()
    ax.set_xlabel("平均秩（越小越好）")
    ax.grid(axis="x", color="#EFEFEF", lw=0.4)
    ax.set_axisbelow(True)
    save(fig, "fig_ranks")


if __name__ == "__main__":
    fig_fuzzy()
    fig_adaptive()
    fig_heatmap()
    fig_roc()
    fig_pr()
    fig_reliability()
    fig_ece_bars()
    fig_improvement()
    fig_dumbbell()
    fig_matched()
    fig_structure()
    fig_retention()
    fig_ablation()
    fig_curves()
    fig_compression()
    fig_effects()
    fig_ranks()
