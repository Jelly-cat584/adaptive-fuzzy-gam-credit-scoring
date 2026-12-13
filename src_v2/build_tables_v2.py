"""Generate every LaTeX table from the v2 result pickles."""
from __future__ import annotations

import json
import os
import pickle

import numpy as np
import pandas as pd

from analysis_v2 import load_results, to_frame
from config import (ALL_METHODS, BENCHMARKS, BENCH_CAPS, COST_RATIO_FN_FP,
                    DATASETS, K_ENSEMBLE, LAM_GRID, M_FUZZ, METHOD_LABELS,
                    TAU_GRID, N_SWEEPS, TOP_M_INTERACTIONS, WINSOR_Q)
from data_v2 import LABELS, dataset_info

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAB = os.path.join(ROOT, "tables_v2")
RES = os.path.join(ROOT, "results_v2")
os.makedirs(TAB, exist_ok=True)


def esc(name):
    return METHOD_LABELS.get(name, name)


def fmt(x, dec=4):
    return f"{x:.{dec}f}"


def _tab_header(caption, label, cols):
    return ["\\begin{table}[htbp]", "\\centering", "\\scriptsize",
            "\\caption{" + caption + "}", "\\label{" + label + "}",
            "\\setlength{\\tabcolsep}{3pt}",
            "\\begin{tabular}{l" + "c" * len(cols) + "}", "\\toprule",
            "模型 & " + " & ".join(cols) + "\\\\", "\\midrule"]


def _tab_footer():
    return ["\\bottomrule", "\\end{tabular}", "\\end{table}"]


def write(name, lines):
    with open(os.path.join(TAB, name + ".tex"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def main_table(df, subset, caption, label, bold=True):
    cols = ["AUC", r"Se$_{0.5}$", r"MCC$_{0.5}$", "Se$_{\\tau^*}$",
            "MCC$_{\\tau^*}$", "Brier", "ECE"]
    lines = _tab_header(caption, label, cols)
    means = {}
    for m in ALL_METHODS:
        d = subset[subset.model == m]
        if not len(d):
            continue
        a = d[d.protocol == "default"]
        b = d[d.protocol == "tau"]
        means[m] = [a.AUC.mean(), a.Sensitivity.mean(), a.MCC.mean(),
                    b.Sensitivity.mean(), b.MCC.mean(), b.Brier.mean(),
                    b.ECE.mean()]
    for m, vals in means.items():
        cells = [fmt(v) for v in vals]
        if bold:
            best = [max(v[i] for v in means.values()) for i in range(len(vals))]
            for i in (0, 2, 3, 4):
                if abs(vals[i] - best[i]) < 1e-12:
                    cells[i] = "\\textbf{" + cells[i] + "}"
            for i in (5, 6):
                low = min(v[i] for v in means.values())
                if abs(vals[i] - low) < 1e-12:
                    cells[i] = "\\textbf{" + cells[i] + "}"
        lines.append(esc(m) + " & " + " & ".join(cells) + "\\\\")
    lines += _tab_footer()
    return lines


def main():
    res = load_results()
    df = to_frame(res)
    for ds in DATASETS:
        write(f"main_{ds}", main_table(
            df, df[df.dataset == ds],
            f"{LABELS[ds]}：两种阈值协议下的性能（25 次配对运行均值）",
            f"tab:main:{ds}"))
    write("main_all", main_table(
        df, df, "五个数据集合并：两种阈值协议下的性能（125 次配对运行均值）",
        "tab:main:all"))

    # dataset summary
    info = [dataset_info(d) for d in DATASETS]
    lines = ["\\begin{table}[htbp]", "\\centering", "\\small",
             "\\caption{五个信贷数据集的基本统计量。}", "\\label{tab:data}",
             "\\begin{tabular}{lrrrrr}", "\\toprule",
             "数据集 & 样本数 & 特征数 & $y=0$ & $y=1$ & 不平衡比\\\\",
             "\\midrule"]
    for r in info:
        lines.append(f"{r['label']} & {r['n']:,} & {r['d']} & {r['neg']:,} & "
                     f"{r['pos']:,} & {r['ir']:.2f}\\\\")
    lines += _tab_footer()
    write("data", lines)

    # hyper-parameters emitted from config.py
    lines = ["\\begin{table}[htbp]", "\\centering", "\\small",
             "\\caption{主要超参数（与 \\texttt{config.py} 完全一致）。}",
             "\\label{tab:hparam}", "\\begin{tabular}{ll}", "\\toprule",
             "项目 & 取值\\\\", "\\midrule"]
    hp = [
        ("Winsorize 分位数", f"[{WINSOR_Q[0]:g}, {WINSOR_Q[1]:g}]（仅训练折）"),
        ("低基数退化为线性", "$\\mathrm{nunique}\\le 5$"),
        ("B 样条", "5 个内部节点、3 次、节点去重"),
        ("集成规模 $k$", str(K_ENSEMBLE)),
        ("模糊度 $m$", f"{M_FUZZ:g}"),
        ("线性学习率 / 轮数", "0.05 / 400"),
        ("$\\lambda$ 网格", ", ".join(f"{x:g}" for x in LAM_GRID)),
        ("后向拟合轮数 / 容差", f"{N_SWEEPS} / $10^{{-9}}$"),
        ("阈值网格", f"{TAU_GRID[0]:.2f}--{TAU_GRID[-1]:.2f}，步长 0.05"),
        ("交互对数 $M$", str(TOP_M_INTERACTIONS)),
        ("误判代价 $C_{FN}/C_{FP}$", f"{COST_RATIO_FN_FP:g}"),
    ]
    for a, b in hp:
        lines.append(f"{a} & {b}\\\\")
    lines += _tab_footer()
    write("hparam", lines)

    # reproduced linear-limit acceptance
    p = os.path.join(RES, "unit_linear_limit.json")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as fh:
            u = json.load(fh)
        lines = ["\\begin{table}[htbp]", "\\centering", "\\small",
                 "\\caption{$\\lambda=10^6$ 的线性极限验收：AUC（验证 / 测试）。}",
                 "\\label{tab:linear}", "\\begin{tabular}{lrrrr}",
                 "\\toprule", "数据集 & 线性 Val & GAM Val & 线性 Test & GAM Test\\\\",
                 "\\midrule"]
        for r in u["rows"]:
            lines.append(f"{LABELS[r['dataset']]} & {r['lin_val']:.4f} & "
                         f"{r['gam_val']:.4f} & {r['lin_test']:.4f} & "
                         f"{r['gam_test']:.4f}\\\\")
        lines += _tab_footer()
        write("linear", lines)

    # Wilcoxon + ranks
    p = os.path.join(RES, "stats_v2.pkl")
    if os.path.exists(p):
        with open(p, "rb") as fh:
            st = pickle.load(fh)
        wt = st["wilcoxon"]
        sub = wt[(wt.metric == "MCC")].copy()
        lines = ["\\begin{table}[htbp]", "\\centering", "\\small",
                 "\\caption{125 对配对 Wilcoxon 检验（MCC，$\\tau^*$ 协议）。}",
                 "\\label{tab:wilcoxon}", "\\begin{tabular}{lrrr}",
                 "\\toprule", "对比模型 & 原始 $p$ & Holm $p$ & Bonferroni $p$\\\\",
                 "\\midrule"]
        for _, r in sub.iterrows():
            lines.append(f"{esc(r['compared'])} & {r['p_raw']:.4g} & "
                         f"{r['p_holm']:.4g} & {r['p_bonf']:.4g}\\\\")
        lines += _tab_footer()
        write("wilcoxon", lines)

        s = st["summary"]
        ranks = s["mean_ranks"]
        lines = ["\\begin{table}[htbp]", "\\centering", "\\small",
                 "\\caption{AUC 平均秩（125 次配对运行，越小越好）。}",
                 "\\label{tab:ranks}", "\\begin{tabular}{lr}",
                 "\\toprule", "模型 & 平均秩\\\\", "\\midrule"]
        for m in sorted(ranks, key=ranks.get):
            lines.append(f"{esc(m)} & {ranks[m]:.2f}\\\\")
        lines += _tab_footer()
        write("ranks", lines)

    # subsampling boundary
    lines = ["\\begin{table}[htbp]", "\\centering", "\\small",
             "\\caption{大样本基准的分层子采样上限（训练折）。}",
             "\\label{tab:caps}", "\\begin{tabular}{lll}",
             "\\toprule", "模型 & 上限 & 说明\\\\", "\\midrule"]
    for m, cap in BENCH_CAPS.items():
        lines.append(f"{m} & {cap:,} & 固定随机种子分层抽样\\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write("caps", lines)

    # sampling-structure synergy evidence
    rows = []
    for ds in DATASETS:
        p = os.path.join(RES, f"main_{ds}_v2.pkl")
        if not os.path.exists(p):
            continue
        with open(p, "rb") as fh:
            r = pickle.load(fh)
        xs = [x["FuzzySynergy"]["n_linear_subsets"] for x in r
              if "FuzzySynergy" in x and "n_linear_subsets" in x["FuzzySynergy"]]
        if xs:
            rows.append((LABELS[ds], float(np.mean(xs)), float(np.std(xs))))
    if rows:
        lines = ["\\begin{table}[htbp]", "\\centering", "\\small",
                 "\\caption{协同分配中线性基学习器被选中的子集数（$k=10$）。}",
                 "\\label{tab:synergy}", "\\begin{tabular}{lcc}",
                 "\\toprule", "数据集 & 线性子集数 & 标准差\\\\", "\\midrule"]
        for n, m, s in rows:
            lines.append(f"{n} & {m:.2f} & {s:.2f}\\\\")
        lines += _tab_footer()
        write("synergy", lines)

    # calibration by model (pooled)
    cal = df[df.protocol == "tau"].groupby("model")[["Brier", "ECE"]].mean()
    lines = ["\\begin{table}[htbp]", "\\centering", "\\small",
             "\\caption{概率校准：Brier 分数与 ECE（越小越好）。}",
             "\\label{tab:calib}", "\\begin{tabular}{lcc}",
             "\\toprule", "模型 & Brier & ECE\\\\", "\\midrule"]
    for m in ALL_METHODS:
        if m in cal.index:
            lines.append(f"{esc(m)} & {cal.loc[m,'Brier']:.4f} & "
                         f"{cal.loc[m,'ECE']:.4f}\\\\")
    lines += _tab_footer()
    write("calib", lines)
    print("tables written to", TAB)


if __name__ == "__main__":
    main()
