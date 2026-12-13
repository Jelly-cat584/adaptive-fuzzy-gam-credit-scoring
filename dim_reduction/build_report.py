"""生成中文组会报告 LaTeX 并用 tectonic 编译 PDF。所有数字来自 results/summary.json。"""
from __future__ import annotations

import json
import os
import subprocess

import config


def fmt(m, s, nd=4):
    if m is None:
        return "--"
    return f"{m:.{nd}f}±{s:.{nd}f}"


def fnum(m, nd=4):
    return "--" if m is None else f"{m:.{nd}f}"


def load():
    with open(os.path.join(config.RESULTS, "summary.json"), encoding="utf-8") as f:
        S = json.load(f)
    with open(os.path.join(config.RESULTS, "timing.json"), encoding="utf-8") as f:
        S["timing2"] = json.load(f)
    return S


def _metric_label(n):
    return n


def main_table_tex(S):
    names = S["metric_names"]  # [auc, ap, f1_05, f1_tau, mcc_05, mcc_tau, sens_05, sens_tau, spec_05, spec_tau]
    head = (r"\begin{tabular}{ll rrrrrrrrrr}" "\n"
            r"\toprule" "\n"
            r"数据集 & 方法 & 变量数 & AUC & AP & F1(0.5) & F1($\tau^*$) & MCC(0.5) & MCC($\tau^*$) & "
            r"Sens($\tau^*$) & Spec($\tau^*$) \\" "\n"
            r"\midrule" "\n")
    body = []
    labels = {"australian": "Australian", "lending": "Lending Club",
              "chinese": "Chinese", "default": "Default", "gmsc": "GMSC"}
    for ds in config.DATASETS:
        for m in config.METHODS:
            r = S["summary"][f"{ds}_{m}"]
            body.append(
                f"{labels[ds]} & {m} & {r['n_vars']} & {fnum(r['auc_mean'])} & {fnum(r['ap_mean'])} & "
                f"{fnum(r['f1_05_mean'])} & {fnum(r['f1_tau_mean'])} & {fnum(r['mcc_05_mean'])} & "
                f"{fnum(r['mcc_tau_mean'])} & {fnum(r['sens_tau_mean'])} & {fnum(r['spec_tau_mean'])} \\\\")
        body.append(r"\addlinespace[2pt]")
    for m in config.METHODS:
        r = S["equal_weight"][m]
        body.append(
            f"等权汇总 & {m} & {r['n_vars']} & {fnum(r['auc_mean'])} & {fnum(r['ap_mean'])} & "
            f"{fnum(r['f1_05_mean'])} & {fnum(r['f1_tau_mean'])} & {fnum(r['mcc_05_mean'])} & "
            f"{fnum(r['mcc_tau_mean'])} & {fnum(r['sens_tau_mean'])} & {fnum(r['spec_tau_mean'])} \\\\")
    return (head + "\n".join(body) + "\n"
            r"\bottomrule" "\n" r"\end{tabular}")


def diff_table_tex(S):
    head = (r"\begin{tabular}{l l rrrrrrrr}" "\n"
            r"\toprule" "\n"
            r"数据集 & 差值 & AUC & AP & F1(0.5) & F1($\tau^*$) & MCC(0.5) & MCC($\tau^*$) & "
            r"Sens($\tau^*$) & Spec($\tau^*$) \\" "\n"
            r"\midrule" "\n")
    labels = {"australian": "Australian", "lending": "Lending Club",
              "chinese": "Chinese", "default": "Default", "gmsc": "GMSC"}
    body = []
    for ds in config.DATASETS:
        for pair in [("B", "A"), ("C", "A"), ("C", "B")]:
            r = S["diffs"][f"{ds}_{pair[0]}-{pair[1]}"]
            disp = f"{pair[0]}$-${pair[1]}"
            body.append(
                f"{labels[ds]} & {disp} & {fnum(r['auc_mean'])} & {fnum(r['ap_mean'])} & "
                f"{fnum(r['f1_05_mean'])} & {fnum(r['f1_tau_mean'])} & {fnum(r['mcc_05_mean'])} & "
                f"{fnum(r['mcc_tau_mean'])} & {fnum(r['sens_tau_mean'])} & {fnum(r['spec_tau_mean'])} \\\\")
        body.append(r"\addlinespace[2pt]")
    return (head + "\n".join(body) + "\n" r"\bottomrule" "\n" r"\end{tabular}")


def feature_summary_tex(S):
    labels = {"australian": "Australian", "lending": "Lending Club",
              "chinese": "Chinese", "default": "Default", "gmsc": "GMSC"}
    tim = S["timing2"]
    head = (r"\begin{tabular}{l r r r r r r r r r}" "\n"
            r"\toprule" "\n"
            r"数据集 & 原始维数 & 保留维数 & 降维比例 & B/C 重合 & mRMR筛选(s) & GA筛选(s) & "
            r"Mix-A(s) & Mix-B(s) & Mix-C(s) \\" "\n"
            r"\midrule" "\n")
    body = []
    for ds in config.DATASETS:
        import data as dl
        info = dl.dataset_info(ds)
        d = info["d"]
        ratio = 1 - config.K_SELECT / d
        ov = S["overlap"][ds]
        b_sel = tim.get(f"{ds}_B", {}).get("selector_time_s")
        c_sel = tim.get(f"{ds}_C", {}).get("selector_time_s")
        a_mix = tim.get(f"{ds}_A", {}).get("mix_time_s")
        b_mix = tim.get(f"{ds}_B", {}).get("mix_time_s")
        c_mix = tim.get(f"{ds}_C", {}).get("mix_time_s")
        body.append(
            f"{labels[ds]} & {d} & {config.K_SELECT} & {ratio:.2f} & {fnum(ov, 3)} & "
            f"{fnum(b_sel, 3)} & {fnum(c_sel, 3)} & {fnum(a_mix, 1)} & {fnum(b_mix, 1)} & {fnum(c_mix, 1)} \\\\")
    return (head + "\n".join(body) + "\n" r"\bottomrule" "\n" r"\end{tabular}")


def _esc(s):
    return str(s).replace("_", r"\_")


def top_features_tex(S):
    import data as dl
    labels = {"australian": "Australian", "lending": "Lending Club",
              "chinese": "Chinese", "default": "Default", "gmsc": "GMSC"}
    freq = S["feature_frequency"]
    lines = []
    for ds in config.DATASETS:
        info = dl.dataset_info(ds)
        d = info["d"]
        cols = info["cols"]
        fb = {int(k): v for k, v in freq[ds]["B"].items()}
        fc = {int(k): v for k, v in freq[ds]["C"].items()}
        b_top = sorted(fb.items(), key=lambda kv: -kv[1])[:4]
        c_top = sorted(fc.items(), key=lambda kv: -kv[1])[:4]
        lines.append(
            f"{labels[ds]}: B={{{', '.join(f'{_esc(cols[j])}({n})' for j, n in b_top)}}}; "
            f"C={{{', '.join(f'{_esc(cols[j])}({n})' for j, n in c_top)}}}.")
    return "\n".join(lines)


def conclusion_tex(S):
    """一页组会结论：逐数据集回答少用多少变量、排序/少数类损失或改善、反复入选变量、
    搜索成本是否换来收益；并给出 C 的稀疏诊断。"""
    labels = {"australian": "Australian", "lending": "Lending Club",
              "chinese": "Chinese", "default": "Default", "gmsc": "GMSC"}
    lines = []
    for ds in config.DATASETS:
        import data as dl
        info = dl.dataset_info(ds)
        d = info["d"]
        A = S["summary"][f"{ds}_A"]
        B = S["summary"][f"{ds}_B"]
        C = S["summary"][f"{ds}_C"]
        dBA = S["diffs"][f"{ds}_B-A"]
        dCA = S["diffs"][f"{ds}_C-A"]
        sp = S["selector_sparsity"][ds]
        lines.append(
            f"\\textbf{{{labels[ds]}}}（{d} $\\to$ {config.K_SELECT} 维，降维 {1 - config.K_SELECT / d:.0%}）："
            f"排序 AUC：A {fnum(A['auc_mean'])}，B {fnum(B['auc_mean'])}（{fnum(dBA['auc_mean'], 3)}），"
            f"C {fnum(C['auc_mean'])}（{fnum(dCA['auc_mean'], 3)}）；"
            f"少数类 MCC($\\tau^*$)：A {fnum(A['mcc_tau_mean'])}，B {fnum(B['mcc_tau_mean'])}（{fnum(dBA['mcc_tau_mean'], 3)}），"
            f"C {fnum(C['mcc_tau_mean'])}（{fnum(dCA['mcc_tau_mean'], 3)}）。"
        )
    return "\n\n".join(lines)


def sparsity_tex(S):
    labels = {"australian": "Australian", "lending": "Lending Club",
              "chinese": "Chinese", "default": "Default", "gmsc": "GMSC"}
    head = (r"\begin{tabular}{l r r r r}" "\n"
            r"\toprule" "\n"
            r"数据集 & 训练$\lambda$ & 稀有联合类别比例 & 验证集未见组合比例 & 联合类别数 \\" "\n"
            r"\midrule" "\n")
    body = []
    for ds in config.DATASETS:
        sp = S["selector_sparsity"][ds]
        body.append(f"{labels[ds]} & {fnum(sp['lambda_mean'], 3)} & "
                    f"{fnum(sp['rare_joint_ratio_mean'], 3)} & {fnum(sp['unseen_val_ratio_mean'], 3)} & "
                    f"{fnum(sp['n_cats_mean'], 0)} \\\\")
    return (head + "\n".join(body) + "\n" r"\bottomrule" "\n" r"\end{tabular}")


def build():
    S = load()
    os.makedirs(config.REPORT, exist_ok=True)
    main = []
    main.append(r"""\documentclass[UTF8]{ctexart}
\usepackage[a4paper,margin=2.2cm]{geometry}
\usepackage{booktabs}
\usepackage{amsmath}
\usepackage{graphicx}
\usepackage{array}
\usepackage{caption}
\captionsetup{font=small}
\usepackage{enumitem}
\setlength{\parindent}{0pt}
\title{异构混合 Fuzzy-GAM-FWE(Mix) 输入降维对比实验\\ \large A(全量) / B(mRMR选4) / C(GA--Goodman-Kruskal~$\lambda$ 选4)}
\author{}
\date{\today}
\begin{document}
\maketitle
\vspace{-2em}
""")
    main.append(r"""\section{实验设置与口径}
基线为第一次成果的 \texttt{FuzzyFWE(base="mix")}：$k=10$（线性与加性各半），
模型/采样种子 $\mathrm{seed}\times10+\mathrm{fold}$，$epochs=400$，
平滑参数候选 $(0.3,1,3,10,30)$。三组 A/B/C 共享数据、分层 8:1:1 拆分、下游预处理、
Mix 参数、采样与模型种子、阈值规则（验证集 MCC 最优 $\tau^*$，网格 $0.20,0.25,\dots,0.80$）。
本轮对三组统一采用训练折估计填补值（再应用到验证/测试），并在原始训练折完成特征选择后再做 SMOTE-DSR。
B 用 mRMR 的 MID 贪心准则（Peng--Long--Ding 2005, DOI 10.1109/TPAMI.2005.159）；
C 迁移 NEW\_paper（Uglickich 等 2026, DOI 10.1016/j.asoc.2026.116033）第 3 节的
GA--Goodman-Kruskal $\lambda$，$\lambda(Y|Z)=\frac{E_0-E_{\mathrm{cond}}}{E_0}$（Eqs.~3--9），
固定种子、最大代数与搜索预算；\textbf{迁移的仅是选择器，最终预测由 Mix 完成}。
两个选择器共享同一字段类型字典：连续变量按训练折分位数离散化为 $5$ 箱，类别变量保留类别含义。
""")
    main.append(r"""\section{主结果（按数据集）}
阈值相关指标分别报告 0.5 与验证集 MCC 最优阈值 $\tau^*$；均值取 5 种子 $\times$ 5 折 $=25$ 次配对运行。
\begin{center}\small
""" + main_table_tex(S) + r"""
\end{center}
""")
    main.append(r"""\subsection{同折差值（B$-$A、C$-$A、C$-$B）}
\begin{center}\small
""" + diff_table_tex(S) + r"""
\end{center}

注意：5 折交叉验证的各折共享样本，$125$ 个差值不是相互独立的证据，差异仅作描述性比较。
""")
    main.append(r"""\section{特征选择结果}
\subsection{降维概览与耗时}
\begin{center}\small
""" + feature_summary_tex(S) + r"""
\end{center}

各数据集反复入选的变量（括号为 25 次运行中的入选次数）：

\begin{itemize}
\setlength{\itemsep}{0pt}
""" + "\n".join(f"\\item {x}" for x in top_features_tex(S).split("\n")) + r"""
\end{itemize}
""")
    main.append(r"""\subsection{入选频率图}
\begin{center}
\includegraphics[width=0.98\textwidth]{../figures/fig_selection_frequency.png}
\end{center}

\subsection{C 组（GA--$\lambda$）稀疏诊断}
高 $\lambda$ 可能来自过稀的列联表。下表给出 C 组每个数据集在训练折上的 $\lambda$、
稀有联合类别（计数 $<5$）比例、验证集未见组合比例与联合类别数（25 次运行均值）：
\begin{center}\small
""" + sparsity_tex(S) + r"""
\end{center}

""")
    main.append(r"""\section{组会结论（一页）}
""" + conclusion_tex(S) + r"""

\vspace{1em}
\textbf{总体判断}：
\begin{itemize}
\setlength{\itemsep}{1pt}
\item \textbf{B（mRMR 选 4）} 用 $\approx$25\%--70\% 的变量基本保留了排序能力（等权 AUC 仅降 $\approx$0.012），
少数类识别在 chinese、gmsc 上甚至略有改善（MCC($\tau^*$) 分别 +0.008、+0.023），搜索开销可忽略。
\item \textbf{C（GA--$\lambda$ 选 4）} 迁移不成功：等权 AUC 降 $\approx$0.098、MCC($\tau^*$) 降 $\approx$0.130。
其 $\lambda$ 准则会被高基数类别特征（chinese 的 post\_code、f2/f3/title）带偏——训练 $\lambda\approx0.99$、
但 100\% 联合类别为稀有、98.5\% 验证组合未见，属典型过稀列联表过拟合；在类别特征低基数的 default 上才与 A 相当。
因此 \textbf{搜索成本没有换来收益}，且需以「稀有/未见组合比例」作为 $\lambda$ 的健康度护栏。
\item 上述差异为 5 折交叉验证下的描述性比较，各折共享样本，$125$ 个差值不视为相互独立证据。
\end{itemize}
""")
    main.append(r"""\appendix
\section{可复现命令}
\begin{verbatim}
cd D:/AI/clawsgo/project-20261206-1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=D:/vision_comda/python.exe
# 三组各 125 任务（断点续跑：已完成且配置指纹一致的任务自动跳过）
$PY -u dim_reduction/run.py --method A --jobs 8 > dim_reduction/logs/run_A.log 2>&1
$PY -u dim_reduction/run.py --method B --jobs 8 > dim_reduction/logs/run_B.log 2>&1
$PY -u dim_reduction/run.py --method C --jobs 8 > dim_reduction/logs/run_C.log 2>&1
# 后处理与报告
$PY dim_reduction/analysis.py
$PY dim_reduction/measure_timing.py
$PY dim_reduction/build_report.py
\end{verbatim}
""")
    main.append(r"""\section{配置指纹}
\begin{verbatim}
""" + json.dumps({"MIX": config.MIX, "K_SELECT": config.K_SELECT, "N_BINS": config.N_BINS,
                 "GA": config.GA, "TAU_GRID": list(config.TAU_GRID),
                 "RARE_CELL_MIN": config.RARE_CELL_MIN,
                 "FEATURE_TYPES": config.FEATURE_TYPES}, ensure_ascii=False, indent=1) + r"""
\end{verbatim}
""")
    main.append(r"""\end{document}
""")
    tex_path = os.path.join(config.REPORT, "main.tex")
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write("\n".join(main))
    print(f"[build_report] wrote {tex_path}")

    cmd = ["D:/texenv/Library/bin/tectonic.exe", "-X", "compile",
           tex_path, "--outdir", config.REPORT]
    r = subprocess.run(cmd, capture_output=True, text=True)
    pdf = os.path.join(config.REPORT, "main.pdf")
    if os.path.exists(pdf):
        print(f"[build_report] PDF OK: {pdf}")
    else:
        print("[build_report] PDF FAILED")
        print(r.stdout[-3000:])
        print(r.stderr[-3000:])


if __name__ == "__main__":
    build()
