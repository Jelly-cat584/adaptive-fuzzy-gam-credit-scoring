"""Generate every LaTeX table from derived.json."""
from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from style import (BAL, BENCH, DS, DS_LABEL, FORMAL, LABEL, OURS, SUF)  # noqa

D = json.load(open(os.path.join(ROOT, "paper_v4", "data", "derived.json"),
                   encoding="utf-8"))
OUT = os.path.join(ROOT, "paper_v4", "tables")
os.makedirs(OUT, exist_ok=True)

CAL_DS = D["calibration"]["per_dataset"]
CAL_FULL = D["calibration"]["full"]


def write(name, text):
    """Write LaTeX, doubling any lone trailing backslash (row terminator)."""
    bs = chr(92)
    out = []
    for line in text.split(chr(10)):
        if line.endswith(bs) and not line.endswith(bs * 2):
            line = line + bs
        out.append(line)
    with open(os.path.join(OUT, name), "w", encoding="utf-8") as fh:
        fh.write(chr(10).join(out))


def fmt(x, nd=4):
    return f"{x:.{nd}f}"


def with_marks(values, higher=True):
    """Return {model: 'bold'|'underline'|''} from raw values."""
    vals = {m:round(v, 12) for m,v in values if v is not None}
    levels = sorted(vals.values(),reverse=higher)
    marks = {m:"first" for m,v in vals.items() if v==levels[0]}
    if len(levels)>1 and levels[0]!=levels[1]:
        marks.update({m:"second" for m,v in vals.items() if v==levels[1]})
    return marks


def cell(model, value, marks, nd=4):
    txt = fmt(value, nd)
    if marks.get(model) == "first":
        return r"\textbf{" + txt + "}"
    if marks.get(model) == "second":
        return r"\underline{" + txt + "}"
    return txt


# --------------------------------------------------------------------- T1 data
rows = []
for ds in DS:
    s = D["datasets"][ds]
    miss = "33,655" if ds == "gmsc" else "0"
    rows.append(
        f"{DS_LABEL[ds]} & {s['n']:,} & {s['d']} & {100*s['pos']:.1f} & "
        f"{s['ir']:.2f} & {s['n_train']:,} / {s['n_val']:,} / {s['n_test']:,}"
        f" & {miss} \\\\".replace(",", "\\,"))
write("tab_data.tex", r"""\begin{table}[htbp]\centering\small
\caption{五个信用评分数据集的描述统计。$n$ 为样本数，$d$ 为原始字段数，
正类为违约样本；IR 为负类与正类之比；缺失为插补前的缺失单元格数。}
\label{tab:data}
\begin{tabular}{lrrrrrr}
\toprule
数据集 & $n$ & $d$ & 正类(\%) & IR & 训练 / 验证 / 测试 & 缺失 \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# ---------------------------------------------------------------- T2 hyperparams
hp = [
    ("LR", "logistic, $C=1$", "2000 次迭代"),
    ("LDA", "lsqr + shrinkage", "自动收缩"),
    ("KNN", "$k=25$", "欧氏距离"),
    ("DT", "深度 8, 叶 20", "Gini"),
    ("SVM", "RBF, $C=1$, $\\gamma$=scale", "子采样上限 4k--6k"),
    ("BP", "64--32, early stop", "子采样上限 20k--30k"),
    ("RF", "300 棵, 深度 12", "叶 5"),
    ("AdaBoost", "100 轮, $\\eta=0.5$", "深度 1"),
    ("GBDT", "200 轮, $\\eta=0.05$", "深度 3"),
    ("XGBoost", "HistGB 400 轮, 31 叶", "$\\ell_2=1$"),
    ("LR_balanced", "LR + 类权重", "balanced"),
    ("RF_balanced", "RF + balanced\\_subsample", "300 棵"),
    ("XGB_balanced", "HistGB + 样本权重", "按类频反比"),
    ("FuzzyLogit", "$m=0.2$, $\\alpha=0.5$", "$K=10$, 400 轮, $\\eta=0.05$"),
    ("FuzzyGAM", "5 节点 3 次样条", "$\\lambda\\in\\{0.03,\\ldots,30\\}$"),
    ("FuzzyAdaptive", "逐特征线性/非线性", "增益门槛 $5\\times10^{-4}$"),
    ("FuzzyGA2M", "Top-$M=6$ 交互", "4 个交互箱"),
    ("FuzzyCost", "代价比 $5{:}1$", "FWE 代价聚合"),
    ("FuzzySynergy", "线性/加性各半", "采样率 DSR"),
    ("V3A", "名义字段类别基", "最小类别频数 20"),
    ("V3B", "$K\\in\\{3,5\\}$ + 线性端点", "EPV 秩预算"),
    ("CAL", "Platt（logit 线性）", "验证折拟合"),
]
rows = []
for key, a, b in hp:
    name = LABEL[key].replace(r"\textbf{", "").replace("（本文）}", "")
    name = name.replace("}", "")
    rows.append(f"{name} & {a} & {b} \\\\")
    if key == "XGB_balanced":
        rows.append(r"\midrule")
write("tab_hparam.tex", r"""\begin{table}[htbp]\centering\small
\setlength{\tabcolsep}{4pt}
\caption{对比模型与本文模型的主要超参数。所有模型共享同一 8:1:1 划分、
同一训练折预处理与同一阈值协议；SVM、MLP 与 KNN 在较大训练集上按上限子采样，
以控制计算量。}\label{tab:hparam}
\begin{tabular}{lll}
\toprule
模型 & 结构 & 关键设置 \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# ------------------------------------------------------------- T3 name mapping
rows = []
for key in BENCH + BAL + OURS:
    if key == "CAL":
        rows.append(r"\midrule")
    key_tex = key.replace("_", r"\_")
    rows.append(f"{LABEL[key]} & {FORMAL[key]} & \\texttt{{{key_tex}}} \\\\")
write("tab_names.tex", r"""\begin{table}[htbp]\centering\small
\setlength{\tabcolsep}{3pt}
\caption{正式名称、表内简称与实验结果文件中的模型键。历史键
\texttt{XGBoost}、\texttt{XGB\_balanced} 对应调参后的
HistGradientBoosting 实现及其平衡版本，本文图表统一以 HistGB 命名。}
\label{tab:names}
\begin{tabular}{lll}
\toprule
表内简称 & 正式名称 & 实验键 \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# --------------------------------------------------- T4..T9 model comparison
COLS = [("auc", "AUC$\\uparrow$", True), ("f1_05", "F1@0.5$\\uparrow$", True),
        ("mcc_05", "MCC@0.5$\\uparrow$", True),
        ("mcc_tau", "MCC$(\\tau^*)\\uparrow$", True),
        ("ece", "ECE$\\downarrow$", False),
        ("brier", "Brier$\\downarrow$", False)]


def comparison_table(table, cal_ds, caption, label, ref_auc):
    marks = {}
    for metric, _, higher in COLS:
        vals = [(m, table[m][f"{metric}_mean"]) for m in BENCH + BAL + OURS
                if m in table]
        marks[metric] = with_marks(vals, higher)
    # calibrated row participates in AUC/ECE/Brier marks
    if cal_ds:
        for metric, key in (("auc", "auc"), ("ece", "ece10"), ("brier", "brier")):
            vals = [(m, table[m][f"{metric}_mean"]) for m in BENCH + BAL + OURS[:-1]
                    if m in table]
            vals.append(("CAL", cal_ds["platt"][key]))
            marks[metric] = with_marks(vals, metric != "ece" and metric != "brier")
    rows = []
    for m in BENCH + BAL + OURS:
        cells = []
        for metric, _, _ in COLS:
            if m == "CAL":
                if metric in ("auc", "ece", "brier") and cal_ds:
                    cells.append(cell("CAL", cal_ds["platt"][
                        {"auc": "auc", "ece": "ece10", "brier": "brier"}[metric]],
                        marks[metric]))
                else:
                    cells.append("--")
            else:
                v = table[m][f"{metric}_mean"]
                cells.append(cell(m, v, marks[metric]))
        # relative improvement in AUC versus the linear reference
        if m == "CAL" and cal_ds:
            rel = 100 * (cal_ds["auc"] / ref_auc - 1)
        elif m == "CAL":
            rel = None
        else:
            rel = 100 * (table[m]["auc_mean"] / ref_auc - 1)
        cells.append("--" if rel is None else f"{rel:+.2f}")
        if m == "FuzzyLogit":
            rows.append(r"\midrule")
        rows.append(f"{LABEL[m]} & " + " & ".join(cells) + r" \\")
        if m == "V3B":
            rows.append(r"\rowcolor{ourrow}")
    body = "\n".join(rows)
    return (r"""\begin{table}[htbp]\centering\small
\setlength{\tabcolsep}{3.2pt}
\caption{""" + caption + r"""}
\label{""" + label + r"""}
\begin{tabular}{lrrrrrrr}
\toprule
模型 & """ + " & ".join(c[1] for c in COLS) + r""" & $\Delta$AUC(\%) \\
\midrule
\begin{rowcolorbox}
""" + body + r"""
\end{rowcolorbox}
\bottomrule
\end{tabular}
\end{table}
""")


# simpler approach: shade via rowcolor only on our block
def comparison_table2(table, cal_ds, caption, label, ref_auc, nd=4):
    marks = {}
    for metric, _, higher in COLS:
        vals = [(m, table[m][f"{metric}_mean"]) for m in BENCH + BAL + OURS[:-1]
                if m in table]
        if cal_ds and metric in ("auc", "ece", "brier"):
            vals.append(("CAL", cal_ds[
                {"auc": "auc", "ece": "ece10", "brier": "brier"}[metric]]))
        marks[metric] = with_marks(vals, higher)
    rows = []
    for m in BENCH + BAL + OURS:
        if m == "FuzzyLogit":
            rows.append(r"\midrule")
        cells = []
        for metric, _, _ in COLS:
            if m == "CAL":
                if cal_ds and metric in ("auc", "ece", "brier"):
                    cells.append(cell("CAL", cal_ds[
                        {"auc": "auc", "ece": "ece10", "brier": "brier"}[metric]],
                        marks[metric], nd))
                else:
                    cells.append("--")
            else:
                cells.append(cell(m, table[m][f"{metric}_mean"],
                                  marks[metric], nd))
        if m == "CAL" and cal_ds:
            rel = 100 * (cal_ds["auc"] / ref_auc - 1)
        elif m == "CAL":
            rel = None
        else:
            rel = 100 * (table[m]["auc_mean"] / ref_auc - 1)
        cells.append("--" if rel is None else f"{rel:+.2f}")
        prefix = r"\rowcolor{ourrow} " if m in OURS[:-1] else ""
        prefix = r"\rowcolor{ourdark} " if m == "CAL" else prefix
        rows.append(prefix + f"{LABEL[m]} & " + " & ".join(cells) + r" \\")
    return (r"""\begin{table}[htbp]\centering\small
\setlength{\tabcolsep}{3.2pt}
\caption{""" + caption + r"""}
\label{""" + label + r"""}
\begin{tabular}{lrrrrrrr}
\toprule
模型 & """ + " & ".join(c[1] for c in COLS) + r""" & $\Delta$AUC(\%) \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")


agg = D["aggregate"]
agg_cal = {"auc": CAL_FULL["V3B"]["platt"]["auc"],
           "ece10": CAL_FULL["V3B"]["platt"]["ece10"],
           "brier": CAL_FULL["V3B"]["platt"]["brier"]}
write("tab_aggregate.tex", comparison_table2(
    agg, agg_cal,
    r"五个数据集合并性能（125 个划分，均值）。AUC、F1、MCC 为越高越好，"
    "ECE、Brier 为越低越好；$\\tau^*$ 为各折验证集 MCC 最优阈值。"
    r"粗体为全表最优，下划线为次优；末列为相对 FL-FWE 的 AUC 相对变化。"
    r"CA-FGAM-FWE 的分类指标随概率尺度改变，需按新尺度重选阈值，故以 -- 表示，"
    r"其校准指标列于表~\ref{tab:calmethods}。",
    "tab:aggregate", agg["FuzzyLogit"]["auc_mean"], nd=4))

for ds in DS:
    write(f"tab_ds_{ds}.tex", comparison_table2(
        D["per_dataset"][ds], CAL_DS[ds]["V3B"]["platt"],
        f"{DS_LABEL[ds]} 数据集性能比较（25 个运行均值）。指标方向与粗体、"
        r"下划线规则同表~\ref{tab:aggregate}；末列为相对 FL-FWE 的 AUC 相对变化。",
        f"tab:ds-{ds}", D["per_dataset"][ds]["FuzzyLogit"]["auc_mean"], nd=4).replace("[htbp]", "[H]"))

# --------------------------------------------------------------- T10 calibrators
rows = []
for model in ("V3B", "V3A"):
    for meth, name in (("raw", "未校准"), ("offset", "截距平移"),
                       ("platt", "Platt"), ("logit_scale", "Logit 缩放"),
                       ("isotonic", "等渗回归"), ("fwe_piecewise", "分段线性（本文）")):
        c = CAL_FULL[model][meth]
        red = 100 * (1 - c["ece10"] / CAL_FULL[model]["raw"]["ece10"])
        rows.append(
            f"{LABEL[model]} & {name} & {c['ece10']:.5f} & {c['brier']:.5f} & "
            f"{c['log_loss']:.5f} & {c['auc']:.4f} & {red:+.1f} \\\\")
    rows.append(r"\midrule")
rows.pop()
write("tab_calmethods.tex", r"""\begin{table}[htbp]\centering\small
\setlength{\tabcolsep}{3.5pt}
\caption{概率校准方法比较（125 个划分，数据集等权均值）。所有校准器只在各折
验证集上拟合，测试集仅用于评价。分段线性方法在 $\mathrm{logit}(p)$ 上以
$p=0.4,0.6$ 为结点设置三段斜率，对应 FWE 的切换阈值 $\tau_w=0.5$；
“本文”标注该设计。ECE 为 10 分箱。}\label{tab:calmethods}
\begin{tabular}{llrrrrr}
\toprule
模型 & 校准器 & ECE$\downarrow$ & Brier$\downarrow$ & Log Loss$\downarrow$ & AUC$\uparrow$ & $\Delta$ECE(\%) \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# ------------------------------------------------------------ T11 improvements
imp = D["calibration"]["improvement"]
rows = []
for ds in DS + ["overall"]:
    v = imp[ds]
    name = "五数据集等权" if ds == "overall" else DS_LABEL[ds]
    rows.append(f"{name} & {v['ece10']:+.1f} & {v['brier']:+.1f} & "
                f"{v['log_loss']:+.1f} \\\\")
write("tab_calgain.tex", r"""\begin{table}[htbp]\centering\small
\caption{A-FGAM-FWE 经 Platt 校准后的误差下降百分比（正值表示改善）。
Australian 的 ECE 上升，相关讨论见
第~\ref{sec:calibration} 节。}\label{tab:calgain}
\begin{tabular}{lrrr}
\toprule
数据集 & $\Delta$ECE(\%) & $\Delta$Brier(\%) & $\Delta$Log Loss(\%) \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# ------------------------------------------------------------- T12 matched Platt
mt = D["calibration"]["matched"]
rel = D["calibration"]["relative"]
base = mt["V3B"]["platt"]["ece10"]
rows = []
for m in ("LR", "RF", "GBDT", "V3A", "V3B"):
    c = mt[m]["platt"]
    d = 100 * (1 - base / c["ece10"])
    shade = r"\rowcolor{ourdark} " if m=="V3B" else (r"\rowcolor{ourrow} " if m=="V3A" else "")
    ece = f"{c['ece10']:.5f}"
    if c['ece10']==min(v["platt"]["ece10"] for v in mt.values()):
        ece = r"\textbf{"+ece+"}"
    rows.append(f"{shade}{LABEL[m]} & {ece} & {c['brier']:.5f} & "
                f"{c['log_loss']:.5f} & {c['auc']:.4f} & {d:+.2f} \\\\")
write("tab_matched.tex", r"""\begin{table}[htbp]\centering\small
\caption{相同校准条件下的模型比较（45 个共同划分：GMSC 全部 25 个，
其余数据集各 5 个种子的第 0 折）。五个模型统一使用 Platt 校准，
各数据集等权，ECE 为 10 分箱。末列为 A-FGAM-FWE 相对该行模型的 ECE 降幅。}
\label{tab:matched}
\begin{tabular}{lrrrrr}
\toprule
模型 & ECE$\downarrow$ & Brier$\downarrow$ & Log Loss$\downarrow$ & AUC$\uparrow$ & $\Delta$ECE(\%) \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# ------------------------------------------------------------ T13 structure
c = D["complexity"]
rows = []
for ds in DS:
    v = c[ds]
    rows.append(f"{DS_LABEL[ds]} & {v['linear']} & {v['k3']} & {v['k5']} & "
                f"{v['linear']+v['k3']+v['k5']} \\\\")
t = c["total"]
rows.append(r"\midrule")
rows.append(f"合计 & {t['linear']} & {t['k3']} & {t['k5']} & 125 \\\\")
rows.append(r"\midrule")
rows.append(f"占比(\\%) & {100*t['linear']/125:.1f} & {100*t['k3']/125:.1f} & "
            f"{100*t['k5']/125:.1f} & 100 \\\\")
write("tab_structure.tex", r"""\begin{table}[htbp]\centering\small
\caption{A-FGAM-FWE 在 125 个划分上由验证集选出的结构。线性端点为与
FL-FWE 完全相同的估计器；“3 节点/5 节点”为被选中的非线性加性候选。}
\label{tab:structure}
\begin{tabular}{lrrrr}
\toprule
数据集 & 线性 & 3 节点 & 5 节点 & 合计 \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# ----------------------------------------------------------- T14 paired tests
T = D["tests"]
CP = {f"{r['metric']}|{r['method']}|{r['reference']}": r
      for r in D["calibration"]["paired"]}
for r in D["calibration"]["paired_extra"]:
    CP[f"{r['metric']}|platt|raw"] = r
rows = []


def add_test(name, key, ref=None):
    if key in T:
        t = T[key]
        p = t["p_raw"]
        rows.append(f"{name} & {t['mean']:+.5f} & [{t['ci'][0]:+.5f}, "
                    f"{t['ci'][1]:+.5f}] & {t['n']} & {p:.4g} \\\\")


add_test("A-FGAM-FWE $-$ FL-FWE", "V3B-FuzzyLogit-auc")
add_test("A-FGAM-FWE $-$ FL-FWE（MCC$\\tau^*$）", "V3B-FuzzyLogit-mcc_tau")
add_test("FS-FGAM-FWE $-$ FL-FWE（F1@0.5）", "FuzzySynergy-FuzzyLogit-f1_05")
add_test("FS-FGAM-FWE $-$ FL-FWE（MCC@0.5）",
         "FuzzySynergy-FuzzyLogit-mcc_05")
add_test("FS-FGAM-FWE $-$ A-FGAM-FWE（F1@0.5）", "FuzzySynergy-V3B-f1_05")
add_test("Cat-FGAM-FWE $-$ FGAM-FWE", "V3A-FuzzyGAM-auc")
for label, key, unit in (
        ("Platt $-$ 未校准（ECE）", "ece10|platt|raw", "25 块"),
        ("Platt $-$ 未校准（Brier）", "brier|platt|raw", "25 块"),
        ("分段线性 $-$ Platt（ECE）", "ece10|fwe_piecewise|platt", "25 块")):
    r = CP[key]
    pv = r.get("p_holm", r.get("p_raw"))
    rows.append(f"{label} & {r['mean_delta']:+.5f} & "
                f"[{r['ci_low']:+.5f}, {r['ci_high']:+.5f}] & "
                f"25 & {pv:.4g} \\\\")
write("tab_tests.tex", r"""\begin{table}[htbp]\centering\small
\setlength{\tabcolsep}{3.5pt}
\caption{配对 Wilcoxon 检验。各行均先按数据集与折对 5 个种子取平均，得到 25 个块。
前八行报告未校正的 $p$ 值及按块重采样 4000 次的描述性区间。
末行取自校准实验，报告 18 项检验的 Holm 校正值及按数据集重采样 10000 次的区间。
未注明指标的行为 AUC。}\label{tab:tests}
\begin{tabular}{lrrrr}
\toprule
对比 & 平均差 & 95\% CI & 块数 & $p$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# ------------------------------------------------------------- T15 ablations
A = D["ablations"]
rows = []
for param, name in (("k", "集成规模 $k$"), ("m", "模糊幅度 $m$"),
                    ("M", "交互数 $M$"), ("lam", "光滑参数 $\\lambda$"),
                    ("tauw", "加权阈值 $\\tau_w$")):
    data = A[param]["data"]
    for ds in DS:
        vals = sorted(data[ds], key=lambda r: r["value"])
        best = max(vals, key=lambda r: r["auc_mean"])
        bv = best["value"]
        btxt = f"{bv:g}"
        rows.append(f"{name} & {DS_LABEL[ds]} & {best['auc_mean']:.4f} & "
                    f"{btxt} & {best['auc_se']:.4f} & {best['n']} \\\\")
    rows.append(r"\midrule")
rows.pop()
write("tab_ablation.tex", r"""\begin{table}[htbp]\centering\small
\caption{超参数消融：每个数据集上使 AUC 均值最高的取值。每个取值覆盖
5 数据集 $\times$ 2 种子 $\times$ 2 折（第 0、2 折），网格小于主实验，
绝对 AUC 低于表~\ref{tab:aggregate}；只比较同一数据集内的相对变化。
完整的曲线见第~\ref{sec:ablation} 节。}
\label{tab:ablation}
\begin{tabular}{llrrrr}
\toprule
参数 & 数据集 & 最优取值处 AUC & 最优取值 & 标准误 & 运行数 \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# ---------------------------------------------------------- T16 compression
C = D["compression"]
rows = []
for ds in DS:
    v = C["per_dataset"][ds]
    rows.append(f"{DS_LABEL[ds]} & {v['A']['auc']:.4f} & {v['B']['auc']:.4f} & "
                f"{v['C']['auc']:.4f} & {v['B']['auc']-v['A']['auc']:+.4f} & "
                f"{v['C']['auc']-v['A']['auc']:+.4f} & {v['B']['mcc_tau']:.4f} \\\\")
ew = C["equal_weight"]
rows.append(r"\midrule")
rows.append(f"等权汇总 & {ew['A']['auc_mean']:.4f} & {ew['B']['auc_mean']:.4f} & "
            f"{ew['C']['auc_mean']:.4f} & "
            f"{ew['B']['auc_mean']-ew['A']['auc_mean']:+.4f} & "
            f"{ew['C']['auc_mean']-ew['A']['auc_mean']:+.4f} & "
            f"{ew['B']['mcc_tau_mean']:.4f} \\\\")
write("tab_compression.tex", r"""\begin{table}[htbp]\centering\small
\caption{特征压缩比较（独立协议，见第~\ref{sec:compression} 节）。
A 为全字段的 FuzzySynergy 主干，B 为 mRMR-MID 选出的四个原始变量，
C 为 GA--Goodman--Kruskal $\lambda$ 选出的四个原始变量。该实验与主实验
共享 8:1:1 思想但独立运行，数字不能与表~\ref{tab:aggregate} 直接配对比较。}
\label{tab:compression}
\begin{tabular}{lrrrrrr}
\toprule
数据集 & A AUC & B AUC & C AUC & B$-$A & C$-$A & B MCC$(\tau^*)$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

print("tables written")

# ------------------------------------------------- appendix supplementary tables
for ds, label in (("default", "Default"), ("gmsc", "GMSC")):
    rows = []
    order = sorted(D["per_dataset"][ds], key=lambda m: -D["per_dataset"][ds][m]["auc_mean"])
    for m in order:
        x = D["per_dataset"][ds][m]
        rows.append(f"{LABEL[m]} & {x['auc_mean']:.4f} & {x['sens_tau_mean']:.4f} & "
                    f"{x['spec_tau_mean']:.4f} & {x['ap_mean']:.4f} & "
                    f"{x['ece_mean']:.4f} & {x['brier_mean']:.4f} \\\\")
    body = r"""\begin{table}[H]\centering\scriptsize
\setlength{\tabcolsep}{3pt}
\caption{__DS__ 的补充指标（25 次运行均值，按 AUC 降序）。敏感度与特异度
对应验证集最优阈值 $\tau^*$；AP 为平均精度。}\label{tab:app-__KEY__}
\begin{tabular}{lrrrrrr}
\toprule
模型 & AUC & 敏感度$(\tau^*)$ & 特异度$(\tau^*)$ & AP & ECE & Brier \
\midrule
__ROWS__
\bottomrule
\end{tabular}
\end{table}
"""
    body = body.replace("__DS__", label).replace("__KEY__", ds)
    body = body.replace("__ROWS__", "\n".join(rows))
    write(f"tab_app_{ds}.tex", body)

# -------------------------------------------------------------------- EPV table
rows = []
for ds in DS:
    e = D["epv"][ds]
    ntr = f"{D['datasets'][ds]['n_train']:,}".replace(",", r"\,")
    dy = r"\," if ds == "gmsc" else ""
    rows.append(f"{DS_LABEL[ds]} & {ntr} & {e['E']} & {e['d']} & "
                f"{e['total_cap']} & {e['per_cap']} \\\\")
write("tab_epv.tex", r"""\begin{table}[htbp]\centering\small
\caption{A-FGAM-FWE 的 EPV 预算（seed 0 / fold 0；其余折按同一规则重算）。
$E$ 为重采样前训练折的阳性事件数，$d$ 为可进入非线性基的数值字段数；
总秩上限 $\lfloor E/10\rfloor$，每字段上限 $\lfloor E/(10d)\rfloor$。}
\label{tab:epv}
\begin{tabular}{lrrrrr}
\toprule
数据集 & $n_{\text{train}}$ & $E$ & $d$ & 总秩上限 & 每字段上限 \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")
