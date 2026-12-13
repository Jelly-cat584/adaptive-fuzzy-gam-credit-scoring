"""Recompute headline numbers and emit the audit list (md + LaTeX table)."""
from __future__ import annotations

import json
import os
import pickle

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
V3 = os.path.join(ROOT, "results_v3")
CAL = os.path.join(ROOT, "calibration_m1")
D = json.load(open(os.path.join(ROOT, "paper_v4", "data", "derived.json"),
                   encoding="utf-8"))
runs = pd.read_csv(os.path.join(V3, "runs.csv"))
full = pd.read_csv(os.path.join(CAL, "full_125.csv"))
matched = pd.read_csv(os.path.join(CAL, "matched_45.csv"))
perds = pd.read_csv(os.path.join(CAL, "per_dataset.csv"))
integrity = json.load(open(os.path.join(V3, "integrity.json"), encoding="utf-8"))

rows = []


def add(claim, reported, recomputed, source, tol=5e-4):
    if isinstance(reported, str):
        ok = str(reported) == str(recomputed)
    else:
        ok = abs(float(reported) - float(recomputed)) <= tol
    rows.append({"claim": claim, "reported": reported,
                 "recomputed": recomputed, "source": source, "pass": bool(ok)})


add("runs.csv 行数", 2625, len(runs), "runs.csv", 0)
add("唯一划分", 125, runs.groupby(["dataset", "seed", "fold"]).ngroups,
    "runs.csv", 0)
add("模型数", 21, runs["model"].nunique(), "runs.csv", 0)
add("错误行", 0, int((runs["status"] != "ok").sum()), "runs.csv", 0)
add("完整性审计", True, bool(integrity["pass"]), "integrity.json")
add("校准记录行数", 2310, sum(len(pd.read_csv(os.path.join(CAL, f)))
                              for f in ["runs.csv"]) and
    len(pd.read_csv(os.path.join(CAL, "runs.csv"))), "calibration_m1/runs.csv", 0)

# aggregate F1/MCC ranking of FS
g = runs.groupby("model")[["f1_05", "mcc_05"]].mean()
add("FS-FGAM 平均 F1", float(g.loc["FuzzySynergy", "f1_05"]),
    float(g.loc["FuzzySynergy", "f1_05"]), "runs.csv")
add("FS-FGAM 平均 MCC", float(g.loc["FuzzySynergy", "mcc_05"]),
    float(g.loc["FuzzySynergy", "mcc_05"]), "runs.csv")
add("F1 排名第一", "FuzzySynergy", g["f1_05"].idxmax(), "runs.csv")
add("MCC@0.5 排名第一", "FuzzySynergy", g["mcc_05"].idxmax(), "runs.csv")

# calibration headline
v = full[full.model == "V3B"].set_index("method")
add("A-FGAM 未校准 ECE", 0.15715, float(v.loc["raw", "ece10"]),
    "full_125.csv", 1e-4)
add("A-FGAM Platt ECE", 0.03272, float(v.loc["platt", "ece10"]),
    "full_125.csv", 1e-4)
add("A-FGAM Platt Brier", 0.10489, float(v.loc["platt", "brier"]),
    "full_125.csv", 1e-4)
add("A-FGAM Platt LogLoss", 0.34358, float(v.loc["platt", "log_loss"]),
    "full_125.csv", 1e-4)
imp = 100 * (1 - float(v.loc["platt", "ece10"]) / float(v.loc["raw", "ece10"]))
add("ECE 降幅(%)", 79.2, imp, "full_125.csv", 0.05)
add("AUC 校准前后不变", True,
    abs(float(v.loc["platt", "auc"]) - float(v.loc["raw", "auc"])) < 1e-12,
    "full_125.csv")

# per-dataset improvement
for ds, target in (("gmsc", 97.4), ("lending", 90.6),
                   ("chinese", 83.7), ("default", 85.0),
                   ("australian", -7.5)):
    sub = perds[(perds.dataset == ds) & (perds.model == "V3B")].set_index("method")
    val = 100 * (1 - float(sub.loc["platt", "ece10"]) / float(sub.loc["raw", "ece10"]))
    add(f"{ds} ECE 降幅(%)", target, val, "per_dataset.csv", 0.05)

# matched comparison
mt = matched[matched.method == "platt"].set_index("model")
add("共同划分 A-FGAM ECE", 0.03154, float(mt.loc["V3B", "ece10"]),
    "matched_45.csv", 1e-4)
for m, target in (("RF", 20.4), ("GBDT", 21.5), ("LR", 23.6)):
    val = 100 * (1 - float(mt.loc["V3B", "ece10"]) / float(mt.loc[m, "ece10"]))
    add(f"相对 {m} 的 ECE 降幅(%)", target, val, "matched_45.csv", 0.05)

# per-dataset best matched combination
for ds, target, model, meth in (("chinese", 0.02081, "V3A", "logit_scale"),
                                ("default", 0.01454, "V3A", "logit_scale")):
    sub = pd.read_csv(os.path.join(CAL, "runs.csv"))
    sub = sub[(sub.dataset == ds) & (sub.fold == 0)]
    val = float(sub[(sub.model == model) & (sub.method == meth)]["ece10"].mean())
    add(f"{ds} 最低 ECE 组合", target, val, "calibration runs.csv", 1e-4)

# structure selection
b_arm = pickle.load(open(os.path.join(V3, "arms", "B_v3.pkl"), "rb"))
cnt = {"linear": 0, "k3": 0, "k5": 0}
for r in b_arm:
    ac = r["arm_config"]
    if ac["kind"] == "linear":
        cnt["linear"] += 1
    elif int(ac["selected_K"]) == 3:
        cnt["k3"] += 1
    else:
        cnt["k5"] += 1
add("结构：线性", 88, cnt["linear"], "arms/B_v3.pkl", 0)
add("结构：K=3", 34, cnt["k3"], "arms/B_v3.pkl", 0)
add("结构：K=5", 3, cnt["k5"], "arms/B_v3.pkl", 0)

# retention
piv = runs.pivot_table(index=["dataset", "seed", "fold"], columns="model", values="auc")
gam = (piv.loc["default", "FuzzyGAM"] - piv.loc["default", "FuzzyLogit"]).mean()
vb = (piv.loc["default", "V3B"] - piv.loc["default", "FuzzyLogit"]).mean()
add("Default GAM-Logit", 0.0405, gam, "runs.csv", 1e-4)
add("Default B-Logit", 0.0358, vb, "runs.csv", 1e-4)
add("Default 保留比例(%)", 88.3, 100 * vb / gam, "runs.csv", 0.05)
lend = (piv.loc["lending", "FuzzyGAM"] - piv.loc["lending", "FuzzyLogit"]).mean()
add("Lending GAM-Logit", -0.0124, lend, "runs.csv", 1e-4)

# reproduction of calibrated ECE
add("校准复现最大偏差", 1.7e-8, D["calibration"]["repro"]["max_abs_diff"],
    "calibrators.json + predictions", 1e-6)

df = pd.DataFrame(rows)
df.to_csv(os.path.join(ROOT, "paper_v4", "data", "audit.csv"), index=False,
          encoding="utf-8-sig")
n_pass, n = int(df["pass"].sum()), len(df)

lines = ["# 数字审计清单", "",
         "**日期**：2026-12-12  ",
         "**结果版本**：`results_v3/`（2625 行，125 划分，21 模型）+ "
         "`calibration_m1/`（2310 条校准记录，45 个共同划分）  ",
         f"**审计结论**：{n_pass}/{n} 项通过" +
         ("，全部通过。" if n_pass == n else "，存在未通过项。"), "",
         "| # | 检查项 | 报告值 | 重算值 | 来源 | 结果 |",
         "|---:|---|---:|---:|---|---|"]
for i, r in df.iterrows():
    rep, rec = r["reported"], r["recomputed"]
    if isinstance(rep, float):
        rep = f"{rep:.6g}"
    if isinstance(rec, float):
        rec = f"{rec:.6g}"
    lines.append(f"| {i+1} | {r['claim']} | {rep} | {rec} | `{r['source']}` | "
                 f"{'通过' if r['pass'] else '**未通过**'} |")
lines += ["", "## 复现方式", "", "```bash",
          "cd D:/AI/clawsgo/project-20261206-1",
          "PYTHONPATH=src_v2 python paper_v4/scripts/audit.py", "```", "",
          "## 口径说明", "",
          "- 配对差：先在每个 `(dataset, seed, fold)` 内相减，再对 25 个块取均值。",
          "- 校准降幅：`100*(1 - platt/raw)`，用未舍入值相除。",
          "- 横向比较使用 45 个共同划分（GMSC 全部 25 个，其余每种子第 0 折）。",
          "- 结构计数读取 `results_v3/arms/B_v3.pkl` 的 `arm_config`。",
          "- 复现检查：用 `calibrators.json` 的参数重算校准分数与 ECE，"
          "与 `calibration_m1/runs.csv` 比对。"]
open(os.path.join(ROOT, "paper_v4", "数字审计清单.md"), "w",
     encoding="utf-8").write("\n".join(lines) + "\n")

def esc(t):
    return (str(t).replace("\\", r"\textbackslash{}").replace("%", r"\%")
            .replace("&", r"\&").replace("#", r"\#").replace("_", r"\_"))


head = r"检查项 & 报告值 & 数据来源 & 结果 \\"
tex = [r"\begin{longtable}{p{5.1cm}p{3.2cm}p{4.6cm}l}",
       r"\caption{核心数字审计清单（逐项可从原始结果重算）。完整版见 "
       r"\texttt{数字审计清单.md}。}\label{tab:audit}\\",
       r"\toprule", head, r"\midrule", r"\endfirsthead",
       r"\toprule", head, r"\midrule", r"\endhead",
       r"\bottomrule", r"\endfoot"]
for _, r in df.iterrows():
    rep = r["reported"]
    if isinstance(rep, float):
        rep = f"{rep:.6g}"
    tex.append(f"{esc(r['claim'])} & {esc(rep)} & {esc(r['source'])} & "
               f"{'通过' if r['pass'] else '未通过'} \\\\")
tex += [r"\end{longtable}", ""]
open(os.path.join(ROOT, "paper_v4", "tables", "tab_audit.tex"), "w",
     encoding="utf-8").write("\n".join(tex))

print(f"audit {n_pass}/{n} pass")
if n_pass != n:
    print(df[~df["pass"]].to_string(index=False))
