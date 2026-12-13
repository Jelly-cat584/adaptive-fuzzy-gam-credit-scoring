"""Emit numbers.tex from derived.json (all prose numbers come from here)."""
from __future__ import annotations

import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = json.load(open(os.path.join(ROOT, "paper_v4", "data", "derived.json"),
                   encoding="utf-8"))
OUT = os.path.join(ROOT, "paper_v4", "numbers.tex")
MAP = os.path.join(ROOT, "paper_v4", "data", "numbers_map.json")

DS = ["australian", "lending", "chinese", "default", "gmsc"]
SUF = {"australian": "Aus", "lending": "Lend", "chinese": "China",
       "default": "Def", "gmsc": "Gmsc"}

mac = {}
vals = {}


def put(name, text, raw, src):
    mac[name] = text
    vals[name] = {"value": raw, "source": src}


def f(x, nd=4, sign=False):
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


m = D["meta"]
put("NRuns", str(m["n_runs"]), m["n_runs"], "runs.csv rows")
put("NSplits", "125", 125, "unique (dataset,seed,fold)")
put("NModels", str(m["n_models"]), m["n_models"], "runs.csv models")
put("NMatched", str(m["n_matched"]), m["n_matched"], "calibration_m1/matched_45.csv")
put("NCalMethods", str(m["n_cal_methods"]), m["n_cal_methods"], "calibrators")

for ds in DS:
    s = D["datasets"][ds]
    put(f"N{SUF[ds]}", f"{s['n']:,}".replace(",", "\\,"), s["n"], "load_raw")
    put(f"D{SUF[ds]}", str(s["d"]), s["d"], "load_raw")
    put(f"Pos{SUF[ds]}", f"{100*s['pos']:.1f}", 100 * s["pos"], "load_raw")
    put(f"IR{SUF[ds]}", f"{s['ir']:.2f}", s["ir"], "load_raw")
    put(f"Ntr{SUF[ds]}", f"{s['n_train']:,}".replace(",", "\\,"),
        s["n_train"], "runs.csv")

# aggregate performance of key models
agg = D["aggregate"]
for key, name in (("FuzzySynergy", "FS"), ("V3B", "A"), ("V3A", "Cat"),
                  ("FuzzyLogit", "FL"), ("FuzzyGAM", "FG"),
                  ("RF", "RF"), ("GBDT", "GBDT"), ("LR", "LR")):
    a = agg[key]
    put(f"AUCAgg{name}", f(a["auc_mean"]), a["auc_mean"], f"{key} auc")
    put(f"Fagg{name}", f(a["f1_05_mean"]), a["f1_05_mean"], f"{key} f1@0.5")
    put(f"Magg{name}", f(a["mcc_05_mean"]), a["mcc_05_mean"], f"{key} mcc@0.5")
    put(f"Mt{name}", f(a["mcc_tau_mean"]), a["mcc_tau_mean"], f"{key} mcc_tau")

r = D["ranks"]["avg_rank"]
put("RankFS", f"{r['FuzzySynergy']:.2f}", r["FuzzySynergy"], "avg rank FS")
put("RankA", f"{r['V3B']:.2f}", r["V3B"], "avg rank A")
put("RankFL", f"{r['FuzzyLogit']:.2f}", r["FuzzyLogit"], "avg rank FL")
put("RankRF", f"{r['RF']:.2f}", r["RF"], "avg rank RF")
put("FriedmanP", f"{D['ranks']['friedman_p']:.1e}", D["ranks"]["friedman_p"],
    "summary.json")
put("CD", f"{D['ranks']['nemenyi_cd']:.2f}", D["ranks"]["nemenyi_cd"],
    "summary.json")

# deltas and retention
for ds in DS:
    g = D["deltas"][ds]["FuzzyGAM-FuzzyLogit"]["auc_mean"]
    b = D["deltas"][ds]["V3B-FuzzyLogit"]["auc_mean"]
    put(f"GAM{SUF[ds]}", f(g, sign=True), g, f"GAM-Logit {ds}")
    put(f"B{SUF[ds]}", f(b, sign=True), b, f"B-Logit {ds}")
put("RetainPct", f"{100*D['deltas']['default']['V3B-FuzzyLogit']['auc_mean']/D['deltas']['default']['FuzzyGAM-FuzzyLogit']['auc_mean']:.1f}",
    100 * D["deltas"]["default"]["V3B-FuzzyLogit"]["auc_mean"]
    / D["deltas"]["default"]["FuzzyGAM-FuzzyLogit"]["auc_mean"],
    "Default retention")

c = D["complexity"]["total"]
put("NLinear", str(c["linear"]), c["linear"], "B arm linear")
put("NKThree", str(c["k3"]), c["k3"], "B arm K=3")
put("NKFive", str(c["k5"]), c["k5"], "B arm K=5")


# per-dataset AUC / F1 of the fuzzy comparators
for ds in DS:
    for key, code in (("FuzzyLogit", "FL"), ("FuzzyGAM", "FG"),
                      ("V3A", "Cat"), ("V3B", "A"),
                      ("FuzzySynergy", "FS"), ("RF", "RF"), ("GBDT", "GBDT")):
        v = D["per_dataset"][ds][key]
        put(f"{code}AUC{SUF[ds]}", f(v["auc_mean"]), v["auc_mean"],
            f"{key} auc {ds}")
        put(f"{code}F{SUF[ds]}", f(v["f1_05_mean"]), v["f1_05_mean"],
            f"{key} f1@0.5 {ds}")
        put(f"{code}M{SUF[ds]}", f(v["mcc_05_mean"]), v["mcc_05_mean"],
            f"{key} mcc@0.5 {ds}")

# calibration headline
cf = D["calibration"]["full"]["V3B"]
for meth, tag in (("raw", "Raw"), ("platt", "Platt")):
    for metric, mk in (("ece10", "ECE"), ("brier", "Brier"),
                       ("log_loss", "LL"), ("auc", "AUC")):
        if metric in cf[meth]:
            put(f"Cal{tag}{mk}", f(cf[meth][metric], 5 if mk != "AUC" else 4),
                cf[meth][metric], f"calibration full V3B {meth} {metric}")
imp = D["calibration"]["improvement"]
put("ImpECE", f"{imp['overall']['ece10']:.1f}", imp["overall"]["ece10"], "overall ECE gain")
put("ImpBrier", f"{imp['overall']['brier']:.1f}", imp["overall"]["brier"], "overall Brier gain")
put("ImpLL", f"{imp['overall']['log_loss']:.1f}", imp["overall"]["log_loss"], "overall LL gain")
for ds in DS:
    v = imp[ds]
    put(f"ImpECE{SUF[ds]}", f"{v['ece10']:.1f}", v["ece10"], f"ECE gain {ds}")
    put(f"ImpECE{SUF[ds]}Mag", f"{abs(v['ece10']):.1f}", abs(v["ece10"]),
        f"|ECE change| {ds}")
    put(f"ImpBrier{SUF[ds]}", f"{v['brier']:.1f}", v["brier"], f"Brier gain {ds}")
    put(f"ImpLL{SUF[ds]}", f"{v['log_loss']:.1f}", v["log_loss"], f"LL gain {ds}")

mt = D["calibration"]["matched"]
rel = D["calibration"]["relative"]
for key, name in (("LR", "LR"), ("RF", "RF"), ("GBDT", "GBDT"), ("V3A", "Cat")):
    put(f"Mat{name}", f(mt[key]['platt']['ece10'], 5),
        mt[key]["platt"]["ece10"], f"matched {key} platt ECE")
    put(f"Rel{name}", f"{rel[key]:.1f}", rel[key], f"relative gain vs {key}")
put("MatA", f(mt["V3B"]["platt"]["ece10"], 5), mt["V3B"]["platt"]["ece10"],
    "matched V3B platt ECE")

# per-dataset best matched combination (observed, not a single model)
for ds in DS:
    b = D["calibration"]["best_matched"][ds][0]
    put(f"BestCal{SUF[ds]}", f(b['ece'], 5), b["ece"],
        f"matched best ECE {ds} {b['model']} {b['method']}")

# per-dataset calibrated ECE of A-FGAM
for ds in DS:
    v = D["calibration"]["per_dataset"][ds]["V3B"]
    put(f"ECE{SUF[ds]}Raw", f(v['raw']['ece10'], 4), v["raw"]["ece10"],
        f"V3B raw ECE {ds}")
    put(f"ECE{SUF[ds]}Cal", f(v['platt']['ece10'], 4), v["platt"]["ece10"],
        f"V3B platt ECE {ds}")

# tests
T = D["tests"]
for key, name in (("V3B-FuzzyLogit-auc", "BAUC"),
                  ("V3B-FuzzyLogit-mcc_tau", "BMCC"),
                  ("FuzzySynergy-FuzzyLogit-f1_05", "FSFLF"),
                  ("FuzzySynergy-FuzzyLogit-mcc_05", "FSFLM"),
                  ("FuzzySynergy-V3B-f1_05", "FSAF"),
                  ("V3A-FuzzyGAM-auc", "CATAUC")):
    t = T[key]
    put(f"{name}P", f"{t['p_raw']:.3g}", t["p_raw"], f"wilcoxon {key}")
    put(f"{name}Diff", f(t["mean"], 5, sign=True), t["mean"], f"mean diff {key}")

# compression
C = D["compression"]["per_dataset"]
for ds in DS:
    put(f"Comp{SUF[ds]}", f(C[ds]['B']['auc'] - C[ds]['A']['auc'], sign=True),
        C[ds]["B"]["auc"] - C[ds]["A"]["auc"], f"compression B-A {ds}")
ew = D["compression"]["equal_weight"]
put("CompBA", f(ew["B"]["auc_mean"] - ew["A"]["auc_mean"], sign=True),
    ew["B"]["auc_mean"] - ew["A"]["auc_mean"], "equal-weight B-A")
put("CompCA", f(ew["C"]["auc_mean"] - ew["A"]["auc_mean"], sign=True),
    ew["C"]["auc_mean"] - ew["A"]["auc_mean"], "equal-weight C-A")

with open(OUT, "w", encoding="utf-8") as fh:
    fh.write("% Auto-generated by paper_v4/scripts/make_numbers.py\n")
    for k, v in mac.items():
        fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
with open(MAP, "w", encoding="utf-8") as fh:
    json.dump(vals, fh, ensure_ascii=False, indent=1)
print("wrote", len(mac), "macros")
