"""测量筛选耗时 / Mix 拟合耗时（seed0/fold0，代表性）。A 组旧任务缺分阶段计时，
用此脚本统一补齐；B/C 组与任务内 mix_time_s/selector_time_s 相互印证。"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import config
import data
import selection
from models import FuzzyFWE


def time_phases(dataset, method, seed=0, fold=0):
    t0 = time.time()
    prep = data.prepare(dataset, seed, fold)
    t_data = time.time()
    cont, cat = config.feature_type_index(dataset)
    sel_t = 0.0
    if method == "A":
        selected = list(range(prep["d"]))
    elif method == "B":
        t = time.time()
        disc = selection.Discretizer.fit(prep["Xtr_imp"], cont, cat)
        Ztr = disc.transform(prep["Xtr_imp"])
        selected, _ = selection.mrmr_mid(Ztr, prep["ytr"], config.K_SELECT)
        sel_t = time.time() - t
    elif method == "C":
        t = time.time()
        disc = selection.Discretizer.fit(prep["Xtr_imp"], cont, cat)
        Ztr = disc.transform(prep["Xtr_imp"])
        rng = np.random.default_rng(config.selector_seed(seed, fold))
        selected, _, _ = selection.ga_gk_select(Ztr, prep["ytr"], rng)
        sel_t = time.time() - t
    Xtr = prep["Xtr"][:, selected]
    Xval = prep["Xval"][:, selected]
    Xte = prep["Xte"][:, selected]
    t = time.time()
    m = FuzzyFWE(seed=config.mix_seed(seed, fold), **config.MIX).fit(Xtr, prep["ytr"], Xval, prep["yval"])
    m.predict_score(Xval)
    m.predict_score(Xte)
    mix_t = time.time() - t
    return {"dataset": dataset, "method": method, "selected": selected,
            "data_time_s": round(t_data - t0, 3),
            "selector_time_s": round(sel_t, 3),
            "mix_time_s": round(mix_t, 3)}


def main():
    out = {}
    for ds in config.DATASETS:
        for m in config.METHODS:
            r = time_phases(ds, m)
            out[f"{ds}_{m}"] = r
            print(f"{ds:10s} {m}: data={r['data_time_s']:7.3f}s "
                  f"selector={r['selector_time_s']:7.3f}s mix={r['mix_time_s']:7.3f}s")
    with open(os.path.join(config.RESULTS, "timing.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("wrote results/timing.json")


if __name__ == "__main__":
    main()
