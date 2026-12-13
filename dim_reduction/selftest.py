"""自检：λ 手算、mRMR、GA，以及 A 组 australian seed0/fold0 与历史 pkl 逐位对照。"""
from __future__ import annotations

import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import config
import selection


def test_gk_lambda_hand():
    # 2x2 表: Y=0|Z=0:40, Y=0|Z=1:10, Y=1|Z=0:10, Y=1|Z=1:40
    y = np.array([0] * 40 + [0] * 10 + [1] * 10 + [1] * 40)
    z = np.array([0] * 40 + [1] * 10 + [0] * 10 + [1] * 40)
    lam, info = selection.gk_lambda(z, y)
    expect = 0.6
    print(f"[lambda] hand: N=100 eps_marginal={info['eps_marginal']} "
          f"eps_cond={info['eps_conditional']} lam={lam:.6f} expect={expect}")
    assert abs(lam - expect) < 1e-9, lam

    # 独立表 -> lambda 0
    y2 = np.array([0] * 50 + [1] * 50)
    z2 = np.array([0] * 25 + [1] * 25 + [0] * 25 + [1] * 25)
    lam2, _ = selection.gk_lambda(z2, y2)
    print(f"[lambda] independent lam={lam2:.6f} expect=0")
    assert abs(lam2) < 1e-9

    # 完美预测 -> lambda 1
    y3 = np.array([0] * 50 + [1] * 50)
    z3 = np.array([0] * 50 + [1] * 50)
    lam3, _ = selection.gk_lambda(z3, y3)
    print(f"[lambda] perfect lam={lam3:.6f} expect=1")
    assert abs(lam3 - 1.0) < 1e-9

    # 方向性：lambda(Y|Z) 与 lambda(Z|Y) 不同（有方向）。
    # 经典 3x3 例（Goodman-Kruskal 教材例）：
    #       Z=1  Z=2  Z=3 | total
    #   Y=1 70   10   10  | 90
    #   Y=2 10   70   10  | 90
    #   tot 80   80   20  | 180
    # 手算：lambda(Y|Z)=(90-30)/90=0.6667；lambda(Z|Y)=(100-40)/100=0.6000。
    def _gk_general(target, feat):
        cats, inv = np.unique(feat, return_inverse=True)
        rows = np.unique(target)
        n = len(target)
        n_rows = {r: int(np.sum(target == r)) for r in rows}
        eps_marg = n - max(n_rows.values())
        eps_cond = 0.0
        for k in range(len(cats)):
            col = target[inv == k]
            if len(col) == 0:
                continue
            cnt = {r: int(np.sum(col == r)) for r in rows}
            eps_cond += len(col) - max(cnt.values())
        return (eps_marg - eps_cond) / eps_marg
    y4 = np.array([1] * 70 + [1] * 10 + [1] * 10 +
                  [2] * 10 + [2] * 70 + [2] * 10)
    z4 = np.array([1] * 70 + [2] * 10 + [3] * 10 +
                  [1] * 10 + [2] * 70 + [3] * 10)
    lam_yz = _gk_general(y4, z4)
    lam_zy = _gk_general(z4, y4)
    print(f"[lambda] direction lam(Y|Z)={lam_yz:.4f} lam(Z|Y)={lam_zy:.4f} (asymmetric)")
    assert abs(lam_yz - 0.6666667) < 1e-6
    assert abs(lam_zy - 0.6) < 1e-6
    print("[lambda] OK")


def test_mrmr():
    rng = np.random.default_rng(0)
    n = 2000
    # x0 强相关 y，x1 弱相关，x2 是 x0 的冗余副本
    x0 = rng.normal(0, 1, n)
    y = (1 / (1 + np.exp(-3 * x0)) > rng.random(n)).astype(int)
    x1 = rng.normal(0, 1, n)
    x2 = x0 + rng.normal(0, 0.05, n)
    Z = np.column_stack([x0, x1, x2])
    disc = selection.Discretizer.fit(Z, continuous_idx=[0, 1, 2], categorical_idx=[])
    Zd = disc.transform(Z)
    sel, steps = selection.mrmr_mid(Zd, y, k=2)
    print("[mrmr] selected", sel, "steps", steps)
    # x0 应首选；x2(冗余) 因与 x0 高互信息被惩罚，x1 更可能入选
    assert sel[0] == 0, f"first should be x0, got {sel}"
    print("[mrmr] OK")


def test_ga():
    rng = np.random.default_rng(0)
    n = 3000
    p = 8
    X = rng.normal(0, 1, (n, p))
    y = (1 / (1 + np.exp(-(2 * X[:, 0] + 2 * X[:, 3]))) > rng.random(n)).astype(int)
    disc = selection.Discretizer.fit(X, continuous_idx=list(range(p)), categorical_idx=[])
    Z = disc.transform(X)
    sel, lam, meta = selection.ga_gk_select(Z, y, np.random.default_rng(1))
    print("[ga] selected", sel, "best_lambda", round(lam, 4), "gens", meta["generations"])
    assert len(set(sel)) == 4
    assert 0.0 <= lam <= 1.0
    print("[ga] OK")


def test_smoke_a_matches_history():
    import data
    import run
    from models import FuzzyFWE
    # 历史 pkl 的 australian seed0 fold0
    with open(os.path.join(config.PROJ, "results", "main_mix.pkl"), "rb") as f:
        hist = pickle.load(f)
    h = [r for r in hist if r["dataset"] == "australian" and r["seed"] == 0 and r["fold"] == 0][0]
    hist_mix = h["Mix"]
    print("[smoke] historical australian s0 f0: AUC=%.6f F1=%.6f MCC=%.6f tau=%.3f gam_lam=%s"
          % (hist_mix["AUC"], hist_mix["F1"], hist_mix["MCC"], hist_mix["tau"], h["gam_lam"]))

    # 直接重算（落盘到 results/tasks），再从落盘文件读取比较
    run.run_one("australian", 0, 0, "A")
    with open(run._task_path("australian", 0, 0, "A"), "rb") as f:
        t = pickle.load(f)
    print("[smoke] new A australian s0 f0: AUC=%.6f F1=%.6f MCC=%.6f tau=%.3f lam=%.3f"
          % (t["test"]["auc"], t["test"]["at_tau"]["f1"], t["test"]["at_tau"]["mcc"],
             t["tau"], t["lambda_selected"]))
    assert abs(t["test"]["auc"] - hist_mix["AUC"]) < 1e-6
    assert abs(t["test"]["at_tau"]["f1"] - hist_mix["F1"]) < 1e-6
    assert abs(t["test"]["at_tau"]["mcc"] - hist_mix["MCC"]) < 1e-6
    assert abs(t["tau"] - hist_mix["tau"]) < 1e-9
    print("[smoke] A australian matches historical main_mix.pkl (exact)")


if __name__ == "__main__":
    test_gk_lambda_hand()
    test_mrmr()
    test_ga()
    test_smoke_a_matches_history()
    print("ALL SELFCHECKS PASSED")
