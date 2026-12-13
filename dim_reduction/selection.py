"""特征选择器：mRMR(MID) 与 GA–Goodman-Kruskal lambda。

两选择器共享同一字段类型字典（config.FEATURE_TYPES）与同一离散化规则：
- 连续变量：仅在选择器内部按训练折分位数离散化为 N_BINS 箱（分位数去重，边界提前固定）；
- 类别变量：保留类别含义（训练折 factorize，验证/测试未见类别记 -1）。
送入 Mix 的是入选字段按原模型处理（标准化）后的数值，选择器只决定入选字段名。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config


# ---------------------------------------------------------------------------
# 离散化
# ---------------------------------------------------------------------------
class Discretizer:
    def __init__(self):
        self.mode = []     # 'cont' / 'cat' per feature (in the SELECTED column order)
        self.edges = []    # for cont: interior quantile edges
        self.cats = []     # for cat: np.array of unique train categories

    @classmethod
    def fit(cls, X, continuous_idx, categorical_idx, n_bins=config.N_BINS):
        d = X.shape[1]
        disc = cls()
        for j in range(d):
            if j in categorical_idx:
                disc.mode.append("cat")
                disc.cats.append(np.unique(X[:, j]))
                disc.edges.append(None)
            else:
                disc.mode.append("cont")
                # 分位数边界去重；退化（唯一值过少）则空边界
                edges = np.unique(np.quantile(
                    X[:, j], np.linspace(0.0, 1.0, n_bins + 1)[1:-1]))
                disc.edges.append(edges)
                disc.cats.append(None)
        return disc

    def transform(self, X):
        X = np.asarray(X, float)
        n, d = X.shape
        out = np.empty((n, d), dtype=np.int64)
        for j in range(d):
            if self.mode[j] == "cat":
                c = pd.Categorical(X[:, j], categories=self.cats[j])
                out[:, j] = c.codes.astype(np.int64)   # unseen -> -1
            else:
                edges = self.edges[j]
                if len(edges) == 0:
                    out[:, j] = 0
                else:
                    out[:, j] = np.digitize(X[:, j], edges).astype(np.int64)
        return out


# ---------------------------------------------------------------------------
# 互信息（离散，直接由列联表计算，确定性）
# ---------------------------------------------------------------------------
def mi_discrete(a, b):
    a = np.asarray(a).reshape(-1)
    b = np.asarray(b).reshape(-1)
    _, a = np.unique(a, return_inverse=True)
    _, b = np.unique(b, return_inverse=True)
    n = len(a)
    n_a = int(a.max()) + 1
    n_b = int(b.max()) + 1
    joint = np.bincount(a * n_b + b, minlength=n_a * n_b).reshape(n_a, n_b).astype(float)
    p_ab = joint / n
    p_a = p_ab.sum(axis=1, keepdims=True)
    p_b = p_ab.sum(axis=0, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(p_ab > 0, p_ab / (p_a * p_b), 1.0)
    return float(np.sum(p_ab * np.log2(ratio)))


# ---------------------------------------------------------------------------
# Goodman–Kruskal lambda（有方向，NEW_paper Eqs. 5–7）
# ---------------------------------------------------------------------------
def gk_lambda(z, y):
    """lambda(Y|Z) = (eps_marginal - eps_conditional) / eps_marginal。

    z: 联合类别编码（1D 整数）；y: 0/1 标签。
    eps_marginal  = N - max(n0, n1)                          (Eq. 6)
    eps_conditional = sum_k (n_k - max(n_{0|k}, n_{1|k}))    (Eq. 7)
    返回 (lam, info)。
    """
    z = np.asarray(z).reshape(-1)
    y = np.asarray(y).reshape(-1).astype(int)
    N = len(y)
    n1 = int(np.sum(y == 1))
    n0 = N - n1
    eps_marginal = N - max(n0, n1)
    if eps_marginal == 0:
        # 单类目标：分母为 0，lambda 无定义，按 0 处理
        return 0.0, dict(eps_marginal=0, eps_conditional=0, n_cats=len(np.unique(z)),
                         n=N, n0=n0, n1=n1, sum_max=max(n0, n1))
    cats, inv = np.unique(z, return_inverse=True)
    cnt1 = np.bincount(inv, weights=(y == 1).astype(float))
    cnt0 = np.bincount(inv, weights=(y == 0).astype(float))
    sum_max = float(np.sum(np.maximum(cnt0, cnt1)))
    eps_conditional = N - sum_max
    lam = (eps_marginal - eps_conditional) / eps_marginal
    info = dict(eps_marginal=float(eps_marginal), eps_conditional=float(eps_conditional),
                n_cats=int(len(cats)), n=N, n0=int(n0), n1=int(n1), sum_max=sum_max)
    return float(lam), info


def _ravel(Z, dims):
    Zs = np.asarray(Z, dtype=np.int64) + 1  # -1 -> 0
    Zs = np.minimum(Zs, np.asarray(dims, dtype=np.int64) - 1)
    return np.ravel_multi_index(Zs.T, dims)


def _dims(Z):
    Zs = np.asarray(Z, dtype=np.int64) + 1
    return tuple(int(Zs[:, j].max()) + 1 for j in range(Zs.shape[1]))


# ---------------------------------------------------------------------------
# mRMR (MID)
# ---------------------------------------------------------------------------
def mrmr_mid(Z, y, k=config.K_SELECT):
    """Peng/Long/Ding (2005) 的 MID 贪心准则。

    第 1 步取与标签互信息最高者；随后每步最大化
        score(j) = MI(y; Z_j) - mean_{i in S} MI(Z_j; Z_i)。
    并列处理：按分数降序，分数相同取特征索引较小者（确定性）。
    返回 (selected_indices, steps)。
    """
    p = Z.shape[1]
    rel = [mi_discrete(y, Z[:, j]) for j in range(p)]
    selected = []
    remaining = set(range(p))
    steps = []
    for t in range(k):
        best_j, best_score, best_red = None, -np.inf, 0.0
        for j in sorted(remaining):
            if t == 0:
                red = 0.0
            else:
                red = float(np.mean([mi_discrete(Z[:, j], Z[:, i]) for i in selected]))
            score = rel[j] - red
            if score > best_score + 1e-12:   # 严格更优才替换 => 并列取较小索引
                best_j, best_score, best_red = j, score, red
        selected.append(best_j)
        remaining.remove(best_j)
        steps.append(dict(step=t + 1, feature=int(best_j), relevance=float(rel[best_j]),
                          redundancy=float(best_red), score=float(best_score)))
    return selected, steps


# ---------------------------------------------------------------------------
# GA–Goodman-Kruskal lambda（NEW_paper 第 3 节 Eqs. 3–9）
# ---------------------------------------------------------------------------
def _init_population(p, d, B, rng):
    pop = []
    all_idx = np.arange(p)
    for _ in range(B):
        pop.append(tuple(sorted(int(x) for x in rng.choice(all_idx, size=d, replace=False))))
    return pop


def _index_shuffle_crossover(p1, p2, rng):
    """index shuffle：去掉共有索引，打乱余下索引后重新分配，再插回共有索引。"""
    s1, s2 = set(p1), set(p2)
    shared = sorted(s1 & s2)
    rem1 = sorted(s1 - s2)
    rem2 = sorted(s2 - s1)
    pool = rem1 + rem2
    pool = list(rng.permutation(pool))
    half = len(rem1)
    c1 = tuple(sorted(int(x) for x in shared + pool[:half]))
    c2 = tuple(sorted(int(x) for x in shared + pool[half:]))
    return c1, c2


def _mutate(subset, p, rng):
    """单个索引替换变异：随机选一个位置换成一个不在子集内的随机新索引。"""
    s = list(subset)
    pos = int(rng.integers(0, len(s)))
    others = [i for i in range(p) if i not in set(s)]
    s[pos] = int(others[rng.integers(0, len(others))])
    return tuple(sorted(int(x) for x in s))


def ga_gk_select(Z, y, rng, d=config.GA["d"], B=config.GA["B"],
                 max_generations=config.GA["max_generations"],
                 tol=config.GA["tol"]):
    """返回 (selected_indices, best_lambda, meta)。"""
    p = Z.shape[1]
    if p < d:
        raise ValueError(f"n_features {p} < d {d}")

    def fit(subset):
        Zd = Z[:, list(subset)]
        z = _ravel(Zd, _dims(Zd))
        lam, info = gk_lambda(z, y)
        return lam, info

    population = _init_population(p, d, B, rng)
    # 评估当前种群
    evals = {s: fit(s) for s in population}
    best_overall = max(population, key=lambda s: (evals[s][0], _neg_key(s)))
    best_overall_lam = evals[best_overall][0]
    best_overall_info = evals[best_overall][1]
    gen = 0
    prev_top = None
    for gen in range(1, max_generations + 1):
        ranked = sorted(population, key=lambda s: (evals[s][0], _neg_key(s)), reverse=True)
        top_half_lams = sorted([evals[s][0] for s in ranked[:B // 2]])
        if prev_top is not None:
            diff = max(abs(a - b) for a, b in zip(top_half_lams, prev_top))
            if diff < tol:
                break
        prev_top = top_half_lams
        elite = ranked[:B // 2]
        bottom = ranked[B // 2:]
        # crossover：elite 两两配对 -> 每对 2 个孩子
        children = []
        for i in range(0, len(elite) - 1, 2):
            children.extend(_index_shuffle_crossover(elite[i], elite[i + 1], rng))
        # mutation：bottom 每个子集变异
        mutants = [_mutate(s, p, rng) for s in bottom]
        population = (children + mutants)[:B]
        # 评估新种群（只评估未评估过的子集）
        new_evals = {}
        for s in population:
            new_evals[s] = evals.get(s) or fit(s)
        evals = new_evals
        # 记录全局最优
        cur_best = max(population, key=lambda s: (evals[s][0], _neg_key(s)))
        if evals[cur_best][0] > best_overall_lam + 1e-12:
            best_overall = cur_best
            best_overall_lam = evals[cur_best][0]
            best_overall_info = evals[cur_best][1]

    best = max(population, key=lambda s: (evals[s][0], _neg_key(s)))
    if best_overall_lam >= evals[best][0]:
        best = best_overall
        lam, info = best_overall_lam, best_overall_info
    else:
        lam, info = evals[best]
    meta = dict(generations=gen, d=d, B=B, max_generations=max_generations,
                tol=tol, crossover=config.GA["crossover"],
                best_lambda=lam, n_cats=info["n_cats"], n=info["n"],
                eps_marginal=info["eps_marginal"], eps_conditional=info["eps_conditional"])
    return list(best), lam, meta


def _neg_key(s):
    return tuple(-x for x in s)
