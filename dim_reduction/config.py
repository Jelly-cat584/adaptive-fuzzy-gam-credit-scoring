"""配置：异构混合 Fuzzy-GAM-FWE(Mix) 的降维对比实验 (A/B/C)。

本文件是实验的唯一超参数与口径来源；报告正文必须与本文件逐字一致。
实验目标：回答“减少输入原始变量后，能否保留信用评分性能”，并检验
NEW_paper 的 GA–Goodman-Kruskal lambda 变量组合搜索能否迁移到本项目。

- A：全量原始变量 -> FuzzyFWE(base="mix")  (本轮对照)
- B：mRMR(MID) 选 4 个原始变量 -> 同一个 Mix
- C：GA–Goodman-Kruskal lambda 选 4 个原始变量 -> 同一个 Mix

三组共享数据、拆分、下游预处理、Mix 参数、采样与模型种子、阈值规则。
"""
from __future__ import annotations

import os

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXT = os.path.dirname(os.path.abspath(__file__))          # 本扩展目录
RESULTS = os.path.join(EXT, "results")
TASKS = os.path.join(RESULTS, "tasks")
SPLITS = os.path.join(RESULTS, "splits")
LOGS = os.path.join(EXT, "logs")
FIGURES = os.path.join(EXT, "figures")
REPORT = os.path.join(EXT, "report")

# 让 src_v2 旧代码里的 fuzzy_lib / models 可被 import（只复用其模型/模糊例程，不改写）
SRC_V2 = os.path.join(PROJ, "src_v2")

# ---------------------------------------------------------------------------
# 数据集 / 实验网格
# ---------------------------------------------------------------------------
DATASETS = ["australian", "lending", "chinese", "default", "gmsc"]
SEEDS = list(range(5))
FOLDS = list(range(5))
N_FOLDS = 5
METHODS = ["A", "B", "C"]          # A 全量 / B mRMR / C GA-GK-lambda

# ---------------------------------------------------------------------------
# 第一次成果的基线：FuzzyFWE(base="mix")
# 与 src/run_mix.py 完全一致（以实际代码为准）
# ---------------------------------------------------------------------------
MIX = dict(
    base="mix",                    # 线性与加性各半 (si 偶->linear, 奇->gam)
    k=10,
    epochs=400,
    lam_grid=(0.3, 1.0, 3.0, 10.0, 30.0),   # 平滑参数候选
    m=0.2, a_left=0.5, a_right=0.5, low=0.01, high=1.0,
    lr=0.05, n_knots=5, tau_w=0.5,
)


def mix_seed(seed: int, fold: int) -> int:
    """Mix 的模型/采样种子：seed*10+fold（与 run_mix.py 一致）。"""
    return seed * 10 + fold


# ---------------------------------------------------------------------------
# 特征选择（B / C 共享字段类型字典）
# ---------------------------------------------------------------------------
K_SELECT = 4                       # B/C 各选 4 个原始变量
N_BINS = 5                         # 连续变量在选择器内按训练折分位数离散化的箱数

# 选择器随机种子（用于 GA 初始化/交叉/变异；mRMR 本身确定性）
def selector_seed(seed: int, fold: int) -> int:
    return seed * 100 + fold


# GA–Goodman-Kruskal lambda (NEW_paper 第 3 节，Eqs. 3–9)
GA = dict(
    d=K_SELECT,                    # 每个候选集合的字段数 (Eq. 3: |J|=d)
    B=20,                          # 种群大小（候选集合数，paper Table 3: B=20）
    max_generations=50,            # 最大代数（搜索预算上限；paper 用 100，这里收紧）
    tol=0.005,                     # 精英半区 lambda 稳定阈值（paper: <0.005）
    crossover="index_shuffle",     # paper Table 3 选用 index shuffle
    elite_frac=0.5,                # 排序前一半做交叉 (Eq. 8)，后一半做变异 (Eq. 9)
)
# 搜索预算 = GA["B"] * GA["max_generations"] 次 lambda 评估（每代评估一次新种群）

# 阈值规则：验证集上在 0.20..0.80 步长 0.05 的网格里选 MCC 最优 tau*（与 models.py 一致）
TAU_GRID = (0.20, 0.80, 0.05)

# 稀有联合类别阈值（用于检查 lambda 是否来自过稀列联表）
RARE_CELL_MIN = 5


# ---------------------------------------------------------------------------
# 字段类型字典（连续 / 类别）。两种选择器共享。
# 约定：连续变量仅在选择器内部按训练折分位数离散化(N_BINS)；类别变量保留类别含义。
# 索引按各数据集 data.load_raw 返回的列顺序（0 起）。
# ---------------------------------------------------------------------------
FEATURE_TYPES = {
    # Statlog Australian (14 列 A1..A14)。A2/A3/A7/A10/A13/A14 连续，其余为类别/二值。
    "australian": {
        "continuous": [1, 2, 6, 9, 12, 13],
        "categorical": [0, 3, 4, 5, 7, 8, 10, 11],
    },
    # Lending Club loan_data.csv（12 列，purpose 已被上游丢弃）。仅 credit.policy 为类别。
    "lending": {
        "continuous": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
        "categorical": [0],
    },
    # Chinese Personal Loan（30 列，Chinese_imputed.csv）。
    "chinese": {
        "continuous": [0, 2, 3, 9, 11, 12, 16, 17, 28, 29],
        "categorical": [1, 4, 5, 6, 7, 8, 10, 13, 14, 15, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27],
    },
    # Default of Credit Card Clients（23 列）。PAY_* 与 SEX/EDUCATION/MARRIAGE 为类别。
    "default": {
        "continuous": [0, 4, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22],
        "categorical": [1, 2, 3, 5, 6, 7, 8, 9, 10],
    },
    # Give Me Some Credit（10 列）。全部为数值型，计数型变量按连续处理（分位数离散化）。
    "gmsc": {
        "continuous": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        "categorical": [],
    },
}


def feature_type_index(name: str):
    """返回 (continuous_idx, categorical_idx) 两个整数列表。"""
    ft = FEATURE_TYPES[name]
    return list(ft["continuous"]), list(ft["categorical"])
