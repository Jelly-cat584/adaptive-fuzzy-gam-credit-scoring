# 降维对比实验（A / B / C）—— 独立扩展目录

本目录是「异构混合 Fuzzy-GAM-FWE(Mix) 输入降维对比」实验的独立扩展目录，
不改动 `src_v2/`、`results_v2/` 等 v2 主实验成果，也不改动首版 `src/`、`results/`。

## 一、实验问题

以第一次成果的基线 `FuzzyFWE(base="mix")` 为主干，回答：**减少输入原始变量后能否保留信用评分性能**，
并检验 NEW_paper 的 GA–Goodman-Kruskal λ 变量组合搜索能否迁移到本项目。

- **A**：全量原始变量 → Mix（本轮对照）
- **B**：mRMR(MID) 选 4 个原始变量 → 同一个 Mix
- **C**：GA–Goodman-Kruskal λ 选 4 个原始变量 → 同一个 Mix

三组共享数据、拆分、下游预处理、Mix 参数、采样与模型种子、阈值规则。
**迁移的仅是选择器，最终预测由 Mix 完成。**

## 二、基线（以实际代码为准）

`FuzzyFWE(base="mix")`：`k=10`（线性与加性各半），`seed = seed*10 + fold`，
`epochs=400`，平滑参数候选 `(0.3, 1, 3, 10, 30)`。其余为 `src/models.py` 的默认值
（`m=0.2, a_left=0.5, a_right=0.5, low=0.01, high=1.0, lr=0.05, n_knots=5, tau_w=0.5`）。

历史 `results/main_mix.pkl` 的 125 条记录摘要（$\tau^*$ 阈值下的 AUC / F1 / MCC 均值）：

| 数据集 | AUC | F1 | MCC |
|---|---|---|---|
| australian | 0.9313 | 0.8492 | 0.7257 |
| lending | 0.6571 | 0.2864 | 0.1446 |
| chinese | 0.8585 | 0.5532 | 0.4675 |
| default | 0.7444 | 0.4885 | 0.3921 |
| gmsc | 0.8395 | 0.3712 | 0.3332 |

（历史 pkl 只存汇总指标、无逐样本分数，且用全数据列均值填补；本轮在扩展目录重新生成
与 B/C 同协议的 A 组结果，改用训练折估计填补值并保存逐样本分数。二者差异来源已注明。）

## 三、可复现命令

```bash
cd D:/AI/clawsgo/project-20261206-1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=D:/vision_comda/python.exe   # 默认 python 无科学包，必须用它

# 自检（λ 手算、mRMR、GA、A 组 australian 与历史逐位对照）
$PY dim_reduction/selftest.py

# 三组各 125 任务（逐任务原子落盘；重启自动跳过已完成且配置指纹一致的任务）
$PY -u dim_reduction/run.py --method A --jobs 8 > dim_reduction/logs/run_A.log 2>&1
$PY -u dim_reduction/run.py --method B --jobs 8 > dim_reduction/logs/run_B.log 2>&1
$PY -u dim_reduction/run.py --method C --jobs 8 > dim_reduction/logs/run_C.log 2>&1

# 后处理与报告
$PY dim_reduction/analysis.py          # 生成逐折结果 + 主表 + 特征表 + 图 + summary.json
$PY dim_reduction/measure_timing.py    # 生成筛选耗时 / Mix 拟合耗时
$PY dim_reduction/build_report.py      # 生成 report/main.tex 并用 tectonic 编译 PDF
```

## 四、目录结构

```
dim_reduction/
  config.py            # 超参数与字段类型字典（唯一口径来源）
  data.py              # 训练折填补的数据加载 + 8:1:1 分层拆分 + 样本索引/哈希
  selection.py         # 离散化、互信息、mRMR(MID)、Goodman-Kruskal λ、GA 选择器
  run.py               # A/B/C 主运行器（逐任务原子落盘 + 断点续跑）
  selftest.py          # 自检（λ 手算、mRMR、GA、A 组与历史逐位对照）
  analysis.py          # 后处理：逐折/主表/特征表/图/summary.json
  measure_timing.py    # 筛选耗时 / Mix 拟合耗时
  build_report.py      # 中文报告 LaTeX + PDF 编译
  results/tasks/       # 每个 (dataset,seed,fold,method) 一个 pkl（断点）
  results/splits/      # 每 (dataset,seed) 的 5 折样本索引
  results/summary.json # 全部汇总数字（报告唯一来源）
  results/per_fold.csv # 逐折结果
  tables/              # main_table.csv / diff_table.csv / feature_table.csv / feature_summary.csv
  figures/             # fig_selection_frequency.png
  report/main.pdf      # 中文组会报告
```

## 五、关键口径

- **拆分**：`StratifiedKFold(5, shuffle, seed)` 取 4/5 训练，余 1/5 分层对半分验证/测试，即 8:1:1。
- **缺失填补**：切分后仅用训练折列均值估计填补值，再应用到验证/测试；对上游已填补的
  `lending/loan_data.csv`、`chinese/Chinese_imputed.csv`（0 缺失）退化为恒等。
- **字段类型字典**：见 `config.FEATURE_TYPES`；连续变量按训练折分位数离散化 5 箱，
  类别变量保留类别含义（factorize，未见类别记 -1）。
- **mRMR(MID)**：第 1 步取与标签互信息最高者，随后每步最大化
  `MI(y; x_j) − mean_{i∈S} MI(x_j; x_i)`；并列取较小特征索引。
- **GA–GK λ**：`λ(Y|Z)=(E0−Econd)/E0`；`d=4, B=20, max_generations=50, tol=0.005`，
  index-shuffle 交叉 + 单索引替换变异，排序前一半交叉、后一半变异；选择器种子 `seed*100+fold`。
- **阈值规则**：验证集在 `0.20..0.80` 步长 0.05 网格选 MCC 最优 $\tau^*$；0.5 与 $\tau^*$ 双阈值均报告。

## 六、验收要点

- 三组各有 125 个唯一任务键 `(dataset, seed, fold, method)`，可按 `(dataset, seed, fold)` 一一配对。
- 所有表中数字均可从 `results/per_fold.csv` 重新生成。
- 报告正文数字来自 `results/summary.json`，无硬编码实验数字。

## 七、已知现象（如实记录）

- **chinese 的 mRMR 会反复选中常数特征 `policy_code`**（nunique=1，互信息为 0）。
  这是 MID 准则在“强制选满 k=4”时的正确行为：选完 `early_return_amount`、`interest` 后，
  其余所有变量的 `MI(y;x)−mean MI(x;S)` 均为负（冗余超过相关性），于是 mRMR 用“最无害”
  （得分最接近 0）的变量填满剩余名额，其中包括零信息的 `policy_code`。这说明 chinese 的
  有效信息变量数 < 4；该常数特征在 Mix 的样条基中被 `std<1e-10` 自动丢弃，等价于 B 实际只用 3 个变量。

