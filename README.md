# Adaptive Fuzzy Additive Ensemble & Probability Calibration for Imbalanced Credit Scoring

面向不平衡信用评分的自适应模糊加性集成模型（`A-FGAM-FWE` / `CA-FGAM-FWE`）与概率校准方法的核心代码与实验结果仓库。

## 目录结构

| 路径 | 内容 |
|---|---|
| `src_v2/` | 主实验核心源码：防泄漏训练折预处理（`data_v2.py`）、模糊逻辑/GAM基学习器与集成（`fuzzy_gam_v2.py` 等）、自适应复杂度与类别基组件、主实验与消融脚本 |
| `results_v3/` | 5 个公开数据集 × 21 个模型 × 125 个配对划分的完整审计结果：`runs.csv`（2,625 行）、`summary.json`、`integrity.json`、`ablations/`、`curves/`、`arms/`（`A_v3.pkl` / `B_v3.pkl`）及 `predictions/`（126 份测试折原始预测分数） |
| `calibration_m1/` | 事后概率校准实验产物（2,310 条记录，125 划分 + 45 共同划分）：`runs.csv`、`calibrators.json`、`full_125.csv`、`matched_45.csv`、`per_dataset.csv`、`paired.csv` |
| `paper_v4/scripts/` & `paper_v4/data/` | 数值派生脚本（`derive.py`）、表格/图表/阈值脚本（`make_numbers.py`、`make_tables.py`、`make_figures.py`、`make_thresholds.py`、`make_matched_ece.py`）与 35 项自动化数字审计脚本（`audit.py`） |
| `dim_reduction/` | 4 变量特征压缩对比实验代码（`mRMR-MID` vs `GA-Goodman-Kruskal λ`）与汇总结果 |
| `experiments.yaml` / `run_all.sh` / `run_post.sh` | 主实验配置文件与批量执行脚本 |

## 快速验证与数字审计

无需重跑全量模型训练，可直接在项目根目录使用已落盘结果与原始预测复核全部 35 项核心数字：

```powershell
$env:PYTHONPATH = "src_v2"
python paper_v4/scripts/audit.py
```

如需复核校准阈值分析或共同划分 ECE 对照表：

```powershell
python paper_v4/scripts/make_matched_ece.py
python paper_v4/scripts/make_thresholds.py
```

> 注：`paper_v4/scripts/derive.py` 中会调用 `src_v2/data_v2.py` 读取原始数据集以重新计算描述统计与 EPV 预算；其余指标审计脚本仅依赖本仓库内的 `results_v3/` 与 `calibration_m1/` 文件。

## 未纳入仓库的大文件与原始数据说明

为遵守 GitHub 单文件 100 MB 上限与第三方数据/文献版权规范，以下内容未包含在仓库中：

1. **超大中间归档**：`results_v3/main_gmsc_v3.pkl`（127.2 MB）、`results_v3/checkpoints/`（150.5 MB）及 `dim_reduction/results/*.pkl` 中间缓存。
2. **第三方原始数据集**：如需从头重跑全量训练或运行 `derive.py`，请自行获取五个公开信用数据集并按 `src_v2/data_v2.py` 中的 `PATHS` 映射放置：
   - `australian`: `data/australian.dat`
   - `default`: `data/uci_default/default of credit card clients.xls`
   - `lending`: `work/paper_repo/Dataset/loan_data.csv`
   - `chinese`: `work/paper_repo/Dataset/Chinese_imputed.csv`
   - `gmsc`: `work/gmsc_repo/Give me some credit/data/cs-training.csv`
3. **论文手稿与历史归档**：未发表论文 LaTeX 源码、编译 PDF、第三方文献及早期 `v1`/`v2` 遗留目录。
