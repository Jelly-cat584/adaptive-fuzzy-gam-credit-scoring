# 第四版 · 自适应模糊加性集成与概率校准

2026-12-12 精修订。匿名稿共 39 页，包含 20 幅图和 24 张表。页码对应本次编译。

[成稿](build/main.pdf) · [排版 AI 指令](排版与出稿指令.txt) · [主文件](main.tex) · [数据审计](数字审计清单.md)

## 重点阅读

| 页码 | 证据 | 用途 |
|---|---|---|
| 13 | 表 4–5 | 总体排序、固定阈值表现及 25 块配对检验 |
| 14–15 | 表 6–8、图 3–4 | 一次只改变阈值规则，解释 GMSC 的名次变化 |
| 16–18 | 表 9–10、图 5–7 | 校准方法及校准前后误差变化 |
| 19 | 表 11–12、图 8 | 同条件模型比较、跨数据集排名和逐划分胜次 |
| 20–21 | 表 13–14、图 9–11 | 结构选择、EPV 预算与非线性收益保留 |
| 27–36 | 附录 | 完整数据集结果、补充图、审计与复现说明 |

## 出稿

在本目录用 PowerShell 执行。仅编译需要 Tectonic 和可用的 TeX 依赖缓存，首次可能联网。无需训练或安装 Python。

```powershell
.\build.ps1
```

如需直接调用编译器，先确保 build 目录存在。

```powershell
New-Item -ItemType Directory -Force -Path build | Out-Null
tectonic -X compile main.tex --outdir build --keep-logs
```

## 重建第 19 页表 12

在 paper_v4 目录执行以下命令。优先读取同级 calibration_m1/runs.csv，独立排版包则使用内附的 [共同划分记录](data/common_ece.csv)。该表仅需 Python 标准库。脚本同时生成 [按模型与数据集汇总的 ECE 和配对次数](data/matched_ece.csv)。

~~~powershell
& 'D:\vision_comda\python.exe' -B -X utf8 scripts/make_matched_ece.py
.\build.ps1
~~~

## 重建阈值对照

排版包包含同级的 `results_v3/runs.csv`，保留原目录结构即可。指定含 NumPy、pandas 和 Matplotlib 的 Python。

```powershell
.\build.ps1 -RefreshThresholds -Python 'D:\vision_comda\python.exe'
```

`scripts/make_thresholds.py` 从 2,625 条模型记录中提取同一测试折的 F1、MCC。统一固定取 05 列，统一选阈值取 tau 列，混合仅对模糊族取 tau 列。选择规则见 `sec_thresholds.tex`。输出包括 [378 条汇总](data/thresholds.csv)、三张表、两组矢量图及 `threshold_numbers.tex`。按均值降序，以 12 位小数处理并列。

## 完整工程复核

仅在完整工程的副本上执行。部分旧版脚本会覆盖精修版表格的版式，单纯出稿直接运行 build.ps1。排版包没有训练集、逐样本预测、模型权重和完整校准档案，以下命令需要完整项目。旧图重绘还需本机中文字体及原有科学计算环境。

```powershell
$env:PYTHONPATH = '..\src_v2'
$py = 'D:\vision_comda\python.exe'
foreach ($step in 'derive','make_numbers','make_tables','make_matched_ece','make_figures','make_thresholds','audit','check_refs') {
    & $py -B -X utf8 "scripts/$step.py"
    if ($LASTEXITCODE -ne 0) { throw $step }
}
.\build.ps1
```

## 交付核对

- 模型归属。V3B 对应 A-FGAM-FWE，CA-FGAM-FWE 为其 Platt 校准版。固定阈值下两项第一属于 FS-FGAM-FWE。
- 可比性。第一版混合规则仅复用决策方式，未复现原论文或第一版训练过程。
- 数字。主实验 125 个划分，统一校准的横向比较覆盖 45 个共同划分并按数据集等权。35 项原始审计与 378 条阈值汇总分别核对。
- 推断。校准前后差异与同条件模型比较分开。表 5 的 Wilcoxon 单位为 25 块，补算行使用未校正值，末行使用 Holm 校正值。两端区间取自同一次重采样。
- 版面。已复核图表标签及成稿页面。Tectonic 环境会提示字体配置、algorithm.sty 的编码和一处参考文献行间距警告，成稿未检出缺字、未定义引用或内容越界。
