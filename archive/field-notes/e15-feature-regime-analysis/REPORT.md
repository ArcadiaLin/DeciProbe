# E15 总报告：不同数据特征下模型档位与 Thinking 策略的性能分布与交叉探索

本实验复用 E14 天然金标全量数据（`39,714` 条 × 6 档）、E12 SemCEB Scaled-D 跨基准数据（`32,100` 条 × DM 3 档），并在同款 A800 GPU 上补做两套严格控制变量的交叉实验（Suite C1 过滤长度压力测试 + Suite C2 Join 前缀缓存交叉扫描）。

## 五大核心交付文档

1. **[01_FEATURE_CHARACTERIZATION.md](01_FEATURE_CHARACTERIZATION.md)** — 四大类特征分布画像、跨数据集分布偏移、BH-FDR 相关性检验与 SemCEB 跨基准复现。
2. **[02_BINNING_REPORT.md](02_BINNING_REPORT.md)** — 全量单维 Q1–Q4 / 复杂度分桶性能、成本、ERR、Thinking Gain 与 Model Upgrade Gain 对比表。
3. **[03_CROSSOVER_ANALYSIS.md](03_CROSSOVER_ANALYSIS.md)** — Suite C1 & C2 控制变量 GPU 实测，严格区分成本收敛、质量收敛与真实物理交叉点 `L*(F)`。
4. **[04_PERFORMANCE_HEATMAPS.md](04_PERFORMANCE_HEATMAPS.md)** — 6 张高分辨率可视化图表与全部二维交叉分桶明细表。
5. **[05_FINDINGS_AND_REGIME_MAP.md](05_FINDINGS_AND_REGIME_MAP.md)** — 五大核心研究问题终极结论与各档位适用区域划分总表。

## 图表与原始数据表清单

- 图表目录：`figures/`（`fig1_single_dim_gains.png`, `fig2_heatmap_length_x_bm25.png`, `fig3_enron_failure_boundary.png`, `fig4_controlled_c1_filter_crossover.png`, `fig5_controlled_c2_join_crossover.png`, `fig6_kappa_crossover_curves.png`）
- 数据表：`features_e14.parquet`、`bin_definitions.json`、`single_dim_metrics.csv`、`single_dim_transitions.csv`、`two_dim_bins.csv`、`feature_correlations.csv`、`semceb_cross_validation.csv`、`controlled/c1_combined.csv`、`controlled/c2_combined.csv`、`crossover_summary.json`
