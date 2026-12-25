# 01. Feature Characterization：不同数据特征如何影响模型档位与 Thinking 策略

> **主样本池**：复用 E14 全部有标天然金标样本 `N = 39,714` 条（6 任务 / 5 数据集；分桶边界严格仅依据可观测输入特征确定，零标签泄露）；另附 E12 SemCEB `32,100` 条 DM 三档跨基准验证。

## 一、四大类可观测特征分布画像（按任务）

| 任务 | 算子 | 样本量 `n` | 正例率 | 输入 Token (中位 / P95) | BM25 (中位 / IQR) | TF-IDF (中位) | 句长标准差 (中位) | 否定/转折≥2 占比 | 多条件占比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `movie_positive` | filter | 10,000 | 65.8% | 246 / 268 | 0.00 / 0.00 | 0.000 | 0.0 | 15.8% | 0.0% |
| `fever_supports` | filter | 13,332 | 50.0% | 284 / 355 | 27.51 / 15.73 | 0.508 | 9.5 | 1.5% | 33.9% |
| `enron_entity` | filter | 1,000 | 7.9% | 941 / 3868 | 0.09 / 0.01 | 0.017 | 5.5 | 46.9% | 0.0% |
| `enron_pipeline` | filter | 1,000 | 5.0% | 960 / 3887 | 0.09 / 0.01 | 0.017 | 5.5 | 46.9% | 100.0% |
| `rotowire_points20` | join | 4,354 | 35.9% | 709 / 1008 | 7.01 / 2.64 | 0.097 | 8.8 | 90.1% | 100.0% |
| `esci_exact` | join | 10,028 | 44.9% | 584 / 1080 | 12.91 / 12.82 | 0.178 | 7.6 | 40.4% | 82.0% |

## 二、跨数据集长度分布偏移警示（为何不能仅凭全局长度分桶下结论）

| 全局输入 Token 桶 | `movie_positive` | `fever_supports` | `enron_entity` | `enron_pipeline` | `rotowire_points20` | `esci_exact` |
|---|---:|---:|---:|---:|---:|---:|
| `<300` | 51.1% | 48.9% | 0.0% | 0.0% | 0.0% | 0.0% |
| `300-599` | 0.0% | 35.9% | 1.5% | 1.4% | 10.8% | 50.4% |
| `600-999` | 0.0% | 0.2% | 5.0% | 5.1% | 38.9% | 50.8% |
| `1000-1999` | 0.0% | 0.1% | 17.7% | 18.2% | 13.9% | 50.1% |
| `2000+` | 0.0% | 0.0% | 49.2% | 49.8% | 0.0% | 1.0% |

> **方法学警示**：`<300 tok` 桶由 Movie+FEVER 主导（100%），`300-599 tok` 由 ESCI (50.4%) + FEVER (35.9%) 主导，`600-999 tok` 由 ESCI (50.8%) + Rotowire (38.9%) 主导，`2000+ tok` 由 Enron (99.0%) 主导。因此一切跨特征结论必须**同时在单任务内分桶验证**，并由 **Suite C1/C2 控制变量 GPU 实验**做因果确认（见 `03_CROSSOVER_ANALYSIS.md`）。

## 三、显著可观测特征与升级收益的 Spearman 相关性（BH-FDR `q < 0.05`，按目标分列前 10）

| 目标变量 | 任务 | 可观测特征 | 样本 `n` | Spearman `r` | BH-FDR `q` | 解读 |
|---|---|---|---:|---:|---:|---|
| `gain_off_to_low` | `enron_pipeline` | `entity_name_overlap` | 1,000 | +0.1301 | 3.13e-04 | 高值区更需要高档/思考 |
| `gain_off_to_low` | `rotowire_points20` | `entity_name_overlap` | 4,354 | -0.0904 | 5.39e-08 | 低值区更需要高档/思考 |
| `gain_off_to_low` | `enron_entity` | `entity_name_overlap` | 1,000 | +0.0847 | 2.80e-02 | 高值区更需要高档/思考 |
| `gain_off_to_low` | `rotowire_points20` | `tfidf_cos` | 4,354 | -0.0478 | 7.86e-03 | 低值区更需要高档/思考 |
| `gain_off_to_low` | `rotowire_points20` | `bm25` | 4,354 | -0.0435 | 1.72e-02 | 低值区更需要高档/思考 |
| `gain_off_to_low` | `movie_positive` | `neg_contrast_total` | 10,000 | +0.0406 | 3.99e-04 | 高值区更需要高档/思考 |
| `gain_off_to_low` | `movie_positive` | `negation_cnt` | 10,000 | +0.0350 | 2.68e-03 | 高值区更需要高档/思考 |
| `gain_off_to_low` | `movie_positive` | `contrast_cnt` | 10,000 | +0.0276 | 2.31e-02 | 高值区更需要高档/思考 |
| `gain_2b_to_9b_raw` | `enron_entity` | `tfidf_cos` | 1,000 | -0.1101 | 2.72e-03 | 低值区更需要高档/思考 |
| `gain_2b_to_9b_raw` | `enron_entity` | `sent_len_std` | 1,000 | -0.1097 | 2.81e-03 | 低值区更需要高档/思考 |
| `gain_2b_to_9b_raw` | `enron_pipeline` | `keyword_overlap` | 1,000 | +0.0908 | 1.72e-02 | 高值区更需要高档/思考 |
| `gain_2b_to_9b_raw` | `rotowire_points20` | `tfidf_cos` | 4,354 | +0.0589 | 7.38e-04 | 高值区更需要高档/思考 |
| `gain_2b_to_9b_raw` | `rotowire_points20` | `sent_len_std` | 4,354 | +0.0573 | 1.02e-03 | 高值区更需要高档/思考 |
| `gain_2b_to_9b_raw` | `movie_positive` | `neg_contrast_total` | 10,000 | +0.0349 | 2.70e-03 | 高值区更需要高档/思考 |
| `gain_2b_to_9b_raw` | `fever_supports` | `input_tokens` | 13,332 | +0.0319 | 1.44e-03 | 高值区更需要高档/思考 |
| `gain_2b_to_9b_raw` | `fever_supports` | `right_char_len` | 13,332 | +0.0282 | 5.54e-03 | 高值区更需要高档/思考 |
| `gain_2b_to_9b_raw` | `fever_supports` | `length_ratio` | 13,332 | -0.0264 | 1.05e-02 | 低值区更需要高档/思考 |
| `gain_2b_to_9b_raw` | `movie_positive` | `negation_cnt` | 10,000 | +0.0259 | 3.44e-02 | 高值区更需要高档/思考 |
| `gain_9b_to_low` | `enron_entity` | `entity_name_overlap` | 1,000 | +0.3480 | 2.34e-27 | 高值区更需要高档/思考 |
| `gain_9b_to_low` | `enron_entity` | `keyword_overlap` | 1,000 | +0.2247 | 3.10e-11 | 高值区更需要高档/思考 |
| `gain_9b_to_low` | `enron_pipeline` | `entity_name_overlap` | 1,000 | +0.1961 | 1.29e-08 | 高值区更需要高档/思考 |
| `gain_9b_to_low` | `enron_entity` | `contrast_cnt` | 1,000 | +0.1597 | 6.59e-06 | 高值区更需要高档/思考 |
| `gain_9b_to_low` | `enron_entity` | `bm25` | 1,000 | +0.1455 | 4.90e-05 | 高值区更需要高档/思考 |
| `gain_9b_to_low` | `enron_entity` | `neg_contrast_total` | 1,000 | +0.1412 | 8.14e-05 | 高值区更需要高档/思考 |
| `gain_9b_to_low` | `enron_entity` | `negation_cnt` | 1,000 | +0.1411 | 8.14e-05 | 高值区更需要高档/思考 |
| `gain_9b_to_low` | `enron_pipeline` | `keyword_overlap` | 1,000 | +0.1190 | 1.06e-03 | 高值区更需要高档/思考 |
| `gain_9b_to_low` | `enron_entity` | `left_char_len` | 1,000 | +0.1163 | 1.44e-03 | 高值区更需要高档/思考 |
| `gain_9b_to_low` | `enron_entity` | `input_tokens` | 1,000 | +0.1119 | 2.34e-03 | 高值区更需要高档/思考 |

## 四、跨基准复现校验：E12 SemCEB Scaled-D（12 题 / 32,100 条，DM 2B / 4B / 9B）

| 切片 | 特征 | 分桶 | `n` | `2B` 错率 | `4B` 错率 | `9B` 错率 | `2B→9B` 降错 [95% CI] | 错误削减比 | BH-FDR `q` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `SEMCEB_ALL` | `overall` | `all` | 32,100 | 18.26% | 16.94% | 12.15% | +6.11pp [+5.19, +7.03] | +33.4% | 1.48e-196 |
| `SEMCEB_ALL` | `op` | `filter` | 7,800 | 4.91% | 3.35% | 1.90% | +3.01pp [+2.43, +3.58] | +61.4% | 2.57e-34 |
| `SEMCEB_FILTER` | `input_tokens` | `Q1` | 2,056 | 0.24% | 0.24% | 0.49% | -0.24pp [-0.60, +0.12] | -100.0% | 2.27e-01 |
| `SEMCEB_FILTER` | `input_tokens` | `Q2` | 1,883 | 1.59% | 0.74% | 0.80% | +0.80pp [+0.21, +1.33] | +50.0% | 6.62e-03 |
| `SEMCEB_FILTER` | `input_tokens` | `Q3` | 1,919 | 3.49% | 2.50% | 1.98% | +1.51pp [+0.59, +2.43] | +43.3% | 1.28e-03 |
| `SEMCEB_FILTER` | `input_tokens` | `Q4` | 1,942 | 14.47% | 9.99% | 4.38% | +10.09pp [+8.36, +11.76] | +69.8% | 1.56e-34 |
| `SEMCEB_ALL` | `op` | `join` | 24,300 | 22.54% | 21.30% | 15.44% | +7.10pp [+5.82, +8.30] | +31.5% | 5.09e-167 |
| `SEMCEB_JOIN` | `input_tokens` | `Q1` | 6,110 | 16.30% | 14.86% | 10.10% | +6.20pp [+4.40, +7.81] | +38.1% | 4.38e-46 |
| `SEMCEB_JOIN` | `input_tokens` | `Q2` | 6,090 | 24.52% | 25.16% | 17.70% | +6.81pp [+4.88, +8.57] | +27.8% | 4.39e-37 |
| `SEMCEB_JOIN` | `input_tokens` | `Q3` | 6,073 | 21.16% | 18.08% | 13.12% | +8.04pp [+6.42, +9.57] | +38.0% | 5.49e-55 |
| `SEMCEB_JOIN` | `input_tokens` | `Q4` | 6,027 | 28.27% | 27.19% | 20.92% | +7.35pp [+4.96, +10.34] | +26.0% | 1.08e-37 |
| `SEMCEB_ALL` | `input_tokens` | `Q1` | 8,053 | 3.81% | 3.22% | 2.31% | +1.50pp [+1.02, +2.09] | +39.4% | 1.91e-13 |
| `SEMCEB_ALL` | `input_tokens` | `Q2` | 8,009 | 20.39% | 19.18% | 12.70% | +7.69pp [+6.20, +9.10] | +37.7% | 8.93e-72 |
| `SEMCEB_ALL` | `input_tokens` | `Q3` | 8,031 | 22.39% | 21.33% | 15.27% | +7.12pp [+5.57, +8.99] | +31.8% | 4.99e-54 |
| `SEMCEB_ALL` | `input_tokens` | `Q4` | 8,007 | 26.51% | 24.10% | 18.38% | +8.13pp [+6.10, +10.26] | +30.7% | 1.65e-63 |
| `SEMCEB_ALL` | `neg_contrast_cnt` | `0` | 12,542 | 15.87% | 14.29% | 9.07% | +6.80pp [+5.67, +8.14] | +42.9% | 7.69e-109 |
| `SEMCEB_ALL` | `neg_contrast_cnt` | `1-2` | 14,199 | 17.29% | 17.09% | 12.28% | +5.01pp [+3.88, +6.36] | +29.0% | 2.31e-62 |
| `SEMCEB_ALL` | `neg_contrast_cnt` | `3-5` | 4,557 | 26.49% | 22.60% | 18.43% | +8.05pp [+5.87, +10.59] | +30.4% | 1.98e-35 |
| `SEMCEB_ALL` | `neg_contrast_cnt` | `6+` | 802 | 26.06% | 23.69% | 22.44% | +3.62pp [+0.69, +6.43] | +13.9% | 1.34e-02 |
