# E17 评价结果（自动生成，需人工复核后方可写入 docs/）

> 生成时间：2026-12-12T04:20:50.019680+00:00
> 档位：tdec_0p8b, tdec_2b, tdec_9b；27B 未纳入；阈值在 cal 侧选定后冻结，test 仅评价一次。

## 一、测得速率（card-s / 1M tok）

| 来源 | tdec_0p8b | tdec_2b | tdec_9b |
|---|---|---|---|
| E16 逐项 | 13.03 | 20.75 | 79.61 |
| E17 结构汇总 | 13.21 | 20.84 | 79.48 |

### 分段实测速率（card-s / 1M tok，按结构×任务×k 独立计费）

| 档位 | 结构 | 任务 | k | 速率 (card-s/1M tok) |
|---|---|---|---:|---:|
| tdec_0p8b | S1_group_existence | biodex_reaction | 4 | 14.12 |
| tdec_0p8b | S1_group_existence | biodex_reaction | 8 | 12.56 |
| tdec_0p8b | S1_group_existence | enron_entity | 4 | 11.51 |
| tdec_0p8b | S1_group_existence | enron_entity | 8 | 14.12 |
| tdec_0p8b | S1_group_existence | enron_pipeline | 4 | 11.56 |
| tdec_0p8b | S1_group_existence | enron_pipeline | 8 | 14.14 |
| tdec_0p8b | S1_group_existence | esci_exact | 4 | 10.23 |
| tdec_0p8b | S1_group_existence | esci_exact | 8 | 10.56 |
| tdec_0p8b | S1_group_existence | fever_supports | 4 | 11.35 |
| tdec_0p8b | S1_group_existence | fever_supports | 8 | 9.99 |
| tdec_0p8b | S1_group_existence | movie_negative | 4 | 17.14 |
| tdec_0p8b | S1_group_existence | movie_negative | 8 | 13.69 |
| tdec_0p8b | S1_group_existence | semceb_Q023 | 4 | 12.52 |
| tdec_0p8b | S1_group_existence | semceb_Q023 | 8 | 10.57 |
| tdec_0p8b | S1_group_existence | semceb_Q047 | 4 | 13.87 |
| tdec_0p8b | S1_group_existence | semceb_Q047 | 8 | 11.95 |
| tdec_0p8b | S1_group_existence | semceb_Q068 | 4 | 10.04 |
| tdec_0p8b | S1_group_existence | semceb_Q068 | 8 | 9.91 |
| tdec_0p8b | S1_group_existence | semceb_Q083 | 4 | 10.18 |
| tdec_0p8b | S1_group_existence | semceb_Q083 | 8 | 9.93 |
| tdec_0p8b | S2_count_witness | biodex_reaction | 4 | 12.55 |
| tdec_0p8b | S2_count_witness | biodex_reaction | 8 | 12.57 |
| tdec_0p8b | S2_count_witness | enron_entity | 4 | 11.52 |
| tdec_0p8b | S2_count_witness | enron_entity | 8 | 14.11 |
| tdec_0p8b | S2_count_witness | enron_pipeline | 4 | 11.55 |
| tdec_0p8b | S2_count_witness | enron_pipeline | 8 | 14.16 |
| tdec_0p8b | S2_count_witness | esci_exact | 4 | 10.26 |
| tdec_0p8b | S2_count_witness | esci_exact | 8 | 10.46 |
| tdec_0p8b | S2_count_witness | fever_supports | 4 | 10.82 |
| tdec_0p8b | S2_count_witness | fever_supports | 8 | 9.83 |
| tdec_0p8b | S2_count_witness | movie_negative | 4 | 13.21 |
| tdec_0p8b | S2_count_witness | movie_negative | 8 | 10.95 |
| tdec_0p8b | S2_count_witness | semceb_Q023 | 4 | 11.34 |
| tdec_0p8b | S2_count_witness | semceb_Q023 | 8 | 10.12 |
| tdec_0p8b | S2_count_witness | semceb_Q047 | 4 | 12.04 |
| tdec_0p8b | S2_count_witness | semceb_Q047 | 8 | 10.37 |
| tdec_0p8b | S2_count_witness | semceb_Q068 | 4 | 9.80 |
| tdec_0p8b | S2_count_witness | semceb_Q068 | 8 | 9.72 |
| tdec_0p8b | S2_count_witness | semceb_Q083 | 4 | 10.01 |
| tdec_0p8b | S2_count_witness | semceb_Q083 | 8 | 10.00 |
| tdec_0p8b | S3_field_truncation | esci_exact | 0 | 17.81 |
| tdec_0p8b | S3_field_truncation | rotowire_points20 | 0 | 13.90 |
| tdec_0p8b | S3_field_truncation | semceb_Q044 | 0 | 20.44 |
| tdec_0p8b | S3_field_truncation | semceb_Q070 | 0 | 13.30 |
| tdec_0p8b | S3_field_truncation | semceb_Q071 | 0 | 16.21 |
| tdec_0p8b | S3_field_truncation | semceb_Q072 | 0 | 16.78 |
| tdec_0p8b | S4_score_1d | rotowire_points20 | 0 | 11.27 |
| tdec_0p8b | S4_score_1d | semceb_Q063 | 0 | 16.36 |
| tdec_0p8b | S4_score_1d | semceb_Q064 | 0 | 16.47 |
| tdec_2b | S1_group_existence | biodex_reaction | 4 | 22.14 |
| tdec_2b | S1_group_existence | biodex_reaction | 8 | 20.28 |
| tdec_2b | S1_group_existence | enron_entity | 4 | 19.27 |
| tdec_2b | S1_group_existence | enron_entity | 8 | 21.83 |
| tdec_2b | S1_group_existence | enron_pipeline | 4 | 19.29 |
| tdec_2b | S1_group_existence | enron_pipeline | 8 | 21.85 |
| tdec_2b | S1_group_existence | esci_exact | 4 | 18.04 |
| tdec_2b | S1_group_existence | esci_exact | 8 | 18.20 |
| tdec_2b | S1_group_existence | fever_supports | 4 | 19.01 |
| tdec_2b | S1_group_existence | fever_supports | 8 | 17.65 |
| tdec_2b | S1_group_existence | movie_negative | 4 | 23.08 |
| tdec_2b | S1_group_existence | movie_negative | 8 | 20.95 |
| tdec_2b | S1_group_existence | semceb_Q023 | 4 | 19.83 |
| tdec_2b | S1_group_existence | semceb_Q023 | 8 | 18.06 |
| tdec_2b | S1_group_existence | semceb_Q047 | 4 | 20.60 |
| tdec_2b | S1_group_existence | semceb_Q047 | 8 | 18.63 |
| tdec_2b | S1_group_existence | semceb_Q068 | 4 | 17.65 |
| tdec_2b | S1_group_existence | semceb_Q068 | 8 | 17.38 |
| tdec_2b | S1_group_existence | semceb_Q083 | 4 | 17.78 |
| tdec_2b | S1_group_existence | semceb_Q083 | 8 | 17.56 |
| tdec_2b | S2_count_witness | biodex_reaction | 4 | 20.38 |
| tdec_2b | S2_count_witness | biodex_reaction | 8 | 20.50 |
| tdec_2b | S2_count_witness | enron_entity | 4 | 19.38 |
| tdec_2b | S2_count_witness | enron_entity | 8 | 21.99 |
| tdec_2b | S2_count_witness | enron_pipeline | 4 | 19.40 |
| tdec_2b | S2_count_witness | enron_pipeline | 8 | 22.02 |
| tdec_2b | S2_count_witness | esci_exact | 4 | 17.94 |
| tdec_2b | S2_count_witness | esci_exact | 8 | 18.06 |
| tdec_2b | S2_count_witness | fever_supports | 4 | 18.46 |
| tdec_2b | S2_count_witness | fever_supports | 8 | 17.51 |
| tdec_2b | S2_count_witness | movie_negative | 4 | 20.14 |
| tdec_2b | S2_count_witness | movie_negative | 8 | 18.53 |
| tdec_2b | S2_count_witness | semceb_Q023 | 4 | 19.25 |
| tdec_2b | S2_count_witness | semceb_Q023 | 8 | 17.74 |
| tdec_2b | S2_count_witness | semceb_Q047 | 4 | 19.28 |
| tdec_2b | S2_count_witness | semceb_Q047 | 8 | 17.97 |
| tdec_2b | S2_count_witness | semceb_Q068 | 4 | 17.47 |
| tdec_2b | S2_count_witness | semceb_Q068 | 8 | 17.44 |
| tdec_2b | S2_count_witness | semceb_Q083 | 4 | 17.68 |
| tdec_2b | S2_count_witness | semceb_Q083 | 8 | 17.54 |
| tdec_2b | S3_field_truncation | esci_exact | 0 | 24.46 |
| tdec_2b | S3_field_truncation | rotowire_points20 | 0 | 20.62 |
| tdec_2b | S3_field_truncation | semceb_Q044 | 0 | 30.84 |
| tdec_2b | S3_field_truncation | semceb_Q070 | 0 | 20.15 |
| tdec_2b | S3_field_truncation | semceb_Q071 | 0 | 22.97 |
| tdec_2b | S3_field_truncation | semceb_Q072 | 0 | 23.21 |
| tdec_2b | S4_score_1d | rotowire_points20 | 0 | 18.51 |
| tdec_2b | S4_score_1d | semceb_Q063 | 0 | 23.77 |
| tdec_2b | S4_score_1d | semceb_Q064 | 0 | 24.29 |
| tdec_4b | S1_group_existence | semceb_Q047 | 4 | 191.83 |
| tdec_4b | S1_group_existence | semceb_Q047 | 8 | 43.15 |
| tdec_4b | S1_group_existence | semceb_Q068 | 4 | 41.75 |
| tdec_4b | S1_group_existence | semceb_Q068 | 8 | 42.65 |
| tdec_4b | S2_count_witness | semceb_Q047 | 4 | 43.14 |
| tdec_4b | S2_count_witness | semceb_Q047 | 8 | 42.32 |
| tdec_4b | S2_count_witness | semceb_Q068 | 4 | 42.00 |
| tdec_4b | S2_count_witness | semceb_Q068 | 8 | 43.07 |
| tdec_9b | S1_group_existence | biodex_reaction | 4 | 82.95 |
| tdec_9b | S1_group_existence | biodex_reaction | 8 | 81.18 |
| tdec_9b | S1_group_existence | enron_entity | 4 | 78.97 |
| tdec_9b | S1_group_existence | enron_entity | 8 | 86.18 |
| tdec_9b | S1_group_existence | enron_pipeline | 4 | 79.37 |
| tdec_9b | S1_group_existence | enron_pipeline | 8 | 86.45 |
| tdec_9b | S1_group_existence | esci_exact | 4 | 73.68 |
| tdec_9b | S1_group_existence | esci_exact | 8 | 74.24 |
| tdec_9b | S1_group_existence | fever_supports | 4 | 72.63 |
| tdec_9b | S1_group_existence | fever_supports | 8 | 72.71 |
| tdec_9b | S1_group_existence | movie_negative | 4 | 75.41 |
| tdec_9b | S1_group_existence | movie_negative | 8 | 74.41 |
| tdec_9b | S1_group_existence | semceb_Q023 | 4 | 73.38 |
| tdec_9b | S1_group_existence | semceb_Q023 | 8 | 72.16 |
| tdec_9b | S1_group_existence | semceb_Q047 | 4 | 73.97 |
| tdec_9b | S1_group_existence | semceb_Q047 | 8 | 72.37 |
| tdec_9b | S1_group_existence | semceb_Q068 | 4 | 72.01 |
| tdec_9b | S1_group_existence | semceb_Q068 | 8 | 72.47 |
| tdec_9b | S1_group_existence | semceb_Q083 | 4 | 72.11 |
| tdec_9b | S1_group_existence | semceb_Q083 | 8 | 72.61 |
| tdec_9b | S2_count_witness | biodex_reaction | 4 | 81.28 |
| tdec_9b | S2_count_witness | biodex_reaction | 8 | 81.59 |
| tdec_9b | S2_count_witness | enron_entity | 4 | 78.58 |
| tdec_9b | S2_count_witness | enron_entity | 8 | 85.81 |
| tdec_9b | S2_count_witness | enron_pipeline | 4 | 78.94 |
| tdec_9b | S2_count_witness | enron_pipeline | 8 | 86.32 |
| tdec_9b | S2_count_witness | esci_exact | 4 | 73.65 |
| tdec_9b | S2_count_witness | esci_exact | 8 | 74.66 |
| tdec_9b | S2_count_witness | fever_supports | 4 | 72.69 |
| tdec_9b | S2_count_witness | fever_supports | 8 | 72.62 |
| tdec_9b | S2_count_witness | movie_negative | 4 | 73.78 |
| tdec_9b | S2_count_witness | movie_negative | 8 | 72.73 |
| tdec_9b | S2_count_witness | semceb_Q023 | 4 | 73.27 |
| tdec_9b | S2_count_witness | semceb_Q023 | 8 | 72.75 |
| tdec_9b | S2_count_witness | semceb_Q047 | 4 | 73.15 |
| tdec_9b | S2_count_witness | semceb_Q047 | 8 | 72.68 |
| tdec_9b | S2_count_witness | semceb_Q068 | 4 | 72.41 |
| tdec_9b | S2_count_witness | semceb_Q068 | 8 | 73.03 |
| tdec_9b | S2_count_witness | semceb_Q083 | 4 | 72.19 |
| tdec_9b | S2_count_witness | semceb_Q083 | 8 | 72.99 |
| tdec_9b | S3_field_truncation | esci_exact | 0 | 77.52 |
| tdec_9b | S3_field_truncation | rotowire_points20 | 0 | 73.80 |
| tdec_9b | S3_field_truncation | semceb_Q044 | 0 | 84.20 |
| tdec_9b | S3_field_truncation | semceb_Q070 | 0 | 73.42 |
| tdec_9b | S3_field_truncation | semceb_Q071 | 0 | 76.35 |
| tdec_9b | S3_field_truncation | semceb_Q072 | 0 | 76.36 |
| tdec_9b | S4_score_1d | rotowire_points20 | 0 | 71.92 |
| tdec_9b | S4_score_1d | semceb_Q063 | 0 | 79.06 |
| tdec_9b | S4_score_1d | semceb_Q064 | 0 | 79.43 |

## 二、Q1 结构可用性（净效用相对同档 S0）

> `S4_score_1d` 区分三种形态：`entity_reuse_pairwise`（`Q064`，`O(N²)→O(N)` 实体复用，查询内零实体泄漏切分）、`single_entity_ordinal`（`rotowire`，1:1 单实体序数对照）、`non_1d_role_complement`（`Q063`，非一维负对照）。

| 结构 | 任务 | 机制/桶 | k | 档位 | ΔU | Δ成本(ms) | Δ净效用 | 95% CI | λ来源 | 可用 |
|---|---|---|---|---|---:|---:|---:|---|---|---|
| S3_field_truncation | semceb_Q070 | - | 0 | tdec_0p8b | +0.1881 | -0.70 | +0.1892 | [+0.1196, +0.2588] | cal_ladder | 是 |
| S4_score_1d | semceb_Q064 | entity_reuse_pairwise | 0 | tdec_9b | -0.0184 | -16.51 | +0.1701 | [+0.0819, +0.2386] | cal_ladder | 是 |
| S4_score_1d | semceb_Q064 | entity_reuse_pairwise | 0 | tdec_0p8b | +0.1172 | -2.93 | +0.1507 | [+0.0834, +0.2241] | cal_ladder | 是 |
| S3_field_truncation | semceb_Q044 | - | 0 | tdec_0p8b | +0.1275 | -0.87 | +0.1288 | [+0.0416, +0.2228] | cal_ladder | 是 |
| S3_field_truncation | semceb_Q044 | - | 0 | tdec_2b | +0.1141 | -1.56 | +0.1165 | [-0.0110, +0.2440] | cal_ladder | 否 |
| S4_score_1d | semceb_Q064 | entity_reuse_pairwise | 0 | tdec_2b | -0.0011 | -5.30 | +0.0594 | [+0.0114, +0.0992] | cal_ladder | 是 |
| S3_field_truncation | semceb_Q070 | - | 0 | tdec_2b | +0.0571 | +0.16 | +0.0568 | [+0.0191, +0.0996] | cal_ladder | 是 |
| S3_field_truncation | esci_exact | - | 0 | tdec_9b | -0.0074 | -23.18 | +0.0274 | [+0.0216, +0.0337] | cal_ladder | 是 |
| S1_group_existence | enron_entity | enron_entity::bm25__quantile__k4::b0+b1+b2 | 4 | tdec_0p8b | +0.0266 | -2.01 | +0.0272 | [+0.0112, +0.0458] | cal_ladder | 是 |
| S1_group_existence | enron_entity | enron_entity::bm25__quantile__k4::b0+b1+b2 | 8 | tdec_0p8b | +0.0266 | +0.10 | +0.0266 | [+0.0080, +0.0452] | cal_ladder | 是 |
| S2_count_witness | enron_entity | enron_entity::bm25__quantile__k4::b0+b1+b2 | 8 | tdec_0p8b | +0.0239 | +0.39 | +0.0238 | [+0.0052, +0.0451] | cal_ladder | 是 |
| S1_group_existence | semceb_Q083 | semceb_Q083::bge_m3_cos__quantile__k4::b0 | 4 | tdec_2b | +0.0204 | -0.06 | +0.0204 | [+0.0103, +0.0335] | cal_ladder | 是 |
| S2_count_witness | enron_entity | enron_entity::bm25__quantile__k4::b0+b1+b2 | 4 | tdec_0p8b | +0.0186 | -1.70 | +0.0191 | [+0.0058, +0.0377] | cal_ladder | 是 |
| S1_group_existence | enron_pipeline | enron_pipeline::bm25__quantile__k4::b0+b1+b2 | 4 | tdec_0p8b | +0.0186 | -2.17 | +0.0187 | [+0.0081, +0.0347] | cal_ladder | 是 |
| S1_group_existence | enron_pipeline | enron_pipeline::bm25__quantile__k4::b0+b1+b2 | 8 | tdec_0p8b | +0.0186 | -0.11 | +0.0186 | [+0.0053, +0.0319] | cal_ladder | 是 |
| S2_count_witness | enron_pipeline | enron_pipeline::bm25__quantile__k4::b0+b1+b2 | 4 | tdec_0p8b | +0.0160 | -0.95 | +0.0160 | [+0.0054, +0.0293] | cal_ladder | 是 |
| S2_count_witness | semceb_Q068 | semceb_Q068::bm25__zero_bucket_then_quantile__k4::b3 | 8 | tdec_9b | +0.0034 | -10.04 | +0.0151 | [+0.0090, +0.0228] | cal_ladder | 是 |
| S1_group_existence | semceb_Q068 | semceb_Q068::bm25__zero_bucket_then_quantile__k4::b0 | 4 | tdec_2b | +0.0181 | +2.94 | +0.0147 | [+0.0067, +0.0238] | cal_ladder | 是 |
| S1_group_existence | semceb_Q068 | semceb_Q068::bm25__zero_bucket_then_quantile__k4::b0 | 4 | tdec_9b | +0.0011 | -11.20 | +0.0142 | [+0.0117, +0.0178] | cal_ladder | 是 |
| S2_count_witness | enron_pipeline | enron_pipeline::bm25__quantile__k4::b0+b1+b2 | 8 | tdec_0p8b | +0.0133 | +0.21 | +0.0133 | [-0.0000, +0.0266] | cal_ladder | 否 |
| S1_group_existence | semceb_Q068 | semceb_Q068::bm25__zero_bucket_then_quantile__k4::b1 | 4 | tdec_9b | +0.0000 | -11.01 | +0.0128 | [+0.0103, +0.0152] | cal_ladder | 是 |
| S1_group_existence | semceb_Q068 | semceb_Q068::bm25__zero_bucket_then_quantile__k4::b0 | 8 | tdec_9b | +0.0011 | -10.04 | +0.0128 | [+0.0090, +0.0173] | cal_ladder | 是 |
| S2_count_witness | semceb_Q068 | semceb_Q068::bm25__zero_bucket_then_quantile__k4::b3 | 4 | tdec_9b | +0.0000 | -10.15 | +0.0118 | [+0.0005, +0.0269] | cal_ladder | 是 |
| S2_count_witness | enron_pipeline | enron_pipeline::bm25__quantile__k4::b0+b1+b2 | 4 | tdec_2b | +0.0106 | -1.37 | +0.0107 | [+0.0027, +0.0213] | cal_ladder | 是 |
| S1_group_existence | semceb_Q068 | semceb_Q068::bm25__zero_bucket_then_quantile__k4::b1 | 8 | tdec_9b | +0.0000 | -8.25 | +0.0096 | [+0.0063, +0.0130] | cal_ladder | 是 |
| S1_group_existence | enron_entity | enron_entity::bm25__quantile__k4::b0+b1+b2 | 4 | tdec_2b | +0.0080 | -2.37 | +0.0086 | [-0.0100, +0.0246] | cal_ladder | 否 |
| S2_count_witness | enron_entity | enron_entity::bm25__quantile__k4::b0+b1+b2 | 4 | tdec_2b | +0.0080 | -1.77 | +0.0085 | [-0.0022, +0.0191] | cal_ladder | 否 |
| S1_group_existence | semceb_Q068 | semceb_Q068::bm25__zero_bucket_then_quantile__k4::b1 | 4 | tdec_4b | +0.0000 | -7.24 | +0.0084 | [+0.0069, +0.0099] | cal_ladder | 是 |
| S1_group_existence | semceb_Q068 | semceb_Q068::bm25__zero_bucket_then_quantile__k4::b0 | 4 | tdec_4b | +0.0000 | -7.24 | +0.0084 | [+0.0070, +0.0098] | cal_ladder | 是 |
| S1_group_existence | enron_entity | enron_entity::bm25__quantile__k4::b0+b1+b2 | 8 | tdec_2b | +0.0080 | -0.42 | +0.0081 | [-0.0079, +0.0214] | cal_ladder | 否 |
| S1_group_existence | semceb_Q068 | semceb_Q068::bm25__zero_bucket_then_quantile__k4::b3 | 4 | tdec_2b | +0.0124 | +3.75 | +0.0081 | [-0.0006, +0.0195] | cal_ladder | 否 |
| S1_group_existence | semceb_Q068 | semceb_Q068::bm25__zero_bucket_then_quantile__k4::b1 | 4 | tdec_2b | +0.0113 | +3.23 | +0.0075 | [-0.0005, +0.0177] | cal_ladder | 否 |
| S1_group_existence | semceb_Q083 | semceb_Q083::bge_m3_cos__quantile__k4::b1 | 4 | tdec_2b | +0.0102 | +2.35 | +0.0074 | [+0.0004, +0.0169] | cal_ladder | 是 |
| S1_group_existence | semceb_Q023 | semceb_Q023::bge_m3_cos__quantile__k4::b1 | 8 | tdec_9b | +0.0013 | -4.92 | +0.0071 | [+0.0052, +0.0101] | cal_ladder | 是 |
| S1_group_existence | semceb_Q023 | semceb_Q023::bge_m3_cos__quantile__k4::b0 | 8 | tdec_9b | +0.0000 | -5.50 | +0.0064 | [+0.0064, +0.0064] | cal_ladder | 是 |
| S2_count_witness | semceb_Q068 | semceb_Q068::bm25__zero_bucket_then_quantile__k4::b0 | 8 | tdec_9b | -0.0056 | -10.32 | +0.0064 | [-0.0002, +0.0126] | cal_ladder | 否 |
| S1_group_existence | semceb_Q068 | semceb_Q068::bm25__zero_bucket_then_quantile__k4::b0 | 8 | tdec_4b | +0.0000 | -5.36 | +0.0062 | [+0.0038, +0.0084] | cal_ladder | 是 |
| S1_group_existence | semceb_Q023 | semceb_Q023::bge_m3_cos__quantile__k4::b2 | 8 | tdec_9b | +0.0000 | -5.08 | +0.0059 | [+0.0052, +0.0064] | cal_ladder | 是 |
| S1_group_existence | semceb_Q068 | semceb_Q068::bm25__zero_bucket_then_quantile__k4::b2 | 4 | tdec_2b | +0.0102 | +3.76 | +0.0058 | [-0.0009, +0.0138] | cal_ladder | 否 |
| S1_group_existence | semceb_Q083 | semceb_Q083::bge_m3_cos__quantile__k4::b0 | 8 | tdec_2b | +0.0079 | +1.94 | +0.0057 | [-0.0005, +0.0153] | cal_ladder | 否 |
| S1_group_existence | semceb_Q068 | semceb_Q068::bm25__zero_bucket_then_quantile__k4::b2 | 4 | tdec_9b | +0.0000 | -4.68 | +0.0055 | [+0.0026, +0.0081] | cal_ladder | 是 |
| S1_group_existence | enron_pipeline | enron_pipeline::bm25__quantile__k4::b0+b1+b2 | 4 | tdec_2b | +0.0053 | -2.67 | +0.0054 | [-0.0132, +0.0187] | cal_ladder | 否 |
| S1_group_existence | semceb_Q023 | semceb_Q023::bge_m3_cos__quantile__k4::b3 | 4 | tdec_9b | +0.0040 | -1.21 | +0.0054 | [+0.0015, +0.0105] | cal_ladder | 是 |
| S1_group_existence | enron_pipeline | enron_pipeline::bm25__quantile__k4::b0+b1+b2 | 8 | tdec_2b | +0.0053 | -0.76 | +0.0053 | [-0.0106, +0.0186] | cal_ladder | 否 |
| S2_count_witness | semceb_Q023 | semceb_Q023::bge_m3_cos__quantile__k4::b1 | 8 | tdec_9b | +0.0013 | -3.33 | +0.0052 | [+0.0033, +0.0083] | cal_ladder | 是 |
| S1_group_existence | semceb_Q023 | semceb_Q023::bge_m3_cos__quantile__k4::b0 | 4 | tdec_9b | +0.0000 | -4.38 | +0.0051 | [+0.0051, +0.0051] | cal_ladder | 是 |
| S2_count_witness | semceb_Q083 | semceb_Q083::bge_m3_cos__quantile__k4::b0 | 4 | tdec_2b | +0.0079 | +2.59 | +0.0049 | [-0.0008, +0.0123] | cal_ladder | 否 |
| S1_group_existence | semceb_Q023 | semceb_Q023::bge_m3_cos__quantile__k4::b1 | 4 | tdec_9b | +0.0000 | -4.14 | +0.0048 | [+0.0045, +0.0051] | cal_ladder | 是 |
| S1_group_existence | semceb_Q023 | semceb_Q023::bge_m3_cos__quantile__k4::b2 | 4 | tdec_9b | +0.0000 | -4.08 | +0.0047 | [+0.0044, +0.0051] | cal_ladder | 是 |
| S2_count_witness | semceb_Q023 | semceb_Q023::bge_m3_cos__quantile__k4::b0 | 8 | tdec_9b | +0.0000 | -3.90 | +0.0045 | [+0.0045, +0.0046] | cal_ladder | 是 |
| S1_group_existence | semceb_Q023 | semceb_Q023::bge_m3_cos__quantile__k4::b3 | 8 | tdec_9b | +0.0040 | -0.31 | +0.0044 | [+0.0001, +0.0092] | cal_ladder | 是 |
| S2_count_witness | semceb_Q023 | semceb_Q023::bge_m3_cos__quantile__k4::b3 | 8 | tdec_9b | +0.0040 | -0.28 | +0.0043 | [-0.0012, +0.0101] | cal_ladder | 否 |
| S1_group_existence | semceb_Q068 | semceb_Q068::bm25__zero_bucket_then_quantile__k4::b3 | 4 | tdec_9b | +0.0023 | -1.72 | +0.0043 | [-0.0001, +0.0094] | cal_ladder | 否 |
| S1_group_existence | semceb_Q068 | semceb_Q068::bm25__zero_bucket_then_quantile__k4::b1 | 8 | tdec_4b | +0.0000 | -3.57 | +0.0042 | [+0.0018, +0.0066] | cal_ladder | 是 |
| S4_score_1d | rotowire_points20 | single_entity_ordinal | 0 | tdec_2b | +0.0027 | -0.83 | +0.0035 | [-0.0034, +0.0099] | cal_ladder | 否 |
| S1_group_existence | semceb_Q068 | semceb_Q068::bm25__zero_bucket_then_quantile__k4::b2 | 4 | tdec_4b | +0.0000 | -3.01 | +0.0035 | [+0.0016, +0.0055] | cal_ladder | 是 |
| S3_field_truncation | esci_exact | - | 0 | tdec_2b | +0.0020 | -0.76 | +0.0031 | [+0.0011, +0.0054] | cal_ladder | 是 |
| S3_field_truncation | semceb_Q072 | - | 0 | tdec_9b | -0.0033 | -4.17 | +0.0030 | [-0.0006, +0.0071] | cal_ladder | 否 |
| S2_count_witness | semceb_Q023 | semceb_Q023::bge_m3_cos__quantile__k4::b0 | 4 | tdec_9b | +0.0000 | -2.50 | +0.0029 | [+0.0029, +0.0029] | cal_ladder | 是 |
| S2_count_witness | semceb_Q023 | semceb_Q023::bge_m3_cos__quantile__k4::b2 | 8 | tdec_9b | -0.0013 | -3.64 | +0.0029 | [-0.0001, +0.0046] | cal_ladder | 否 |
| S2_count_witness | semceb_Q023 | semceb_Q023::bge_m3_cos__quantile__k4::b1 | 4 | tdec_9b | +0.0000 | -2.46 | +0.0029 | [+0.0026, +0.0030] | cal_ladder | 是 |
| S2_count_witness | semceb_Q023 | semceb_Q023::bge_m3_cos__quantile__k4::b2 | 4 | tdec_9b | +0.0000 | -2.39 | +0.0028 | [+0.0025, +0.0030] | cal_ladder | 是 |
| S4_score_1d | semceb_Q063 | non_1d_role_complement | 0 | tdec_2b | +0.0011 | -5.58 | +0.0027 | [+0.0013, +0.0082] | cal_ladder | 是 |
| S2_count_witness | enron_entity | enron_entity::bm25__quantile__k4::b0+b1+b2 | 8 | tdec_2b | +0.0027 | +0.20 | +0.0026 | [-0.0160, +0.0186] | cal_ladder | 否 |
| S2_count_witness | semceb_Q068 | semceb_Q068::bm25__zero_bucket_then_quantile__k4::b1 | 4 | tdec_9b | -0.0113 | -11.86 | +0.0025 | [-0.0051, +0.0091] | cal_ladder | 否 |
| S1_group_existence | semceb_Q068 | semceb_Q068::bm25__zero_bucket_then_quantile__k4::b3 | 4 | tdec_4b | +0.0000 | -1.74 | +0.0020 | [+0.0001, +0.0039] | cal_ladder | 是 |
| S4_score_1d | rotowire_points20 | single_entity_ordinal | 0 | tdec_9b | -0.0005 | -2.37 | +0.0019 | [+0.0007, +0.0027] | cal_ladder | 是 |
| S2_count_witness | semceb_Q068 | semceb_Q068::bm25__zero_bucket_then_quantile__k4::b1 | 8 | tdec_9b | -0.0124 | -12.21 | +0.0018 | [-0.0050, +0.0087] | cal_ladder | 否 |
| S1_group_existence | semceb_Q023 | semceb_Q023::bge_m3_cos__quantile__k4::b0 | 8 | tdec_2b | +0.0000 | -1.49 | +0.0017 | [+0.0017, +0.0017] | cal_ladder | 是 |
| S2_count_witness | semceb_Q083 | semceb_Q083::bge_m3_cos__quantile__k4::b0 | 8 | tdec_2b | +0.0045 | +2.51 | +0.0016 | [-0.0031, +0.0082] | cal_ladder | 否 |
| S1_group_existence | semceb_Q023 | semceb_Q023::bge_m3_cos__quantile__k4::b1 | 8 | tdec_2b | +0.0000 | -1.35 | +0.0016 | [+0.0014, +0.0017] | cal_ladder | 是 |
| S1_group_existence | semceb_Q023 | semceb_Q023::bge_m3_cos__quantile__k4::b2 | 8 | tdec_2b | +0.0000 | -1.17 | +0.0014 | [+0.0011, +0.0016] | cal_ladder | 是 |
| S2_count_witness | semceb_Q023 | semceb_Q023::bge_m3_cos__quantile__k4::b0 | 8 | tdec_2b | +0.0000 | -1.09 | +0.0013 | [+0.0012, +0.0013] | cal_ladder | 是 |
| S1_group_existence | semceb_Q068 | semceb_Q068::bm25__zero_bucket_then_quantile__k4::b2 | 8 | tdec_9b | +0.0000 | -1.09 | +0.0013 | [-0.0027, +0.0053] | cal_ladder | 否 |
| S1_group_existence | semceb_Q023 | semceb_Q023::bge_m3_cos__quantile__k4::b0 | 4 | tdec_2b | +0.0000 | -1.08 | +0.0013 | [+0.0013, +0.0013] | cal_ladder | 是 |
| S1_group_existence | semceb_Q023 | semceb_Q023::bge_m3_cos__quantile__k4::b1 | 4 | tdec_2b | +0.0000 | -1.02 | +0.0012 | [+0.0011, +0.0013] | cal_ladder | 是 |
| S1_group_existence | semceb_Q023 | semceb_Q023::bge_m3_cos__quantile__k4::b2 | 8 | tdec_0p8b | +0.0000 | -0.99 | +0.0012 | [+0.0011, +0.0012] | cal_ladder | 是 |
| S1_group_existence | semceb_Q023 | semceb_Q023::bge_m3_cos__quantile__k4::b1 | 8 | tdec_0p8b | +0.0000 | -0.99 | +0.0012 | [+0.0011, +0.0012] | cal_ladder | 是 |
| S1_group_existence | semceb_Q023 | semceb_Q023::bge_m3_cos__quantile__k4::b0 | 8 | tdec_0p8b | +0.0000 | -0.99 | +0.0012 | [+0.0011, +0.0012] | cal_ladder | 是 |
| S2_count_witness | semceb_Q083 | semceb_Q083::bge_m3_cos__quantile__k4::b0 | 8 | tdec_0p8b | +0.0023 | +1.02 | +0.0011 | [-0.0014, +0.0044] | cal_ladder | 否 |
| S1_group_existence | semceb_Q023 | semceb_Q023::bge_m3_cos__quantile__k4::b2 | 4 | tdec_2b | +0.0000 | -0.92 | +0.0011 | [+0.0009, +0.0012] | cal_ladder | 是 |
| S4_score_1d | semceb_Q063 | non_1d_role_complement | 0 | tdec_0p8b | +0.0000 | -3.50 | +0.0010 | [+0.0007, +0.0013] | cal_ladder | 是 |
| S2_count_witness | semceb_Q023 | semceb_Q023::bge_m3_cos__quantile__k4::b1 | 8 | tdec_0p8b | +0.0000 | -0.84 | +0.0010 | [+0.0009, +0.0010] | cal_ladder | 是 |
| S3_field_truncation | semceb_Q070 | - | 0 | tdec_9b | +0.0175 | +10.94 | +0.0010 | [-0.0100, +0.0142] | cal_ladder | 否 |
| S2_count_witness | semceb_Q023 | semceb_Q023::bge_m3_cos__quantile__k4::b2 | 8 | tdec_0p8b | +0.0000 | -0.82 | +0.0010 | [+0.0009, +0.0010] | cal_ladder | 是 |
| S2_count_witness | semceb_Q083 | semceb_Q083::bge_m3_cos__quantile__k4::b1 | 4 | tdec_9b | +0.0181 | +14.70 | +0.0009 | [-0.0111, +0.0179] | cal_ladder | 否 |
| S2_count_witness | semceb_Q023 | semceb_Q023::bge_m3_cos__quantile__k4::b0 | 8 | tdec_0p8b | +0.0000 | -0.81 | +0.0009 | [+0.0009, +0.0009] | cal_ladder | 是 |
| S2_count_witness | semceb_Q023 | semceb_Q023::bge_m3_cos__quantile__k4::b2 | 8 | tdec_2b | +0.0000 | -0.80 | +0.0009 | [+0.0007, +0.0012] | cal_ladder | 是 |
| S2_count_witness | semceb_Q068 | semceb_Q068::bm25__zero_bucket_then_quantile__k4::b2 | 8 | tdec_9b | -0.0102 | -9.48 | +0.0009 | [-0.0090, +0.0100] | cal_ladder | 否 |
| S2_count_witness | enron_entity | enron_entity::bm25__quantile__k4::b0+b1+b2 | 4 | tdec_9b | +0.0000 | -2.95 | +0.0008 | [+0.0008, +0.0008] | cal_ladder | 是 |
| S1_group_existence | semceb_Q023 | semceb_Q023::bge_m3_cos__quantile__k4::b0 | 4 | tdec_0p8b | +0.0000 | -0.67 | +0.0008 | [+0.0008, +0.0008] | cal_ladder | 是 |
| S1_group_existence | semceb_Q023 | semceb_Q023::bge_m3_cos__quantile__k4::b1 | 4 | tdec_0p8b | +0.0000 | -0.66 | +0.0008 | [+0.0007, +0.0008] | cal_ladder | 是 |
| S1_group_existence | semceb_Q023 | semceb_Q023::bge_m3_cos__quantile__k4::b2 | 4 | tdec_0p8b | +0.0000 | -0.65 | +0.0008 | [+0.0007, +0.0008] | cal_ladder | 是 |
| S2_count_witness | semceb_Q023 | semceb_Q023::bge_m3_cos__quantile__k4::b0 | 4 | tdec_2b | +0.0000 | -0.61 | +0.0007 | [+0.0007, +0.0007] | cal_ladder | 是 |
| S2_count_witness | semceb_Q023 | semceb_Q023::bge_m3_cos__quantile__k4::b1 | 4 | tdec_0p8b | +0.0000 | -0.49 | +0.0006 | [+0.0005, +0.0006] | cal_ladder | 是 |
| S2_count_witness | semceb_Q023 | semceb_Q023::bge_m3_cos__quantile__k4::b0 | 4 | tdec_0p8b | +0.0000 | -0.48 | +0.0006 | [+0.0006, +0.0006] | cal_ladder | 是 |
| S2_count_witness | semceb_Q023 | semceb_Q023::bge_m3_cos__quantile__k4::b2 | 4 | tdec_0p8b | +0.0000 | -0.45 | +0.0005 | [+0.0005, +0.0006] | cal_ladder | 是 |
| S2_count_witness | semceb_Q023 | semceb_Q023::bge_m3_cos__quantile__k4::b2 | 4 | tdec_2b | +0.0000 | -0.41 | +0.0005 | [+0.0003, +0.0006] | cal_ladder | 是 |
| S1_group_existence | semceb_Q068 | semceb_Q068::bm25__zero_bucket_then_quantile__k4::b2 | 8 | tdec_4b | +0.0000 | -0.38 | +0.0004 | [-0.0020, +0.0030] | cal_ladder | 否 |
| S2_count_witness | semceb_Q083 | semceb_Q083::bge_m3_cos__quantile__k4::b0 | 4 | tdec_9b | +0.0079 | +6.45 | +0.0004 | [-0.0075, +0.0101] | cal_ladder | 否 |
| S3_field_truncation | esci_exact | - | 0 | tdec_0p8b | +0.0014 | +0.71 | +0.0004 | [-0.0013, +0.0021] | cal_ladder | 否 |
| S1_group_existence | semceb_Q023 | semceb_Q023::bge_m3_cos__quantile__k4::b3 | 4 | tdec_2b | +0.0000 | -0.31 | +0.0004 | [-0.0065, +0.0070] | cal_ladder | 否 |
| S1_group_existence | biodex_reaction | biodex_reaction::keyword_overlap__zero_bucket_then_quantile__k4::b0 | 8 | tdec_9b | +0.0000 | -309.26 | +0.0004 | [+0.0003, +0.0004] | cal_ladder | 是 |
| S1_group_existence | biodex_reaction | biodex_reaction::keyword_overlap__zero_bucket_then_quantile__k4::b0 | 4 | tdec_9b | +0.0000 | -262.73 | +0.0003 | [+0.0003, +0.0003] | cal_ladder | 是 |
| S2_count_witness | semceb_Q083 | semceb_Q083::bge_m3_cos__quantile__k4::b0 | 8 | tdec_9b | +0.0079 | +6.58 | +0.0003 | [-0.0078, +0.0104] | cal_ladder | 否 |
| S2_count_witness | enron_pipeline | enron_pipeline::bm25__quantile__k4::b0+b1+b2 | 4 | tdec_9b | +0.0000 | -3.82 | +0.0001 | [+0.0001, +0.0002] | cal_ladder | 是 |
| S1_group_existence | biodex_reaction | biodex_reaction::keyword_overlap__zero_bucket_then_quantile__k4::b0 | 8 | tdec_2b | +0.0000 | -81.13 | +0.0001 | [+0.0001, +0.0001] | cal_ladder | 是 |
| S1_group_existence | biodex_reaction | biodex_reaction::keyword_overlap__zero_bucket_then_quantile__k4::b0 | 4 | tdec_2b | +0.0000 | -68.10 | +0.0001 | [+0.0001, +0.0001] | cal_ladder | 是 |
| S1_group_existence | biodex_reaction | biodex_reaction::keyword_overlap__zero_bucket_then_quantile__k4::b0 | 8 | tdec_0p8b | +0.0000 | -51.66 | +0.0001 | [-0.0008, +0.0008] | cal_ladder | 否 |
| S1_group_existence | biodex_reaction | biodex_reaction::keyword_overlap__zero_bucket_then_quantile__k4::b0 | 4 | tdec_0p8b | +0.0000 | -42.69 | +0.0000 | [-0.0008, +0.0008] | cal_ladder | 否 |
| S1_group_existence | semceb_Q023 | semceb_Q023::bge_m3_cos__quantile__k4::b3 | 8 | tdec_2b | +0.0000 | -0.04 | +0.0000 | [-0.0070, +0.0055] | cal_ladder | 否 |
| S2_count_witness | enron_pipeline | enron_pipeline::bm25__quantile__k4::b0+b1+b2 | 8 | tdec_9b | +0.0000 | +1.10 | -0.0000 | [-0.0001, -0.0000] | cal_ladder | 否 |
| S2_count_witness | biodex_reaction | biodex_reaction::keyword_overlap__zero_bucket_then_quantile__k4::b0 | 4 | tdec_0p8b | -0.0002 | -43.38 | -0.0002 | [-0.0008, +0.0003] | cal_ladder | 否 |
| S2_count_witness | semceb_Q023 | semceb_Q023::bge_m3_cos__quantile__k4::b3 | 4 | tdec_9b | +0.0000 | +0.19 | -0.0002 | [-0.0052, +0.0051] | cal_ladder | 否 |
| S2_count_witness | semceb_Q023 | semceb_Q023::bge_m3_cos__quantile__k4::b1 | 8 | tdec_2b | -0.0013 | -0.95 | -0.0002 | [-0.0031, +0.0013] | cal_ladder | 否 |
| S1_group_existence | semceb_Q083 | semceb_Q083::bge_m3_cos__quantile__k4::b0 | 8 | tdec_0p8b | +0.0011 | +1.18 | -0.0002 | [-0.0016, +0.0020] | cal_ladder | 否 |
| S1_group_existence | semceb_Q068 | semceb_Q068::bm25__zero_bucket_then_quantile__k4::b0 | 4 | tdec_0p8b | +0.0011 | +1.29 | -0.0004 | [-0.0019, +0.0026] | cal_ladder | 否 |
| S1_group_existence | semceb_Q068 | semceb_Q068::bm25__zero_bucket_then_quantile__k4::b1 | 4 | tdec_0p8b | +0.0011 | +1.31 | -0.0004 | [-0.0019, +0.0026] | cal_ladder | 否 |
| S2_count_witness | biodex_reaction | biodex_reaction::keyword_overlap__zero_bucket_then_quantile__k4::b0 | 8 | tdec_0p8b | -0.0005 | -50.71 | -0.0004 | [-0.0013, +0.0002] | cal_ladder | 否 |
| S1_group_existence | semceb_Q083 | semceb_Q083::bge_m3_cos__quantile__k4::b0 | 4 | tdec_0p8b | +0.0011 | +1.35 | -0.0004 | [-0.0018, +0.0018] | cal_ladder | 否 |
| S1_group_existence | enron_entity | enron_entity::bm25__quantile__k4::b0+b1+b2 | 8 | tdec_9b | +0.0000 | +1.68 | -0.0005 | [-0.0011, -0.0000] | cal_ladder | 否 |
| S2_count_witness | enron_entity | enron_entity::bm25__quantile__k4::b0+b1+b2 | 8 | tdec_9b | +0.0000 | +2.02 | -0.0006 | [-0.0007, -0.0004] | cal_ladder | 否 |
| S2_count_witness | semceb_Q023 | semceb_Q023::bge_m3_cos__quantile__k4::b1 | 4 | tdec_2b | -0.0013 | -0.61 | -0.0006 | [-0.0033, +0.0008] | cal_ladder | 否 |
| S2_count_witness | semceb_Q083 | semceb_Q083::bge_m3_cos__quantile__k4::b3 | 8 | tdec_0p8b | +0.0023 | +2.51 | -0.0007 | [-0.0031, +0.0047] | cal_ladder | 否 |
| S1_group_existence | semceb_Q068 | semceb_Q068::bm25__zero_bucket_then_quantile__k4::b2 | 8 | tdec_2b | +0.0034 | +3.54 | -0.0007 | [-0.0042, +0.0034] | cal_ladder | 否 |
| S2_count_witness | semceb_Q068 | semceb_Q068::bm25__zero_bucket_then_quantile__k4::b0 | 4 | tdec_0p8b | +0.0011 | +1.60 | -0.0007 | [-0.0044, +0.0034] | cal_ladder | 否 |
| S1_group_existence | semceb_Q023 | semceb_Q023::bge_m3_cos__quantile__k4::b3 | 8 | tdec_0p8b | -0.0013 | -0.24 | -0.0011 | [-0.0077, +0.0042] | cal_ladder | 否 |
| S2_count_witness | semceb_Q068 | semceb_Q068::bm25__zero_bucket_then_quantile__k4::b1 | 4 | tdec_0p8b | +0.0011 | +1.93 | -0.0011 | [-0.0057, +0.0050] | cal_ladder | 否 |
| S2_count_witness | semceb_Q068 | semceb_Q068::bm25__zero_bucket_then_quantile__k4::b0 | 8 | tdec_0p8b | +0.0011 | +2.00 | -0.0012 | [-0.0024, +0.0016] | cal_ladder | 否 |
| S1_group_existence | semceb_Q068 | semceb_Q068::bm25__zero_bucket_then_quantile__k4::b3 | 8 | tdec_9b | +0.0023 | +2.99 | -0.0012 | [-0.0070, +0.0043] | cal_ladder | 否 |
| S2_count_witness | semceb_Q083 | semceb_Q083::bge_m3_cos__quantile__k4::b0 | 4 | tdec_0p8b | +0.0000 | +1.08 | -0.0013 | [-0.0048, +0.0015] | cal_ladder | 否 |
| S1_group_existence | semceb_Q068 | semceb_Q068::bm25__zero_bucket_then_quantile__k4::b0 | 8 | tdec_2b | +0.0023 | +3.26 | -0.0015 | [-0.0039, +0.0026] | cal_ladder | 否 |
| S1_group_existence | semceb_Q068 | semceb_Q068::bm25__zero_bucket_then_quantile__k4::b2 | 4 | tdec_0p8b | +0.0000 | +1.61 | -0.0019 | [-0.0023, -0.0014] | cal_ladder | 否 |
| S1_group_existence | semceb_Q083 | semceb_Q083::bge_m3_cos__quantile__k4::b1 | 8 | tdec_0p8b | +0.0000 | +1.66 | -0.0019 | [-0.0022, -0.0016] | cal_ladder | 否 |
| S1_group_existence | semceb_Q068 | semceb_Q068::bm25__zero_bucket_then_quantile__k4::b3 | 8 | tdec_2b | +0.0023 | +3.65 | -0.0020 | [-0.0043, +0.0014] | cal_ladder | 否 |
| S1_group_existence | semceb_Q068 | semceb_Q068::bm25__zero_bucket_then_quantile__k4::b3 | 4 | tdec_0p8b | +0.0000 | +1.75 | -0.0020 | [-0.0025, -0.0015] | cal_ladder | 否 |
| S1_group_existence | semceb_Q068 | semceb_Q068::bm25__zero_bucket_then_quantile__k4::b0 | 8 | tdec_0p8b | +0.0000 | +1.77 | -0.0021 | [-0.0022, -0.0019] | cal_ladder | 否 |
| S2_count_witness | semceb_Q083 | semceb_Q083::bge_m3_cos__quantile__k4::b1 | 8 | tdec_0p8b | +0.0000 | +1.78 | -0.0021 | [-0.0024, -0.0017] | cal_ladder | 否 |
| S2_count_witness | semceb_Q083 | semceb_Q083::bge_m3_cos__quantile__k4::b1 | 4 | tdec_0p8b | +0.0000 | +1.81 | -0.0021 | [-0.0025, -0.0017] | cal_ladder | 否 |
| S2_count_witness | semceb_Q068 | semceb_Q068::bm25__zero_bucket_then_quantile__k4::b2 | 4 | tdec_0p8b | +0.0000 | +1.85 | -0.0022 | [-0.0025, -0.0018] | cal_ladder | 否 |
| S1_group_existence | fever_supports | fever_supports::bge_m3_cos__quantile__k4::b3 | 8 | tdec_0p8b | +0.0000 | +1.08 | -0.0022 | [-0.0022, -0.0021] | task_cal_ladder | 否 |
| S1_group_existence | semceb_Q068 | semceb_Q068::bm25__zero_bucket_then_quantile__k4::b3 | 8 | tdec_0p8b | +0.0000 | +1.87 | -0.0022 | [-0.0024, -0.0019] | cal_ladder | 否 |
| S1_group_existence | semceb_Q068 | semceb_Q068::bm25__zero_bucket_then_quantile__k4::b1 | 8 | tdec_0p8b | +0.0000 | +1.89 | -0.0022 | [-0.0023, -0.0020] | cal_ladder | 否 |
| S1_group_existence | semceb_Q083 | semceb_Q083::bge_m3_cos__quantile__k4::b1 | 4 | tdec_0p8b | +0.0000 | +1.91 | -0.0022 | [-0.0025, -0.0019] | cal_ladder | 否 |
| S1_group_existence | semceb_Q068 | semceb_Q068::bm25__zero_bucket_then_quantile__k4::b2 | 8 | tdec_0p8b | +0.0000 | +1.94 | -0.0023 | [-0.0024, -0.0020] | cal_ladder | 否 |
| S2_count_witness | semceb_Q083 | semceb_Q083::bge_m3_cos__quantile__k4::b3 | 4 | tdec_0p8b | +0.0011 | +2.91 | -0.0023 | [-0.0035, +0.0004] | cal_ladder | 否 |
| S2_count_witness | biodex_reaction | biodex_reaction::keyword_overlap__zero_bucket_then_quantile__k4::b0 | 8 | tdec_2b | -0.0024 | -73.76 | -0.0023 | [-0.0037, -0.0009] | cal_ladder | 否 |
| S2_count_witness | semceb_Q068 | semceb_Q068::bm25__zero_bucket_then_quantile__k4::b1 | 8 | tdec_0p8b | +0.0000 | +2.09 | -0.0024 | [-0.0025, -0.0023] | cal_ladder | 否 |
| S1_group_existence | semceb_Q083 | semceb_Q083::bge_m3_cos__quantile__k4::b2 | 8 | tdec_0p8b | +0.0000 | +2.13 | -0.0025 | [-0.0026, -0.0023] | cal_ladder | 否 |
| S2_count_witness | semceb_Q068 | semceb_Q068::bm25__zero_bucket_then_quantile__k4::b3 | 4 | tdec_4b | -0.0113 | -7.56 | -0.0025 | [-0.0087, +0.0031] | cal_ladder | 否 |
| S2_count_witness | semceb_Q068 | semceb_Q068::bm25__zero_bucket_then_quantile__k4::b2 | 8 | tdec_0p8b | +0.0000 | +2.14 | -0.0025 | [-0.0026, -0.0024] | cal_ladder | 否 |
| S1_group_existence | semceb_Q023 | semceb_Q023::bge_m3_cos__quantile__k4::b3 | 4 | tdec_0p8b | -0.0027 | -0.14 | -0.0025 | [-0.0079, +0.0003] | cal_ladder | 否 |
| S2_count_witness | semceb_Q068 | semceb_Q068::bm25__zero_bucket_then_quantile__k4::b3 | 8 | tdec_0p8b | +0.0000 | +2.15 | -0.0025 | [-0.0027, -0.0023] | cal_ladder | 否 |
| S1_group_existence | esci_exact | esci_exact::bge_m3_cos__quantile__k4::b3 | 4 | tdec_0p8b | +0.0006 | +3.17 | -0.0025 | [-0.0034, -0.0009] | cal_ladder | 否 |
| S2_count_witness | semceb_Q083 | semceb_Q083::bge_m3_cos__quantile__k4::b2 | 8 | tdec_0p8b | +0.0000 | +2.22 | -0.0026 | [-0.0028, -0.0023] | cal_ladder | 否 |
| S1_group_existence | esci_exact | esci_exact::bge_m3_cos__quantile__k4::b3 | 8 | tdec_0p8b | +0.0006 | +3.32 | -0.0027 | [-0.0035, -0.0010] | cal_ladder | 否 |
| S2_count_witness | enron_pipeline | enron_pipeline::bm25__quantile__k4::b0+b1+b2 | 8 | tdec_2b | -0.0027 | +0.52 | -0.0027 | [-0.0187, +0.0133] | cal_ladder | 否 |
| S1_group_existence | fever_supports | fever_supports::bge_m3_cos__quantile__k4::b3 | 4 | tdec_0p8b | +0.0000 | +1.38 | -0.0028 | [-0.0028, -0.0027] | task_cal_ladder | 否 |
| S1_group_existence | semceb_Q068 | semceb_Q068::bm25__zero_bucket_then_quantile__k4::b1 | 8 | tdec_2b | +0.0011 | +3.34 | -0.0028 | [-0.0040, -0.0003] | cal_ladder | 否 |
| S1_group_existence | semceb_Q083 | semceb_Q083::bge_m3_cos__quantile__k4::b3 | 8 | tdec_0p8b | +0.0000 | +2.37 | -0.0028 | [-0.0029, -0.0027] | cal_ladder | 否 |
| S1_group_existence | semceb_Q068 | semceb_Q068::bm25__zero_bucket_then_quantile__k4::b3 | 8 | tdec_4b | +0.0000 | +2.40 | -0.0028 | [-0.0051, -0.0002] | cal_ladder | 否 |
| S1_group_existence | semceb_Q083 | semceb_Q083::bge_m3_cos__quantile__k4::b2 | 4 | tdec_0p8b | +0.0000 | +2.44 | -0.0028 | [-0.0030, -0.0027] | cal_ladder | 否 |
| S2_count_witness | semceb_Q068 | semceb_Q068::bm25__zero_bucket_then_quantile__k4::b1 | 4 | tdec_2b | +0.0023 | +4.46 | -0.0029 | [-0.0075, +0.0041] | cal_ladder | 否 |
| S1_group_existence | semceb_Q083 | semceb_Q083::bge_m3_cos__quantile__k4::b3 | 4 | tdec_2b | +0.0023 | +4.49 | -0.0030 | [-0.0055, +0.0007] | cal_ladder | 否 |
| S1_group_existence | semceb_Q083 | semceb_Q083::bge_m3_cos__quantile__k4::b2 | 4 | tdec_2b | +0.0011 | +3.70 | -0.0032 | [-0.0099, +0.0040] | cal_ladder | 否 |
| S1_group_existence | semceb_Q083 | semceb_Q083::bge_m3_cos__quantile__k4::b3 | 4 | tdec_0p8b | +0.0000 | +2.76 | -0.0032 | [-0.0034, -0.0031] | cal_ladder | 否 |
| S2_count_witness | biodex_reaction | biodex_reaction::keyword_overlap__zero_bucket_then_quantile__k4::b0 | 4 | tdec_2b | -0.0035 | -65.57 | -0.0034 | [-0.0054, -0.0014] | cal_ladder | 否 |
| S2_count_witness | semceb_Q068 | semceb_Q068::bm25__zero_bucket_then_quantile__k4::b1 | 8 | tdec_2b | +0.0011 | +3.91 | -0.0034 | [-0.0046, -0.0009] | cal_ladder | 否 |
| S2_count_witness | semceb_Q068 | semceb_Q068::bm25__zero_bucket_then_quantile__k4::b2 | 8 | tdec_2b | +0.0011 | +4.09 | -0.0036 | [-0.0048, -0.0012] | cal_ladder | 否 |
| S2_count_witness | semceb_Q023 | semceb_Q023::bge_m3_cos__quantile__k4::b3 | 8 | tdec_0p8b | -0.0040 | -0.19 | -0.0038 | [-0.0104, +0.0003] | cal_ladder | 否 |
| S1_group_existence | fever_supports | fever_supports::bge_m3_cos__quantile__k4::b3 | 8 | tdec_2b | +0.0000 | +1.92 | -0.0038 | [-0.0039, -0.0037] | task_cal_ladder | 否 |
| S1_group_existence | fever_supports | fever_supports::bge_m3_cos__quantile__k4::b2 | 8 | tdec_0p8b | +0.0000 | +1.14 | -0.0039 | [-0.0040, -0.0038] | cal_ladder | 否 |
| S1_group_existence | enron_entity | enron_entity::bm25__quantile__k4::b0+b1+b2 | 4 | tdec_9b | -0.0053 | -4.63 | -0.0040 | [-0.0147, +0.0013] | cal_ladder | 否 |
| S1_group_existence | semceb_Q083 | semceb_Q083::bge_m3_cos__quantile__k4::b1 | 8 | tdec_2b | +0.0000 | +3.47 | -0.0040 | [-0.0042, -0.0039] | cal_ladder | 否 |
| S2_count_witness | semceb_Q068 | semceb_Q068::bm25__zero_bucket_then_quantile__k4::b0 | 4 | tdec_9b | -0.0158 | -10.08 | -0.0041 | [-0.0133, +0.0054] | cal_ladder | 否 |
| S2_count_witness | semceb_Q083 | semceb_Q083::bge_m3_cos__quantile__k4::b1 | 8 | tdec_2b | +0.0000 | +3.69 | -0.0043 | [-0.0045, -0.0040] | cal_ladder | 否 |
| S2_count_witness | semceb_Q068 | semceb_Q068::bm25__zero_bucket_then_quantile__k4::b2 | 4 | tdec_2b | +0.0011 | +4.67 | -0.0043 | [-0.0055, -0.0018] | cal_ladder | 否 |
| S1_group_existence | semceb_Q083 | semceb_Q083::bge_m3_cos__quantile__k4::b2 | 8 | tdec_2b | +0.0000 | +3.82 | -0.0045 | [-0.0046, -0.0043] | cal_ladder | 否 |
| S2_count_witness | semceb_Q068 | semceb_Q068::bm25__zero_bucket_then_quantile__k4::b0 | 8 | tdec_2b | +0.0000 | +3.85 | -0.0045 | [-0.0045, -0.0044] | cal_ladder | 否 |
| S2_count_witness | fever_supports | fever_supports::bge_m3_cos__quantile__k4::b3 | 8 | tdec_2b | +0.0000 | +2.26 | -0.0045 | [-0.0046, -0.0044] | task_cal_ladder | 否 |
| S1_group_existence | fever_supports | fever_supports::bge_m3_cos__quantile__k4::b3 | 4 | tdec_2b | +0.0000 | +2.30 | -0.0046 | [-0.0047, -0.0045] | task_cal_ladder | 否 |
| S2_count_witness | semceb_Q068 | semceb_Q068::bm25__zero_bucket_then_quantile__k4::b2 | 4 | tdec_9b | -0.0181 | -11.48 | -0.0047 | [-0.0157, +0.0052] | cal_ladder | 否 |
| S1_group_existence | fever_supports | fever_supports::bge_m3_cos__quantile__k4::b2 | 4 | tdec_0p8b | +0.0000 | +1.40 | -0.0048 | [-0.0050, -0.0046] | cal_ladder | 否 |
| S2_count_witness | semceb_Q083 | semceb_Q083::bge_m3_cos__quantile__k4::b2 | 8 | tdec_2b | +0.0000 | +4.14 | -0.0048 | [-0.0050, -0.0046] | cal_ladder | 否 |
| S1_group_existence | semceb_Q083 | semceb_Q083::bge_m3_cos__quantile__k4::b3 | 8 | tdec_2b | +0.0000 | +4.15 | -0.0048 | [-0.0050, -0.0046] | cal_ladder | 否 |
| S2_count_witness | semceb_Q083 | semceb_Q083::bge_m3_cos__quantile__k4::b1 | 4 | tdec_2b | +0.0000 | +4.15 | -0.0048 | [-0.0052, -0.0045] | cal_ladder | 否 |
| S1_group_existence | enron_pipeline | enron_pipeline::bm25__quantile__k4::b0+b1+b2 | 4 | tdec_9b | -0.0053 | -5.47 | -0.0051 | [-0.0157, +0.0002] | cal_ladder | 否 |
| S2_count_witness | semceb_Q083 | semceb_Q083::bge_m3_cos__quantile__k4::b2 | 4 | tdec_0p8b | -0.0023 | +2.48 | -0.0052 | [-0.0101, -0.0027] | cal_ladder | 否 |
| S2_count_witness | semceb_Q083 | semceb_Q083::bge_m3_cos__quantile__k4::b3 | 8 | tdec_2b | +0.0000 | +4.53 | -0.0053 | [-0.0055, -0.0051] | cal_ladder | 否 |
| S1_group_existence | enron_pipeline | enron_pipeline::bm25__quantile__k4::b0+b1+b2 | 8 | tdec_9b | -0.0053 | -0.63 | -0.0053 | [-0.0159, +0.0000] | cal_ladder | 否 |
| S2_count_witness | semceb_Q023 | semceb_Q023::bge_m3_cos__quantile__k4::b3 | 8 | tdec_2b | -0.0053 | +0.15 | -0.0055 | [-0.0151, +0.0039] | cal_ladder | 否 |
| S2_count_witness | semceb_Q083 | semceb_Q083::bge_m3_cos__quantile__k4::b2 | 4 | tdec_2b | +0.0000 | +4.79 | -0.0056 | [-0.0058, -0.0053] | cal_ladder | 否 |
| S2_count_witness | semceb_Q068 | semceb_Q068::bm25__zero_bucket_then_quantile__k4::b3 | 8 | tdec_2b | -0.0011 | +4.16 | -0.0060 | [-0.0086, -0.0048] | cal_ladder | 否 |
| S2_count_witness | semceb_Q068 | semceb_Q068::bm25__zero_bucket_then_quantile__k4::b3 | 8 | tdec_4b | -0.0124 | -5.48 | -0.0061 | [-0.0130, +0.0008] | cal_ladder | 否 |
| S2_count_witness | semceb_Q083 | semceb_Q083::bge_m3_cos__quantile__k4::b3 | 4 | tdec_2b | +0.0000 | +5.21 | -0.0061 | [-0.0064, -0.0058] | cal_ladder | 否 |
| S3_field_truncation | semceb_Q072 | - | 0 | tdec_2b | -0.0070 | -0.59 | -0.0061 | [-0.0121, +0.0011] | cal_ladder | 否 |
| S2_count_witness | semceb_Q068 | semceb_Q068::bm25__zero_bucket_then_quantile__k4::b0 | 4 | tdec_2b | -0.0011 | +4.39 | -0.0062 | [-0.0087, -0.0051] | cal_ladder | 否 |
| S1_group_existence | esci_exact | esci_exact::bge_m3_cos__quantile__k4::b3 | 4 | tdec_2b | -0.0006 | +5.67 | -0.0063 | [-0.0096, -0.0038] | cal_ladder | 否 |
| S2_count_witness | semceb_Q068 | semceb_Q068::bm25__zero_bucket_then_quantile__k4::b3 | 4 | tdec_0p8b | -0.0045 | +1.84 | -0.0067 | [-0.0141, -0.0009] | cal_ladder | 否 |
| S2_count_witness | semceb_Q068 | semceb_Q068::bm25__zero_bucket_then_quantile__k4::b3 | 4 | tdec_2b | -0.0011 | +4.78 | -0.0067 | [-0.0093, -0.0054] | cal_ladder | 否 |
| S1_group_existence | fever_supports | fever_supports::bge_m3_cos__quantile__k4::b2 | 8 | tdec_2b | +0.0000 | +2.01 | -0.0069 | [-0.0070, -0.0067] | cal_ladder | 否 |
| S2_count_witness | biodex_reaction | biodex_reaction::keyword_overlap__zero_bucket_then_quantile__k4::b0 | 8 | tdec_9b | -0.0081 | -269.35 | -0.0077 | [-0.0111, -0.0044] | cal_ladder | 否 |
| S2_count_witness | esci_exact | esci_exact::bge_m3_cos__quantile__k4::b3 | 8 | tdec_2b | -0.0045 | +4.51 | -0.0090 | [-0.0329, +0.0127] | cal_ladder | 否 |
| S2_count_witness | semceb_Q068 | semceb_Q068::bm25__zero_bucket_then_quantile__k4::b1 | 4 | tdec_4b | -0.0192 | -8.50 | -0.0093 | [-0.0189, -0.0012] | cal_ladder | 否 |
| S2_count_witness | esci_exact | esci_exact::bge_m3_cos__quantile__k4::b3 | 4 | tdec_2b | -0.0064 | +4.36 | -0.0108 | [-0.0272, +0.0039] | cal_ladder | 否 |
| S1_group_existence | movie_negative | movie_negative::bge_m3_cos__quantile__k4::b2 | 8 | tdec_0p8b | +0.0000 | +0.82 | -0.0114 | [-0.0116, -0.0112] | cal_ladder | 否 |
| S2_count_witness | semceb_Q068 | semceb_Q068::bm25__zero_bucket_then_quantile__k4::b2 | 4 | tdec_4b | -0.0203 | -7.58 | -0.0115 | [-0.0241, -0.0002] | cal_ladder | 否 |
| S1_group_existence | movie_negative | movie_negative::bge_m3_cos__quantile__k4::b3 | 8 | tdec_0p8b | +0.0000 | +0.81 | -0.0117 | [-0.0119, -0.0115] | cal_ladder | 否 |
| S1_group_existence | esci_exact | esci_exact::bge_m3_cos__quantile__k4::b3 | 8 | tdec_2b | -0.0064 | +5.79 | -0.0122 | [-0.0199, -0.0065] | cal_ladder | 否 |
| S2_count_witness | fever_supports | fever_supports::bge_m3_cos__quantile__k4::b2 | 8 | tdec_2b | -0.0047 | +2.24 | -0.0124 | [-0.0216, -0.0075] | cal_ladder | 否 |
| S1_group_existence | fever_supports | fever_supports::bge_m3_cos__quantile__k4::b2 | 4 | tdec_2b | -0.0047 | +2.31 | -0.0126 | [-0.0222, -0.0077] | cal_ladder | 否 |
| S2_count_witness | biodex_reaction | biodex_reaction::keyword_overlap__zero_bucket_then_quantile__k4::b0 | 4 | tdec_9b | -0.0130 | -241.33 | -0.0127 | [-0.0170, -0.0087] | cal_ladder | 否 |
| S2_count_witness | movie_negative | movie_negative::bge_m3_cos__quantile__k4::b3 | 8 | tdec_0p8b | +0.0000 | +0.88 | -0.0128 | [-0.0129, -0.0126] | cal_ladder | 否 |
| S2_count_witness | semceb_Q068 | semceb_Q068::bm25__zero_bucket_then_quantile__k4::b0 | 4 | tdec_4b | -0.0215 | -7.48 | -0.0128 | [-0.0263, -0.0012] | cal_ladder | 否 |
| S2_count_witness | semceb_Q083 | semceb_Q083::bge_m3_cos__quantile__k4::b2 | 4 | tdec_9b | +0.0079 | +18.10 | -0.0132 | [-0.0219, -0.0004] | cal_ladder | 否 |
| S2_count_witness | semceb_Q023 | semceb_Q023::bge_m3_cos__quantile__k4::b3 | 4 | tdec_2b | -0.0133 | +0.03 | -0.0134 | [-0.0252, -0.0027] | cal_ladder | 否 |
| S2_count_witness | esci_exact | esci_exact::bge_m3_cos__quantile__k4::b3 | 8 | tdec_0p8b | -0.0102 | +3.15 | -0.0134 | [-0.0270, -0.0017] | cal_ladder | 否 |
| S1_group_existence | semceb_Q083 | semceb_Q083::bge_m3_cos__quantile__k4::b0 | 8 | tdec_9b | +0.0000 | +11.87 | -0.0138 | [-0.0144, -0.0131] | cal_ladder | 否 |
| S2_count_witness | fever_supports | fever_supports::bge_m3_cos__quantile__k4::b2 | 8 | tdec_0p8b | -0.0094 | +1.29 | -0.0138 | [-0.0325, -0.0045] | cal_ladder | 否 |
| S2_count_witness | esci_exact | esci_exact::bge_m3_cos__quantile__k4::b3 | 4 | tdec_0p8b | -0.0109 | +3.01 | -0.0139 | [-0.0273, -0.0017] | cal_ladder | 否 |
| S2_count_witness | semceb_Q083 | semceb_Q083::bge_m3_cos__quantile__k4::b1 | 8 | tdec_9b | +0.0023 | +14.07 | -0.0141 | [-0.0174, -0.0100] | cal_ladder | 否 |
| S2_count_witness | semceb_Q068 | semceb_Q068::bm25__zero_bucket_then_quantile__k4::b2 | 8 | tdec_4b | -0.0226 | -7.18 | -0.0142 | [-0.0269, -0.0040] | cal_ladder | 否 |
| S1_group_existence | semceb_Q083 | semceb_Q083::bge_m3_cos__quantile__k4::b0 | 4 | tdec_9b | +0.0000 | +12.38 | -0.0144 | [-0.0159, -0.0124] | cal_ladder | 否 |
| S2_count_witness | movie_negative | movie_negative::bge_m3_cos__quantile__k4::b2 | 8 | tdec_0p8b | -0.0031 | +0.82 | -0.0144 | [-0.0294, -0.0017] | cal_ladder | 否 |
| S1_group_existence | fever_supports | fever_supports::bge_m3_cos__quantile__k4::b3 | 8 | tdec_9b | +0.0000 | +7.89 | -0.0158 | [-0.0161, -0.0154] | task_cal_ladder | 否 |
| S2_count_witness | semceb_Q068 | semceb_Q068::bm25__zero_bucket_then_quantile__k4::b1 | 8 | tdec_4b | -0.0237 | -6.67 | -0.0160 | [-0.0251, -0.0069] | cal_ladder | 否 |
| S1_group_existence | semceb_Q083 | semceb_Q083::bge_m3_cos__quantile__k4::b1 | 8 | tdec_9b | +0.0000 | +14.36 | -0.0167 | [-0.0172, -0.0161] | cal_ladder | 否 |
| S2_count_witness | semceb_Q068 | semceb_Q068::bm25__zero_bucket_then_quantile__k4::b0 | 8 | tdec_4b | -0.0260 | -7.93 | -0.0168 | [-0.0283, -0.0071] | cal_ladder | 否 |
| S2_count_witness | semceb_Q023 | semceb_Q023::bge_m3_cos__quantile__k4::b3 | 4 | tdec_0p8b | -0.0173 | -0.31 | -0.0170 | [-0.0288, -0.0050] | cal_ladder | 否 |
| S2_count_witness | semceb_Q083 | semceb_Q083::bge_m3_cos__quantile__k4::b2 | 8 | tdec_9b | +0.0023 | +16.63 | -0.0171 | [-0.0207, -0.0105] | cal_ladder | 否 |
| S1_group_existence | movie_negative | movie_negative::bge_m3_cos__quantile__k4::b2 | 8 | tdec_2b | +0.0000 | +1.26 | -0.0174 | [-0.0178, -0.0171] | cal_ladder | 否 |
| S1_group_existence | fever_supports | fever_supports::bge_m3_cos__quantile__k4::b3 | 4 | tdec_9b | +0.0000 | +8.81 | -0.0176 | [-0.0180, -0.0173] | task_cal_ladder | 否 |
| S1_group_existence | movie_negative | movie_negative::bge_m3_cos__quantile__k4::b3 | 4 | tdec_0p8b | +0.0000 | +1.24 | -0.0179 | [-0.0182, -0.0176] | cal_ladder | 否 |
| S1_group_existence | movie_negative | movie_negative::bge_m3_cos__quantile__k4::b3 | 8 | tdec_2b | +0.0000 | +1.24 | -0.0179 | [-0.0183, -0.0176] | cal_ladder | 否 |
| S2_count_witness | semceb_Q083 | semceb_Q083::bge_m3_cos__quantile__k4::b3 | 8 | tdec_9b | +0.0034 | +18.33 | -0.0180 | [-0.0222, -0.0117] | cal_ladder | 否 |
| S2_count_witness | movie_negative | movie_negative::bge_m3_cos__quantile__k4::b3 | 4 | tdec_0p8b | +0.0000 | +1.25 | -0.0180 | [-0.0265, -0.0093] | cal_ladder | 否 |
| S1_group_existence | semceb_Q083 | semceb_Q083::bge_m3_cos__quantile__k4::b2 | 8 | tdec_9b | +0.0000 | +15.94 | -0.0186 | [-0.0193, -0.0179] | cal_ladder | 否 |
| S4_score_1d | rotowire_points20 | single_entity_ordinal | 0 | tdec_0p8b | -0.0192 | -0.43 | -0.0187 | [-0.0368, -0.0019] | cal_ladder | 否 |
| S2_count_witness | fever_supports | fever_supports::bge_m3_cos__quantile__k4::b3 | 8 | tdec_9b | +0.0000 | +9.38 | -0.0188 | [-0.0192, -0.0184] | task_cal_ladder | 否 |
| S1_group_existence | semceb_Q083 | semceb_Q083::bge_m3_cos__quantile__k4::b1 | 4 | tdec_9b | +0.0000 | +16.42 | -0.0191 | [-0.0199, -0.0184] | cal_ladder | 否 |
| S4_score_1d | semceb_Q063 | non_1d_role_complement | 0 | tdec_9b | -0.0258 | -22.07 | -0.0195 | [-0.0694, +0.0192] | cal_ladder | 否 |
| S1_group_existence | semceb_Q083 | semceb_Q083::bge_m3_cos__quantile__k4::b3 | 8 | tdec_9b | +0.0000 | +17.35 | -0.0202 | [-0.0210, -0.0194] | cal_ladder | 否 |
| S2_count_witness | semceb_Q083 | semceb_Q083::bge_m3_cos__quantile__k4::b3 | 4 | tdec_9b | +0.0023 | +20.20 | -0.0213 | [-0.0245, -0.0173] | cal_ladder | 否 |
| S1_group_existence | semceb_Q083 | semceb_Q083::bge_m3_cos__quantile__k4::b2 | 4 | tdec_9b | +0.0000 | +18.28 | -0.0213 | [-0.0222, -0.0204] | cal_ladder | 否 |
| S2_count_witness | movie_negative | movie_negative::bge_m3_cos__quantile__k4::b2 | 4 | tdec_0p8b | -0.0092 | +0.92 | -0.0219 | [-0.0562, +0.0116] | cal_ladder | 否 |
| S1_group_existence | semceb_Q083 | semceb_Q083::bge_m3_cos__quantile__k4::b3 | 4 | tdec_9b | +0.0000 | +19.90 | -0.0232 | [-0.0242, -0.0222] | cal_ladder | 否 |
| S2_count_witness | movie_negative | movie_negative::bge_m3_cos__quantile__k4::b3 | 8 | tdec_2b | -0.0029 | +1.44 | -0.0237 | [-0.0281, -0.0213] | cal_ladder | 否 |
| S1_group_existence | movie_negative | movie_negative::bge_m3_cos__quantile__k4::b3 | 4 | tdec_2b | +0.0000 | +1.67 | -0.0241 | [-0.0245, -0.0237] | cal_ladder | 否 |
| S1_group_existence | esci_exact | esci_exact::bge_m3_cos__quantile__k4::b3 | 4 | tdec_9b | +0.0000 | +25.00 | -0.0250 | [-0.0263, -0.0236] | cal_ladder | 否 |
| S1_group_existence | esci_exact | esci_exact::bge_m3_cos__quantile__k4::b3 | 8 | tdec_9b | -0.0032 | +23.12 | -0.0263 | [-0.0323, -0.0207] | cal_ladder | 否 |
| S1_group_existence | fever_supports | fever_supports::bge_m3_cos__quantile__k4::b2 | 8 | tdec_9b | +0.0000 | +8.29 | -0.0284 | [-0.0290, -0.0278] | cal_ladder | 否 |
| S1_group_existence | movie_negative | movie_negative::bge_m3_cos__quantile__k4::b2 | 4 | tdec_0p8b | -0.0154 | +1.07 | -0.0301 | [-0.0555, -0.0062] | cal_ladder | 否 |
| S1_group_existence | fever_supports | fever_supports::bge_m3_cos__quantile__k4::b2 | 4 | tdec_9b | +0.0000 | +8.97 | -0.0307 | [-0.0319, -0.0293] | cal_ladder | 否 |
| S3_field_truncation | semceb_Q072 | - | 0 | tdec_0p8b | -0.0321 | +0.12 | -0.0323 | [-0.0411, -0.0234] | cal_ladder | 否 |
| S1_group_existence | movie_negative | movie_negative::bge_m3_cos__quantile__k4::b2 | 4 | tdec_2b | -0.0123 | +1.45 | -0.0324 | [-0.0505, -0.0169] | cal_ladder | 否 |
| S2_count_witness | fever_supports | fever_supports::bge_m3_cos__quantile__k4::b3 | 4 | tdec_9b | -0.0133 | +9.85 | -0.0330 | [-0.0499, -0.0205] | task_cal_ladder | 否 |
| S2_count_witness | fever_supports | fever_supports::bge_m3_cos__quantile__k4::b3 | 8 | tdec_0p8b | -0.0311 | +1.19 | -0.0335 | [-0.0844, -0.0025] | task_cal_ladder | 否 |
| S2_count_witness | fever_supports | fever_supports::bge_m3_cos__quantile__k4::b2 | 8 | tdec_9b | -0.0094 | +9.09 | -0.0405 | [-0.0526, -0.0323] | cal_ladder | 否 |
| S2_count_witness | movie_negative | movie_negative::bge_m3_cos__quantile__k4::b2 | 8 | tdec_2b | -0.0308 | +1.11 | -0.0461 | [-0.0718, -0.0279] | cal_ladder | 否 |
| S2_count_witness | fever_supports | fever_supports::bge_m3_cos__quantile__k4::b2 | 4 | tdec_9b | -0.0189 | +8.17 | -0.0468 | [-0.0665, -0.0314] | cal_ladder | 否 |
| S2_count_witness | esci_exact | esci_exact::bge_m3_cos__quantile__k4::b3 | 8 | tdec_9b | -0.0301 | +17.70 | -0.0478 | [-0.0724, -0.0210] | cal_ladder | 否 |
| S2_count_witness | fever_supports | fever_supports::bge_m3_cos__quantile__k4::b3 | 4 | tdec_2b | -0.0444 | +2.24 | -0.0489 | [-0.0797, -0.0226] | task_cal_ladder | 否 |
| S2_count_witness | esci_exact | esci_exact::bge_m3_cos__quantile__k4::b3 | 4 | tdec_9b | -0.0327 | +16.85 | -0.0495 | [-0.0732, -0.0272] | cal_ladder | 否 |
| S2_count_witness | fever_supports | fever_supports::bge_m3_cos__quantile__k4::b2 | 4 | tdec_2b | -0.0495 | +1.85 | -0.0559 | [-0.0870, -0.0283] | cal_ladder | 否 |
| S1_group_existence | movie_negative | movie_negative::bge_m3_cos__quantile__k4::b2 | 8 | tdec_9b | +0.0000 | +4.48 | -0.0619 | [-0.0631, -0.0606] | cal_ladder | 否 |
| S1_group_existence | movie_negative | movie_negative::bge_m3_cos__quantile__k4::b3 | 8 | tdec_9b | +0.0000 | +4.41 | -0.0636 | [-0.0648, -0.0625] | cal_ladder | 否 |
| S2_count_witness | movie_negative | movie_negative::bge_m3_cos__quantile__k4::b2 | 4 | tdec_2b | -0.0492 | +1.19 | -0.0656 | [-0.1059, -0.0272] | cal_ladder | 否 |
| S1_group_existence | movie_negative | movie_negative::bge_m3_cos__quantile__k4::b2 | 4 | tdec_9b | -0.0031 | +4.83 | -0.0699 | [-0.0845, -0.0561] | cal_ladder | 否 |
| S2_count_witness | movie_negative | movie_negative::bge_m3_cos__quantile__k4::b3 | 4 | tdec_2b | -0.0468 | +1.73 | -0.0718 | [-0.1103, -0.0401] | cal_ladder | 否 |
| S2_count_witness | fever_supports | fever_supports::bge_m3_cos__quantile__k4::b2 | 4 | tdec_0p8b | -0.0684 | +1.26 | -0.0727 | [-0.1126, -0.0333] | cal_ladder | 否 |
| S2_count_witness | fever_supports | fever_supports::bge_m3_cos__quantile__k4::b3 | 4 | tdec_0p8b | -0.0733 | +1.34 | -0.0760 | [-0.1221, -0.0344] | task_cal_ladder | 否 |
| S1_group_existence | movie_negative | movie_negative::bge_m3_cos__quantile__k4::b3 | 4 | tdec_9b | +0.0000 | +5.45 | -0.0788 | [-0.0800, -0.0774] | cal_ladder | 否 |
| S2_count_witness | movie_negative | movie_negative::bge_m3_cos__quantile__k4::b3 | 8 | tdec_9b | +0.0000 | +5.86 | -0.0847 | [-0.0859, -0.0836] | cal_ladder | 否 |
| S2_count_witness | movie_negative | movie_negative::bge_m3_cos__quantile__k4::b2 | 4 | tdec_9b | -0.0338 | +3.99 | -0.0891 | [-0.1258, -0.0535] | cal_ladder | 否 |
| S2_count_witness | movie_negative | movie_negative::bge_m3_cos__quantile__k4::b2 | 8 | tdec_9b | -0.0462 | +3.81 | -0.0988 | [-0.1386, -0.0620] | cal_ladder | 否 |
| S3_field_truncation | rotowire_points20 | - | 0 | tdec_0p8b | -0.1131 | +0.50 | -0.1136 | [-0.1350, -0.0950] | cal_ladder | 否 |
| S3_field_truncation | rotowire_points20 | - | 0 | tdec_2b | -0.1163 | +0.02 | -0.1164 | [-0.1391, -0.0968] | cal_ladder | 否 |
| S2_count_witness | movie_negative | movie_negative::bge_m3_cos__quantile__k4::b3 | 4 | tdec_9b | -0.0556 | +6.20 | -0.1451 | [-0.1811, -0.1167] | cal_ladder | 否 |
| S3_field_truncation | rotowire_points20 | - | 0 | tdec_9b | -0.2067 | -9.61 | -0.1972 | [-0.2265, -0.1719] | cal_ladder | 否 |
| S3_field_truncation | semceb_Q044 | - | 0 | tdec_9b | -0.5705 | -10.07 | -0.5552 | [-0.7216, -0.3998] | cal_ladder | 否 |

## 三、Q2 档位换位（交互项）

- `U_bal` 显著交互的来源族（BH + CI 不含零）：['biodex', 'enron', 'esci', 'fever', 'movie', 'semceb']（门槛 2）
- **判定：换位成立**

| 效用目标 | 全切片显著族（BH+CI） | 剔除负对照主测显著族（BH+CI） | 主测满足门槛 |
|---|---|---|---|
| `U_bal` | biodex, enron, esci, fever, movie, semceb (6) | biodex, enron, esci, semceb (4) | 是 |
| `U_hp` | esci, fever, movie, semceb (4) | semceb (1) | 否 |
| `U_hr` | enron, fever, movie, semceb (4) | enron, semceb (2) | 是 |
| `U_htp` | enron, esci, fever, movie, semceb (5) | enron, esci, semceb (3) | 是 |

| 结构 | 任务 | 桶 | 档位对 | 交互 | 95% CI | 显著 | S0 最优档 | 结构最优档 |
|---|---|---|---|---:|---|---|---|---|
| S3_field_truncation | semceb_Q044 |  | tdec_0p8b/tdec_9b | +0.6841 | [+0.4884, +0.8928] | 是 | tdec_9b | tdec_2b |
| S3_field_truncation | semceb_Q044 |  | tdec_2b/tdec_9b | +0.6717 | [+0.4376, +0.9139] | 是 | tdec_9b | tdec_2b |
| S3_field_truncation | semceb_Q070 |  | tdec_0p8b/tdec_9b | +0.1882 | [+0.1222, +0.2527] | 是 | tdec_9b | tdec_2b |
| S3_field_truncation | semceb_Q070 |  | tdec_0p8b/tdec_2b | +0.1324 | [+0.0864, +0.1761] | 是 | tdec_9b | tdec_2b |
| S2_count_witness | movie_negative | movie_negative::bge_m3_cos__quantile__k4::b3 | tdec_0p8b/tdec_9b | +0.1271 | [+0.0972, +0.1653] | 是 | tdec_2b | tdec_0p8b |
| S4_score_1d | semceb_Q064 |  | tdec_2b/tdec_9b | -0.1108 | [-0.1604, -0.0470] | 是 | tdec_2b | tdec_2b |
| S4_score_1d | semceb_Q064 |  | tdec_0p8b/tdec_2b | +0.0913 | [+0.0282, +0.1719] | 是 | tdec_2b | tdec_2b |
| S2_count_witness | movie_negative | movie_negative::bge_m3_cos__quantile__k4::b2 | tdec_0p8b/tdec_9b | +0.0844 | [+0.0441, +0.1246] | 是 | tdec_2b | tdec_0p8b |
| S3_field_truncation | rotowire_points20 |  | tdec_0p8b/tdec_9b | +0.0836 | [+0.0556, +0.1127] | 是 | tdec_2b | tdec_2b |
| S3_field_truncation | rotowire_points20 |  | tdec_2b/tdec_9b | +0.0809 | [+0.0532, +0.1105] | 是 | tdec_2b | tdec_2b |
| S2_count_witness | movie_negative | movie_negative::bge_m3_cos__quantile__k4::b3 | tdec_2b/tdec_9b | +0.0733 | [+0.0474, +0.0985] | 是 | tdec_2b | tdec_0p8b |
| S2_count_witness | movie_negative | movie_negative::bge_m3_cos__quantile__k4::b3 | tdec_0p8b/tdec_9b | +0.0719 | [+0.0710, +0.0729] | 是 | tdec_2b | tdec_0p8b |
| S2_count_witness | movie_negative | movie_negative::bge_m3_cos__quantile__k4::b2 | tdec_0p8b/tdec_9b | +0.0671 | [+0.0186, +0.1131] | 是 | tdec_2b | tdec_0p8b |
| S2_count_witness | movie_negative | movie_negative::bge_m3_cos__quantile__k4::b3 | tdec_2b/tdec_9b | +0.0610 | [+0.0562, +0.0638] | 是 | tdec_2b | tdec_0p8b |
| S1_group_existence | movie_negative | movie_negative::bge_m3_cos__quantile__k4::b3 | tdec_0p8b/tdec_9b | +0.0609 | [+0.0598, +0.0619] | 是 | tdec_2b | tdec_2b |
| S3_field_truncation | semceb_Q070 |  | tdec_2b/tdec_9b | +0.0559 | [+0.0219, +0.0928] | 是 | tdec_9b | tdec_2b |
| S1_group_existence | movie_negative | movie_negative::bge_m3_cos__quantile__k4::b3 | tdec_2b/tdec_9b | +0.0547 | [+0.0537, +0.0556] | 是 | tdec_2b | tdec_2b |
| S2_count_witness | movie_negative | movie_negative::bge_m3_cos__quantile__k4::b3 | tdec_0p8b/tdec_2b | +0.0538 | [+0.0207, +0.0925] | 是 | tdec_2b | tdec_0p8b |
| S2_count_witness | movie_negative | movie_negative::bge_m3_cos__quantile__k4::b2 | tdec_2b/tdec_9b | +0.0528 | [+0.0209, +0.0816] | 是 | tdec_2b | tdec_0p8b |
| S1_group_existence | movie_negative | movie_negative::bge_m3_cos__quantile__k4::b3 | tdec_0p8b/tdec_9b | +0.0519 | [+0.0510, +0.0529] | 是 | tdec_2b | tdec_2b |
| S1_group_existence | movie_negative | movie_negative::bge_m3_cos__quantile__k4::b2 | tdec_0p8b/tdec_9b | +0.0505 | [+0.0495, +0.0515] | 是 | tdec_2b | tdec_2b |
| S1_group_existence | movie_negative | movie_negative::bge_m3_cos__quantile__k4::b3 | tdec_2b/tdec_9b | +0.0457 | [+0.0449, +0.0466] | 是 | tdec_2b | tdec_2b |
| S1_group_existence | movie_negative | movie_negative::bge_m3_cos__quantile__k4::b2 | tdec_2b/tdec_9b | +0.0445 | [+0.0436, +0.0453] | 是 | tdec_2b | tdec_2b |
| S2_count_witness | movie_negative | movie_negative::bge_m3_cos__quantile__k4::b2 | tdec_0p8b/tdec_2b | +0.0437 | [+0.0044, +0.0809] | 是 | tdec_2b | tdec_0p8b |
| S2_count_witness | fever_supports | fever_supports::bge_m3_cos__quantile__k4::b3 | tdec_0p8b/tdec_9b | -0.0430 | [-0.0889, -0.0053] | 是 | tdec_0p8b | tdec_2b |
| S1_group_existence | movie_negative | movie_negative::bge_m3_cos__quantile__k4::b2 | tdec_0p8b/tdec_9b | +0.0397 | [+0.0121, +0.0670] | 是 | tdec_2b | tdec_2b |
| S2_count_witness | esci_exact | esci_exact::bge_m3_cos__quantile__k4::b3 | tdec_2b/tdec_9b | +0.0388 | [+0.0161, +0.0615] | 是 | tdec_2b | tdec_2b |
| S2_count_witness | esci_exact | esci_exact::bge_m3_cos__quantile__k4::b3 | tdec_2b/tdec_9b | +0.0387 | [+0.0178, +0.0590] | 是 | tdec_2b | tdec_2b |
| S1_group_existence | movie_negative | movie_negative::bge_m3_cos__quantile__k4::b2 | tdec_2b/tdec_9b | +0.0375 | [+0.0166, +0.0576] | 是 | tdec_2b | tdec_2b |
| S2_count_witness | esci_exact | esci_exact::bge_m3_cos__quantile__k4::b3 | tdec_0p8b/tdec_9b | +0.0356 | [+0.0107, +0.0600] | 是 | tdec_2b | tdec_2b |
| S3_field_truncation | semceb_Q072 |  | tdec_0p8b/tdec_9b | -0.0353 | [-0.0445, -0.0259] | 是 | tdec_2b | tdec_2b |
| S1_group_existence | semceb_Q083 | semceb_Q083::bge_m3_cos__quantile__k4::b0 | tdec_2b/tdec_9b | +0.0349 | [+0.0246, +0.0486] | 是 | tdec_0p8b | tdec_0p8b |
| S2_count_witness | esci_exact | esci_exact::bge_m3_cos__quantile__k4::b3 | tdec_0p8b/tdec_9b | +0.0344 | [+0.0070, +0.0607] | 是 | tdec_2b | tdec_2b |
| S2_count_witness | movie_negative | movie_negative::bge_m3_cos__quantile__k4::b2 | tdec_0p8b/tdec_2b | +0.0316 | [+0.0075, +0.0592] | 是 | tdec_2b | tdec_0p8b |
| S1_group_existence | enron_entity | enron_entity::bm25__quantile__k4::b0+b1+b2 | tdec_0p8b/tdec_9b | +0.0312 | [+0.0099, +0.0525] | 是 | tdec_2b | tdec_0p8b |
| S2_count_witness | fever_supports | fever_supports::bge_m3_cos__quantile__k4::b3 | tdec_0p8b/tdec_2b | -0.0290 | [-0.0799, +0.0020] | 否 | tdec_0p8b | tdec_2b |
| S2_count_witness | fever_supports | fever_supports::bge_m3_cos__quantile__k4::b2 | tdec_2b/tdec_9b | +0.0281 | [+0.0227, +0.0371] | 是 | tdec_2b | tdec_2b |
| S2_count_witness | fever_supports | fever_supports::bge_m3_cos__quantile__k4::b3 | tdec_0p8b/tdec_2b | -0.0271 | [-0.0819, +0.0238] | 否 | tdec_0p8b | tdec_2b |
| S1_group_existence | enron_entity | enron_entity::bm25__quantile__k4::b0+b1+b2 | tdec_0p8b/tdec_9b | +0.0270 | [+0.0090, +0.0460] | 是 | tdec_2b | tdec_0p8b |
| S3_field_truncation | esci_exact |  | tdec_0p8b/tdec_9b | -0.0270 | [-0.0335, -0.0212] | 是 | tdec_2b | tdec_9b |

## 四、并发请求延迟曲线（elapsed_ms ~ c0 + c1·tok + c2·tok²）

| 档位 | n | c1 | c2 | R² | 超线性 |
|---|---:|---:|---:|---:|---|
| tdec_0p8b | 94330 | 4.665e-01 | -2.022e-05 | 0.541 | 否 |
| tdec_2b | 94330 | 7.854e-01 | -3.675e-05 | 0.657 | 否 |
| tdec_4b | 5134 | -2.759e+00 | 1.492e-03 | 0.015 | 是 |
| tdec_9b | 94330 | 3.181e+00 | -1.544e-04 | 0.783 | 否 |

> 请求延迟含并发排队。卡秒按结构调用账本的吞吐摊销。

## 五、4B 条件补跑判定

- 触发门槛档补跑的切片：['S1_group_existence / semceb_Q068 / semceb_Q068::bm25__zero_bucket_then_quantile__k4::b1 / k=8', 'S2_count_witness / semceb_Q068 / semceb_Q068::bm25__zero_bucket_then_quantile__k4::b3 / k=4', 'S2_count_witness / semceb_Q068 / semceb_Q068::bm25__zero_bucket_then_quantile__k4::b3 / k=8']
- 动作：backfill_tdec_4b_on_that_structure_only（本协议唯一允许的事后扩跑）

